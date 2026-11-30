"""
Motor de Visión Artificial y Seguimiento Autónomo ("Modo Mírame" y "Modo Sígueme") - Fase 2.
Características:
- Soporta 3 fuentes de vídeo:
  1. Cámara frontal WebRTC del Unitree Go2 (`conn.video` en modo `webrtc`).
  2. Webcam local del portátil (`cv2.VideoCapture(0)` en modo `mock` o pruebas sin robot).
  3. Escena sintética interactiva de respaldo si no hay webcam física disponible.
- Detección en tiempo real de caras (frontal + perfil) con OpenCV Haar Cascades y filtrado EMA.
- Dos modos de control autónomo por visión (Visual Servoing):
  * `watch_me`  ("Modo Mírame"): El perro no camina; mueve su cabeza/torso con `Euler(roll, pitch, yaw)`
    para mantener tu cara centrada en su cámara.
  * `follow_me` ("Modo Sígueme"): El perro gira hacia ti (`vyaw`) y camina hacia adelante/atrás (`vx`)
    según la distancia estimada por el tamaño de tu cara, manteniendo ~1.5 m de distancia segura.
- Renderiza un HUD táctico sobre el stream MJPEG (`/api/vision/stream`) a ~20 FPS.
"""

import asyncio
import logging
import math
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

import cv2
import numpy as np

from src.robot_controller import BaseRobotController

logger = logging.getLogger("unitree.vision")

VisionMode = Literal["off", "camera_only", "watch_me", "follow_me"]
CameraSource = Literal["auto", "webcam", "robot", "synthetic"]

YUNET_ONNX_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
YUNET_ONNX_PATH = Path(__file__).resolve().parent / "models" / "face_detection_yunet_2023mar.onnx"


@dataclass
class VisionStatus:
    """Estado en tiempo real del motor de visión artificial."""

    enabled: bool = False
    mode: VisionMode = "off"
    source: str = "webcam"
    faces_detected: int = 0
    target_locked: bool = False
    error_x: float = 0.0        # -1.0 (izquierda) a +1.0 (derecha)
    error_y: float = 0.0        # -1.0 (arriba) a +1.0 (abajo)
    face_area_ratio: float = 0.0  # Fracción del área del frame ocupada por la cara
    distance_label: str = "Sin objetivo"
    active_command: str = "En espera"
    fps: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class VisionEngine:
    """
    Orquesta la captura de vídeo (Go2 WebRTC o Webcam), detección de caras/personas
    y el lazo de control proporcional (Visual Servoing) sobre el Unitree Go2.
    """

    def __init__(self, robot: BaseRobotController) -> None:
        self.robot = robot
        self.status = VisionStatus()
        self.requested_source: CameraSource = "auto"

        # Detector neuronal de rostros YuNet (OpenCV FaceDetectorYN, 227 KB ONNX)
        self._yunet_detector: Any = None
        self._face_cascade: Any = None
        self._init_face_detector()

        # Estado interno de captura y tracking
        self._cap: Optional[cv2.VideoCapture] = None
        self._latest_robot_frame: Optional[np.ndarray] = None
        self._latest_jpeg: Optional[bytes] = None
        self._loop_task: Optional[asyncio.Task] = None
        self._running: bool = False

        # Suavizado exponencial (EMA) del objetivo para movimientos fluidos del robot
        self._smooth_cx: float = 0.5
        self._smooth_cy: float = 0.5
        self._smooth_area: float = 0.0
        self._last_seen_time: float = 0.0

        # Estado de comando actual en el robot
        self._cur_yaw: float = 0.0
        self._cur_pitch: float = 0.0
        self._last_control_time: float = 0.0
        self._status_callback: Optional[Callable[[Dict[str, Any]], Any]] = None

    def _init_face_detector(self) -> None:
        """Inicializa el detector neuronal de caras YuNet (OpenCV 5.x/4.x) con puntos faciales."""
        try:
            YUNET_ONNX_PATH.parent.mkdir(parents=True, exist_ok=True)
            if not YUNET_ONNX_PATH.exists():
                logger.info("⬇️ Descargando modelo ligero YuNet Face Detection (227 KB)...")
                urllib.request.urlretrieve(YUNET_ONNX_URL, str(YUNET_ONNX_PATH))

            if hasattr(cv2, "FaceDetectorYN"):
                self._yunet_detector = cv2.FaceDetectorYN.create(
                    str(YUNET_ONNX_PATH),
                    "",
                    (640, 360),
                    0.55,
                    0.3,
                    5000,
                )
                logger.info("👁️ Detector neuronal de rostros OpenCV YuNet inicializado.")
                return
        except Exception as exc:
            logger.warning("Aviso inicializando YuNet (%s). Probando fallback CascadeClassifier...", exc)

        if hasattr(cv2, "CascadeClassifier"):
            self._face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )

    def set_status_callback(self, callback: Callable[[Dict[str, Any]], Any]) -> None:
        self._status_callback = callback

    async def set_mode(
        self,
        mode: VisionMode,
        source: Optional[CameraSource] = None,
    ) -> VisionStatus:
        """Cambia el modo de visión ('off', 'camera_only', 'watch_me', 'follow_me')."""
        if source is not None:
            self.requested_source = source

        if mode == "off":
            await self.stop()
            return self.status

        self.status.mode = mode
        self.status.enabled = True

        # Activar o desactivar evasión de obstáculos en el Go2 real cuando está en follow_me
        await self._configure_robot_vision_mode(mode)

        if not self._running or self._loop_task is None or self._loop_task.done():
            self._running = True
            self._loop_task = asyncio.create_task(self._vision_main_loop())

        logger.info("👁️ Modo de visión cambiado a: %s (fuente: %s)", mode.upper(), self.requested_source)
        return self.status

    async def stop(self) -> None:
        """Detiene inmediatamente el seguimiento autónomo y libera la cámara."""
        self._running = False
        self.status.enabled = False
        self.status.mode = "off"
        self.status.target_locked = False
        self.status.faces_detected = 0
        self.status.active_command = "Desactivado"

        if self._loop_task and not self._loop_task.done():
            self._loop_task.cancel()
            try:
                await self._loop_task
            except asyncio.CancelledError:
                pass

        self._release_webcam()
        await self._reset_robot_tracking_pose()
        logger.info("👁️ Motor de visión detenido.")

    def describe_scene_es(self) -> str:
        """Devuelve una descripción natural en español de lo que está viendo la cámara ahora mismo."""
        if not self.status.enabled:
            return "Ahora mismo tengo la cámara apagada, pero si me dices 'mírame' o 'sígueme' la encenderé al instante."

        n = self.status.faces_detected
        if n == 0:
            return "Estoy mirando con mi cámara frontal, pero ahora mismo no veo ninguna cara delante de mí. ¡Ponte frente a mi visor!"

        pos_x = (
            "bien centrado frente a mí"
            if abs(self.status.error_x) < 0.18
            else ("a mi izquierda" if self.status.error_x < 0 else "a mi derecha")
        )
        dist = self.status.distance_label.lower()

        if n == 1:
            return f"¡Te veo perfectamente! Detecto a una persona {pos_x}, a una distancia {dist}."
        return f"¡Veo a {n} personas frente a mi cámara! Mi objetivo principal está {pos_x}, a distancia {dist}."

    def get_latest_jpeg(self) -> bytes:
        """Devuelve el último frame procesado en formato JPEG para el stream MJPEG."""
        if self._latest_jpeg:
            return self._latest_jpeg
        return self._generate_placeholder_jpeg("INICIANDO CAMARA...")

    # ==========================================================================
    # CONEXIÓN CON CÁMARA WEBRTC DEL UNITREE GO2 O WEBCAM LOCAL
    # ==========================================================================

    async def _configure_robot_vision_mode(self, mode: VisionMode) -> None:
        """Configura el canal de vídeo WebRTC y la evasión de obstáculos si estamos conectados al Go2 real."""
        conn = getattr(self.robot, "conn", None)
        if conn is not None and getattr(conn, "isConnected", False):
            try:
                if hasattr(conn, "video") and conn.video is not None:
                    conn.video.switchVideoChannel(True)
                    if self._on_webrtc_video_track not in conn.video.track_callbacks:
                        conn.video.add_track_callback(self._on_webrtc_video_track)
            except Exception as exc:
                logger.debug("Aviso activando canal de vídeo WebRTC del Go2: %s", exc)

        if mode == "watch_me":
            await self.robot.set_head_led("cyan", duration=5)
        elif mode == "follow_me":
            await self.robot.set_head_led("green", duration=5)

    async def _on_webrtc_video_track(self, track: Any) -> None:
        """Recibe el track de vídeo H.264 del Unitree Go2 vía aiortc y actualiza `self._latest_robot_frame`."""
        logger.info("📹 Recibiendo stream de vídeo WebRTC de la cámara frontal del Unitree Go2.")
        try:
            while self._running:
                frame = await track.recv()
                img = frame.to_ndarray(format="bgr24")
                self._latest_robot_frame = img
        except Exception as exc:
            logger.debug("Stream de vídeo WebRTC finalizado: %s", exc)

    def _acquire_frame_sync(self, t_elapsed: float) -> Tuple[np.ndarray, str]:
        """Obtiene el siguiente frame BGR desde la cámara del robot, la webcam del PC o el generador sintético."""
        use_robot = (
            self.requested_source == "robot"
            or (self.requested_source == "auto" and self.robot.telemetry.mode == "webrtc" and self._latest_robot_frame is not None)
        )
        if use_robot and self._latest_robot_frame is not None:
            return self._latest_robot_frame.copy(), "robot_go2"

        if self.requested_source != "synthetic":
            if self._cap is None or not self._cap.isOpened():
                try:
                    # En Windows CAP_DSHOW abre la webcam mucho más rápido sin bloquear
                    self._cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
                    if not self._cap.isOpened():
                        self._cap = cv2.VideoCapture(0)
                    if self._cap.isOpened():
                        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)
                except Exception:
                    self._cap = None

            if self._cap is not None and self._cap.isOpened():
                ok, frame = self._cap.read()
                if ok and frame is not None:
                    # Efecto espejo en webcam para que moverse a la izquierda/derecha sea intuitivo
                    return cv2.flip(frame, 1), "webcam_pc"

        return self._generate_synthetic_frame(t_elapsed), "simulador_virtual"

    def _release_webcam(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

    # ==========================================================================
    # BUCLE PRINCIPAL DE VISIÓN + DETECCIÓN + VISUAL SERVOING
    # ==========================================================================

    async def _vision_main_loop(self) -> None:
        t0 = time.monotonic()
        last_frame_t = t0
        try:
            while self._running:
                now = time.monotonic()
                dt = max(0.001, now - last_frame_t)
                last_frame_t = now
                self.status.fps = round(0.85 * self.status.fps + 0.15 * (1.0 / dt), 1)

                # 1. Capturar y detectar caras en hilo separado para no bloquear asyncio
                frame, actual_source, faces = await asyncio.to_thread(
                    self._capture_and_detect_sync,
                    now - t0,
                )
                self.status.source = actual_source
                self.status.faces_detected = len(faces)

                # 2. Actualizar tracking del objetivo principal (la cara más grande)
                h, w = frame.shape[:2]
                if faces:
                    # Ordenar por área descendente
                    faces.sort(key=lambda f: f["bbox"][2] * f["bbox"][3], reverse=True)
                    tx, ty, tw, th = faces[0]["bbox"]
                    raw_cx = (tx + tw / 2.0) / float(w)
                    raw_cy = (ty + th / 2.0) / float(h)
                    raw_area = (tw * th) / float(w * h)

                    alpha = 0.45
                    self._smooth_cx = alpha * raw_cx + (1.0 - alpha) * self._smooth_cx
                    self._smooth_cy = alpha * raw_cy + (1.0 - alpha) * self._smooth_cy
                    self._smooth_area = alpha * raw_area + (1.0 - alpha) * self._smooth_area
                    self._last_seen_time = now

                    self.status.target_locked = True
                    # Error normalizado entre -1.0 y +1.0 respecto al centro (0.5, 0.5)
                    self.status.error_x = round((self._smooth_cx - 0.5) * 2.0, 3)
                    self.status.error_y = round((self._smooth_cy - 0.5) * 2.0, 3)
                    self.status.face_area_ratio = round(self._smooth_area, 4)

                    if self._smooth_area > 0.115:
                        self.status.distance_label = "Muy cerca (<0.9m)"
                    elif self._smooth_area >= 0.042:
                        self.status.distance_label = "Óptima (~1.5m)"
                    else:
                        self.status.distance_label = "Lejos (>2.0m)"
                else:
                    if (now - self._last_seen_time) > 1.2:
                        self.status.target_locked = False
                        self.status.error_x = 0.0
                        self.status.error_y = 0.0
                        self.status.face_area_ratio = 0.0
                        self.status.distance_label = "Buscando cara..."

                # 3. Ejecutar lazo de control Visual Servoing según el modo activo
                await self._apply_visual_servoing(now)

                # 4. Dibujar HUD táctico y codificar a JPEG
                hud_jpeg = await asyncio.to_thread(
                    self._render_hud_and_encode_sync,
                    frame,
                    faces,
                )
                self._latest_jpeg = hud_jpeg

                if self._status_callback:
                    try:
                        await self._status_callback(self.status.to_dict())
                    except Exception:
                        pass

                await asyncio.sleep(0.05)  # ~20 FPS
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.error("Error en bucle de visión artificial: %s", exc)
        finally:
            self._release_webcam()

    def _capture_and_detect_sync(
        self, t_elapsed: float
    ) -> Tuple[np.ndarray, str, List[Dict[str, Any]]]:
        frame, src = self._acquire_frame_sync(t_elapsed)
        h, w = frame.shape[:2]
        if (w, h) != (640, 360):
            frame = cv2.resize(frame, (640, 360))
            h, w = 360, 640

        faces: List[Dict[str, Any]] = []

        # 1. Detección neuronal YuNet (caja + 5 puntos faciales: ojos, nariz, comisuras)
        if self._yunet_detector is not None:
            try:
                self._yunet_detector.setInputSize((w, h))
                _, raw_faces = self._yunet_detector.detect(frame)
                if raw_faces is not None:
                    for row in raw_faces:
                        x, y, fw, fh = int(row[0]), int(row[1]), int(row[2]), int(row[3])
                        score = float(row[14])
                        landmarks = [
                            (int(row[4]), int(row[5])),   # Ojo derecho
                            (int(row[6]), int(row[7])),   # Ojo izquierdo
                            (int(row[8]), int(row[9])),   # Punta nariz
                            (int(row[10]), int(row[11])), # Comisura derecha
                            (int(row[12]), int(row[13])), # Comisura izquierda
                        ]
                        faces.append(
                            {
                                "bbox": (max(0, x), max(0, y), max(10, fw), max(10, fh)),
                                "score": score,
                                "landmarks": landmarks,
                            }
                        )
            except Exception as exc:
                logger.debug("Error en YuNet detect: %s", exc)

        # 2. Fallback Haar Cascade si se usa OpenCV 4.x sin YuNet
        elif self._face_cascade is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            rects = self._face_cascade.detectMultiScale(gray, 1.15, 5, minSize=(38, 38))
            for (x, y, fw, fh) in rects:
                faces.append({"bbox": (int(x), int(y), int(fw), int(fh)), "score": 0.9, "landmarks": []})

        return frame, src, faces

    # ==========================================================================
    # CONTROLADOR PROPORCIONAL DE SEGUIMIENTO ("MÍRAME" Y "SÍGUEME")
    # ==========================================================================

    async def _apply_visual_servoing(self, now: float) -> None:
        """
        Aplica los comandos de seguimiento al robot (tanto en modo WebRTC real como en el Simulador Mock):
        - `watch_me`: Ajusta orientación Euler (Pitch y Yaw) para mirar siempre a la cara.
        - `follow_me`: Gira (`vyaw`) y camina hacia adelante/atrás (`vx`) para seguir a la persona.
        """
        if self.robot.telemetry.emergency_active:
            self.status.active_command = "🛑 DETENIDO POR EMERGENCIA"
            return

        if self.status.mode == "camera_only":
            self.status.active_command = "📷 Solo visualización (sin movimiento)"
            return

        # Limitar frecuencia de comandos al hardware a ~5 Hz (cada 0.2s)
        if (now - self._last_control_time) < 0.20:
            return
        self._last_control_time = now

        if not self.status.target_locked:
            self.status.active_command = "🔍 Buscando cara en el campo visual..."
            self.robot.telemetry.current_action = "idle"
            self.robot.telemetry.is_moving = False
            return

        err_x = self.status.error_x  # negativo = cara a la izquierda, positivo = cara a la derecha
        err_y = self.status.error_y  # negativo = cara arriba, positivo = cara abajo
        area = self.status.face_area_ratio

        # --- MODO 1: "MÍRAME" (Seguimiento de cabeza/torso en Euler sin caminar) ---
        if self.status.mode == "watch_me":
            # En el Unitree Go2: Yaw positivo mira a la izquierda, Pitch positivo inclina hocico abajo
            target_yaw = -err_x * 0.45 if abs(err_x) > 0.08 else 0.0
            target_pitch = err_y * 0.38 if abs(err_y) > 0.08 else 0.0

            self._cur_yaw = round(max(-0.45, min(0.45, 0.55 * target_yaw + 0.45 * self._cur_yaw)), 3)
            self._cur_pitch = round(max(-0.38, min(0.38, 0.55 * target_pitch + 0.45 * self._cur_pitch)), 3)

            self.robot.telemetry.imu_rpy = [0.0, self._cur_pitch, self._cur_yaw]
            self.robot.telemetry.current_action = "look_around" if abs(err_x) > 0.15 else "nod_yes"
            self.robot.telemetry.led_color = "cyan"

            yaw_deg = round(self._cur_yaw * 180.0 / math.pi, 1)
            pitch_deg = round(self._cur_pitch * 180.0 / math.pi, 1)
            self.status.active_command = f"👀 Mirando cara -> Yaw: {yaw_deg}° | Pitch: {pitch_deg}°"

            if self.robot.telemetry.mode == "webrtc" and hasattr(self.robot, "_publish_sport_command"):
                await self.robot._publish_sport_command(  # type: ignore[attr-defined]
                    1007,  # Euler
                    parameter={"x": 0.0, "y": self._cur_pitch, "z": self._cur_yaw},
                )
            return

        # --- MODO 2: "SÍGUEME" (Giro + Avance autónomo manteniendo distancia óptima) ---
        if self.status.mode == "follow_me":
            vyaw = 0.0
            vx = 0.0
            cmd_parts: List[str] = []

            if abs(err_x) > 0.14:
                vyaw = round(max(-0.75, min(0.75, -err_x * 0.85)), 2)
                cmd_parts.append("Girando Izq ↩️" if vyaw > 0 else "Girando Der ↪️")
            else:
                cmd_parts.append("Centrado 🎯")

            if area < 0.042:
                vx = 0.35
                cmd_parts.append("Avanzando ⬆️")
            elif area > 0.118:
                vx = -0.22
                cmd_parts.append("Retrocediendo ⬇️")
            else:
                vx = 0.0
                cmd_parts.append("Distancia OK ✅")

            self.status.active_command = " · ".join(cmd_parts) + f" (vx={vx}, vyaw={vyaw})"

            # Actualizar animación en el simulador visual y telemetría
            self.robot.telemetry.led_color = "green"
            self.robot.telemetry.imu_rpy = [0.0, 0.0, round(vyaw * 0.4, 3)]
            if vx > 0:
                self.robot.telemetry.current_action = "walk_forward"
                self.robot.telemetry.is_moving = True
            elif vx < 0:
                self.robot.telemetry.current_action = "walk_backward"
                self.robot.telemetry.is_moving = True
            elif abs(vyaw) > 0.1:
                self.robot.telemetry.current_action = "turn_left" if vyaw > 0 else "turn_right"
                self.robot.telemetry.is_moving = True
            else:
                self.robot.telemetry.current_action = "idle"
                self.robot.telemetry.is_moving = False

            if self.robot.telemetry.mode == "webrtc" and hasattr(self.robot, "_publish_sport_command"):
                if abs(vx) > 0.01 or abs(vyaw) > 0.05:
                    await self.robot._publish_sport_command(  # type: ignore[attr-defined]
                        1008,  # Move
                        parameter={"x": vx, "y": 0.0, "z": vyaw},
                    )
                else:
                    await self.robot._publish_sport_command(1003)  # StopMove

    async def _reset_robot_tracking_pose(self) -> None:
        self.robot.telemetry.current_action = "idle"
        self.robot.telemetry.is_moving = False
        self.robot.telemetry.imu_rpy = [0.0, 0.0, 0.0]
        if self.robot.telemetry.mode == "webrtc" and hasattr(self.robot, "_reset_neutral_stand"):
            try:
                await self.robot._reset_neutral_stand()  # type: ignore[attr-defined]
            except Exception:
                pass

    # ==========================================================================
    # RENDERIZADO DE HUD TÁCTICO Y GENERADOR SINTÉTICO DE RESPALDO
    # ==========================================================================

    def _render_hud_and_encode_sync(
        self,
        frame: np.ndarray,
        faces: List[Dict[str, Any]],
    ) -> bytes:
        canvas = frame.copy()
        h, w = canvas.shape[:2]
        cx_mid, cy_mid = w // 2, h // 2

        # 1. Retícula central del visor del robot
        cv2.line(canvas, (cx_mid - 18, cy_mid), (cx_mid + 18, cy_mid), (255, 240, 0), 1)
        cv2.line(canvas, (cx_mid, cy_mid - 18), (cx_mid, cy_mid + 18), (255, 240, 0), 1)
        cv2.circle(canvas, (cx_mid, cy_mid), 32, (120, 120, 60), 1)

        # 2. Cajas delimitadoras y puntos faciales (ojos, nariz, boca) sobre cada cara detectada
        for idx, face_info in enumerate(faces):
            x, y, fw, fh = face_info["bbox"]
            score_pct = int(face_info.get("score", 0.9) * 100)
            is_primary = idx == 0
            color = (0, 255, 140) if is_primary else (255, 200, 0)
            thickness = 2 if is_primary else 1
            cv2.rectangle(canvas, (x, y), (x + fw, y + fh), color, thickness)

            # Dibujar los 5 landmarks faciales (ojos, nariz, comisuras)
            for lx, ly in face_info.get("landmarks", []):
                cv2.circle(canvas, (lx, ly), 3, (255, 240, 0), -1)

            # Línea de vector de seguimiento desde el centro de la cámara al objetivo principal
            if is_primary:
                tx, ty = x + fw // 2, y + fh // 2
                cv2.line(canvas, (cx_mid, cy_mid), (tx, ty), (0, 240, 255), 2)
                cv2.circle(canvas, (tx, ty), 5, (0, 60, 255), -1)
                label = f"CARA #{idx + 1} ({score_pct}%) [{self.status.distance_label}]"
                cv2.putText(
                    canvas,
                    label,
                    (x, max(44, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    color,
                    2,
                )

        # 3. Barra superior e inferior de telemetría de visión
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (w, 32), (10, 14, 24), -1)
        cv2.rectangle(overlay, (0, h - 32), (w, h), (10, 14, 24), -1)
        cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)

        mode_str = self.status.mode.upper()
        top_text = f"MODO: {mode_str} | FUENTE: {self.status.source.upper()} | CARAS: {len(faces)} | {self.status.fps:.0f} FPS"
        cv2.putText(
            canvas,
            top_text,
            (10, 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (255, 240, 0),
            1,
        )

        bottom_text = f"ERR X:{self.status.error_x:+.2f} Y:{self.status.error_y:+.2f} | {self.status.active_command}"
        cv2.putText(
            canvas,
            bottom_text,
            (10, h - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (120, 255, 180),
            1,
        )

        ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
        return buf.tobytes() if ok else b""

    def _generate_synthetic_frame(self, t_elapsed: float) -> np.ndarray:
        """Genera un frame sintético de 640x360 si el portátil no tiene webcam conectada."""
        img = np.zeros((360, 640, 3), dtype=np.uint8)
        img[:] = (22, 16, 10)
        # Rejilla de fondo
        for gx in range(0, 640, 40):
            cv2.line(img, (gx, 0), (gx, 360), (40, 32, 22), 1)
        for gy in range(0, 360, 40):
            cv2.line(img, (0, gy), (640, gy), (40, 32, 22), 1)

        cv2.putText(
            img,
            "SIMULADOR CAMARA (CONECTA WEBCAM O GO2 WEBRTC)",
            (95, 180),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (200, 220, 255),
            1,
        )
        return img

    @staticmethod
    def _generate_placeholder_jpeg(message: str) -> bytes:
        img = np.zeros((360, 640, 3), dtype=np.uint8)
        img[:] = (18, 12, 8)
        cv2.putText(
            img,
            message,
            (165, 185),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 240, 0),
            2,
        )
        ok, buf = cv2.imencode(".jpg", img)
        return buf.tobytes() if ok else b""
