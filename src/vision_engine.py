"""
Motor de Visión Artificial Autónoma v2 - Universidad San Jorge (USJ).
Autor: Alejandro Serrano

Arquitectura de Fusión Neuronal (100% Local con ONNX Runtime + OpenCV):
1. YOLOv8-Nano ONNX (`yolov8n.onnx`):
   - Detecta personas de cuerpo completo (`person`) incluso de espaldas, de perfil o cuando la cámara
     baja del Unitree Go2 (a ~38 cm del suelo) solo ve piernas y torso.
   - Detecta simultáneamente las 80 clases de objetos cotidianos COCO (sillas, mochilas, botellas,
     portátiles, móviles, etc.) para conciencia situacional y descripción de escena por voz.
2. YuNet Face Detector (`face_detection_yunet_2023mar.onnx`):
   - Detecta rostros y sus 5 puntos faciales (ojos, punta de nariz y comisuras) y se fusiona con la
     caja de cuerpo completo cuando la persona mira hacia el robot.
3. Bloqueo de Objetivo con Re-Identificación Visual ("Target Lock"):
   - Memoriza la firma cromática HSV del torso/ropa del objetivo fijado y su trayectoria espacial,
     manteniendo el seguimiento sobre la persona correcta aunque camine de espaldas o se cruce gente.
4. Controlador Proporcional-Derivativo (PD) + Memoria Espacial de Búsqueda:
   - Amortigua oscilaciones de giro y, si el objetivo dobla una esquina, gira suavemente durante
     unos segundos hacia el último borde por el que salió antes de detenerse en espera segura.
"""

import asyncio
import logging
import math
import threading
import time
import urllib.request
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort

from src.robot_controller import BaseRobotController

logger = logging.getLogger("unitree.vision")

VisionMode = Literal["off", "camera_only", "watch_me", "follow_me"]
CameraSource = Literal["auto", "webcam", "robot", "synthetic"]

MODELS_DIR = Path(__file__).resolve().parent / "models"

YUNET_ONNX_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
YUNET_ONNX_PATH = MODELS_DIR / "face_detection_yunet_2023mar.onnx"

YOLOV8N_ONNX_URL = "https://huggingface.co/Kalray/yolov8/resolve/main/yolov8n.onnx"
YOLOV8N_ONNX_PATH = MODELS_DIR / "yolov8n.onnx"

# Las 80 clases de COCO traducidas al español para el HUD y respuestas por voz
COCO_CLASSES_ES: Tuple[str, ...] = (
    "persona", "bicicleta", "coche", "moto", "avión", "autobús", "tren", "camión", "barco",
    "semáforo", "hidrante", "señal de stop", "parquímetro", "banco", "pájaro", "gato", "perro",
    "caballo", "oveja", "vaca", "elefante", "oso", "cebra", "jirafa", "mochila", "paraguas",
    "bolso", "corbata", "maleta", "frisbee", "esquís", "snowboard", "balón", "cometa",
    "bate de béisbol", "guante", "monopatín", "tabla de surf", "raqueta", "botella", "copa",
    "taza", "tenedor", "cuchillo", "cuchara", "cuenco", "plátano", "manzana", "sándwich",
    "naranja", "brócoli", "zanahoria", "perrito caliente", "pizza", "dónut", "tarta", "silla",
    "sofá", "planta", "cama", "mesa", "inodoro", "monitor", "portátil", "ratón", "mando",
    "teclado", "móvil", "microondas", "horno", "tostadora", "fregadero", "nevera", "libro",
    "reloj", "jarrón", "tijeras", "peluche", "secador", "cepillo",
)


def _nms_numpy(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.45) -> List[int]:
    """Non-Maximum Suppression (NMS) vectorizado en NumPy puro (compatible con OpenCV 4.x y 5.x)."""
    if len(boxes) == 0:
        return []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 0] + boxes[:, 2]
    y2 = boxes[:, 1] + boxes[:, 3]
    areas = np.maximum(1.0, x2 - x1) * np.maximum(1.0, y2 - y1)
    order = scores.argsort()[::-1]

    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        inter_w = np.maximum(0.0, xx2 - xx1)
        inter_h = np.maximum(0.0, yy2 - yy1)
        inter = inter_w * inter_h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]
    return keep


def _box_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return float(inter) / float(max(1, union))


@dataclass
class VisionStatus:
    """Estado en tiempo real del motor de visión artificial v2."""

    enabled: bool = False
    mode: VisionMode = "off"
    source: str = "webcam"
    persons_detected: int = 0
    faces_detected: int = 0
    objects_summary: List[str] = field(default_factory=list)
    target_locked: bool = False
    target_reid_score: float = 0.0
    tracking_type: str = "none"  # "body+face", "body_only", "face_only", "searching", "none"
    error_x: float = 0.0
    error_y: float = 0.0
    target_size_ratio: float = 0.0
    distance_label: str = "Sin objetivo"
    active_command: str = "En espera"
    fps: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class VisionEngine:
    """
    Orquesta captura de vídeo, fusión YOLOv8n (cuerpo + objetos) + YuNet (cara),
    Re-ID por histograma de color de torso y Visual Servoing PD sobre el Unitree Go2.
    """

    def __init__(self, robot: BaseRobotController) -> None:
        self.robot = robot
        self.status = VisionStatus()
        self.requested_source: CameraSource = "auto"

        # Detectores neuronales
        self._yolo_session: Optional[ort.InferenceSession] = None
        self._yolo_input_name: str = "images"
        self._yunet_detector: Any = None
        self._face_cascade: Any = None
        self._init_detectors()

        # Captura y bucle asíncrono
        self._cap_lock = threading.Lock()
        self._cap: Optional[cv2.VideoCapture] = None
        self._latest_robot_frame: Optional[np.ndarray] = None
        self._latest_jpeg: Optional[bytes] = None
        self._loop_task: Optional[asyncio.Task] = None
        self._running: bool = False

        # Estado de Target Lock (Re-ID + Cinemática PD)
        self._target_hist: Optional[np.ndarray] = None
        self._last_target_bbox: Optional[Tuple[int, int, int, int]] = None
        self._request_relock: bool = False
        self._cycle_target_offset: int = 0

        self._smooth_cx: float = 0.5
        self._smooth_cy: float = 0.5
        self._smooth_size: float = 0.0
        self._prev_err_x: float = 0.0
        self._prev_err_time: float = time.monotonic()
        self._last_seen_time: float = 0.0
        self._last_seen_side: int = 1  # -1 izquierda, +1 derecha

        self._cur_yaw: float = 0.0
        self._cur_pitch: float = 0.0
        self._last_control_time: float = 0.0
        self._status_callback: Optional[Callable[[Dict[str, Any]], Any]] = None

    def _init_detectors(self) -> None:
        """Inicializa YOLOv8n ONNX (cuerpo completo + 80 objetos) y YuNet ONNX (rostros)."""
        MODELS_DIR.mkdir(parents=True, exist_ok=True)

        # 1. YOLOv8-Nano ONNX en ONNX Runtime (CUDA si existe, si no CPU multi-hilo)
        try:
            if not YOLOV8N_ONNX_PATH.exists():
                logger.info("⬇️ Descargando modelo YOLOv8n ONNX (12.2 MB) para detección de personas y objetos...")
                urllib.request.urlretrieve(YOLOV8N_ONNX_URL, str(YOLOV8N_ONNX_PATH))

            avail_providers = ort.get_available_providers()
            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if "CUDAExecutionProvider" in avail_providers
                else ["CPUExecutionProvider"]
            )
            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = 4
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

            self._yolo_session = ort.InferenceSession(
                str(YOLOV8N_ONNX_PATH),
                sess_options=sess_opts,
                providers=providers,
            )
            self._yolo_input_name = self._yolo_session.get_inputs()[0].name
            logger.info("👁️ Detector de personas y objetos YOLOv8n ONNX activo (%s).", providers[0])
        except Exception as exc:
            logger.warning("No se pudo cargar YOLOv8n ONNX (%s). Se usará detección facial.", exc)
            self._yolo_session = None

        # 2. YuNet Face Detector (OpenCV)
        try:
            if not YUNET_ONNX_PATH.exists():
                logger.info("⬇️ Descargando modelo YuNet Face Detection (227 KB)...")
                urllib.request.urlretrieve(YUNET_ONNX_URL, str(YUNET_ONNX_PATH))

            if hasattr(cv2, "FaceDetectorYN"):
                self._yunet_detector = cv2.FaceDetectorYN.create(
                    str(YUNET_ONNX_PATH), "", (640, 360), 0.55, 0.3, 5000
                )
                logger.info("👁️ Detector facial YuNet ONNX activo.")
                return
        except Exception as exc:
            logger.warning("Aviso inicializando YuNet (%s).", exc)

        if hasattr(cv2, "CascadeClassifier"):
            self._face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )

    def set_status_callback(self, callback: Callable[[Dict[str, Any]], Any]) -> None:
        self._status_callback = callback

    def lock_new_target(self, cycle_next: bool = False) -> None:
        """Fuerza al rastreador a fijar (o rotar hacia) la persona frente a la cámara."""
        self._target_hist = None
        self._last_target_bbox = None
        self._request_relock = True
        if cycle_next:
            self._cycle_target_offset += 1
        logger.info("🎯 Solicitud de bloqueo de objetivo visual activada (cycle=%s).", cycle_next)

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
        if mode in ("watch_me", "follow_me") and self._target_hist is None:
            self._request_relock = True

        await self._configure_robot_vision_mode(mode)

        if not self._running or self._loop_task is None or self._loop_task.done():
            self._running = True
            self._loop_task = asyncio.create_task(self._vision_main_loop())

        logger.info("👁️ Modo de visión v2 cambiado a: %s (fuente: %s)", mode.upper(), self.requested_source)
        return self.status

    async def stop(self) -> None:
        """Detiene inmediatamente el seguimiento autónomo y libera la cámara."""
        self._running = False
        self.status.enabled = False
        self.status.mode = "off"
        self.status.target_locked = False
        self.status.persons_detected = 0
        self.status.faces_detected = 0
        self.status.objects_summary = []
        self.status.tracking_type = "none"
        self.status.active_command = "Desactivado"
        self._target_hist = None
        self._last_target_bbox = None

        if self._loop_task and not self._loop_task.done():
            self._loop_task.cancel()
            try:
                await self._loop_task
            except asyncio.CancelledError:
                pass

        await asyncio.to_thread(self._release_webcam)
        await self._reset_robot_tracking_pose()
        logger.info("👁️ Motor de visión detenido.")

    def describe_scene_es(self) -> str:
        """Genera una descripción rica en español con personas, distancias y objetos COCO visibles."""
        if not self.status.enabled:
            return "Ahora mismo tengo la cámara apagada, pero si me dices 'mírame', 'sígueme' o 'abre la cámara' analizaré todo el entorno."

        p_count = self.status.persons_detected
        f_count = self.status.faces_detected
        objs = [o for o in self.status.objects_summary if not o.endswith("persona") and not o.endswith("personas")]

        parts: List[str] = []
        if p_count == 0 and f_count == 0:
            parts.append("No veo a ninguna persona delante de mí ahora mismo")
        else:
            total_people = max(p_count, f_count)
            pos_x = (
                "en el centro"
                if abs(self.status.error_x) < 0.18
                else ("a mi izquierda" if self.status.error_x < 0 else "a mi derecha")
            )
            dist = self.status.distance_label.lower()
            if total_people == 1:
                parts.append(f"¡Te veo! Detecto a 1 persona {pos_x}, a distancia {dist}")
            else:
                parts.append(f"¡Veo a {total_people} personas! Mi objetivo principal está {pos_x}, a distancia {dist}")

        if objs:
            objs_str = ", ".join(objs[:4])
            parts.append(f"y también distingo en la escena: {objs_str}")

        return ", ".join(parts) + "."

    def get_latest_jpeg(self) -> bytes:
        if self._latest_jpeg:
            return self._latest_jpeg
        return self._generate_placeholder_jpeg("INICIANDO VISION NEURONAL v2...")

    # ==========================================================================
    # CONEXIÓN CON CÁMARA WEBRTC DEL UNITREE GO2 (INCLUYENDO OBSTACLES_AVOID)
    # ==========================================================================

    async def _configure_robot_vision_mode(self, mode: VisionMode) -> None:
        conn = getattr(self.robot, "conn", None)
        if conn is not None and getattr(conn, "isConnected", False):
            try:
                if hasattr(conn, "video") and conn.video is not None:
                    conn.video.switchVideoChannel(True)
                    if self._on_webrtc_video_track not in conn.video.track_callbacks:
                        conn.video.add_track_callback(self._on_webrtc_video_track)
            except Exception as exc:
                logger.debug("Aviso activando vídeo WebRTC del Go2: %s", exc)

            # En modo Sígueme, encender el sistema nativo de evasión de obstáculos del Go2
            if mode == "follow_me":
                try:
                    obs_topic = getattr(self.robot, "_RTC_TOPIC", {}).get(
                        "OBSTACLES_AVOID", "rt/api/obstacles_avoid/request"
                    )
                    await asyncio.wait_for(
                        conn.datachannel.pub_sub.publish_request_new(
                            obs_topic,
                            {"api_id": 1001, "parameter": {"switch": True}},
                        ),
                        timeout=1.5,
                    )
                except Exception:
                    pass

        if mode == "watch_me":
            await self.robot.set_head_led("cyan", duration=5)
        elif mode == "follow_me":
            await self.robot.set_head_led("green", duration=5)

    async def _on_webrtc_video_track(self, track: Any) -> None:
        logger.info("📹 Stream WebRTC de la cámara frontal del Unitree Go2 conectado.")
        try:
            while self._running:
                frame = await track.recv()
                self._latest_robot_frame = frame.to_ndarray(format="bgr24")
        except Exception as exc:
            logger.debug("Stream de vídeo WebRTC finalizado: %s", exc)

    def _acquire_frame_sync(self, t_elapsed: float) -> Tuple[np.ndarray, str]:
        use_robot = (
            self.requested_source == "robot"
            or (
                self.requested_source == "auto"
                and self.robot.telemetry.mode == "webrtc"
                and self._latest_robot_frame is not None
            )
        )
        if use_robot and self._latest_robot_frame is not None:
            return self._latest_robot_frame.copy(), "robot_go2"

        if self.requested_source != "synthetic":
            if self._cap is None or not self._cap.isOpened():
                try:
                    if hasattr(cv2, "CAP_DSHOW"):
                        self._cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
                    if self._cap is None or not self._cap.isOpened():
                        self._cap = cv2.VideoCapture(0)
                    if self._cap is not None and self._cap.isOpened():
                        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)
                except Exception:
                    self._cap = None

            if self._cap is not None and self._cap.isOpened():
                ok, frame = self._cap.read()
                if ok and frame is not None:
                    return cv2.flip(frame, 1), "webcam"

        return self._generate_synthetic_frame(t_elapsed), "simulador_virtual"

    def _release_webcam(self) -> None:
        with self._cap_lock:
            if self._cap is not None:
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = None

    # ==========================================================================
    # INFERENCIA EN FUSIÓN: YOLOv8n (CUERPO + OBJETOS) + YuNet (ROSTROS)
    # ==========================================================================

    def _detect_yolo_objects_sync(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """Ejecuta YOLOv8n ONNX sobre un frame 640x360 usando letterbox a 640x640."""
        if self._yolo_session is None:
            return []

        h, w = frame.shape[:2]  # 360, 640
        # Letterbox 640x360 -> 640x640 con padding superior/inferior de 140 px
        scale = min(640.0 / float(w), 640.0 / float(h))
        new_w, new_h = int(round(w * scale)), int(round(h * scale))
        pad_x = (640 - new_w) // 2
        pad_y = (640 - new_h) // 2

        resized = cv2.resize(frame, (new_w, new_h)) if (new_w != w or new_h != h) else frame
        padded = np.full((640, 640, 3), 114, dtype=np.uint8)
        padded[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized

        # BGR -> RGB, HWC -> NCHW, float32 [0, 1]
        blob = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32) / 255.0
        blob = np.expand_dims(blob, axis=0)

        preds = self._yolo_session.run(None, {self._yolo_input_name: blob})[0]  # (1, 84, 8400)
        preds = preds[0].T  # (8400, 84)

        class_scores = preds[:, 4:]
        class_ids = np.argmax(class_scores, axis=1)
        confidences = class_scores[np.arange(len(class_scores)), class_ids]

        mask = confidences >= 0.38
        if not np.any(mask):
            return []

        filtered_boxes = preds[mask, :4]
        filtered_scores = confidences[mask]
        filtered_cls = class_ids[mask]

        # Convertir de (cx, cy, bw, bh) en espacio 640x640 a (x, y, bw, bh) en el frame original
        cx = (filtered_boxes[:, 0] - pad_x) / scale
        cy = (filtered_boxes[:, 1] - pad_y) / scale
        bw = filtered_boxes[:, 2] / scale
        bh = filtered_boxes[:, 3] / scale
        x1 = np.clip(cx - bw / 2.0, 0, w - 1)
        y1 = np.clip(cy - bh / 2.0, 0, h - 1)
        bw = np.clip(bw, 8, w - x1)
        bh = np.clip(bh, 8, h - y1)

        xywh = np.stack([x1, y1, bw, bh], axis=1)
        keep_indices = _nms_numpy(xywh, filtered_scores, iou_threshold=0.45)

        detections: List[Dict[str, Any]] = []
        for idx in keep_indices:
            cid = int(filtered_cls[idx])
            label_es = COCO_CLASSES_ES[cid] if 0 <= cid < len(COCO_CLASSES_ES) else f"obj_{cid}"
            bx, by, b_w, b_h = xywh[idx]
            detections.append(
                {
                    "class_id": cid,
                    "label": label_es,
                    "score": float(filtered_scores[idx]),
                    "bbox": (int(bx), int(by), int(b_w), int(b_h)),
                }
            )
        return detections

    def _detect_faces_sync(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """Ejecuta YuNet ONNX para obtener rostros y los 5 puntos faciales."""
        h, w = frame.shape[:2]
        faces: List[Dict[str, Any]] = []
        if self._yunet_detector is not None:
            try:
                self._yunet_detector.setInputSize((w, h))
                _, raw_faces = self._yunet_detector.detect(frame)
                if raw_faces is not None:
                    for row in raw_faces:
                        x, y, fw, fh = int(row[0]), int(row[1]), int(row[2]), int(row[3])
                        landmarks = [
                            (int(row[4]), int(row[5])),
                            (int(row[6]), int(row[7])),
                            (int(row[8]), int(row[9])),
                            (int(row[10]), int(row[11])),
                            (int(row[12]), int(row[13])),
                        ]
                        faces.append(
                            {
                                "bbox": (max(0, x), max(0, y), max(10, fw), max(10, fh)),
                                "score": float(row[14]),
                                "landmarks": landmarks,
                            }
                        )
            except Exception:
                pass
        elif self._face_cascade is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            for (x, y, fw, fh) in self._face_cascade.detectMultiScale(gray, 1.15, 5, minSize=(36, 36)):
                faces.append({"bbox": (int(x), int(y), int(fw), int(fh)), "score": 0.85, "landmarks": []})
        return faces

    @staticmethod
    def _compute_torso_histogram(frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> Optional[np.ndarray]:
        """Extrae el histograma HSV normalizado de la franja central del torso/ropa de la persona."""
        h, w = frame.shape[:2]
        x, y, bw, bh = bbox
        # Recortar la región central del torso (evitando fondo lateral y cabeza/pies)
        tx1 = max(0, int(x + bw * 0.22))
        tx2 = min(w, int(x + bw * 0.78))
        ty1 = max(0, int(y + bh * 0.20))
        ty2 = min(h, int(y + bh * 0.68))
        if (tx2 - tx1) < 12 or (ty2 - ty1) < 12:
            return None

        roi = frame[ty1:ty2, tx1:tx2]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [18, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
        return hist

    def _capture_and_analyze_sync(
        self, t_elapsed: float
    ) -> Tuple[np.ndarray, str, List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Captura el frame de forma thread-safe, ejecuta YOLOv8n + YuNet y fusiona caras con cuerpos."""
        with self._cap_lock:
            if not self._running:
                return self._generate_synthetic_frame(t_elapsed), "stopped", [], [], []
            frame, src = self._acquire_frame_sync(t_elapsed)
        h, w = frame.shape[:2]
        if (w, h) != (640, 360):
            frame = cv2.resize(frame, (640, 360))
            h, w = 360, 640

        yolo_dets = self._detect_yolo_objects_sync(frame)
        faces = self._detect_faces_sync(frame)

        persons = [d for d in yolo_dets if d["class_id"] == 0]
        other_objects = [d for d in yolo_dets if d["class_id"] != 0]

        # Asociar caras detectadas con su correspondiente cuerpo `person`
        used_faces = set()
        for p in persons:
            px, py, pw, ph = p["bbox"]
            p["face"] = None
            p["hist"] = self._compute_torso_histogram(frame, p["bbox"])
            for f_idx, f in enumerate(faces):
                if f_idx in used_faces:
                    continue
                fx, fy, fw, fh = f["bbox"]
                fcx, fcy = fx + fw / 2.0, fy + fh / 2.0
                if (px - pw * 0.15) <= fcx <= (px + pw * 1.15) and (py - ph * 0.15) <= fcy <= (py + ph * 0.55):
                    p["face"] = f
                    used_faces.add(f_idx)
                    break

        # Si hay una cara muy cercana en primer plano cuyo cuerpo no entró en YOLO, crear candidato sintético
        for f_idx, f in enumerate(faces):
            if f_idx not in used_faces:
                persons.append(
                    {
                        "class_id": 0,
                        "label": "persona",
                        "score": f["score"],
                        "bbox": f["bbox"],
                        "face": f,
                        "hist": None,
                        "face_only": True,
                    }
                )

        return frame, src, persons, faces, other_objects

    # ==========================================================================
    # SELECCIÓN DE OBJETIVO CON RE-ID ("TARGET LOCK") Y BUCLE PRINCIPAL
    # ==========================================================================

    def _select_locked_person(self, persons: List[Dict[str, Any]], w: int, h: int) -> Optional[Dict[str, Any]]:
        """
        Selecciona de forma consistente a la misma persona usando continuidad espacial (IoU/distancia)
        y similitud de color del torso (Re-ID HSV), evitando cambiar de objetivo si pasa otra persona.
        """
        if not persons:
            return None

        # Si aún no hay objetivo fijado o el usuario pidió re-fijar ("Fíjame a mí" / botón Target Lock)
        if self._request_relock or (self._target_hist is None and self._last_target_bbox is None):
            # Ordenar priorizando personas con cara visible y cercanas al centro del visor
            def _initial_priority(cand: Dict[str, Any]) -> float:
                bx, by, bw, bh = cand["bbox"]
                cx_norm = abs(((bx + bw / 2.0) / w) - 0.5)
                area_norm = (bw * bh) / float(w * h)
                face_bonus = 0.25 if cand.get("face") is not None else 0.0
                return area_norm + face_bonus - 0.35 * cx_norm

            sorted_p = sorted(persons, key=_initial_priority, reverse=True)
            chosen = sorted_p[self._cycle_target_offset % len(sorted_p)]
            if chosen.get("hist") is not None:
                self._target_hist = chosen["hist"]
            self._last_target_bbox = chosen["bbox"]
            self._request_relock = False
            chosen["reid_score"] = 1.0
            return chosen

        # Evaluar coincidencia de cada candidato con el objetivo bloqueado
        best_person: Optional[Dict[str, Any]] = None
        best_score = -1.0

        for cand in persons:
            score_parts: List[float] = []
            weights: List[float] = []

            if self._last_target_bbox is not None:
                iou = _box_iou(self._last_target_bbox, cand["bbox"])
                lx, ly, lw, lh = self._last_target_bbox
                cx1, cy1 = (lx + lw / 2.0) / w, (ly + lh / 2.0) / h
                bx, by, bw, bh = cand["bbox"]
                cx2, cy2 = (bx + bw / 2.0) / w, (by + bh / 2.0) / h
                center_dist = math.hypot(cx1 - cx2, cy1 - cy2)
                spatial_sim = max(iou, max(0.0, 1.0 - center_dist * 1.8))
                score_parts.append(spatial_sim)
                weights.append(0.58)

            if self._target_hist is not None and cand.get("hist") is not None:
                # Bhattacharyya: 0.0 = idéntico, 1.0 = totalmente distinto
                bhatt = float(cv2.compareHist(self._target_hist, cand["hist"], cv2.HISTCMP_BHATTACHARYYA))
                color_sim = max(0.0, 1.0 - bhatt)
                score_parts.append(color_sim)
                weights.append(0.42)

            total = (
                sum(s * wt for s, wt in zip(score_parts, weights)) / sum(weights)
                if weights
                else cand["score"]
            )
            cand["reid_score"] = round(float(total), 2)
            if total > best_score:
                best_score = total
                best_person = cand

        if best_person is not None and best_score >= 0.25:
            self._last_target_bbox = best_person["bbox"]
            # Adaptar suavemente el histograma a cambios graduales de iluminación cuando la coincidencia es alta
            if best_score > 0.68 and best_person.get("hist") is not None and self._target_hist is not None:
                self._target_hist = 0.90 * self._target_hist + 0.10 * best_person["hist"]
            elif self._target_hist is None and best_person.get("hist") is not None:
                self._target_hist = best_person["hist"]
            return best_person

        return None

    async def _vision_main_loop(self) -> None:
        t0 = time.monotonic()
        last_frame_t = t0
        try:
            while self._running:
                now = time.monotonic()
                dt = max(0.001, now - last_frame_t)
                last_frame_t = now
                self.status.fps = round(0.85 * self.status.fps + 0.15 * (1.0 / dt), 1)

                frame, actual_source, persons, faces, other_objects = await asyncio.to_thread(
                    self._capture_and_analyze_sync,
                    now - t0,
                )
                h, w = frame.shape[:2]
                self.status.source = actual_source
                self.status.persons_detected = len(persons)
                self.status.faces_detected = len(faces)

                # Resumen legible de todos los objetos detectados en la escena
                counts = Counter([d["label"] for d in other_objects])
                summary: List[str] = []
                if persons:
                    summary.append(f"{len(persons)} persona" if len(persons) == 1 else f"{len(persons)} personas")
                for obj_name, cnt in counts.most_common(5):
                    summary.append(f"{cnt} {obj_name}")
                self.status.objects_summary = summary

                # Seleccionar objetivo bloqueado (Target Lock)
                primary = self._select_locked_person(persons, w, h)

                if primary is not None:
                    bx, by, bw, bh = primary["bbox"]
                    face_info = primary.get("face")
                    is_face_only = bool(primary.get("face_only", False))

                    # Punto de mira: si estamos en `watch_me` y se ve la cara, apuntar a la cara;
                    # en `follow_me` apuntar al centro horizontal del cuerpo para caminar detrás aunque vaya de espaldas
                    if self.status.mode == "watch_me" and face_info is not None:
                        fx, fy, fw, fh = face_info["bbox"]
                        raw_cx = (fx + fw / 2.0) / float(w)
                        raw_cy = (fy + fh / 2.0) / float(h)
                    else:
                        raw_cx = (bx + bw / 2.0) / float(w)
                        raw_cy = (by + bh * 0.35) / float(h)

                    # Métrica robusta de distancia:
                    # - Si se detecta cuerpo completo (`person`), usamos combinación de altura relativa (bh / h) y ancho (bw / w)
                    # - Si solo se ve la cara de cerca (`face_only`), escalamos el área de la cara a la misma escala [0..1]
                    if is_face_only:
                        face_area = (bw * bh) / float(w * h)
                        raw_size = min(1.0, math.sqrt(face_area) * 2.4)
                        self.status.tracking_type = "face_only"
                    else:
                        height_ratio = bh / float(h)
                        width_ratio = bw / float(w)
                        raw_size = min(1.0, max(height_ratio * 0.85, width_ratio * 1.45))
                        self.status.tracking_type = "body+face" if face_info is not None else "body_only"

                    alpha = 0.45
                    self._smooth_cx = alpha * raw_cx + (1.0 - alpha) * self._smooth_cx
                    self._smooth_cy = alpha * raw_cy + (1.0 - alpha) * self._smooth_cy
                    self._smooth_size = alpha * raw_size + (1.0 - alpha) * self._smooth_size
                    self._last_seen_time = now

                    self.status.target_locked = True
                    self.status.target_reid_score = float(primary.get("reid_score", 1.0))
                    self.status.error_x = round((self._smooth_cx - 0.5) * 2.0, 3)
                    self.status.error_y = round((self._smooth_cy - 0.5) * 2.0, 3)
                    self.status.target_size_ratio = round(self._smooth_size, 3)

                    if abs(self.status.error_x) > 0.12:
                        self._last_seen_side = -1 if self.status.error_x < 0 else 1

                    # Umbrales calibrados para cuerpo completo / cara (~1.5 m óptimo)
                    if self._smooth_size > 0.78:
                        self.status.distance_label = "Muy cerca (<0.9m)"
                    elif self._smooth_size >= 0.46:
                        self.status.distance_label = "Óptima (~1.5m)"
                    else:
                        self.status.distance_label = "Lejos (>2.0m)"
                else:
                    time_lost = now - self._last_seen_time
                    self.status.target_locked = False
                    if time_lost <= 3.2 and self._last_seen_time > 0 and self.status.mode in ("watch_me", "follow_me"):
                        self.status.tracking_type = "searching"
                        side_txt = "izquierda" if self._last_seen_side < 0 else "derecha"
                        self.status.distance_label = f"Buscando ({side_txt})..."
                    else:
                        self.status.tracking_type = "none"
                        self.status.error_x = 0.0
                        self.status.error_y = 0.0
                        self.status.target_size_ratio = 0.0
                        self.status.distance_label = "Buscando persona..."
                        self._last_target_bbox = None

                # Comprobar si hay un obstáculo grande justo en el centro inferior (ej. silla/mesa)
                obstacle_ahead = any(
                    (obj["bbox"][2] * obj["bbox"][3]) / float(w * h) > 0.22
                    and 0.25 <= ((obj["bbox"][0] + obj["bbox"][2] / 2.0) / w) <= 0.75
                    and (obj["bbox"][1] + obj["bbox"][3]) > h * 0.72
                    for obj in other_objects
                )

                await self._apply_visual_servoing_pd(now, obstacle_ahead)

                self._latest_jpeg = await asyncio.to_thread(
                    self._render_hud_and_encode_sync,
                    frame,
                    persons,
                    primary,
                    other_objects,
                )

                if self._status_callback:
                    try:
                        await self._status_callback(self.status.to_dict())
                    except Exception:
                        pass

                await asyncio.sleep(0.05)
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.error("Error en bucle de visión artificial v2: %s", exc)
        finally:
            self._release_webcam()

    # ==========================================================================
    # CONTROLADOR PROPORCIONAL-DERIVATIVO (PD) + MEMORIA ESPACIAL DE BÚSQUEDA
    # ==========================================================================

    async def _apply_visual_servoing_pd(self, now: float, obstacle_ahead: bool) -> None:
        if self.robot.telemetry.emergency_active:
            self.status.active_command = "🛑 DETENIDO POR EMERGENCIA"
            return

        if self.status.mode == "camera_only":
            self.status.active_command = "📷 Percepción activa (sin mover patas)"
            return

        if (now - self._last_control_time) < 0.18:
            return
        dt_ctrl = max(0.05, now - self._prev_err_time)
        self._last_control_time = now

        # Caso A: Objetivo temporalmente fuera de plano -> Búsqueda activa hacia el último borde visto
        if not self.status.target_locked:
            time_lost = now - self._last_seen_time
            if 0.5 <= time_lost <= 3.2 and self._last_seen_time > 0:
                search_yaw_dir = 1.0 if self._last_seen_side < 0 else -1.0  # +vyaw gira a izquierda en Go2
                side_es = "Izq ↩️" if search_yaw_dir > 0 else "Der ↪️"

                if self.status.mode == "watch_me":
                    self._cur_yaw = round(max(-0.45, min(0.45, self._cur_yaw + search_yaw_dir * 0.08)), 3)
                    self.robot.telemetry.imu_rpy = [0.0, 0.0, self._cur_yaw]
                    self.robot.telemetry.current_action = "look_around"
                    self.status.active_command = f"🔄 Buscando con la mirada ({side_es})"
                    if self.robot.telemetry.mode == "webrtc" and hasattr(self.robot, "_publish_sport_command"):
                        await self.robot._publish_sport_command(
                            1007, parameter={"x": 0.0, "y": 0.0, "z": self._cur_yaw}
                        )
                elif self.status.mode == "follow_me":
                    vyaw_search = round(0.40 * search_yaw_dir, 2)
                    self.robot.telemetry.current_action = "turn_left" if vyaw_search > 0 else "turn_right"
                    self.robot.telemetry.is_moving = True
                    self.status.active_command = f"🔄 Girando para reencontrar objetivo ({side_es})"
                    if self.robot.telemetry.mode == "webrtc" and hasattr(self.robot, "_publish_sport_command"):
                        await self.robot._publish_sport_command(
                            1008, parameter={"x": 0.0, "y": 0.0, "z": vyaw_search}
                        )
                return

            # Si lleva > 3.2 s sin ver a nadie, detener con seguridad
            self.status.active_command = "🔍 En espera de persona..."
            self.robot.telemetry.current_action = "idle"
            self.robot.telemetry.is_moving = False
            if self.robot.telemetry.mode == "webrtc" and hasattr(self.robot, "_publish_sport_command"):
                if self.status.mode == "follow_me":
                    await self.robot._publish_sport_command(1003)  # StopMove
            return

        # Caso B: Objetivo fijado -> Control PD
        err_x = self.status.error_x
        err_y = self.status.error_y
        d_err_x = (err_x - self._prev_err_x) / dt_ctrl
        self._prev_err_x = err_x
        self._prev_err_time = now
        size = self.status.target_size_ratio

        # --- MODO 1: "MÍRAME" (Euler Pitch + Yaw con amortiguación derivativa) ---
        if self.status.mode == "watch_me":
            pd_x = err_x * 0.46 + d_err_x * 0.06
            target_yaw = -pd_x if abs(err_x) > 0.07 else 0.0
            target_pitch = err_y * 0.36 if abs(err_y) > 0.07 else 0.0

            self._cur_yaw = round(max(-0.45, min(0.45, 0.55 * target_yaw + 0.45 * self._cur_yaw)), 3)
            self._cur_pitch = round(max(-0.38, min(0.38, 0.55 * target_pitch + 0.45 * self._cur_pitch)), 3)

            self.robot.telemetry.imu_rpy = [0.0, self._cur_pitch, self._cur_yaw]
            self.robot.telemetry.current_action = "look_around" if abs(err_x) > 0.14 else "nod_yes"
            self.robot.telemetry.led_color = "cyan"

            yaw_deg = round(self._cur_yaw * 180.0 / math.pi, 1)
            pitch_deg = round(self._cur_pitch * 180.0 / math.pi, 1)
            self.status.active_command = f"👀 Siguiendo [{self.status.tracking_type}] -> Yaw:{yaw_deg}° Pitch:{pitch_deg}°"

            if self.robot.telemetry.mode == "webrtc" and hasattr(self.robot, "_publish_sport_command"):
                await self.robot._publish_sport_command(
                    1007,
                    parameter={"x": 0.0, "y": self._cur_pitch, "z": self._cur_yaw},
                )
            return

        # --- MODO 2: "SÍGUEME" (Control PD de giro + velocidad adaptativa de avance) ---
        if self.status.mode == "follow_me":
            vyaw = 0.0
            vx = 0.0
            cmd_parts: List[str] = []

            if abs(err_x) > 0.12:
                pd_yaw = -(err_x * 0.85 + d_err_x * 0.10)
                vyaw = round(max(-0.78, min(0.78, pd_yaw)), 2)
                cmd_parts.append("Giro Izq ↩️" if vyaw > 0 else "Giro Der ↪️")
            else:
                cmd_parts.append("Centrado 🎯")

            if obstacle_ahead and size < 0.78:
                vx = 0.0
                cmd_parts.append("⚠️ Obstáculo delante (Freno)")
            elif size < 0.46:
                # Velocidad proporcional a lo lejos que esté la persona (entre 0.25 y 0.48 m/s)
                # Reducir velocidad de avance si primero tiene que girar mucho
                turn_slowdown = max(0.35, 1.0 - abs(err_x) * 0.7)
                raw_vx = 0.25 + (0.46 - size) * 0.65
                vx = round(min(0.48, raw_vx * turn_slowdown), 2)
                cmd_parts.append(f"Avanzando ⬆️ ({vx}m/s)")
            elif size > 0.78:
                vx = -0.22
                cmd_parts.append("Retrocediendo ⬇️")
            else:
                vx = 0.0
                cmd_parts.append("Distancia OK ✅")

            self.status.active_command = " · ".join(cmd_parts)
            self.robot.telemetry.led_color = "green"
            self.robot.telemetry.imu_rpy = [0.0, 0.0, round(vyaw * 0.35, 3)]

            if vx > 0.02:
                self.robot.telemetry.current_action = "walk_forward"
                self.robot.telemetry.is_moving = True
            elif vx < -0.02:
                self.robot.telemetry.current_action = "walk_backward"
                self.robot.telemetry.is_moving = True
            elif abs(vyaw) > 0.08:
                self.robot.telemetry.current_action = "turn_left" if vyaw > 0 else "turn_right"
                self.robot.telemetry.is_moving = True
            else:
                self.robot.telemetry.current_action = "idle"
                self.robot.telemetry.is_moving = False

            if self.robot.telemetry.mode == "webrtc" and hasattr(self.robot, "_publish_sport_command"):
                if abs(vx) > 0.02 or abs(vyaw) > 0.06:
                    await self.robot._publish_sport_command(
                        1008,
                        parameter={"x": vx, "y": 0.0, "z": vyaw},
                    )
                else:
                    await self.robot._publish_sport_command(1003)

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
    # RENDERIZADO DE HUD TÁCTICO MULTICAPA (PERSONAS, RE-ID, CARA Y OBJETOS COCO)
    # ==========================================================================

    def _render_hud_and_encode_sync(
        self,
        frame: np.ndarray,
        persons: List[Dict[str, Any]],
        primary: Optional[Dict[str, Any]],
        other_objects: List[Dict[str, Any]],
    ) -> bytes:
        canvas = frame.copy()
        h, w = canvas.shape[:2]
        cx_mid, cy_mid = w // 2, h // 2

        # 1. Retícula central del visor
        cv2.line(canvas, (cx_mid - 18, cy_mid), (cx_mid + 18, cy_mid), (255, 240, 0), 1)
        cv2.line(canvas, (cx_mid, cy_mid - 18), (cx_mid, cy_mid + 18), (255, 240, 0), 1)
        cv2.circle(canvas, (cx_mid, cy_mid), 30, (110, 110, 55), 1)

        # 2. Objetos secundarios del entorno COCO (sillas, mochilas, móviles, botellas...)
        for obj in other_objects:
            ox, oy, ow, oh = obj["bbox"]
            pct = int(obj["score"] * 100)
            cv2.rectangle(canvas, (ox, oy), (ox + ow, oy + oh), (210, 140, 50), 1)
            cv2.putText(
                canvas,
                f"{obj['label']} {pct}%",
                (ox, max(42, oy - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (235, 185, 90),
                1,
            )

        # 3. Personas detectadas (diferenciando el Objetivo Fijado del resto de personas)
        for p in persons:
            bx, by, bw, bh = p["bbox"]
            is_locked = primary is not None and p is primary
            color = (0, 255, 130) if is_locked else (0, 190, 255)
            thick = 2 if is_locked else 1
            cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), color, thick)

            # Si tiene cara asociada, dibujar sub-caja cian y los 5 landmarks faciales
            face_info = p.get("face")
            if face_info is not None:
                fx, fy, fw, fh = face_info["bbox"]
                cv2.rectangle(canvas, (fx, fy), (fx + fw, fy + fh), (255, 240, 0), 1)
                for lx, ly in face_info.get("landmarks", []):
                    cv2.circle(canvas, (lx, ly), 2, (255, 240, 0), -1)

            if is_locked:
                tx = int(self._smooth_cx * w)
                ty = int(self._smooth_cy * h)
                cv2.line(canvas, (cx_mid, cy_mid), (tx, ty), (0, 240, 255), 2)
                cv2.circle(canvas, (tx, ty), 5, (0, 60, 255), -1)
                reid_pct = int(p.get("reid_score", 1.0) * 100)
                mode_tag = "CUERPO+CARA" if face_info is not None and not p.get("face_only") else (
                    "SOLO CARA" if p.get("face_only") else "CUERPO/ESPALDA"
                )
                tag = f"OBJETIVO FIJADO ({mode_tag} {reid_pct}%) [{self.status.distance_label}]"
                cv2.putText(
                    canvas,
                    tag,
                    (bx, max(44, by - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.46,
                    (0, 255, 130),
                    2,
                )
            else:
                cv2.putText(
                    canvas,
                    f"Persona ({int(p['score']*100)}%)",
                    (bx, max(44, by - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.44,
                    color,
                    1,
                )

        # 4. Barras de telemetría superior e inferior
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (w, 30), (10, 14, 24), -1)
        cv2.rectangle(overlay, (0, h - 30), (w, h), (10, 14, 24), -1)
        cv2.addWeighted(overlay, 0.74, canvas, 0.26, 0, canvas)

        top_text = (
            f"YOLO+YUNET v2 | MODO: {self.status.mode.upper()} | "
            f"PERSONAS: {len(persons)} | OBJ: {len(other_objects)} | {self.status.fps:.0f} FPS"
        )
        cv2.putText(canvas, top_text, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 240, 0), 1)

        bottom_text = f"ERR X:{self.status.error_x:+.2f} | {self.status.active_command}"
        cv2.putText(canvas, bottom_text, (10, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (120, 255, 180), 1)

        ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
        return buf.tobytes() if ok else b""

    def _generate_synthetic_frame(self, t_elapsed: float) -> np.ndarray:
        img = np.zeros((360, 640, 3), dtype=np.uint8)
        img[:] = (22, 16, 10)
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
        cv2.putText(img, message, (130, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 240, 0), 2)
        ok, buf = cv2.imencode(".jpg", img)
        return buf.tobytes() if ok else b""
