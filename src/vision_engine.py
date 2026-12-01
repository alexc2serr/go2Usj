"""
Motor de Visión Artificial Autónoma v3 - Universidad San Jorge (USJ).
Autor: Alejandro Serrano

Capacidades integradas (100% Local con ONNX Runtime + OpenCV):
1. Fusión Neuronal YOLOv8-Nano ONNX (personas de cuerpo completo + 80 objetos COCO) + YuNet (rostros).
2. Re-Identificación Visual ("Target Lock") por histograma HSV de torso y continuidad IoU.
3. Modos Autónomos:
   - `camera_only`: Solo visualización y percepción de objetos/personas.
   - `watch_me`   : Seguimiento estático en 2 ejes (`Euler` Pitch y Yaw).
   - `follow_me`  : Seguimiento autónomo PD manteniendo ~1.5 m + memoria al doblar esquinas.
   - `find_object`: Búsqueda activa 360° y aproximación autónoma hacia cualquier objeto pedido por voz
                    (ej. "busca mi mochila", "encuentra una botella", "dónde está el móvil").
   - `patrol_ot`  : Ronda autónoma de Patrulla e Inspección OT (escaneo perimetral + avance por tramos),
                    detección de intrusos en zona restringida u obstáculos en pasillo, alerta por voz
                    y captura automática de evidencias fotográficas con HUD y telemetría.
"""

import asyncio
import base64
import datetime
import logging
import math
import threading
import time
import urllib.request
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Literal, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort

from src.robot_controller import BaseRobotController

logger = logging.getLogger("unitree.vision")

VisionMode = Literal["off", "camera_only", "watch_me", "follow_me", "find_object", "patrol_ot"]
CameraSource = Literal["auto", "webcam", "robot", "synthetic"]

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = Path(__file__).resolve().parent / "models"
INCIDENTS_DIR = BASE_DIR / "incidents"

YUNET_ONNX_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
YUNET_ONNX_PATH = MODELS_DIR / "face_detection_yunet_2023mar.onnx"

YOLOV8N_ONNX_URL = "https://huggingface.co/Kalray/yolov8/resolve/main/yolov8n.onnx"
YOLOV8N_ONNX_PATH = MODELS_DIR / "yolov8n.onnx"

OSNET_ONNX_URL = "https://huggingface.co/kornia/osnet/resolve/main/osnet_x0_25_msmt17.onnx"
OSNET_ONNX_PATH = MODELS_DIR / "osnet_x0_25_msmt17.onnx"

SFACE_ONNX_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"
)
SFACE_ONNX_PATH = MODELS_DIR / "face_recognition_sface_2021dec.onnx"

POSE_ONNX_URL = "https://huggingface.co/Xenova/yolov8-pose-onnx/resolve/main/yolov8n-pose.onnx"
POSE_ONNX_PATH = MODELS_DIR / "yolov8n-pose.onnx"

# Pares de esqueleto COCO para dibujar brazos y torso en modo Gestos
POSE_ARM_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12)
)

# Las 80 clases de COCO traducidas al español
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

# Sinónimos habituales en español hacia la etiqueta canónica de COCO_CLASSES_ES
OBJECT_SYNONYMS_ES: Dict[str, str] = {
    "telefono": "móvil",
    "celular": "móvil",
    "smartphone": "móvil",
    "movil": "móvil",
    "ordenador": "portátil",
    "laptop": "portátil",
    "computadora": "portátil",
    "portatil": "portátil",
    "pantalla": "monitor",
    "tele": "monitor",
    "television": "monitor",
    "agua": "botella",
    "termo": "botella",
    "botella": "botella",
    "mochila": "mochila",
    "cartera": "bolso",
    "bolsa": "bolso",
    "bolso": "bolso",
    "maleta": "maleta",
    "silla": "silla",
    "asiento": "silla",
    "taburete": "silla",
    "sofa": "sofá",
    "sillon": "sofá",
    "mesa": "mesa",
    "escritorio": "mesa",
    "taza": "taza",
    "cafe": "taza",
    "vaso": "copa",
    "copa": "copa",
    "libro": "libro",
    "cuaderno": "libro",
    "apuntes": "libro",
    "raton": "ratón",
    "mouse": "ratón",
    "teclado": "teclado",
    "mando": "mando",
    "control": "mando",
    "reloj": "reloj",
    "paraguas": "paraguas",
    "pelota": "balón",
    "balon": "balón",
    "planta": "planta",
    "maceta": "planta",
    "perro": "perro",
    "gato": "gato",
    "coche": "coche",
    "bicicleta": "bicicleta",
    "bici": "bicicleta",
    "peluche": "peluche",
    "tijeras": "tijeras",
}


def _nms_numpy(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.45) -> List[int]:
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

        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]
    return keep


def _box_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax1 + aw, bx1 + bw), min(ay1 + ah, by1 + bh)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    return float(inter) / float(max(1, aw * ah + bw * bh - inter))


@dataclass
class OTIncidentRecord:
    """Registro de incidencia o inspección capturada durante la Patrulla OT."""

    id: str
    timestamp_str: str
    category: Literal["intruder", "obstacle", "manual_inspection", "object_found"]
    title: str
    detail: str
    battery_level: int
    temperature_c: float
    objects_detected: List[str]
    image_base64: str  # Miniatura JPEG con HUD en Base64 para visualización inmediata en UI

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class VisionStatus:
    """Estado en tiempo real del motor de visión artificial v3."""

    enabled: bool = False
    mode: VisionMode = "off"
    source: str = "webcam"
    persons_detected: int = 0
    faces_detected: int = 0
    objects_summary: List[str] = field(default_factory=list)
    target_locked: bool = False
    target_reid_score: float = 0.0
    target_gallery_count: int = 0
    enrolling: bool = False
    target_thumbnail_b64: str = ""
    gestures_enabled: bool = False
    last_gesture: str = ""
    tracking_type: str = "none"
    search_object_target: str = ""
    patrol_stage: str = ""
    incidents_count: int = 0
    error_x: float = 0.0
    error_y: float = 0.0
    target_size_ratio: float = 0.0
    distance_label: str = "Sin objetivo"
    active_command: str = "En espera"
    fps: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


VisionEventCallback = Callable[[str, Dict[str, Any]], Awaitable[None]]


class VisionEngine:
    """
    Orquesta captura de vídeo, fusión YOLOv8n + YuNet, Re-ID, Búsqueda Autónoma de Objetos
    (`find_object`) y Patrulla/Inspección Perimetral OT (`patrol_ot`) con evidencias.
    """

    def __init__(self, robot: BaseRobotController) -> None:
        self.robot = robot
        self.status = VisionStatus()
        self.requested_source: CameraSource = "auto"

        self._yolo_session: Optional[ort.InferenceSession] = None
        self._yolo_input_name: str = "images"
        self._osnet_session: Optional[ort.InferenceSession] = None
        self._osnet_input_name: str = "input"
        self._osnet_batch_size: int = 16
        self._pose_session: Optional[ort.InferenceSession] = None
        self._pose_input_name: str = "images"
        self._yunet_detector: Any = None
        self._sface_recognizer: Any = None
        self._face_cascade: Any = None
        self._init_detectors()

        self._cap_lock = threading.Lock()
        self._cap: Optional[cv2.VideoCapture] = None
        self._latest_robot_frame: Optional[np.ndarray] = None
        self._latest_jpeg: Optional[bytes] = None
        self._loop_task: Optional[asyncio.Task] = None
        self._running: bool = False

        # Estado Target Lock (Memoria Biométrica Triple: OSNet Deep Re-ID + SFace + Ropa 3-Bandas)
        self._target_hist: Optional[np.ndarray] = None
        self._target_clothing: Optional[Dict[str, Any]] = None
        self._target_gallery: List[Dict[str, Any]] = []
        self._target_osnet_gallery: List[np.ndarray] = []
        self._target_face_gallery: List[np.ndarray] = []
        self._target_swatch_bgr: Tuple[int, int, int] = (0, 255, 130)
        self._last_target_bbox: Optional[Tuple[int, int, int, int]] = None
        self._request_relock: bool = False
        self._cycle_target_offset: int = 0
        self._enroll_until: float = 0.0
        self._last_enroll_shot_t: float = 0.0
        self._latest_frame_bgr: Optional[np.ndarray] = None

        # Estado Búsqueda Autónoma de Objetos (`find_object`)
        self._target_object_name: str = ""
        self._search_start_time: float = 0.0
        self._object_found_announced: bool = False

        # Estado Patrulla e Inspección OT (`patrol_ot`)
        self._patrol_start_time: float = 0.0
        self._last_intruder_alert_time: float = 0.0
        self._last_obstacle_alert_time: float = 0.0
        self.incidents: List[OTIncidentRecord] = []
        self._max_incidents: int = 20

        # Variables cinemáticas PD + Predicción de movimiento + Detector de escaleras
        self._smooth_cx: float = 0.5
        self._smooth_cy: float = 0.5
        self._smooth_size: float = 0.0
        self._prev_size: float = 0.0
        self._prev_vx: float = 0.0
        self._person_vx_norm: float = 0.0
        self._prev_raw_cx: float = 0.5
        self._prev_raw_cx_time: float = time.monotonic()
        self._stairs_detected_visual: bool = False
        self._stairs_active: bool = False
        self._last_stairs_time: float = 0.0
        self._prev_err_x: float = 0.0

        # Estado de reconocimiento de gestos corporales (YOLOv8n-Pose)
        self._gesture_candidate: str = ""
        self._gesture_hold_start: float = 0.0
        self._last_gesture_trigger_t: float = 0.0
        self._latest_pose_kps: Optional[np.ndarray] = None
        self._prev_err_time: float = time.monotonic()
        self._last_seen_time: float = 0.0
        self._last_seen_side: int = 1

        self._cur_yaw: float = 0.0
        self._cur_pitch: float = 0.0
        self._last_control_time: float = 0.0
        self._last_follow_pitch_time: float = 0.0

        self._status_callback: Optional[Callable[[Dict[str, Any]], Any]] = None
        self._event_callback: Optional[VisionEventCallback] = None

    def _init_detectors(self) -> None:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        INCIDENTS_DIR.mkdir(parents=True, exist_ok=True)

        try:
            if not YOLOV8N_ONNX_PATH.exists():
                logger.info("⬇️ Descargando modelo YOLOv8n ONNX (12.2 MB)...")
                urllib.request.urlretrieve(YOLOV8N_ONNX_URL, str(YOLOV8N_ONNX_PATH))

            avail = ort.get_available_providers()
            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if "CUDAExecutionProvider" in avail
                else ["CPUExecutionProvider"]
            )
            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = 4
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

            self._yolo_session = ort.InferenceSession(
                str(YOLOV8N_ONNX_PATH), sess_options=sess_opts, providers=providers
            )
            self._yolo_input_name = self._yolo_session.get_inputs()[0].name
            logger.info("👁️ Detector YOLOv8n ONNX activo (%s).", providers[0])
        except Exception as exc:
            logger.warning("No se pudo cargar YOLOv8n ONNX (%s).", exc)
            self._yolo_session = None

        try:
            if not YUNET_ONNX_PATH.exists():
                urllib.request.urlretrieve(YUNET_ONNX_URL, str(YUNET_ONNX_PATH))
            if hasattr(cv2, "FaceDetectorYN"):
                self._yunet_detector = cv2.FaceDetectorYN.create(
                    str(YUNET_ONNX_PATH), "", (640, 360), 0.55, 0.3, 5000
                )
                logger.info("👁️ Detector facial YuNet ONNX activo.")
        except Exception as exc:
            logger.warning("Aviso inicializando YuNet (%s).", exc)

        # Red neuronal profunda OSNet x0.25 (512-D Person Re-ID)
        try:
            if not OSNET_ONNX_PATH.exists():
                logger.info("⬇️ Descargando modelo Deep Re-ID OSNet x0.25 ONNX (0.9 MB)...")
                urllib.request.urlretrieve(OSNET_ONNX_URL, str(OSNET_ONNX_PATH))
            avail = ort.get_available_providers()
            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if "CUDAExecutionProvider" in avail
                else ["CPUExecutionProvider"]
            )
            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = 4
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._osnet_session = ort.InferenceSession(
                str(OSNET_ONNX_PATH), sess_options=sess_opts, providers=providers
            )
            inp0 = self._osnet_session.get_inputs()[0]
            self._osnet_input_name = inp0.name
            self._osnet_batch_size = inp0.shape[0] if isinstance(inp0.shape[0], int) else 1
            logger.info("🧠 Deep Re-ID OSNet x0.25 (512-D) activo.")
        except Exception as exc:
            logger.warning("Aviso cargando OSNet Re-ID (%s).", exc)
            self._osnet_session = None

        # Reconocimiento facial profundo SFace (128-D) sobre landmarks de YuNet
        try:
            if not SFACE_ONNX_PATH.exists():
                logger.info("⬇️ Descargando modelo facial SFace ONNX (38 MB)...")
                urllib.request.urlretrieve(SFACE_ONNX_URL, str(SFACE_ONNX_PATH))
            if hasattr(cv2, "FaceRecognizerSF") and SFACE_ONNX_PATH.exists():
                self._sface_recognizer = cv2.FaceRecognizerSF.create(str(SFACE_ONNX_PATH), "")
                logger.info("🪪 Reconocimiento facial SFace (128-D) activo.")
        except Exception as exc:
            logger.warning("Aviso cargando SFace (%s).", exc)
            self._sface_recognizer = None

        # Modelo YOLOv8n-Pose ONNX para reconocimiento de gestos corporales (lazy/bajo demanda o al inicio)
        try:
            if not POSE_ONNX_PATH.exists():
                logger.info("⬇️ Descargando modelo YOLOv8n-Pose ONNX (13.5 MB)...")
                urllib.request.urlretrieve(POSE_ONNX_URL, str(POSE_ONNX_PATH))
            if POSE_ONNX_PATH.exists():
                avail = ort.get_available_providers()
                providers = (
                    ["CUDAExecutionProvider", "CPUExecutionProvider"]
                    if "CUDAExecutionProvider" in avail
                    else ["CPUExecutionProvider"]
                )
                sess_opts = ort.SessionOptions()
                sess_opts.intra_op_num_threads = 4
                sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                self._pose_session = ort.InferenceSession(
                    str(POSE_ONNX_PATH), sess_options=sess_opts, providers=providers
                )
                self._pose_input_name = self._pose_session.get_inputs()[0].name
                logger.info("🤚 Detector de Gestos YOLOv8n-Pose ONNX activo.")
        except Exception as exc:
            logger.warning("Aviso cargando YOLOv8n-Pose (%s).", exc)
            self._pose_session = None

        if self._yunet_detector is None and hasattr(cv2, "CascadeClassifier"):
            self._face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )

    def set_status_callback(self, callback: Callable[[Dict[str, Any]], Any]) -> None:
        self._status_callback = callback

    def set_event_callback(self, callback: VisionEventCallback) -> None:
        """Registra un callback asíncrono para eventos autónomos (objeto encontrado, intruso OT, etc.)."""
        self._event_callback = callback

    def set_gestures_enabled(self, enabled: bool) -> VisionStatus:
        """Activa o desactiva el control por gestos corporales (YOLOv8n-Pose)."""
        self.status.gestures_enabled = bool(enabled)
        self._gesture_candidate = ""
        self._gesture_hold_start = 0.0
        self._latest_pose_kps = None
        if not enabled:
            self.status.last_gesture = ""
        logger.info("🤚 Control por Gestos: %s", "ACTIVADO" if enabled else "DESACTIVADO")
        return self.status

    def lock_new_target(self, cycle_next: bool = False) -> None:
        self._target_hist = None
        self._target_clothing = None
        self._target_gallery = []
        self._target_osnet_gallery = []
        self._target_face_gallery = []
        self._last_target_bbox = None
        self._enroll_until = 0.0
        self.status.target_thumbnail_b64 = ""
        self.status.target_gallery_count = 0
        self.status.enrolling = False
        self._enroll_until = 0.0
        self._last_enroll_shot_t = 0.0
        self.status.target_thumbnail_b64 = ""
        self.status.target_gallery_count = 0
        self.status.enrolling = False
        self._request_relock = True
        if cycle_next:
            self._cycle_target_offset += 1

    async def start_object_search(
        self,
        object_label_es: str,
        source: Optional[CameraSource] = None,
    ) -> VisionStatus:
        """Inicia la búsqueda activa 360° y aproximación autónoma hacia un objeto COCO concreto."""
        self._target_object_name = object_label_es.strip().lower()
        self.status.search_object_target = self._target_object_name
        self._search_start_time = time.monotonic()
        self._object_found_announced = False
        return await self.set_mode("find_object", source=source)

    async def set_mode(
        self,
        mode: VisionMode,
        source: Optional[CameraSource] = None,
        target_object: Optional[str] = None,
    ) -> VisionStatus:
        if source is not None:
            self.requested_source = source

        if mode == "off":
            await self.stop()
            return self.status

        if mode == "find_object":
            if target_object:
                self._target_object_name = target_object.strip().lower()
            elif not self._target_object_name:
                self._target_object_name = "botella"
            self.status.search_object_target = self._target_object_name
            self._search_start_time = time.monotonic()
            self._object_found_announced = False
        else:
            self.status.search_object_target = ""

        if mode == "patrol_ot":
            self._patrol_start_time = time.monotonic()
            self.status.patrol_stage = "Iniciando ronda OT"
        else:
            self.status.patrol_stage = ""

        self.status.mode = mode
        self.status.enabled = True
        if mode in ("watch_me", "follow_me") and self._target_hist is None:
            self._request_relock = True

        await self._configure_robot_vision_mode(mode)

        if not self._running or self._loop_task is None or self._loop_task.done():
            self._running = True
            self._loop_task = asyncio.create_task(self._vision_main_loop())

        logger.info("👁️ Modo de visión v3 activo: %s (target_obj=%r)", mode.upper(), self.status.search_object_target)
        return self.status

    async def stop(self) -> None:
        self._running = False
        self.status.enabled = False
        self.status.mode = "off"
        self.status.target_locked = False
        self.status.persons_detected = 0
        self.status.faces_detected = 0
        self.status.objects_summary = []
        self.status.tracking_type = "none"
        self.status.search_object_target = ""
        self.status.patrol_stage = ""
        self.status.active_command = "Desactivado"
        self._target_hist = None
        self._target_clothing = None
        self._target_gallery = []
        self._target_osnet_gallery = []
        self._target_face_gallery = []
        self._last_target_bbox = None
        self._enroll_until = 0.0
        self.status.target_thumbnail_b64 = ""
        self.status.target_gallery_count = 0
        self.status.enrolling = False

        if self._loop_task and not self._loop_task.done():
            self._loop_task.cancel()
            try:
                await self._loop_task
            except asyncio.CancelledError:
                pass

        await asyncio.to_thread(self._release_webcam)
        await self._reset_robot_tracking_pose()
        logger.info("👁️ Motor de visión detenido.")

    def capture_manual_inspection(self, note: str = "Inspección visual registrada por operador") -> Optional[Dict[str, Any]]:
        """Guarda una captura manual de evidencia OT desde el stream actual."""
        if not self._latest_jpeg:
            return None
        rec = self._record_incident_from_jpeg(
            category="manual_inspection",
            title="📸 Captura de Inspección OT",
            detail=note,
            jpeg_bytes=self._latest_jpeg,
        )
        return rec.to_dict()

    def clear_incidents(self) -> None:
        self.incidents.clear()
        self.status.incidents_count = 0

    def get_incidents_list(self) -> List[Dict[str, Any]]:
        return [inc.to_dict() for inc in self.incidents]

    def describe_scene_es(self) -> str:
        if not self.status.enabled:
            return "Ahora mismo tengo la cámara apagada, pero si me dices 'mírame', 'sígueme' o 'inicia patrulla' analizaré el entorno."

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
            parts.append(f"y también distingo en la escena: {', '.join(objs[:5])}")

        return ", ".join(parts) + "."

    def get_latest_jpeg(self) -> bytes:
        if self._latest_jpeg:
            return self._latest_jpeg
        return self._generate_placeholder_jpeg("INICIANDO VISION NEURONAL v3...")

    # ==========================================================================
    # REGISTRO DE EVIDENCIAS E INCIDENCIAS OT
    # ==========================================================================

    def _record_incident_from_jpeg(
        self,
        category: Literal["intruder", "obstacle", "manual_inspection", "object_found"],
        title: str,
        detail: str,
        jpeg_bytes: bytes,
    ) -> OTIncidentRecord:
        now_dt = datetime.datetime.now()
        inc_id = f"ot_{now_dt.strftime('%H%M%S_%f')[:10]}"
        ts_str = now_dt.strftime("%H:%M:%S")
        tel = self.robot.get_telemetry()

        # Guardar copia en carpeta local `incidents/` (ignorada por Git) para auditoría OT
        try:
            INCIDENTS_DIR.mkdir(parents=True, exist_ok=True)
            (INCIDENTS_DIR / f"{inc_id}_{category}.jpg").write_bytes(jpeg_bytes)
        except Exception:
            pass

        b64_img = base64.b64encode(jpeg_bytes).decode("ascii")
        record = OTIncidentRecord(
            id=inc_id,
            timestamp_str=ts_str,
            category=category,
            title=title,
            detail=detail,
            battery_level=tel.battery_level,
            temperature_c=tel.temperature_c,
            objects_detected=list(self.status.objects_summary),
            image_base64=b64_img,
        )
        self.incidents.insert(0, record)
        if len(self.incidents) > self._max_incidents:
            self.incidents = self.incidents[: self._max_incidents]
        self.status.incidents_count = len(self.incidents)
        return record

    async def _emit_vision_event(self, event_name: str, payload: Dict[str, Any]) -> None:
        if self._event_callback:
            try:
                await self._event_callback(event_name, payload)
            except Exception as exc:
                logger.error("Error en callback de evento de visión (%s): %s", event_name, exc)

    # ==========================================================================
    # CONEXIÓN CON CÁMARA WEBRTC DEL UNITREE GO2
    # ==========================================================================

    async def _configure_robot_vision_mode(self, mode: VisionMode) -> None:
        conn = getattr(self.robot, "conn", None)
        if conn is not None and getattr(conn, "isConnected", False):
            try:
                if hasattr(conn, "video") and conn.video is not None:
                    conn.video.switchVideoChannel(True)
                    if self._on_webrtc_video_track not in conn.video.track_callbacks:
                        conn.video.add_track_callback(self._on_webrtc_video_track)
            except Exception:
                pass

            if mode in ("follow_me", "find_object", "patrol_ot"):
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

        if mode in ("follow_me", "find_object", "patrol_ot"):
            # Asegurar que el robot esté de pie en BalanceStand (si estaba sentado o inclinado con Euler)
            try:
                if self.robot.telemetry.posture == "sitting":
                    await self.robot._send_hardware_action("stand_up")
                    self.robot.telemetry.posture = "standing"
                elif hasattr(self.robot, "_reset_neutral_stand"):
                    await self.robot._reset_neutral_stand()  # type: ignore[attr-defined]
                # En Sígueme, elevar la altura del cuerpo (+8.5 cm) para ampliar visión hacia torso y cara
                # sin usar Euler (1007) en marcha porque bloquea Move (1008).
                if mode == "follow_me" and hasattr(self.robot, "_publish_sport_command"):
                    await self.robot._publish_sport_command(1002)  # BalanceStand
                    await self.robot._publish_sport_command(
                        1013, parameter={"data": 0.085}  # BodyHeight +8.5 cm
                    )
                    await self.robot._publish_sport_command(
                        1015, parameter={"data": 1}  # SpeedLevel ágil para seguimiento adaptativo
                    )
                    self.robot.telemetry.imu_rpy = [0.0, 0.0, 0.0]
            except Exception:
                pass

        led_by_mode = {
            "watch_me": "cyan",
            "follow_me": "green",
            "find_object": "yellow",
            "patrol_ot": "purple",
        }
        if mode in led_by_mode:
            await self.robot.set_head_led(led_by_mode[mode], duration=5)

    async def _on_webrtc_video_track(self, track: Any) -> None:
        logger.info("📹 Stream WebRTC de la cámara frontal del Unitree Go2 conectado.")
        try:
            while self._running:
                frame = await track.recv()
                self._latest_robot_frame = frame.to_ndarray(format="bgr24")
        except Exception:
            pass

    def _acquire_frame_sync(self, t_elapsed: float) -> Tuple[np.ndarray, str]:
        robot_frame = getattr(self.robot, "latest_video_frame", None)
        if robot_frame is None:
            robot_frame = self._latest_robot_frame

        is_real_robot_mode = self.robot.telemetry.mode in ("webrtc", "dds")

        use_robot = (
            self.requested_source == "robot"
            or (self.requested_source == "auto" and is_real_robot_mode)
        )
        if use_robot:
            # Si usamos el robot físico, cerrar la webcam del portátil si hubiera quedado abierta antes en modo MOCK
            if self._cap is not None:
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = None

            if robot_frame is not None:
                return robot_frame.copy(), "robot_go2"

            # Mientras llega el primer fotograma H264 del robot (~0.5-1.5s), NO abrir la webcam del PC
            wait_canvas = np.zeros((360, 640, 3), dtype=np.uint8)
            wait_canvas[:] = (18, 24, 38)
            cv2.putText(
                wait_canvas,
                "CONECTANDO CAMARA FRONTAL DEL ROBOT (WEBRTC)...",
                (55, 180),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (0, 240, 255),
                2,
                cv2.LINE_AA,
            )
            return wait_canvas, "robot_go2_esperando"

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
    # INFERENCIA EN FUSIÓN: YOLOv8n + YuNet
    # ==========================================================================

    def _detect_yolo_objects_sync(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        if self._yolo_session is None:
            return []

        h, w = frame.shape[:2]
        scale = min(640.0 / float(w), 640.0 / float(h))
        new_w, new_h = int(round(w * scale)), int(round(h * scale))
        pad_x = (640 - new_w) // 2
        pad_y = (640 - new_h) // 2

        resized = cv2.resize(frame, (new_w, new_h)) if (new_w != w or new_h != h) else frame
        padded = np.full((640, 640, 3), 114, dtype=np.uint8)
        padded[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized

        blob = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32) / 255.0
        blob = np.expand_dims(blob, axis=0)

        preds = self._yolo_session.run(None, {self._yolo_input_name: blob})[0][0].T
        class_scores = preds[:, 4:]
        class_ids = np.argmax(class_scores, axis=1)
        confidences = class_scores[np.arange(len(class_scores)), class_ids]

        mask = confidences >= 0.36
        if not np.any(mask):
            return []

        filtered_boxes = preds[mask, :4]
        filtered_scores = confidences[mask]
        filtered_cls = class_ids[mask]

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
                        face_emb = None
                        if self._sface_recognizer is not None and fw >= 24 and fh >= 24:
                            try:
                                aligned = self._sface_recognizer.alignCrop(frame, row)
                                face_emb = self._sface_recognizer.feature(aligned)
                            except Exception:
                                face_emb = None
                        faces.append(
                            {
                                "bbox": (max(0, x), max(0, y), max(10, fw), max(10, fh)),
                                "score": float(row[14]),
                                "landmarks": landmarks,
                                "face_emb": face_emb,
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
        h, w = frame.shape[:2]
        x, y, bw, bh = bbox
        tx1, tx2 = max(0, int(x + bw * 0.24)), min(w, int(x + bw * 0.76))
        ty1, ty2 = max(0, int(y + bh * 0.18)), min(h, int(y + bh * 0.56))
        if (tx2 - tx1) < 12 or (ty2 - ty1) < 12:
            return None
        roi = frame[ty1:ty2, tx1:tx2]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [18, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
        return hist

    @staticmethod
    def _extract_region_hist(roi: np.ndarray) -> Optional[Dict[str, Any]]:
        """
        Extrae histogramas HSV + CIELAB (L normalizado con CLAHE + a,b) usando una máscara
        elíptica central para ignorar el fondo que se cuela por los bordes de la caja.
        """
        rh, rw = roi.shape[:2]
        if rw < 10 or rh < 10:
            return None

        mask = np.zeros((rh, rw), dtype=np.uint8)
        cv2.ellipse(
            mask,
            (rw // 2, rh // 2),
            (max(3, int(rw * 0.42)), max(3, int(rh * 0.44))),
            0,
            0,
            360,
            255,
            -1,
        )

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        hs_hist = cv2.calcHist([hsv], [0, 1], mask, [18, 16], [0, 180, 0, 256])
        cv2.normalize(hs_hist, hs_hist, 0, 1, cv2.NORM_MINMAX)

        lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        l_eq = clahe.apply(l_chan)
        lab_eq = cv2.merge([l_eq, a_chan, b_chan])

        ab_hist = cv2.calcHist([lab_eq], [1, 2], mask, [16, 16], [0, 256, 0, 256])
        cv2.normalize(ab_hist, ab_hist, 0, 1, cv2.NORM_MINMAX)

        l_hist = cv2.calcHist([lab], [0], mask, [16], [0, 256])
        cv2.normalize(l_hist, l_hist, 0, 1, cv2.NORM_MINMAX)

        return {"hs": hs_hist, "ab": ab_hist, "l": l_hist}

    @staticmethod
    def _compare_region_hist(r1: Dict[str, Any], r2: Dict[str, Any]) -> float:
        s_hs = max(0.0, 1.0 - float(cv2.compareHist(r1["hs"], r2["hs"], cv2.HISTCMP_BHATTACHARYYA)))
        s_ab = max(0.0, 1.0 - float(cv2.compareHist(r1["ab"], r2["ab"], cv2.HISTCMP_BHATTACHARYYA)))
        s_l = max(0.0, 1.0 - float(cv2.compareHist(r1["l"], r2["l"], cv2.HISTCMP_BHATTACHARYYA)))
        return 0.38 * s_hs + 0.38 * s_ab + 0.24 * s_l

    @classmethod
    def _compute_clothing_signature(
        cls, frame: np.ndarray, bbox: Tuple[int, int, int, int]
    ) -> Optional[Dict[str, Any]]:
        """
        Firma biométrica de vestimenta en 3 bandas verticales (Cabeza/Pelo + Torso + Pantalón)
        en doble espacio de color (HSV + CIELAB) con máscara elíptica anti-fondo.
        """
        h, w = frame.shape[:2]
        x, y, bw, bh = bbox
        ux1, ux2 = max(0, int(x + bw * 0.20)), min(w, int(x + bw * 0.80))
        uy1, uy2 = max(0, int(y + bh * 0.19)), min(h, int(y + bh * 0.52))
        if (ux2 - ux1) < 12 or (uy2 - uy1) < 12:
            return None

        upper_roi = frame[uy1:uy2, ux1:ux2]
        upper_sig = cls._extract_region_hist(upper_roi)
        if upper_sig is None:
            return None

        # Color medio del centro del torso para la muestra visual del HUD
        ch1, ch2 = max(0, upper_roi.shape[0] // 4), min(upper_roi.shape[0], (upper_roi.shape[0] * 3) // 4)
        cw1, cw2 = max(0, upper_roi.shape[1] // 4), min(upper_roi.shape[1], (upper_roi.shape[1] * 3) // 4)
        center_crop = upper_roi[ch1:ch2, cw1:cw2]
        mean_bgr = (center_crop if center_crop.size > 0 else upper_roi).mean(axis=(0, 1))
        swatch_bgr = (int(mean_bgr[0]), int(mean_bgr[1]), int(mean_bgr[2]))

        lower_sig = None
        ly1, ly2 = max(0, int(y + bh * 0.54)), min(h, int(y + bh * 0.88))
        if (ux2 - ux1) >= 12 and (ly2 - ly1) >= 12:
            lower_sig = cls._extract_region_hist(frame[ly1:ly2, ux1:ux2])

        head_sig = None
        hx1, hx2 = max(0, int(x + bw * 0.28)), min(w, int(x + bw * 0.72))
        hy1, hy2 = max(0, int(y + bh * 0.02)), min(h, int(y + bh * 0.20))
        if (hx2 - hx1) >= 10 and (hy2 - hy1) >= 10:
            head_sig = cls._extract_region_hist(frame[hy1:hy2, hx1:hx2])

        return {
            "upper": upper_sig,
            "upper_hist": upper_sig["hs"],
            "lower": lower_sig,
            "head": head_sig,
            "swatch_bgr": swatch_bgr,
        }

    @classmethod
    def _compare_clothing_signatures(cls, target: Dict[str, Any], cand: Dict[str, Any]) -> float:
        parts: List[float] = [cls._compare_region_hist(target["upper"], cand["upper"])]
        weights: List[float] = [0.56]

        if target.get("lower") is not None and cand.get("lower") is not None:
            parts.append(cls._compare_region_hist(target["lower"], cand["lower"]))
            weights.append(0.28)
        if target.get("head") is not None and cand.get("head") is not None:
            parts.append(cls._compare_region_hist(target["head"], cand["head"]))
            weights.append(0.16)

        return sum(p * wt for p, wt in zip(parts, weights)) / sum(weights)

    def _extract_osnet_embeddings_sync(self, frame: np.ndarray, persons: List[Dict[str, Any]]) -> None:
        """Extrae embeddings profundos de 512 dimensiones (OSNet x0.25) en un solo batch ONNX."""
        if self._osnet_session is None or not persons:
            return
        fh, fw = frame.shape[:2]
        max_n = min(len(persons), self._osnet_batch_size)
        batch_arr = np.zeros((self._osnet_batch_size, 3, 256, 128), dtype=np.float32)
        valid_indices: List[int] = []

        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

        for i in range(max_n):
            bx, by, bw, bh = persons[i]["bbox"]
            x1, y1 = max(0, int(bx)), max(0, int(by))
            x2, y2 = min(fw, int(bx + bw)), min(fh, int(by + bh))
            if (x2 - x1) < 16 or (y2 - y1) < 24:
                continue
            crop = frame[y1:y2, x1:x2]
            resized = cv2.resize(crop, (128, 256))
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            normed = (rgb - mean) / std
            batch_arr[len(valid_indices)] = normed.transpose(2, 0, 1)
            valid_indices.append(i)

        if not valid_indices:
            return

        try:
            outputs = self._osnet_session.run(None, {self._osnet_input_name: batch_arr})[0]
            for batch_idx, p_idx in enumerate(valid_indices):
                vec = outputs[batch_idx].astype(np.float32)
                norm = float(np.linalg.norm(vec))
                if norm > 1e-6:
                    persons[p_idx]["osnet_emb"] = vec / norm
        except Exception as exc:
            logger.debug("Aviso en inferencia OSNet: %s", exc)

    def _capture_and_analyze_sync(
        self, t_elapsed: float
    ) -> Tuple[np.ndarray, str, List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
        with self._cap_lock:
            if not self._running:
                return self._generate_synthetic_frame(t_elapsed), "stopped", [], [], []
            frame, src = self._acquire_frame_sync(t_elapsed)

        h, w = frame.shape[:2]
        if (w, h) != (640, 360):
            frame = cv2.resize(frame, (640, 360))
            h, w = 360, 640
        self._latest_frame_bgr = frame

        yolo_dets = self._detect_yolo_objects_sync(frame)
        faces = self._detect_faces_sync(frame)

        persons = [d for d in yolo_dets if d["class_id"] == 0]
        other_objects = [d for d in yolo_dets if d["class_id"] != 0]

        if self.status.mode in ("watch_me", "follow_me", "camera_only"):
            self._extract_osnet_embeddings_sync(frame, persons)

        used_faces = set()
        for p in persons:
            px, py, pw, ph = p["bbox"]
            p["face"] = None
            p.setdefault("osnet_emb", None)
            p["clothing"] = self._compute_clothing_signature(frame, p["bbox"])
            p["hist"] = p["clothing"]["upper_hist"] if p["clothing"] is not None else self._compute_torso_histogram(frame, p["bbox"])
            for f_idx, f in enumerate(faces):
                if f_idx in used_faces:
                    continue
                fx, fy, fw, fh = f["bbox"]
                fcx, fcy = fx + fw / 2.0, fy + fh / 2.0
                if (px - pw * 0.15) <= fcx <= (px + pw * 1.15) and (py - ph * 0.15) <= fcy <= (py + ph * 0.55):
                    p["face"] = f
                    used_faces.add(f_idx)
                    break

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

    @staticmethod
    def _detect_stairs_sync(frame: np.ndarray) -> bool:
        """
        Detecta escalones delante del robot buscando >= 4 líneas horizontales paralelas
        fuertes espaciadas verticalmente en la zona baja-central del encuadre.
        """
        h, w = frame.shape[:2]
        roi = frame[int(h * 0.48) : int(h * 0.94), int(w * 0.20) : int(w * 0.80)]
        if roi.size == 0:
            return False
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        sobel_y = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
        row_strength = sobel_y.mean(axis=1)
        row_coverage = (sobel_y > 38.0).mean(axis=1)
        is_step_row = (row_strength > 18.0) & (row_coverage > 0.34)

        # Contar bandas horizontales separadas por al menos 6 píxeles
        step_bands = 0
        last_y = -20
        for y_idx, flag in enumerate(is_step_row):
            if flag and (y_idx - last_y) >= 6:
                step_bands += 1
                last_y = y_idx
        return step_bands >= 4

    def _detect_pose_for_target_sync(
        self, frame: np.ndarray, target_bbox: Tuple[int, int, int, int]
    ) -> Optional[np.ndarray]:
        """Ejecuta YOLOv8n-Pose y devuelve los 17 keypoints (17, 3) del sujeto más cercano a target_bbox."""
        if self._pose_session is None:
            return None

        h, w = frame.shape[:2]
        scale = min(640.0 / float(w), 640.0 / float(h))
        new_w, new_h = int(round(w * scale)), int(round(h * scale))
        pad_x = (640 - new_w) // 2
        pad_y = (640 - new_h) // 2

        resized = cv2.resize(frame, (new_w, new_h)) if (new_w != w or new_h != h) else frame
        padded = np.full((640, 640, 3), 114, dtype=np.uint8)
        padded[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized

        blob = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32) / 255.0
        blob = np.expand_dims(blob, axis=0)

        preds = self._pose_session.run(None, {self._pose_input_name: blob})[0][0].T  # (8400, 56)
        scores = preds[:, 4]
        mask = scores >= 0.42
        if not np.any(mask):
            return None

        cand_preds = preds[mask]
        cand_scores = scores[mask]
        cx = (cand_preds[:, 0] - pad_x) / scale
        cy = (cand_preds[:, 1] - pad_y) / scale
        bw = cand_preds[:, 2] / scale
        bh = cand_preds[:, 3] / scale
        xywh = np.stack([cx - bw / 2.0, cy - bh / 2.0, bw, bh], axis=1)
        keep = _nms_numpy(xywh, cand_scores, iou_threshold=0.45)

        best_iou = 0.15
        best_kps: Optional[np.ndarray] = None
        for idx in keep:
            bx, by, b_w, b_h = xywh[idx]
            iou = _box_iou(target_bbox, (int(bx), int(by), int(b_w), int(b_h)))
            if iou > best_iou:
                best_iou = iou
                raw_kps = cand_preds[idx, 5:].reshape(17, 3).copy()
                raw_kps[:, 0] = (raw_kps[:, 0] - pad_x) / scale
                raw_kps[:, 1] = (raw_kps[:, 1] - pad_y) / scale
                best_kps = raw_kps
        return best_kps

    @staticmethod
    def _classify_body_gesture(kps: np.ndarray) -> str:
        """
        Clasifica gestos inequívocos a partir de los 17 keypoints COCO:
        5=L_Shoulder, 6=R_Shoulder, 9=L_Wrist, 10=R_Wrist, 0=Nose.
        """
        if kps is None or kps.shape != (17, 3):
            return ""
        nose_y, nose_c = float(kps[0, 1]), float(kps[0, 2])
        ls_x, ls_y, ls_c = float(kps[5, 0]), float(kps[5, 1]), float(kps[5, 2])
        rs_x, rs_y, rs_c = float(kps[6, 0]), float(kps[6, 1]), float(kps[6, 2])
        lw_x, lw_y, lw_c = float(kps[9, 0]), float(kps[9, 1]), float(kps[9, 2])
        rw_x, rw_y, rw_c = float(kps[10, 0]), float(kps[10, 1]), float(kps[10, 2])

        if ls_c < 0.40 or rs_c < 0.40:
            return ""
        shoulder_w = max(20.0, abs(ls_x - rs_x))
        ref_top_y = min(ls_y, rs_y) - shoulder_w * 0.25
        if nose_c > 0.40:
            ref_top_y = min(ref_top_y, nose_y + shoulder_w * 0.10)

        left_up = lw_c >= 0.45 and lw_y < ref_top_y
        right_up = rw_c >= 0.45 and rw_y < ref_top_y

        if left_up and right_up:
            return "both_hands_up"
        if right_up and not left_up:
            return "right_hand_up"
        if left_up and not right_up:
            return "left_hand_up"

        # Brazos en cruz (T-Pose) a la altura de los hombros
        if (
            lw_c >= 0.45
            and rw_c >= 0.45
            and abs(lw_y - ls_y) < shoulder_w * 0.45
            and abs(rw_y - rs_y) < shoulder_w * 0.45
            and abs(lw_x - rw_x) > shoulder_w * 2.15
        ):
            return "t_pose"
        return ""

    # ==========================================================================
    # BUCLE PRINCIPAL MULTIMODO (SEGUIMIENTO + BÚSQUEDA OBJETOS + PATRULLA OT)
    # ==========================================================================

    @staticmethod
    def _capture_target_thumbnail_b64(frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> str:
        """Recorta y codifica la miniatura JPEG del sujeto fijado para mostrarla en la UI."""
        try:
            fh, fw = frame.shape[:2]
            bx, by, bw, bh = bbox
            x1, y1 = max(0, int(bx)), max(0, int(by))
            x2, y2 = min(fw, int(bx + bw)), min(fh, int(by + bh))
            if (x2 - x1) < 16 or (y2 - y1) < 20:
                return ""
            crop = cv2.resize(frame[y1:y2, x1:x2], (96, 128))
            ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ok:
                return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
        except Exception:
            pass
        return ""

    def _select_locked_person(self, persons: List[Dict[str, Any]], w: int, h: int) -> Optional[Dict[str, Any]]:
        if not persons:
            return None

        # Bloqueo inicial o cambio explícito solicitado por el usuario
        if self._request_relock or (
            not self._target_osnet_gallery
            and not self._target_gallery
            and self._target_clothing is None
            and self._target_hist is None
        ):
            def _initial_priority(cand: Dict[str, Any]) -> float:
                bx, by, bw, bh = cand["bbox"]
                cx_norm = abs(((bx + bw / 2.0) / w) - 0.5)
                area_norm = (bw * bh) / float(w * h)
                face_bonus = 0.25 if cand.get("face") is not None else 0.0
                return area_norm + face_bonus - 0.35 * cx_norm

            sorted_p = sorted(persons, key=_initial_priority, reverse=True)
            chosen = sorted_p[self._cycle_target_offset % len(sorted_p)]
            if chosen.get("osnet_emb") is not None:
                self._target_osnet_gallery = [chosen["osnet_emb"]]
            if chosen.get("face") is not None and chosen["face"].get("face_emb") is not None:
                self._target_face_gallery = [chosen["face"]["face_emb"]]
            if chosen.get("clothing") is not None:
                self._target_clothing = chosen["clothing"]
                self._target_gallery = [chosen["clothing"]]
                self._target_swatch_bgr = chosen["clothing"]["swatch_bgr"]
                self._target_hist = chosen["clothing"]["upper_hist"]
            elif chosen.get("hist") is not None:
                self._target_hist = chosen["hist"]
            self._last_target_bbox = chosen["bbox"]
            self._request_relock = False
            now_enr = time.monotonic()
            self._enroll_until = now_enr + 2.2
            self._last_enroll_shot_t = now_enr
            self.status.enrolling = True
            self.status.target_gallery_count = max(len(self._target_osnet_gallery), len(self._target_gallery), 1)
            if self._latest_frame_bgr is not None:
                self.status.target_thumbnail_b64 = self._capture_target_thumbnail_b64(
                    self._latest_frame_bgr, chosen["bbox"]
                )
            chosen["reid_score"] = 1.0
            return chosen

        best_person: Optional[Dict[str, Any]] = None
        best_score = -1.0
        best_appearance = 0.0

        for cand in persons:
            app_parts: List[float] = []
            app_weights: List[float] = []

            osnet_sim: Optional[float] = None
            if self._target_osnet_gallery and cand.get("osnet_emb") is not None:
                c_emb = cand["osnet_emb"]
                osnet_sim = max(0.0, max(float(np.dot(g_emb, c_emb)) for g_emb in self._target_osnet_gallery))
                app_parts.append(osnet_sim)
                app_weights.append(0.55)

            face_sim: Optional[float] = None
            c_face = cand.get("face")
            if (
                self._sface_recognizer is not None
                and self._target_face_gallery
                and c_face is not None
                and c_face.get("face_emb") is not None
            ):
                f_emb = c_face["face_emb"]
                raw_cos = max(
                    float(self._sface_recognizer.match(g_f, f_emb, cv2.FaceRecognizerSF_FR_COSINE))
                    for g_f in self._target_face_gallery
                )
                # Rechazo biométrico duro si la cara es claramente de otra persona
                if raw_cos < 0.18:
                    cand["reid_score"] = round(max(0.0, raw_cos), 2)
                    continue
                face_sim = min(1.0, max(0.0, (raw_cos - 0.12) / 0.48))
                app_parts.append(face_sim)
                app_weights.append(0.32)

            cloth_sim: Optional[float] = None
            if self._target_gallery and cand.get("clothing") is not None:
                cloth_sim = max(
                    self._compare_clothing_signatures(snap, cand["clothing"])
                    for snap in self._target_gallery
                )
                app_parts.append(cloth_sim)
                app_weights.append(0.28)
            elif self._target_clothing is not None and cand.get("clothing") is not None:
                cloth_sim = self._compare_clothing_signatures(self._target_clothing, cand["clothing"])
                app_parts.append(cloth_sim)
                app_weights.append(0.28)
            elif self._target_hist is not None and cand.get("hist") is not None:
                bhatt = float(cv2.compareHist(self._target_hist, cand["hist"], cv2.HISTCMP_BHATTACHARYYA))
                cloth_sim = max(0.0, 1.0 - bhatt)
                app_parts.append(cloth_sim)
                app_weights.append(0.25)

            appearance_sim: Optional[float] = (
                sum(p * wt for p, wt in zip(app_parts, app_weights)) / sum(app_weights)
                if app_weights
                else None
            )

            spatial_sim = 0.0
            if self._last_target_bbox is not None:
                iou = _box_iou(self._last_target_bbox, cand["bbox"])
                lx, ly, lw, lh = self._last_target_bbox
                cx1, cy1 = (lx + lw / 2.0) / w, (ly + lh / 2.0) / h
                bx, by, bw, bh = cand["bbox"]
                cx2, cy2 = (bx + bw / 2.0) / w, (by + bh / 2.0) / h
                spatial_sim = max(iou, max(0.0, 1.0 - math.hypot(cx1 - cx2, cy1 - cy2) * 1.8))

            # Si solo hay caja facial sin cuerpo ni OSNet y ya tenemos galería, exigir solape con último bbox
            if appearance_sim is None and (self._target_osnet_gallery or self._target_gallery):
                if self._last_target_bbox is None or _box_iou(self._last_target_bbox, cand["bbox"]) < 0.15:
                    cand["reid_score"] = 0.0
                    continue

            # Barrera estricta de identidad (OSNet + SFace + Ropa): nunca saltar a otro sujeto
            min_app_gate = 0.56 if (self._last_target_bbox is None or spatial_sim >= 0.25) else 0.65
            if appearance_sim is not None and appearance_sim < min_app_gate:
                cand["reid_score"] = round(float(appearance_sim), 2)
                continue

            total = (
                (0.82 * appearance_sim + 0.18 * spatial_sim)
                if appearance_sim is not None
                else spatial_sim
            )
            cand["reid_score"] = round(float(appearance_sim if appearance_sim is not None else total), 2)
            if total > best_score:
                best_score = total
                best_person = cand
                best_appearance = appearance_sim if appearance_sim is not None else total

        if best_person is not None and best_score >= 0.48:
            now_lock = time.monotonic()
            enrolling_now = now_lock < self._enroll_until
            self.status.enrolling = enrolling_now
            prev_bbox = self._last_target_bbox
            self._last_target_bbox = best_person["bbox"]

            # Enrolamiento multi-captura (2.2s iniciales aunque haya más gente siguiendo IoU >= 0.30)
            # o enriquecimiento continuo cuando estás solo en escena
            should_capture_enroll = (
                enrolling_now
                and (now_lock - self._last_enroll_shot_t) >= 0.35
                and (prev_bbox is None or _box_iou(prev_bbox, best_person["bbox"]) >= 0.30)
                and best_appearance >= 0.58
            )
            should_capture_solo = len(persons) == 1 and best_appearance >= 0.72

            if should_capture_enroll or should_capture_solo:
                if should_capture_enroll:
                    self._last_enroll_shot_t = now_lock
                    if (
                        best_person.get("face") is not None
                        and self._latest_frame_bgr is not None
                    ):
                        thumb = self._capture_target_thumbnail_b64(
                            self._latest_frame_bgr, best_person["bbox"]
                        )
                        if thumb:
                            self.status.target_thumbnail_b64 = thumb

                if best_person.get("osnet_emb") is not None:
                    c_emb = best_person["osnet_emb"]
                    if not self._target_osnet_gallery:
                        self._target_osnet_gallery.append(c_emb)
                    elif len(self._target_osnet_gallery) < 8:
                        max_o = max(float(np.dot(g, c_emb)) for g in self._target_osnet_gallery)
                        if max_o < (0.94 if should_capture_enroll else 0.90):
                            self._target_osnet_gallery.append(c_emb)
                if (
                    best_person.get("face") is not None
                    and best_person["face"].get("face_emb") is not None
                    and self._sface_recognizer is not None
                ):
                    f_emb = best_person["face"]["face_emb"]
                    if not self._target_face_gallery:
                        self._target_face_gallery.append(f_emb)
                    elif len(self._target_face_gallery) < 4:
                        max_f = max(
                            float(self._sface_recognizer.match(g, f_emb, cv2.FaceRecognizerSF_FR_COSINE))
                            for g in self._target_face_gallery
                        )
                        if max_f < 0.78:
                            self._target_face_gallery.append(f_emb)
                if best_person.get("clothing") is not None:
                    cand_cloth = best_person["clothing"]
                    if not self._target_gallery:
                        self._target_gallery.append(cand_cloth)
                    elif len(self._target_gallery) < 6:
                        max_existing = max(
                            self._compare_clothing_signatures(s, cand_cloth) for s in self._target_gallery
                        )
                        if max_existing < 0.88:
                            self._target_gallery.append(cand_cloth)

            self.status.target_gallery_count = max(
                len(self._target_osnet_gallery), len(self._target_gallery)
            )
            return best_person
        self.status.enrolling = time.monotonic() < self._enroll_until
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
                if self.status.mode == "follow_me":
                    self._stairs_detected_visual = await asyncio.to_thread(self._detect_stairs_sync, frame)
                else:
                    self._stairs_detected_visual = False
                h, w = frame.shape[:2]
                self.status.source = actual_source
                self.status.persons_detected = len(persons)
                self.status.faces_detected = len(faces)

                counts = Counter([d["label"] for d in other_objects])
                summary: List[str] = []
                if persons:
                    summary.append(f"{len(persons)} persona" if len(persons) == 1 else f"{len(persons)} personas")
                for obj_name, cnt in counts.most_common(5):
                    summary.append(f"{cnt} {obj_name}")
                self.status.objects_summary = summary

                matched_object: Optional[Dict[str, Any]] = None
                primary_person: Optional[Dict[str, Any]] = None

                # --- RAMA A: BÚSQUEDA AUTÓNOMA DE UN OBJETO ESPECÍFICO (`find_object`) ---
                if self.status.mode == "find_object":
                    all_candidates = other_objects + persons
                    matching = [
                        d for d in all_candidates if d["label"].lower() == self._target_object_name
                    ]
                    if matching:
                        matching.sort(key=lambda d: d["bbox"][2] * d["bbox"][3], reverse=True)
                        matched_object = matching[0]
                        ox, oy, ow, oh = matched_object["bbox"]
                        raw_cx = (ox + ow / 2.0) / float(w)
                        raw_cy = (oy + oh / 2.0) / float(h)
                        raw_size = min(1.0, max(oh / float(h), (ow / float(w)) * 1.4))

                        alpha = 0.45
                        self._smooth_cx = alpha * raw_cx + (1.0 - alpha) * self._smooth_cx
                        self._smooth_cy = alpha * raw_cy + (1.0 - alpha) * self._smooth_cy
                        self._smooth_size = alpha * raw_size + (1.0 - alpha) * self._smooth_size
                        self._last_seen_time = now

                        self.status.target_locked = True
                        self.status.tracking_type = f"obj:{self._target_object_name}"
                        self.status.error_x = round((self._smooth_cx - 0.5) * 2.0, 3)
                        self.status.error_y = round((self._smooth_cy - 0.5) * 2.0, 3)
                        self.status.target_size_ratio = round(self._smooth_size, 3)
                        self.status.distance_label = (
                            "Alcanzado (<0.8m)" if self._smooth_size >= 0.36 else "Aproximándose..."
                        )
                    else:
                        self.status.target_locked = False
                        self.status.tracking_type = "searching_object"
                        self.status.distance_label = f"Buscando {self._target_object_name}..."

                    hud_jpeg = await asyncio.to_thread(
                        self._render_hud_and_encode_sync,
                        frame,
                        persons,
                        None,
                        other_objects,
                        matched_object,
                    )
                    self._latest_jpeg = hud_jpeg
                    await self._apply_object_search_control(now, matched_object, hud_jpeg)

                # --- RAMA B: PATRULLA E INSPECCIÓN PERIMETRAL OT (`patrol_ot`) ---
                elif self.status.mode == "patrol_ot":
                    if persons:
                        primary_person = persons[0]
                        px, py, pw, ph = primary_person["bbox"]
                        self.status.error_x = round((((px + pw / 2.0) / w) - 0.5) * 2.0, 3)
                        self.status.distance_label = "⚠️ INTRUSO DETECTADO"
                    else:
                        self.status.error_x = 0.0
                        self.status.distance_label = "Perímetro despejado"

                    hud_jpeg = await asyncio.to_thread(
                        self._render_hud_and_encode_sync,
                        frame,
                        persons,
                        primary_person,
                        other_objects,
                        None,
                    )
                    self._latest_jpeg = hud_jpeg
                    await self._apply_ot_patrol_control(now, persons, other_objects, w, h, hud_jpeg)

                # --- RAMA C: SEGUIMIENTO DE PERSONA (`watch_me` / `follow_me` / `camera_only`) ---
                else:
                    primary_person = self._select_locked_person(persons, w, h)
                    if primary_person is not None:
                        bx, by, bw, bh = primary_person["bbox"]
                        face_info = primary_person.get("face")
                        is_face_only = bool(primary_person.get("face_only", False))

                        if self.status.mode == "watch_me" and face_info is not None:
                            fx, fy, fw, fh = face_info["bbox"]
                            raw_cx = (fx + fw / 2.0) / float(w)
                            raw_cy = (fy + fh / 2.0) / float(h)
                        else:
                            raw_cx = (bx + bw / 2.0) / float(w)
                            raw_cy = (by + bh * 0.35) / float(h)

                        if is_face_only:
                            raw_size = min(1.0, math.sqrt((bw * bh) / float(w * h)) * 2.4)
                            self.status.tracking_type = "face_only"
                        else:
                            raw_size = min(1.0, max((bh / float(h)) * 0.85, (bw / float(w)) * 1.45))
                            self.status.tracking_type = "body+face" if face_info is not None else "body_only"

                        alpha = 0.45
                        dt_cx = max(0.03, now - self._prev_raw_cx_time)
                        inst_vx = (raw_cx - self._prev_raw_cx) / dt_cx
                        self._person_vx_norm = round(0.55 * inst_vx + 0.45 * self._person_vx_norm, 3)
                        self._prev_raw_cx = raw_cx
                        self._prev_raw_cx_time = now

                        self._smooth_cx = alpha * raw_cx + (1.0 - alpha) * self._smooth_cx
                        self._smooth_cy = alpha * raw_cy + (1.0 - alpha) * self._smooth_cy
                        self._smooth_size = alpha * raw_size + (1.0 - alpha) * self._smooth_size
                        self._last_seen_time = now

                        self.status.target_locked = True
                        self.status.target_reid_score = float(primary_person.get("reid_score", 1.0))
                        self.status.error_x = round((self._smooth_cx - 0.5) * 2.0, 3)
                        self.status.error_y = round((self._smooth_cy - 0.5) * 2.0, 3)
                        self.status.target_size_ratio = round(self._smooth_size, 3)

                        if abs(self._person_vx_norm) > 0.14:
                            self._last_seen_side = -1 if self._person_vx_norm < 0 else 1
                        elif abs(self.status.error_x) > 0.10:
                            self._last_seen_side = -1 if self.status.error_x < 0 else 1

                        if self._smooth_size > 0.85:
                            self.status.distance_label = "Muy cerca (<0.7m)"
                        elif self._smooth_size >= 0.64:
                            self.status.distance_label = "Óptima (~1.1m)"
                        else:
                            self.status.distance_label = "Lejos (>1.4m)"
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

                    blocking_objs = [
                        obj
                        for obj in other_objects
                        if obj.get("label") not in ("portatil", "movil", "televisor", "libro", "reloj", "taza", "botella")
                        and (obj["bbox"][2] * obj["bbox"][3]) / float(w * h) > 0.12
                        and 0.28 <= ((obj["bbox"][0] + obj["bbox"][2] / 2.0) / w) <= 0.72
                        and (obj["bbox"][1] + obj["bbox"][3]) > h * 0.72
                    ]
                    blocking_obj: Optional[Dict[str, Any]] = None
                    if blocking_objs:
                        blocking_obj = max(blocking_objs, key=lambda o: o["bbox"][2] * o["bbox"][3])
                        bx_o, by_o, bw_o, bh_o = blocking_obj["bbox"]
                        blocking_obj = {
                            **blocking_obj,
                            "_cx_norm": (bx_o + bw_o / 2.0) / float(w),
                            "_area_norm": (bw_o * bh_o) / float(w * h),
                        }

                    await self._apply_visual_servoing_pd(now, blocking_obj)

                    # Reconocimiento de Gestos Corporales (YOLOv8n-Pose) sobre el sujeto fijado
                    if self.status.gestures_enabled and primary_person is not None and not primary_person.get("face_only"):
                        kps = await asyncio.to_thread(
                            self._detect_pose_for_target_sync, frame, primary_person["bbox"]
                        )
                        self._latest_pose_kps = kps
                        if kps is not None:
                            g_code = self._classify_body_gesture(kps)
                            if g_code:
                                if g_code == self._gesture_candidate:
                                    if (
                                        (now - self._gesture_hold_start) >= 0.60
                                        and (now - self._last_gesture_trigger_t) >= 4.0
                                    ):
                                        self._last_gesture_trigger_t = now
                                        self._gesture_candidate = ""
                                        gesture_map = {
                                            "both_hands_up": ("🙌 Dos manos arriba", "sit", "¡Gesto de alto detectado! Me siento quieto."),
                                            "right_hand_up": ("✋ Mano derecha arriba", "hello", "¡Hola! Veo tu saludo y te devuelvo la pata."),
                                            "left_hand_up": ("🙋 Brazo izquierdo arriba", "follow_me", "¡Gesto de sígueme detectado! Voy detrás de ti."),
                                            "t_pose": ("🙆 Brazos en cruz", "heart", "¡Gesto de cariño detectado! Ahí va un corazón."),
                                        }
                                        g_lbl, g_act, g_speech = gesture_map.get(g_code, (g_code, "none", ""))
                                        self.status.last_gesture = g_lbl
                                        await self._emit_vision_event(
                                            "gesture_detected",
                                            {"gesture": g_code, "label": g_lbl, "action": g_act, "speech": g_speech},
                                        )
                                else:
                                    self._gesture_candidate = g_code
                                    self._gesture_hold_start = now
                            else:
                                self._gesture_candidate = ""
                    else:
                        self._latest_pose_kps = None

                    self._latest_jpeg = await asyncio.to_thread(
                        self._render_hud_and_encode_sync,
                        frame,
                        persons,
                        primary_person,
                        other_objects,
                        None,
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
            logger.error("Error en bucle de visión artificial v3: %s", exc)
        finally:
            self._release_webcam()

    # ==========================================================================
    # MODO 1 NUEVO: BÚSQUEDA AUTÓNOMA DE OBJETOS (`find_object`)
    # ==========================================================================

    async def _apply_object_search_control(
        self,
        now: float,
        matched_object: Optional[Dict[str, Any]],
        hud_jpeg: bytes,
    ) -> None:
        if self.robot.telemetry.emergency_active:
            self.status.active_command = "🛑 DETENIDO POR EMERGENCIA"
            return

        target_name = self._target_object_name or "objeto"

        # Si el objeto ya está centrado y suficientemente cerca -> ¡Misión cumplida inmediata!
        if (
            matched_object is not None
            and abs(self.status.error_x) <= 0.22
            and self.status.target_size_ratio >= 0.34
        ):
            self.robot.telemetry.led_color = "green"
            self.robot.telemetry.current_action = "nod_yes"
            self.robot.telemetry.is_moving = False
            self.status.active_command = f"✅ ¡'{target_name.upper()}' LOCALIZADO Y ALCANZADO!"

            if self.robot.telemetry.mode == "webrtc" and hasattr(self.robot, "_publish_sport_command"):
                await self.robot._publish_sport_command(1003)  # StopMove
                await self.robot.set_head_led("green", duration=5)

            if not self._object_found_announced:
                self._object_found_announced = True
                rec = self._record_incident_from_jpeg(
                    category="object_found",
                    title=f"🎯 Objeto localizado: {target_name.capitalize()}",
                    detail=f"El robot localizó y se aproximó a '{target_name}' (confianza {int(matched_object['score']*100)}%).",
                    jpeg_bytes=hud_jpeg,
                )
                await self._emit_vision_event(
                    "object_found",
                    {"object_name": target_name, "incident": rec.to_dict()},
                )
                self.status.mode = "camera_only"
            return

        if (now - self._last_control_time) < 0.18:
            return
        self._last_control_time = now

        # 1. Si aún no ve el objeto: girar suavemente sobre sí mismo escaneando la sala
        if matched_object is None:
            elapsed_search = now - self._search_start_time
            if elapsed_search > 20.0:
                # Timeout de seguridad tras ~20s de escaneo sin hallar el objeto
                self.status.active_command = f"⏹️ No se encontró '{target_name}' tras escanear la sala"
                self.robot.telemetry.current_action = "idle"
                self.robot.telemetry.is_moving = False
                if self.robot.telemetry.mode == "webrtc" and hasattr(self.robot, "_publish_sport_command"):
                    await self.robot._publish_sport_command(1003)
                await self._emit_vision_event(
                    "object_not_found",
                    {"object_name": target_name},
                )
                self.status.mode = "camera_only"
                return

            self.status.active_command = f"🔎 Escaneando 360° buscando '{target_name}'..."
            self.robot.telemetry.led_color = "yellow"
            self.robot.telemetry.current_action = "turn_left"
            self.robot.telemetry.is_moving = True
            self.robot.telemetry.imu_rpy = [0.0, 0.12, round(0.35 * math.sin(elapsed_search * 2.5), 3)]

            if self.robot.telemetry.mode == "webrtc" and hasattr(self.robot, "_publish_sport_command"):
                await self.robot._publish_sport_command(
                    1008, parameter={"x": 0.0, "y": 0.0, "z": 0.45}
                )
            return

        # 2. Objeto detectado pero aún lejos o descentrado -> Centrar y acercarse
        err_x = self.status.error_x
        size = self.status.target_size_ratio

        # Aproximación proporcional hacia el objeto
        vyaw = round(max(-0.68, min(0.68, -err_x * 0.80)), 2) if abs(err_x) > 0.14 else 0.0
        vx = 0.28 if size < 0.34 else 0.0
        self.status.active_command = f"🎯 Yendo hacia '{target_name}' (vx={vx}, vyaw={vyaw})"
        self.robot.telemetry.led_color = "cyan"
        self.robot.telemetry.current_action = "walk_forward" if vx > 0 else ("turn_left" if vyaw > 0 else "turn_right")
        self.robot.telemetry.is_moving = True

        if self.robot.telemetry.mode == "webrtc" and hasattr(self.robot, "_publish_sport_command"):
            await self.robot._publish_sport_command(
                1008, parameter={"x": vx, "y": 0.0, "z": vyaw}
            )

    # ==========================================================================
    # MODO 2 NUEVO: PATRULLA E INSPECCIÓN PERIMETRAL OT (`patrol_ot`)
    # ==========================================================================

    async def _apply_ot_patrol_control(
        self,
        now: float,
        persons: List[Dict[str, Any]],
        other_objects: List[Dict[str, Any]],
        w: int,
        h: int,
        hud_jpeg: bytes,
    ) -> None:
        if self.robot.telemetry.emergency_active:
            self.status.active_command = "🛑 PATRULLA DETENIDA POR EMERGENCIA"
            return

        # 1. Comprobar detección de INTRUSO / PERSONA en zona OT restringida
        if persons:
            self.status.patrol_stage = "🚨 ALERTA: Persona en zona restringida"
            self.status.active_command = f"🚨 INTRUSO DETECTADO ({len(persons)} pers.) · Posición de bloqueo"
            self.robot.telemetry.led_color = "red"
            self.robot.telemetry.current_action = "idle"
            self.robot.telemetry.is_moving = False

            if (now - self._last_intruder_alert_time) >= 12.0:
                self._last_intruder_alert_time = now
                if self.robot.telemetry.mode == "webrtc" and hasattr(self.robot, "_publish_sport_command"):
                    await self.robot._publish_sport_command(1003)
                    await self.robot.set_head_led("red", duration=6)

                rec = self._record_incident_from_jpeg(
                    category="intruder",
                    title="🚨 Alerta OT: Persona en Zona Restringida",
                    detail=f"Detectadas {len(persons)} persona(s) durante ronda de vigilancia perimetral.",
                    jpeg_bytes=hud_jpeg,
                )
                await self._emit_vision_event(
                    "ot_intruder",
                    {"persons_count": len(persons), "incident": rec.to_dict()},
                )
            return

        # 2. Comprobar OBSTÁCULO bloqueando el pasillo central de patrulla
        blocking_objs = [
            obj
            for obj in other_objects
            if (obj["bbox"][2] * obj["bbox"][3]) / float(w * h) > 0.18
            and 0.25 <= ((obj["bbox"][0] + obj["bbox"][2] / 2.0) / w) <= 0.75
        ]
        if blocking_objs and (now - self._last_obstacle_alert_time) >= 15.0:
            self._last_obstacle_alert_time = now
            obj_names = ", ".join({o["label"] for o in blocking_objs})
            rec = self._record_incident_from_jpeg(
                category="obstacle",
                title=f"⚠️ Obstáculo OT en Pasillo ({obj_names})",
                detail=f"Objeto '{obj_names}' detectado en trayectoria de ronda industrial.",
                jpeg_bytes=hud_jpeg,
            )
            await self._emit_vision_event(
                "ot_obstacle",
                {"object_names": obj_names, "incident": rec.to_dict()},
            )

        if (now - self._last_control_time) < 0.20:
            return
        self._last_control_time = now

        # 3. Ciclo autónomo de Ronda de Inspección OT (cada 8 segundos: 4s escaneo angular + 2.5s avance + 1.5s giro)
        cycle_t = (now - self._patrol_start_time) % 8.0

        if cycle_t < 4.0:
            # Fase 1: Escaneo perimetral de cámaras (Yaw sinusoidal suave)
            scan_yaw = round(0.40 * math.sin(cycle_t * math.pi / 2.0 * 2.0), 3)
            self.status.patrol_stage = " Fase 1/3: Escaneo óptico perimetral"
            self.status.active_command = f"🏭 Patrulla OT · Escaneando sector (Yaw {round(scan_yaw*57.3, 1)}°)"
            self.robot.telemetry.led_color = "purple"
            self.robot.telemetry.imu_rpy = [0.0, 0.0, scan_yaw]
            self.robot.telemetry.current_action = "look_around"
            self.robot.telemetry.is_moving = True

            if self.robot.telemetry.mode == "webrtc" and hasattr(self.robot, "_publish_sport_command"):
                await self.robot._publish_sport_command(
                    1007, parameter={"x": 0.0, "y": 0.0, "z": scan_yaw}
                )
        elif cycle_t < 6.4 and not blocking_objs:
            # Fase 2: Avance corto de ronda por pasillo despejado
            self.status.patrol_stage = "Fase 2/3: Avance de ronda OT"
            self.status.active_command = "🏭 Patrulla OT · Avanzando tramo de inspección (0.25 m/s)"
            self.robot.telemetry.led_color = "cyan"
            self.robot.telemetry.imu_rpy = [0.0, 0.0, 0.0]
            self.robot.telemetry.current_action = "walk_forward"
            self.robot.telemetry.is_moving = True

            if self.robot.telemetry.mode == "webrtc" and hasattr(self.robot, "_publish_sport_command"):
                await self.robot._publish_sport_command(
                    1008, parameter={"x": 0.25, "y": 0.0, "z": 0.0}
                )
        else:
            # Fase 3: Cambio de orientación al siguiente sector del perímetro
            self.status.patrol_stage = "Fase 3/3: Rotación al siguiente sector"
            self.status.active_command = "🏭 Patrulla OT · Orientando siguiente punto de control"
            self.robot.telemetry.led_color = "yellow"
            self.robot.telemetry.current_action = "turn_left"
            self.robot.telemetry.is_moving = True

            if self.robot.telemetry.mode == "webrtc" and hasattr(self.robot, "_publish_sport_command"):
                await self.robot._publish_sport_command(
                    1008, parameter={"x": 0.0, "y": 0.0, "z": 0.50}
                )

    # ==========================================================================
    # CONTROLADOR PD ESTÁNDAR ("MÍRAME" Y "SÍGUEME")
    # ==========================================================================

    async def _apply_visual_servoing_pd(
        self, now: float, blocking_obj: Optional[Dict[str, Any]]
    ) -> None:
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

        if not self.status.target_locked:
            time_lost = now - self._last_seen_time
            if 0.0 <= time_lost < 1.0 and self._last_seen_time > 0:
                # Espera anti-oclusión de 1s si alguien se cruza delante brevemente (no gira de golpe)
                self.status.active_command = "⏳ Manteniendo bloqueo (oclusión breve)..."
                self.robot.telemetry.current_action = "idle"
                self.robot.telemetry.is_moving = False
                if self.robot.telemetry.mode in ("webrtc", "dds") and self.robot.telemetry.connected:
                    if self.status.mode == "follow_me":
                        await self.robot._send_hardware_velocity(0.0, 0.0, 0.0)
                return

            if 1.0 <= time_lost <= 5.0 and self._last_seen_time > 0:
                search_yaw_dir = 1.0 if self._last_seen_side < 0 else -1.0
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
                    vyaw_search = round(0.85 * search_yaw_dir, 2)
                    self.robot.telemetry.current_action = "turn_left" if vyaw_search > 0 else "turn_right"
                    self.robot.telemetry.is_moving = True
                    self.status.active_command = f"🔄 Giro rápido buscando objetivo ({side_es})"
                    if self.robot.telemetry.mode in ("webrtc", "dds") and self.robot.telemetry.connected:
                        await self.robot._send_hardware_velocity(0.0, 0.0, vyaw_search)
                return

            self.status.active_command = "🔍 Buscando tu ropa..." if self._target_clothing is not None else "🔍 En espera de persona..."
            self.robot.telemetry.current_action = "idle"
            self.robot.telemetry.is_moving = False
            if self.robot.telemetry.mode in ("webrtc", "dds") and self.robot.telemetry.connected:
                if self.status.mode == "follow_me":
                    await self.robot._send_hardware_velocity(0.0, 0.0, 0.0)
            return

        err_x = self.status.error_x
        err_y = self.status.error_y
        d_err_x = (err_x - self._prev_err_x) / dt_ctrl
        self._prev_err_x = err_x
        self._prev_err_time = now
        size = self.status.target_size_ratio
        d_size = (size - self._prev_size) / dt_ctrl if self._prev_size > 0.0 else 0.0
        self._prev_size = size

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
                    1007, parameter={"x": 0.0, "y": self._cur_pitch, "z": self._cur_yaw}
                )
            return

        if self.status.mode == "follow_me":
            vyaw = 0.0
            vx = 0.0
            vy = 0.0
            cmd_parts: List[str] = []

            # Fusión Visual + IMU para detección de escaleras (subida: pitch IMU < -0.10 rad o >=4 peldaños visuales)
            imu_pitch = float(self.robot.telemetry.imu_rpy[1]) if len(self.robot.telemetry.imu_rpy) >= 2 else 0.0
            stairs_now = self._stairs_detected_visual or (imu_pitch < -0.10)
            if stairs_now:
                self._last_stairs_time = now
                if not self._stairs_active:
                    self._stairs_active = True
                    if self.robot.telemetry.mode == "webrtc" and hasattr(self.robot, "_publish_sport_command"):
                        await self.robot._publish_sport_command(1011, parameter={"d": 3})  # Gait Escaleras
                        await self.robot._publish_sport_command(1013, parameter={"data": 0.115})  # +11.5 cm altura
            elif self._stairs_active and (now - self._last_stairs_time) > 2.5:
                self._stairs_active = False
                if self.robot.telemetry.mode == "webrtc" and hasattr(self.robot, "_publish_sport_command"):
                    await self.robot._publish_sport_command(1011, parameter={"d": 1})  # Trote normal
                    await self.robot._publish_sport_command(1013, parameter={"data": 0.085})  # +8.5 cm altura

            # Anticipación predictiva de movimiento (Feedforward 0.28s) + giro rápido (hasta 1.35 rad/s)
            pred_err_x = max(-1.2, min(1.2, err_x + self._person_vx_norm * 0.28 * 2.0))
            if abs(pred_err_x) > 0.06:
                pd_yaw = -(pred_err_x * 1.45 + d_err_x * 0.22)
                vyaw = round(max(-1.35, min(1.35, pd_yaw)), 2)
                antic_tag = " ⚡Anticip." if abs(self._person_vx_norm) > 0.15 else ""
                cmd_parts.append(("Giro Izq ↩️" if vyaw > 0 else "Giro Der ↪️") + antic_tag)
            else:
                cmd_parts.append("Centrado 🎯")

            if self._stairs_active:
                cmd_parts.append("🪜 ESCALERAS (+11.5cm)")

            if blocking_obj is not None and size < 0.85:
                obj_cx = float(blocking_obj.get("_cx_norm", 0.5))
                obj_area = float(blocking_obj.get("_area_norm", 0.1))
                obj_lbl = str(blocking_obj.get("label", "objeto"))
                dodge_left = obj_cx >= 0.50
                vy = 0.32 if dodge_left else -0.32
                vyaw = round(max(-0.75, min(0.75, vyaw + (0.28 if dodge_left else -0.28))), 2)
                vx = 0.0 if obj_area > 0.24 else 0.16
                dir_txt = "Izquierda ⬅️" if dodge_left else "Derecha ➡️"
                cmd_parts.append(f"🛡️ Esquivando {obj_lbl} -> {dir_txt}")
            elif size < 0.72:
                turn_slowdown = max(0.48, 1.0 - abs(err_x) * 0.50)
                raw_vx = 0.36 + (0.72 - size) * 0.95
                # Empuje adaptativo: si la persona se aleja rápido (d_size < 0), acelera proporcionalmente hasta ~0.95 m/s
                recede_boost = max(0.0, min(0.32, (-d_size) * 1.15)) if d_size < -0.02 else 0.0
                target_vx = min(0.95, (raw_vx + recede_boost) * turn_slowdown)
                vx = round(0.72 * target_vx + 0.28 * self._prev_vx, 2)
                self._prev_vx = vx
                boost_tag = " ⚡" if recede_boost > 0.08 else ""
                cmd_parts.append(f"Siguiendo{boost_tag} ⬆️ ({vx}m/s)")
            elif size > 0.88:
                vx = -0.24
                self._prev_vx = vx
                cmd_parts.append("Retrocediendo ⬇️")
            else:
                vx = 0.0
                self._prev_vx = 0.0
                cmd_parts.append("Distancia OK ✅")

            self.status.active_command = " · ".join(cmd_parts)
            self.robot.telemetry.led_color = "yellow" if blocking_obj is not None else "green"
            self.robot.telemetry.imu_rpy = [0.0, 0.0, round(vyaw * 0.35, 3)]

            if blocking_obj is not None or abs(vy) > 0.05:
                self.robot.telemetry.current_action = "walk_forward"
                self.robot.telemetry.is_moving = True
            elif vx > 0.02:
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

            if self.robot.telemetry.mode in ("webrtc", "dds") and self.robot.telemetry.connected:
                await self.robot._send_hardware_velocity(vx, vy, vyaw)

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
    # RENDERIZADO DE HUD TÁCTICO MULTICAPA
    # ==========================================================================

    def _render_hud_and_encode_sync(
        self,
        frame: np.ndarray,
        persons: List[Dict[str, Any]],
        primary: Optional[Dict[str, Any]],
        other_objects: List[Dict[str, Any]],
        matched_object: Optional[Dict[str, Any]] = None,
    ) -> bytes:
        canvas = frame.copy()
        h, w = canvas.shape[:2]
        cx_mid, cy_mid = w // 2, h // 2

        # Borde rojo de alerta si estamos en Patrulla OT y hay un intruso
        is_ot_alert = self.status.mode == "patrol_ot" and len(persons) > 0
        if is_ot_alert:
            cv2.rectangle(canvas, (2, 2), (w - 3, h - 3), (0, 0, 255), 4)

        cv2.line(canvas, (cx_mid - 18, cy_mid), (cx_mid + 18, cy_mid), (255, 240, 0), 1)
        cv2.line(canvas, (cx_mid, cy_mid - 18), (cx_mid, cy_mid + 18), (255, 240, 0), 1)
        cv2.circle(canvas, (cx_mid, cy_mid), 30, (110, 110, 55), 1)

        # Objetos COCO (resaltando el objeto buscado si estamos en `find_object`)
        for obj in other_objects:
            ox, oy, ow, oh = obj["bbox"]
            pct = int(obj["score"] * 100)
            is_searched = matched_object is not None and obj is matched_object
            if is_searched:
                cv2.rectangle(canvas, (ox, oy), (ox + ow, oy + oh), (255, 80, 255), 3)
                tx, ty = ox + ow // 2, oy + oh // 2
                cv2.line(canvas, (cx_mid, cy_mid), (tx, ty), (255, 80, 255), 2)
                cv2.circle(canvas, (tx, ty), 6, (0, 255, 120), -1)
                cv2.putText(
                    canvas,
                    f"OBJETIVO: {obj['label'].upper()} ({pct}%)",
                    (ox, max(44, oy - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (255, 110, 255),
                    2,
                )
            else:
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

        # Personas detectadas
        for p in persons:
            bx, by, bw, bh = p["bbox"]
            is_locked = primary is not None and p is primary
            if is_ot_alert:
                color = (0, 40, 255)
                thick = 3
            else:
                color = (0, 255, 130) if is_locked else (0, 190, 255)
                thick = 2 if is_locked else 1
            cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), color, thick)

            face_info = p.get("face")
            if face_info is not None:
                fx, fy, fw, fh = face_info["bbox"]
                cv2.rectangle(canvas, (fx, fy), (fx + fw, fy + fh), (255, 240, 0), 1)
                for lx, ly in face_info.get("landmarks", []):
                    cv2.circle(canvas, (lx, ly), 2, (255, 240, 0), -1)

            if is_ot_alert:
                cv2.putText(
                    canvas,
                    "ALERTA OT: PERSONA EN ZONA RESTRINGIDA",
                    (max(10, bx), max(44, by - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (40, 60, 255),
                    2,
                )
            elif is_locked:
                tx = int(self._smooth_cx * w)
                ty = int(self._smooth_cy * h)
                cv2.line(canvas, (cx_mid, cy_mid), (tx, ty), (0, 240, 255), 2)
                cv2.circle(canvas, (tx, ty), 5, (0, 60, 255), -1)
                reid_pct = int(p.get("reid_score", 1.0) * 100)
                mode_tag = "CUERPO+CARA" if face_info is not None and not p.get("face_only") else (
                    "SOLO CARA" if p.get("face_only") else "CUERPO/ESPALDA"
                )
                # Muestra visual del color de ropa fijado en la esquina superior izquierda de la caja
                sw_x1, sw_y1 = max(2, bx + 4), max(34, by + 4)
                cv2.rectangle(canvas, (sw_x1, sw_y1), (sw_x1 + 14, sw_y1 + 14), self._target_swatch_bgr, -1)
                cv2.rectangle(canvas, (sw_x1, sw_y1), (sw_x1 + 14, sw_y1 + 14), (255, 255, 255), 1)
                tag = f"FIJADO · ROPA {reid_pct}% ({mode_tag}) [{self.status.distance_label}]"
                cv2.putText(canvas, tag, (bx, max(44, by - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 255, 130), 2)

                # Esqueleto de gestos si está activo
                if self.status.gestures_enabled and self._latest_pose_kps is not None:
                    kps = self._latest_pose_kps
                    for idx_a, idx_b in POSE_ARM_CONNECTIONS:
                        if float(kps[idx_a, 2]) > 0.35 and float(kps[idx_b, 2]) > 0.35:
                            pt_a = (int(kps[idx_a, 0]), int(kps[idx_a, 1]))
                            pt_b = (int(kps[idx_b, 0]), int(kps[idx_b, 1]))
                            cv2.line(canvas, pt_a, pt_b, (255, 120, 255), 2)
                    for kp_idx in (0, 5, 6, 7, 8, 9, 10):
                        if float(kps[kp_idx, 2]) > 0.35:
                            cv2.circle(canvas, (int(kps[kp_idx, 0]), int(kps[kp_idx, 1])), 4, (0, 255, 255), -1)
            else:
                cand_pct = int(p.get("reid_score", 0.0) * 100)
                other_lbl = f"OTRA PERSONA (ROPA {cand_pct}%)" if self._target_clothing is not None else f"Persona ({int(p['score']*100)}%)"
                cv2.putText(
                    canvas,
                    other_lbl,
                    (bx, max(44, by - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (0, 175, 255),
                    1,
                )

        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (w, 30), (10, 14, 24), -1)
        cv2.rectangle(overlay, (0, h - 30), (w, h), (10, 14, 24), -1)
        cv2.addWeighted(overlay, 0.75, canvas, 0.25, 0, canvas)

        ts_now = datetime.datetime.now().strftime("%H:%M:%S")
        top_text = (
            f"{ts_now} | MODO: {self.status.mode.upper()} | "
            f"PERS: {len(persons)} | OBJ: {len(other_objects)} | {self.status.fps:.0f} FPS"
        )
        cv2.putText(canvas, top_text, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 240, 0), 1)
        cv2.putText(
            canvas,
            f"CMD: {self.status.active_command}",
            (10, h - 9),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (80, 110, 255) if is_ot_alert else (120, 255, 180),
            1,
        )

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
            "SIMULADOR CAMARA OT (CONECTA WEBCAM O GO2 WEBRTC)",
            (82, 180),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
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
