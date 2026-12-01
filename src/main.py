"""
Servidor Principal FastAPI + Orquestador Asíncrono en Tiempo Real para Unitree Go2.
Coordina:
- Conexión WebRTC o Simulador Mock del robot (`robot_controller`).
- Reconocimiento de voz local Faster-Whisper y síntesis Edge-TTS (`audio_engine`).
- Toma de decisiones e intenciones con Google Gemini Structured Outputs (`brain`).
- WebSockets en tiempo real para el panel de control web y endpoints REST de emergencia/control.
"""

import asyncio
import logging
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import uvicorn
from fastapi import FastAPI, File, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.a2w_controller import (
    A2WRobotController,
    MockA2WController,
    create_a2w_controller,
)
from src.audio_engine import AudioEngine
from src.brain import PERSONALITIES, RobotBrain, RobotDecision
from src.config import get_settings
from src.network_utils import ensure_self_signed_cert, get_local_lan_ips
from src.robot_controller import (
    ACTION_LABELS_ES,
    HIGH_ENERGY_JUMP_ACTIONS,
    VALID_ACTIONS,
    BaseRobotController,
    MockRobotController,
    WebRTCRobotController,
    create_robot_controller,
)
from src.security_monitor import OTSecurityMonitor
from src.vision_engine import CameraSource, VisionEngine, VisionMode

# Configuración de logging con formato claro para consola de demo
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)-15s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("unitree.main")

settings = get_settings()
BASE_DIR = Path(__file__).resolve().parent.parent
WEB_DIR = BASE_DIR / "web"


class WebSocketManager:
    """Gestiona las conexiones WebSocket activas con el panel de control web."""

    def __init__(self) -> None:
        self.active_connections: Set[WebSocket] = set()

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self.active_connections.add(websocket)
        logger.info("💻 Cliente UI conectado por WebSocket (Total: %d)", len(self.active_connections))

    def disconnect(self, websocket: WebSocket) -> None:
        self.active_connections.discard(websocket)
        logger.info("💻 Cliente UI desconectado (Total: %d)", len(self.active_connections))

    def get_connected_ips(self) -> List[str]:
        ips: List[str] = []
        for ws in list(self.active_connections):
            client = getattr(ws, "client", None)
            host = getattr(client, "host", None) if client else None
            if host and host not in ips:
                ips.append(host)
        return ips

    async def broadcast(self, event_type: str, payload: Dict[str, Any]) -> None:
        if not self.active_connections:
            return
        message = {"type": event_type, "data": payload, "timestamp": time.time()}
        stale: List[WebSocket] = []
        for ws in list(self.active_connections):
            try:
                await ws.send_json(message)
            except Exception:
                stale.append(ws)
        for ws in stale:
            self.active_connections.discard(ws)


ws_manager = WebSocketManager()
active_platform: str = settings.active_platform if settings.active_platform in ("go2", "a2w") else "go2"
controllers: Dict[str, BaseRobotController] = {
    "go2": create_robot_controller(settings),
    "a2w": create_a2w_controller(settings),
}
robot: BaseRobotController = controllers[active_platform]
audio: AudioEngine = AudioEngine(settings)
brain: RobotBrain = RobotBrain(settings)
vision: VisionEngine = VisionEngine(robot)
security: OTSecurityMonitor = OTSecurityMonitor(initial_pin=settings.operator_pin)
_current_action_task: Optional[asyncio.Task] = None
_mode_switch_lock = asyncio.Lock()


def get_telemetry_payload() -> Dict[str, Any]:
    data = robot.get_telemetry().to_dict()
    data["active_platform"] = active_platform
    return data


def get_security_state() -> Dict[str, Any]:
    tel = robot.get_telemetry()
    aes_ok = (
        bool(settings.a2w_aes_key.strip() or settings.unitree_aes_key.strip())
        if active_platform == "a2w"
        else bool(settings.unitree_aes_key.strip())
    )
    return security.get_security_snapshot(
        robot_mode=tel.mode,
        robot_connected=tel.connected,
        aes_configured=aes_ok,
        active_ws_ips=ws_manager.get_connected_ips(),
    )


async def select_robot_platform(target_platform: str, client_ip: str = "local") -> Dict[str, Any]:
    """
    Conmuta de forma 100% aislada entre el Unitree Go2 (`go2`) y el Unitree A2-W (`a2w`)
    sin sobrescribir ni mezclar las sesiones, IPs ni credenciales del otro robot.
    """
    global active_platform, robot
    clean_plat = target_platform.strip().lower()
    if clean_plat not in ("go2", "a2w"):
        raise HTTPException(status_code=400, detail="Plataforma debe ser 'go2' o 'a2w'.")

    async with _mode_switch_lock:
        if active_platform == clean_plat and robot.get_telemetry().connected:
            return {
                "status": "already_active",
                "active_platform": active_platform,
                "telemetry": get_telemetry_payload(),
            }

        plat_label = "Unitree A2-W (Ruedas)" if clean_plat == "a2w" else "Unitree Go2"
        logger.info("🔀 Cambiando plataforma robótica activa -> %s", plat_label)

        was_vision_mode = vision.status.mode if vision.status.enabled else "off"
        if vision.status.enabled:
            await vision.stop()

        # Desconectar limpiamente el robot saliente sin alterar su configuración guardada
        await robot.disconnect()

        active_platform = clean_plat
        target_ctrl = controllers[clean_plat]
        target_ctrl.register_touch_callback(on_physical_touch_detected)
        ok = await target_ctrl.connect()

        if not ok:
            logger.warning(
                "⚠️ %s no alcanzable en la red actual. Activando su simulador MOCK aislado.",
                plat_label,
            )
            fallback_ctrl: BaseRobotController = (
                MockA2WController(settings) if clean_plat == "a2w" else MockRobotController(settings)
            )
            fallback_ctrl.register_touch_callback(on_physical_touch_detected)
            await fallback_ctrl.connect()
            controllers[clean_plat] = fallback_ctrl
            target_ctrl = fallback_ctrl
            msg = (
                f"Plataforma cambiada a {plat_label} en modo MOCK "
                f"(conéctate a la Wi-Fi {'A2_11900' if clean_plat == 'a2w' else 'del Go2'} y pulsa MODO: MOCK ⇄ para enlace real)."
            )
        else:
            msg = f"Plataforma activa conectada: {plat_label} (modo {target_ctrl.get_telemetry().mode.upper()})."

        robot = target_ctrl
        vision.robot = robot
        if was_vision_mode != "off":
            await vision.set_mode(was_vision_mode)

        security.record_event(
            client_ip,
            "PLATFORM_SWAP",
            f"SELECT_{clean_plat.upper()}",
            "ALLOWED",
            msg,
        )
        await ws_manager.broadcast("telemetry", get_telemetry_payload())
        await ws_manager.broadcast("security_status", get_security_state())
        return {
            "status": "ok",
            "active_platform": active_platform,
            "mode": robot.get_telemetry().mode,
            "message": msg,
            "telemetry": get_telemetry_payload(),
        }


async def hot_swap_robot_mode(target_mode: str, client_ip: str = "local") -> Dict[str, Any]:
    """
    Conmuta en caliente entre `mock` y `webrtc` (o `dds` en A2-W) únicamente sobre la plataforma
    actualmente seleccionada (`go2` o `a2w`), dejando la otra plataforma intacta.
    """
    global robot
    clean_mode = target_mode.strip().lower()
    allowed_modes = ("mock", "webrtc", "dds") if active_platform == "a2w" else ("mock", "webrtc")
    if clean_mode not in allowed_modes:
        raise HTTPException(status_code=400, detail=f"Modo debe ser uno de {allowed_modes}.")

    async with _mode_switch_lock:
        if robot.get_telemetry().mode == clean_mode and robot.get_telemetry().connected:
            return {
                "status": "already_active",
                "active_platform": active_platform,
                "mode": clean_mode,
                "telemetry": get_telemetry_payload(),
            }

        plat_name = "Unitree A2-W" if active_platform == "a2w" else "Unitree Go2"
        logger.info("🔄 [%s] Conmutando en caliente hacia modo: %s", plat_name, clean_mode.upper())
        was_vision_mode = vision.status.mode if vision.status.enabled else "off"
        if vision.status.enabled:
            await vision.stop()

        await robot.disconnect()

        if active_platform == "a2w":
            new_controller: BaseRobotController = (
                MockA2WController(settings)
                if clean_mode == "mock"
                else A2WRobotController(settings, transport_mode=clean_mode)
            )
        else:
            new_controller = (
                WebRTCRobotController(settings) if clean_mode == "webrtc" else MockRobotController(settings)
            )

        new_controller.register_touch_callback(on_physical_touch_detected)
        new_controller.register_audio_frame_callback(on_robot_mic_frame)
        ok = await new_controller.connect()

        if not ok and clean_mode != "mock":
            logger.warning("⚠️ %s no alcanzable por %s. Volviendo a modo MOCK seguro.", plat_name, clean_mode.upper())
            fallback: BaseRobotController = (
                MockA2WController(settings) if active_platform == "a2w" else MockRobotController(settings)
            )
            fallback.register_touch_callback(on_physical_touch_detected)
            await fallback.connect()
            controllers[active_platform] = fallback
            robot = fallback
            vision.robot = robot
            security.record_event(
                client_ip,
                "MODE_SWAP",
                f"{active_platform.upper()}_{clean_mode.upper()}_FALLBACK",
                "ALERT",
                f"{plat_name} fuera de alcance -> retorno seguro a MOCK",
            )
            await ws_manager.broadcast("telemetry", get_telemetry_payload())
            await ws_manager.broadcast("security_status", get_security_state())
            hint = (
                "Conecta el PC a la Wi-Fi 'A2_11900' (cierra antes la app del móvil) o por cable Ethernet."
                if active_platform == "a2w"
                else "Verifica que el Unitree Go2 esté encendido en la misma Wi-Fi."
            )
            return {
                "status": "fallback_mock",
                "active_platform": active_platform,
                "mode": "mock",
                "message": f"No se detectó el {plat_name} en red ({clean_mode.upper()}). {hint} Se mantiene el Simulador MOCK.",
                "telemetry": get_telemetry_payload(),
            }

        controllers[active_platform] = new_controller
        robot = new_controller
        vision.robot = robot
        if was_vision_mode != "off":
            await vision.set_mode(was_vision_mode)

        security.record_event(
            client_ip,
            "MODE_SWAP",
            f"{active_platform.upper()}_SWITCH_TO_{clean_mode.upper()}",
            "ALLOWED",
            f"[{plat_name}] Controlador activo cambiado a {clean_mode.upper()}",
        )
        await ws_manager.broadcast("telemetry", get_telemetry_payload())
        await ws_manager.broadcast("security_status", get_security_state())
        return {
            "status": "ok",
            "active_platform": active_platform,
            "mode": clean_mode,
            "message": f"[{plat_name}] Modo cambiado correctamente a {clean_mode.upper()}.",
            "telemetry": get_telemetry_payload(),
        }


# ==============================================================================
# FLUJO DE ORQUESTACIÓN VOZ -> CEREBRO -> VOZ + MOVIMIENTO SINCRONIZADO
# ==============================================================================


async def execute_decision_synchronized(
    decision: RobotDecision,
    user_text: str = "",
    source: str = "voice",
) -> Dict[str, Any]:
    """
    Ejecuta en paralelo y de forma sincronizada:
    1. La síntesis y reproducción de voz neuronal (`edge-tts`).
    2. La secuencia ordenada de movimientos físicos en el Unitree Go2 (`SportClient` / `Mock`).
    """
    global _current_action_task

    persona = PERSONALITIES.get(brain.personality_id, PERSONALITIES["mascota_juguetona"])
    voice_id = persona.get("voice", settings.tts_voice)

    # -1. Si el usuario pidió por voz cambiar entre Go2 y A2-W, conmutar de forma aislada
    if getattr(decision, "switch_platform", None) in ("go2", "a2w"):
        res_plat = await select_robot_platform(decision.switch_platform, client_ip="voice")  # type: ignore[arg-type]
        await ws_manager.broadcast("platform_switched", res_plat)

    # 0. Si la decisión incluye cambio de modo, búsqueda de objeto o bloqueo Re-ID, aplicarlo
    if decision.vision_mode == "find_object" and decision.search_object:
        await vision.start_object_search(decision.search_object)
    elif decision.vision_mode is not None:
        await vision.set_mode(decision.vision_mode)
    if decision.vision_action == "relock":
        vision.lock_new_target(cycle_next=False)
    elif decision.vision_action == "cycle_target":
        if not vision.status.enabled:
            await vision.set_mode("watch_me")
        vision.lock_new_target(cycle_next=True)
    if decision.vision_mode is not None or decision.vision_action is not None:
        await ws_manager.broadcast("vision_status", vision.status.to_dict())

    # 1. Sintetizar audio neuronal (y lanzar reproducción local + altavoz integrado del Go2)
    tts_result = await audio.synthesize_and_speak(
        text=decision.speech,
        voice=voice_id,
        play_locally=True,
    )
    if tts_result.get("audio_bytes") and robot.telemetry.mode == "webrtc":
        audio._robot_mute_until = time.monotonic() + float(tts_result.get("duration_est", 2.0)) + 0.8
        asyncio.create_task(
            robot.speak_on_robot(
                tts_result["audio_bytes"],
                tts_result.get("mime_type", "audio/mpeg"),
            )
        )

    # 2. Emitir respuesta completa a la UI web (texto, acciones, emoción y audio en Base64)
    response_payload = {
        "user_text": user_text,
        "speech": decision.speech,
        "actions": decision.actions,
        "action_labels": [ACTION_LABELS_ES.get(a, a) for a in decision.actions],
        "emotion": decision.emotion,
        "personality_id": brain.personality_id,
        "personality_name": persona["name"],
        "audio_base64": tts_result.get("audio_base64", ""),
        "audio_mime": tts_result.get("mime_type", "audio/mpeg"),
        "source": source,
    }
    await ws_manager.broadcast("assistant_response", response_payload)

    # 3. Callbacks de progreso de cada acción física para actualizar la UI en vivo
    async def _on_action_start(action_name: str) -> None:
        await ws_manager.broadcast(
            "action_progress",
            {
                "action": action_name,
                "label": ACTION_LABELS_ES.get(action_name, action_name),
                "status": "started",
            },
        )

    async def _on_action_end(result: Dict[str, Any]) -> None:
        await ws_manager.broadcast("action_progress", result)

    # 4. Lanzar la secuencia de movimientos en segundo plano para no bloquear el servidor
    if _current_action_task and not _current_action_task.done():
        # Esperamos o encadenamos de forma segura mediante el lock interno del controlador
        pass

    _current_action_task = asyncio.create_task(
        robot.execute_action_sequence(
            decision.actions,
            on_action_start=_on_action_start,
            on_action_end=_on_action_end,
        )
    )
    return response_payload


async def handle_transcribed_command(text: str, source: str = "voice") -> Dict[str, Any]:
    """Procesa un comando transcrito por Whisper o enviado por texto."""
    clean = text.strip()
    if not clean:
        await ws_manager.broadcast(
            "stt_status",
            {"state": "idle", "message": "No se detectó voz clara."},
        )
        return {"status": "empty_transcription"}

    await ws_manager.broadcast("transcription", {"text": clean, "source": source})
    await ws_manager.broadcast("stt_status", {"state": "thinking", "message": "IA Local procesando..."})

    telemetry = robot.get_telemetry()
    # Si pregunta "¿qué ves?" y la cámara estaba apagada, encenderla un instante antes para capturar la escena real
    norm_check = clean.lower()
    if not vision.status.enabled and any(
        q in norm_check for q in ("qué ves", "que ves", "personas ves", "objetos ves", "tienes delante", "describe")
    ):
        await vision.set_mode("watch_me")
        await asyncio.sleep(0.35)

    vision_desc = vision.describe_scene_es() if vision.status.enabled else ""
    decision = await brain.process_user_input(
        user_text=clean,
        battery_level=telemetry.battery_level,
        posture=telemetry.posture,
        vision_description=vision_desc,
    )

    await ws_manager.broadcast("stt_status", {"state": "idle", "message": "Listo"})
    return await execute_decision_synchronized(decision, user_text=clean, source=source)


async def on_physical_touch_detected(delta_accel: float) -> None:
    """
    Callback disparado automáticamente cuando el acelerómetro (IMU) del Unitree Go2
    detecta un toque o palmada en el lomo del robot.
    """
    logger.info("🖐️ Reaccionando a toque físico en el lomo (Delta IMU=%.2f m/s²)", delta_accel)
    decision = brain.get_touch_reaction()
    await ws_manager.broadcast(
        "imu_touch_event",
        {
            "delta_accel": round(delta_accel, 2),
            "speech": decision.speech,
            "actions": decision.actions,
        },
    )
    await execute_decision_synchronized(
        decision,
        user_text=f"[Toque físico detectado en el lomo · IMU Δ={delta_accel:.1f} m/s²]",
        source="imu_touch",
    )


async def on_audio_level(level: float, source: str) -> None:
    """Envía el nivel de onda de audio en tiempo real al visualizador del panel web."""
    await ws_manager.broadcast("audio_level", {"level": level, "source": source})


async def on_robot_mic_frame(frame: Any) -> None:
    """Escucha continua del micrófono integrado del Go2 con palabra de activación 'Byte' y LED morado."""
    async def _on_wake() -> None:
        await robot.set_head_led("purple", duration=8)
        await ws_manager.broadcast(
            "stt_status",
            {"state": "listening_vad", "message": "✨ ¡'Byte' detectado! Escuchando tu orden..."},
        )

    async def _on_cmd(cmd_text: str) -> None:
        await handle_transcribed_command(cmd_text, source="robot_mic")
        await robot.set_head_led("cyan", duration=4)

    async def _on_timeout() -> None:
        await robot.set_head_led("cyan", duration=4)
        await ws_manager.broadcast("stt_status", {"state": "idle", "message": "Listo"})

    await audio.process_robot_audio_frame(
        frame,
        on_wake_word=_on_wake,
        on_command=_on_cmd,
        on_listen_timeout=_on_timeout,
    )


async def on_vision_status(status_dict: Dict[str, Any]) -> None:
    """Emite el estado de detección de caras, objetos y patrulla OT a la UI."""
    await ws_manager.broadcast("vision_status", status_dict)


async def on_vision_autonomous_event(event_name: str, payload: Dict[str, Any]) -> None:
    """
    Gestiona eventos autónomos disparados por VisionEngine:
    - `object_found` / `object_not_found` (Búsqueda autónoma de objetos)
    - `ot_intruder` / `ot_obstacle` (Alertas de Patrulla e Inspección OT con foto de evidencia)
    """
    incident = payload.get("incident")
    if incident:
        await ws_manager.broadcast("ot_incident", incident)

    persona = PERSONALITIES.get(brain.personality_id, PERSONALITIES["mascota_juguetona"])
    voice_id = persona.get("voice", settings.tts_voice)
    speech_text = ""

    if event_name == "object_found":
        obj_name = payload.get("object_name", "objeto")
        speech_text = f"¡Objetivo localizado! Aquí delante tienes tu {obj_name}."
    elif event_name == "object_not_found":
        obj_name = payload.get("object_name", "objeto")
        speech_text = f"He escaneado todo el alrededor, pero no he encontrado ningún {obj_name}."
    elif event_name == "ot_intruder":
        cnt = payload.get("persons_count", 1)
        speech_text = (
            f"¡Alerta de seguridad OT! Detectada presencia humana en zona restringida ({cnt} sujeto). "
            "Evidencia fotográfica guardada en el registro."
        )
    elif event_name == "ot_obstacle":
        objs = payload.get("object_names", "obstáculo")
        speech_text = f"¡Aviso de inspección OT! Obstáculo detectado en el pasillo: {objs}. Captura registrada."
    elif event_name == "gesture_detected":
        g_act = str(payload.get("action", "none"))
        speech_text = str(payload.get("speech", ""))
        if g_act == "follow_me":
            await vision.set_mode("follow_me")
            await ws_manager.broadcast("vision_status", vision.status.to_dict())
        elif g_act == "sit":
            if vision.status.mode == "follow_me":
                await vision.set_mode("camera_only")
                await ws_manager.broadcast("vision_status", vision.status.to_dict())
            asyncio.create_task(robot.execute_action("sit"))
        elif g_act in VALID_ACTIONS and g_act != "none":
            asyncio.create_task(robot.execute_action(g_act))

    if speech_text:
        tts_res = await audio.synthesize_and_speak(speech_text, voice=voice_id, play_locally=True)
        await ws_manager.broadcast(
            "assistant_response",
            {
                "user_text": f"[Evento Autónomo Visión: {event_name}]",
                "speech": speech_text,
                "actions": ["nod_yes"] if event_name == "object_found" else ["none"],
                "action_labels": ["Confirmación visual"],
                "emotion": "happy" if event_name == "object_found" else "alert",
                "personality_id": brain.personality_id,
                "personality_name": persona["name"],
                "audio_base64": tts_res.get("audio_base64", ""),
                "audio_mime": tts_res.get("mime_type", "audio/mpeg"),
                "source": "vision_event",
            },
        )


async def telemetry_broadcast_loop() -> None:
    """Emite periódicamente el estado de telemetría del robot y ciberseguridad a los clientes WebSocket."""
    tick = 0
    try:
        while True:
            await asyncio.sleep(0.5)
            tick += 1
            await ws_manager.broadcast("telemetry", get_telemetry_payload())
            if tick % 2 == 0:
                await ws_manager.broadcast("security_status", get_security_state())
    except asyncio.CancelledError:
        pass


# ==============================================================================
# CICLO DE VIDA FASTAPI
# ==============================================================================


_lifespan_ref_count = 0
_telemetry_task: Optional[asyncio.Task] = None
_lifespan_lock = asyncio.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Inicializa el robot, el motor de audio y la telemetría una única vez,
    incluso cuando se levantan simultáneamente los servidores HTTP (8000) y HTTPS (8443).
    """
    global _lifespan_ref_count, _telemetry_task
    async with _lifespan_lock:
        _lifespan_ref_count += 1
        if _lifespan_ref_count == 1:
            logger.info("🚀 Iniciando servidor Unitree Go2 Voice Assistant...")
            audio.set_level_callback(on_audio_level)
            vision.set_status_callback(on_vision_status)
            vision.set_event_callback(on_vision_autonomous_event)
            await audio.initialize()

            robot.register_touch_callback(on_physical_touch_detected)
            robot.register_audio_frame_callback(on_robot_mic_frame)
            # Conectar al robot en segundo plano para que HTTP:8000 y HTTPS:8443 abran al instante
            asyncio.create_task(robot.connect())

            # Si el usuario puso otra cuenta distinta en A2W_EMAIL/A2W_PASSWORD y aún tenemos internet,
            # pre-descargar A2W_AES_KEY en segundo plano sin tocar jamás UNITREE_*
            a2w_ctrl = controllers.get("a2w")
            if isinstance(a2w_ctrl, A2WRobotController) and not settings.a2w_aes_key and settings.a2w_email:
                asyncio.create_task(asyncio.to_thread(a2w_ctrl.prefetch_cloud_key))

            # Precalentar Faster-Whisper en segundo plano sin bloquear el arranque del servidor web
            asyncio.create_task(audio.warmup_whisper())
            _telemetry_task = asyncio.create_task(telemetry_broadcast_loop())

    try:
        yield
    finally:
        async with _lifespan_lock:
            _lifespan_ref_count -= 1
            if _lifespan_ref_count == 0:
                logger.info("🛑 Apagando servidor Unitree Go2 Voice Assistant...")
                if _telemetry_task:
                    _telemetry_task.cancel()
                await vision.stop()
                await audio.stop_speaking()
                await robot.disconnect()


app = FastAPI(
    title="Unitree Go2 AI Voice Assistant",
    description="Control por voz en tiempo real en español para el robot cuadrúpedo Unitree Go2",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==============================================================================
# ESQUEMAS DE PETICIONES REST
# ==============================================================================


class TextCommandRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Comando en lenguaje natural en español.")


class ManualActionRequest(BaseModel):
    action: str = Field(..., description="Nombre de la acción del catálogo cerrado.")
    speak_feedback: bool = Field(default=True, description="Si el robot debe comentar el truco.")


class PersonalityRequest(BaseModel):
    personality_id: str = Field(..., description="ID de la personalidad a activar.")


class MockBatteryRequest(BaseModel):
    battery_level: int = Field(..., ge=1, le=100, description="Nivel de batería simulado (1-100).")


class VisionModeRequest(BaseModel):
    mode: VisionMode = Field(..., description="Modo de visión activa.")
    source: Optional[CameraSource] = Field(default=None, description="Fuente de cámara: 'auto', 'webcam', 'robot'.")
    target_object: Optional[str] = Field(default=None, description="Objeto COCO a buscar si mode='find_object'.")


class SwitchRobotModeRequest(BaseModel):
    mode: str = Field(..., description="'mock', 'webrtc' o 'dds'.")


class SelectPlatformRequest(BaseModel):
    platform: str = Field(..., description="'go2' o 'a2w'.")


class TeleopDriveRequest(BaseModel):
    vx: float = 0.0
    vy: float = 0.0
    vyaw: float = 0.0


class SecurityPinConfigRequest(BaseModel):
    enabled: bool
    pin: str = ""


class SecurityUnlockRequest(BaseModel):
    pin: str


# ==============================================================================
# ENDPOINTS REST
# ==============================================================================


@app.get("/api/state")
async def get_system_state() -> Dict[str, Any]:
    """Devuelve el estado completo del robot, personalidades, URLs móviles y catálogo de trucos."""
    lan_ips = get_local_lan_ips()
    primary_ip = lan_ips[0]
    return {
        "active_platform": active_platform,
        "telemetry": get_telemetry_payload(),
        "vision": vision.status.to_dict(),
        "security": get_security_state(),
        "ot_incidents": vision.get_incidents_list(),
        "personality_id": brain.personality_id,
        "personalities": brain.get_personalities(),
        "actions_catalog": [
            {"id": act, "label": ACTION_LABELS_ES.get(act, act)}
            for act in VALID_ACTIONS
            if act != "none"
        ],
        "history": brain.history[-10:],
        "min_safe_jump_battery": settings.min_safe_jump_battery,
        "mobile_access": {
            "primary_ip": primary_ip,
            "all_ips": lan_ips,
            "http_url": f"http://{primary_ip}:{settings.port}",
            "https_url": f"https://{primary_ip}:{settings.https_port}",
            "https_port": settings.https_port,
        },
    }


@app.post("/api/emergency-stop")
async def trigger_emergency_stop() -> Dict[str, Any]:
    """
    PARADA DE EMERGENCIA INMEDIATA:
    Cancela cualquier acrobacia o seguimiento por visión en curso, detiene la voz TTS y pone al robot en BalanceStand seguro.
    """
    global _current_action_task
    await vision.stop()
    await ws_manager.broadcast("vision_status", vision.status.to_dict())
    await audio.stop_speaking()
    res = await robot.emergency_stop()

    if _current_action_task and not _current_action_task.done():
        _current_action_task.cancel()

    await ws_manager.broadcast(
        "emergency_alert",
        {
            "message": "¡PARADA DE EMERGENCIA ACTIVADA! Robot detenido en postura segura (BalanceStand).",
            "telemetry": get_telemetry_payload(),
        },
    )
    return res


@app.post("/api/command")
async def send_text_command(req: TextCommandRequest) -> Dict[str, Any]:
    """Permite enviar un comando en español por texto como alternativa o respaldo al micrófono."""
    return await handle_transcribed_command(req.text, source="text")


@app.post("/api/action")
async def trigger_manual_action(req: ManualActionRequest) -> Dict[str, Any]:
    """Dispara manualmente una acrobacia o coreografía desde los botones rápidos del panel web."""
    action = req.action.strip().lower()
    if action not in VALID_ACTIONS:
        raise HTTPException(status_code=400, detail=f"Acción '{action}' no válida.")

    telemetry = robot.get_telemetry()
    label = ACTION_LABELS_ES.get(action, action)

    if action in HIGH_ENERGY_JUMP_ACTIONS and telemetry.battery_level < settings.min_safe_jump_battery:
        speech = (
            f"¡Salto bloqueado por seguridad! Mi batería está al {telemetry.battery_level}% "
            f"y necesito al menos un {settings.min_safe_jump_battery}% para saltar sin riesgo."
        )
        decision = RobotDecision(speech=speech, actions=["shake_no"], emotion="alert")
        return await execute_decision_synchronized(
            decision,
            user_text=f"[Truco manual bloqueado: {label}]",
            source="manual",
        )

    speech, emotion = brain._build_action_speech([action], telemetry.battery_level)  # type: ignore[list-item]
    if not req.speak_feedback:
        speech = ""
    decision = RobotDecision(
        speech=speech,
        actions=[action],  # type: ignore[list-item]
        emotion=emotion,
    )
    return await execute_decision_synchronized(
        decision,
        user_text=f"[Truco manual: {label}]",
        source="manual",
    )


@app.post("/api/personality")
async def change_personality(req: PersonalityRequest) -> Dict[str, Any]:
    """Cambia la personalidad activa del robot en caliente."""
    try:
        persona = brain.set_personality(req.personality_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    await ws_manager.broadcast(
        "personality_changed",
        {"personality_id": req.personality_id, "personality": persona},
    )
    return {"status": "ok", "personality_id": req.personality_id, "personality": persona}


@app.post("/api/simulate-touch")
async def trigger_simulated_touch() -> Dict[str, Any]:
    """Simula un toque brusco en el acelerómetro (IMU) para demostrar la reacción física en vivo."""
    await robot.simulate_touch(intensity=5.4)
    return {"status": "touch_simulated"}


@app.post("/api/mock/battery")
async def update_mock_battery(req: MockBatteryRequest) -> Dict[str, Any]:
    """Ajusta el nivel de batería en modo Mock para probar el bloqueo de saltos (<25%)."""
    if isinstance(robot, (MockRobotController, MockA2WController)):
        robot.set_mock_battery(req.battery_level)
    else:
        robot.telemetry.battery_level = req.battery_level
    await ws_manager.broadcast("telemetry", get_telemetry_payload())
    return {"status": "ok", "battery_level": robot.telemetry.battery_level}


@app.post("/api/vision/mode")
async def set_vision_mode_endpoint(req: VisionModeRequest) -> Dict[str, Any]:
    """Activa o cambia el modo de visión artificial."""
    status = await vision.set_mode(req.mode, source=req.source, target_object=req.target_object)
    await ws_manager.broadcast("vision_status", status.to_dict())
    return {"status": "ok", "vision": status.to_dict()}


@app.get("/api/ot/incidents")
async def list_ot_incidents() -> Dict[str, Any]:
    """Devuelve el historial de evidencias e incidencias capturadas en Patrulla OT."""
    return {"incidents": vision.get_incidents_list()}


@app.post("/api/ot/capture")
async def capture_manual_ot_incident() -> Dict[str, Any]:
    """Toma una fotografía manual con HUD y telemetría para el registro de inspección OT."""
    if not vision.status.enabled:
        await vision.set_mode("camera_only")
        await asyncio.sleep(0.35)
    rec = vision.capture_manual_inspection()
    if rec:
        await ws_manager.broadcast("ot_incident", rec)
        await ws_manager.broadcast("vision_status", vision.status.to_dict())
        return {"status": "ok", "incident": rec}
    raise HTTPException(status_code=503, detail="Aún no hay fotograma disponible en la cámara.")


@app.post("/api/ot/clear")
async def clear_ot_incidents_endpoint() -> Dict[str, Any]:
    """Limpia la galería en memoria de incidencias OT."""
    vision.clear_incidents()
    await ws_manager.broadcast("ot_incidents_cleared", {})
    await ws_manager.broadcast("vision_status", vision.status.to_dict())
    return {"status": "ok"}


@app.post("/api/robot/switch-mode")
async def switch_robot_mode_endpoint(req: SwitchRobotModeRequest, request: Request) -> Dict[str, Any]:
    """Conmuta en caliente entre MOCK y WEBRTC/DDS sobre la plataforma activa."""
    client_ip = request.client.host if request.client else "local"
    token = request.headers.get("x-operator-token", "")
    allowed, reason = security.authorize_command(client_ip, "REST", f"switch_mode:{req.mode}", token=token)
    if not allowed:
        await ws_manager.broadcast("security_status", get_security_state())
        raise HTTPException(status_code=403, detail=reason)
    return await hot_swap_robot_mode(req.mode, client_ip=client_ip)


@app.post("/api/robot/select-platform")
async def select_robot_platform_endpoint(req: SelectPlatformRequest, request: Request) -> Dict[str, Any]:
    """Conmuta de forma aislada entre Unitree Go2 ('go2') y Unitree A2-W ('a2w')."""
    client_ip = request.client.host if request.client else "local"
    token = request.headers.get("x-operator-token", "")
    allowed, reason = security.authorize_command(client_ip, "REST", f"select_platform:{req.platform}", token=token)
    if not allowed:
        await ws_manager.broadcast("security_status", get_security_state())
        raise HTTPException(status_code=403, detail=reason)
    return await select_robot_platform(req.platform, client_ip=client_ip)


@app.post("/api/teleop")
async def teleop_drive_endpoint(req: TeleopDriveRequest, request: Request) -> Dict[str, Any]:
    """Endpoint REST para conducción continua FPV con Deadman's Switch."""
    client_ip = request.client.host if request.client else "local"
    token = request.headers.get("x-operator-token", "")
    allowed, reason = security.authorize_command(
        client_ip, "REST_TELEOP", "teleop_drive", token=token, is_teleop_tick=True
    )
    if not allowed:
        raise HTTPException(status_code=403, detail=reason)
    t0 = time.perf_counter()
    res = await robot.teleop_drive(req.vx, req.vy, req.vyaw)
    security.record_rpc_latency((time.perf_counter() - t0) * 1000.0)
    return res


@app.post("/api/security/pin-config")
async def configure_security_pin_endpoint(req: SecurityPinConfigRequest, request: Request) -> Dict[str, Any]:
    """Activa o desactiva el candado Zero-Trust por PIN de Operador."""
    token = security.configure_pin_lock(enabled=req.enabled, new_pin=req.pin)
    await ws_manager.broadcast("security_status", get_security_state())
    return {"status": "ok", "pin_lock_enabled": security.pin_lock_enabled, "operator_token": token}


@app.post("/api/security/unlock")
async def unlock_operator_session_endpoint(req: SecurityUnlockRequest, request: Request) -> Dict[str, Any]:
    """Verifica el PIN de Operador y devuelve un token de sesión válido."""
    client_ip = request.client.host if request.client else "local"
    tok = security.verify_pin_and_issue_token(req.pin, client_ip=client_ip)
    await ws_manager.broadcast("security_status", get_security_state())
    if not tok:
        raise HTTPException(status_code=401, detail="PIN de Operador incorrecto.")
    return {"status": "ok", "operator_token": tok}


@app.get("/api/vision/stream")
async def stream_vision_mjpeg() -> StreamingResponse:
    """Stream de vídeo MJPEG en tiempo real con el HUD de detección de caras y seguimiento."""

    async def _frame_generator():
        while True:
            jpeg_bytes = vision.get_latest_jpeg()
            if jpeg_bytes:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpeg_bytes + b"\r\n"
                )
            await asyncio.sleep(0.06)

    return StreamingResponse(
        _frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.post("/api/audio/upload")
async def upload_voice_audio(file: UploadFile = File(...)) -> Dict[str, Any]:
    """
    Recibe un clip WAV grabado desde el micrófono del navegador web (Push-to-Talk),
    lo transcribe localmente con `faster-whisper` y ejecuta la respuesta en el robot.
    """
    await ws_manager.broadcast(
        "stt_status",
        {"state": "transcribing", "message": "Transcribiendo con Faster-Whisper..."},
    )
    wav_bytes = await file.read()
    text = await audio.transcribe_wav_bytes(wav_bytes)
    if not text:
        await ws_manager.broadcast(
            "stt_status",
            {"state": "idle", "message": "No se detectó voz en el audio."},
        )
        return {"status": "empty", "text": ""}

    return await handle_transcribed_command(text, source="voice")


@app.post("/api/audio/ptt/start")
async def start_server_mic_ptt() -> Dict[str, Any]:
    """Inicia la grabación Push-to-Talk directamente desde el micrófono físico del servidor."""
    res = await audio.start_ptt_recording()
    if res.get("status") == "recording_started":
        await ws_manager.broadcast(
            "stt_status",
            {"state": "listening_ptt", "message": "Escuchando micrófono local (suelta para enviar)..."},
        )
    return res


@app.post("/api/audio/ptt/stop")
async def stop_server_mic_ptt() -> Dict[str, Any]:
    """Detiene la grabación Push-to-Talk del micrófono del servidor y procesa el comando."""
    await ws_manager.broadcast(
        "stt_status",
        {"state": "transcribing", "message": "Transcribiendo con Faster-Whisper..."},
    )
    text = await audio.stop_ptt_and_transcribe()
    if not text:
        await ws_manager.broadcast(
            "stt_status",
            {"state": "idle", "message": "Grabación vacía o sin voz."},
        )
        return {"status": "empty", "text": ""}
    return await handle_transcribed_command(text, source="voice")


@app.post("/api/audio/vad-once")
async def trigger_vad_listen() -> Dict[str, Any]:
    """Activa la escucha automática por detección de actividad de voz (VAD) en el micrófono local."""
    await ws_manager.broadcast(
        "stt_status",
        {"state": "listening_vad", "message": "Escuchando con VAD automático (habla ahora)..."},
    )
    text = await audio.listen_once_vad(max_duration_sec=9.0)
    if not text:
        await ws_manager.broadcast(
            "stt_status",
            {"state": "idle", "message": "No se detectó voz durante la ventana VAD."},
        )
        return {"status": "empty", "text": ""}
    return await handle_transcribed_command(text, source="voice")


# ==============================================================================
# ENDPOINT WEBSOCKET EN TIEMPO REAL
# ==============================================================================


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    await ws_manager.connect(websocket)
    try:
        # Enviar estado inicial completo apenas conecta el navegador
        await websocket.send_json(
            {
                "type": "initial_state",
                "data": await get_system_state(),
                "timestamp": time.time(),
            }
        )

        client_ip = websocket.client.host if websocket.client else "ws_client"
        security.record_event(client_ip, "WS", "CLIENT_CONNECTED", "ALLOWED", "Sesión WebSocket establecida")
        await ws_manager.broadcast("security_status", get_security_state())

        while True:
            msg = await websocket.receive_json()
            msg_type = msg.get("type", "")
            payload = msg.get("data", {})
            op_token = str(msg.get("token", "") or payload.get("token", ""))

            if msg_type == "emergency_stop":
                security.authorize_command(client_ip, "WS", "emergency_stop")
                await trigger_emergency_stop()
                await ws_manager.broadcast("security_status", get_security_state())
                continue

            # Validar autorización OT (PIN Lock + Rate-Limiter anti-inyección)
            is_teleop = msg_type == "teleop_drive"
            allowed, reason = security.authorize_command(
                client_ip,
                "WS",
                msg_type,
                token=op_token,
                is_teleop_tick=is_teleop,
            )
            if not allowed:
                await websocket.send_json(
                    {"type": "security_blocked", "data": {"reason": reason, "command": msg_type}}
                )
                await ws_manager.broadcast("security_status", get_security_state())
                continue

            t_cmd = time.perf_counter()

            if msg_type == "teleop_drive":
                vx = float(payload.get("vx", 0.0))
                vy = float(payload.get("vy", 0.0))
                vyaw = float(payload.get("vyaw", 0.0))
                await robot.teleop_drive(vx, vy, vyaw)
                security.record_rpc_latency((time.perf_counter() - t_cmd) * 1000.0)
            elif msg_type == "switch_robot_mode":
                target_m = str(payload.get("mode", "mock"))
                res_swap = await hot_swap_robot_mode(target_m, client_ip=client_ip)
                await websocket.send_json({"type": "mode_switched", "data": res_swap})
            elif msg_type == "select_platform":
                target_p = str(payload.get("platform", "go2"))
                res_plat = await select_robot_platform(target_p, client_ip=client_ip)
                await websocket.send_json({"type": "platform_switched", "data": res_plat})
            elif msg_type == "text_command":
                text = str(payload.get("text", "")).strip()
                if text:
                    asyncio.create_task(handle_transcribed_command(text, source="text"))
            elif msg_type == "manual_action":
                act = str(payload.get("action", "")).strip()
                if act:
                    asyncio.create_task(
                        trigger_manual_action(ManualActionRequest(action=act, speak_feedback=True))
                    )
            elif msg_type == "set_personality":
                pid = str(payload.get("personality_id", "")).strip()
                if pid:
                    await change_personality(PersonalityRequest(personality_id=pid))
            elif msg_type == "ptt_start":
                await start_server_mic_ptt()
            elif msg_type == "ptt_stop":
                asyncio.create_task(stop_server_mic_ptt())
            elif msg_type == "vad_listen":
                asyncio.create_task(trigger_vad_listen())
            elif msg_type == "simulate_touch":
                asyncio.create_task(robot.simulate_touch(intensity=5.4))
            elif msg_type == "set_vision_mode":
                vmode = str(payload.get("mode", "off")).strip()
                vsrc = payload.get("source")
                vobj = payload.get("target_object")
                await vision.set_mode(vmode, source=vsrc, target_object=vobj)  # type: ignore[arg-type]
                await ws_manager.broadcast("vision_status", vision.status.to_dict())
            elif msg_type == "start_object_search":
                obj_name = str(payload.get("object_name", "botella")).strip()
                await vision.start_object_search(obj_name)
                await ws_manager.broadcast("vision_status", vision.status.to_dict())
            elif msg_type == "ot_capture_manual":
                if not vision.status.enabled:
                    await vision.set_mode("camera_only")
                    await asyncio.sleep(0.35)
                rec = vision.capture_manual_inspection()
                if rec:
                    await ws_manager.broadcast("ot_incident", rec)
                    await ws_manager.broadcast("vision_status", vision.status.to_dict())
            elif msg_type == "ot_clear_incidents":
                vision.clear_incidents()
                await ws_manager.broadcast("ot_incidents_cleared", {})
                await ws_manager.broadcast("vision_status", vision.status.to_dict())
            elif msg_type == "vision_lock_target":
                cycle = bool(payload.get("cycle", False))
                vision.lock_new_target(cycle_next=cycle)
                await ws_manager.broadcast("vision_status", vision.status.to_dict())
            elif msg_type == "toggle_gestures":
                enabled_g = bool(payload.get("enabled", not vision.status.gestures_enabled))
                if enabled_g and not vision.status.enabled:
                    await vision.set_mode("camera_only")
                vision.set_gestures_enabled(enabled_g)
                await ws_manager.broadcast("vision_status", vision.status.to_dict())

            if not is_teleop:
                security.record_rpc_latency((time.perf_counter() - t_cmd) * 1000.0)
                await ws_manager.broadcast("security_status", get_security_state())

    except WebSocketDisconnect:
        ws_manager.disconnect(websocket)
    except Exception as exc:
        logger.debug("Conexión WebSocket finalizada: %s", exc)
        ws_manager.disconnect(websocket)


# ==============================================================================
# ARCHIVOS ESTÁTICOS DEL PANEL WEB
# ==============================================================================

if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/")
async def serve_index(request: Request):
    """
    Si el usuario entra desde el portátil (`localhost` o `127.0.0.1`), sirve directamente HTTP.
    Si entra desde el móvil escribiendo `<IP_LOCAL>:8000` (sin https://), lo redirige
    automáticamente a `https://<IP_LOCAL>:8443` para que el navegador móvil active el micrófono.
    """
    host_header = request.headers.get("host", "")
    hostname = host_header.split(":")[0].strip().lower()
    if request.url.scheme == "http" and hostname not in ("localhost", "127.0.0.1", ""):
        return RedirectResponse(url=f"https://{hostname}:{settings.https_port}/")
    return FileResponse(str(WEB_DIR / "index.html"))


@app.get("/wiki")
async def serve_wiki():
    """Sirve la Wiki técnica completa en HTML."""
    wiki_file = BASE_DIR / "wiki.html"
    if not wiki_file.exists():
        raise HTTPException(status_code=404, detail="Wiki no encontrada.")
    return FileResponse(str(wiki_file))


async def _serve_http_and_https() -> None:
    """
    Levanta simultáneamente:
    - Servidor HTTP en `settings.port` (8000) para `http://localhost:8000` en el portátil/proyector.
    - Servidor HTTPS en `settings.https_port` (8443) con certificado SSL autofirmado para que
      el navegador del móvil (Android/iOS) permita usar el micrófono del teléfono por Wi-Fi.
    """
    cert_dir = BASE_DIR / ".certs"
    lan_ips = get_local_lan_ips()
    primary_ip = lan_ips[0]

    http_config = uvicorn.Config(
        app,
        host=settings.host,
        port=settings.port,
        log_level="info",
    )
    http_server = uvicorn.Server(http_config)

    servers = [http_server.serve()]

    try:
        cert_path, key_path = ensure_self_signed_cert(cert_dir)
        https_config = uvicorn.Config(
            app,
            host=settings.host,
            port=settings.https_port,
            ssl_certfile=str(cert_path),
            ssl_keyfile=str(key_path),
            log_level="info",
        )
        https_server = uvicorn.Server(https_config)
        servers.append(https_server.serve())
        logger.info("=" * 74)
        logger.info("🖥️  PANEL EN PORTÁTIL / PROYECTOR : http://localhost:%d", settings.port)
        logger.info("📱  CONTROL Y VOZ DESDE EL MÓVIL  : https://%s:%d", primary_ip, settings.https_port)
        for extra_ip in lan_ips[1:]:
            logger.info("📱  IP ALTERNATIVA MÓVIL          : https://%s:%d", extra_ip, settings.https_port)
        logger.info("    (En el móvil: pulsa 'Configuración avanzada' -> 'Continuar' la 1ª vez)")
        logger.info("=" * 74)
    except Exception as exc:
        logger.warning("No se pudo iniciar el puerto HTTPS secundario (%s). Usando solo HTTP.", exc)

    await asyncio.gather(*servers)


if __name__ == "__main__":
    # Asegurar que el directorio raíz esté en sys.path al ejecutar `python src/main.py`
    if str(BASE_DIR) not in sys.path:
        sys.path.insert(0, str(BASE_DIR))

    asyncio.run(_serve_http_and_https())
