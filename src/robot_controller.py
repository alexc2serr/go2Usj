"""
Controlador del Robot Cuadrúpedo Unitree Go2 (Fase 1 Extendida).
Incluye:
- Clase abstracta BaseRobotController.
- Implementación real WebRTCRobotController con unitree_webrtc_connect:
  * Acciones nativas de SportClient + Acrobacias avanzadas Go2 Edu (MoonWalk, CrossStep, Scrape, Content, FrontPounce).
  * Motor de Cinemática Corporal Personalizada no predefinida (`Euler` 1007, `Pose` 1028, `BodyHeight` 1013, `Move` 1008)
    para ejecutar bailes específicos ("La Macarena", "Salsa/Reggaetón") y lenguaje corporal ("Decir Sí", "Decir No",
    "Reverencia", "Olfatear", "Mirar alrededor", "Modo Sigilo", "Giro 360°", "Retroceder").
  * Control del visor LED RGB físico de la cabeza del robot (`VUI` - rt/api/vui/request).
  * Telemetría BMS/IMU y reacción automática al toque físico en el lomo.
- Implementación simulada MockRobotController.
- Parada de emergencia inmediata y bloqueo de saltos con batería baja (<25%).
"""

import asyncio
import json
import logging
import math
import random
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional

from src.config import Settings, get_settings

logger = logging.getLogger("unitree.robot")

# Catálogo cerrado de acciones (predefinidas + coreografías y cinemática personalizada Euler)
VALID_ACTIONS: tuple[str, ...] = (
    # Acrobacias y movimientos base
    "hello",
    "stretch",
    "wiggle_hips",
    "heart",
    "dance1",
    "dance2",
    "front_jump",
    "sit",
    "stand_up",
    "turn_left",
    "turn_right",
    "walk_forward",
    "walk_backward",
    "spin_360",
    # Bailes específicos y acrobacias avanzadas Go2 Edu
    "dance_macarena",
    "moonwalk",
    "dance_salsa",
    "scrape",
    "content",
    "front_pounce",
    # Movimientos personalizados NO predefinidos (Cinemática Euler / Pose / BodyHeight)
    "nod_yes",
    "shake_no",
    "bow",
    "sniff",
    "look_around",
    "stealth_walk",
    "none",
)

# Acciones de alto consumo que se bloquean si la batería es < 25%
HIGH_ENERGY_JUMP_ACTIONS = {"front_jump", "front_pounce"}

# Duración estimada (en segundos) de cada acción física
ACTION_DURATIONS: Dict[str, float] = {
    "hello": 3.2,
    "stretch": 3.8,
    "wiggle_hips": 3.5,
    "heart": 3.6,
    "dance1": 5.5,
    "dance2": 5.5,
    "front_jump": 3.2,
    "sit": 2.4,
    "stand_up": 2.4,
    "turn_left": 1.8,
    "turn_right": 1.8,
    "walk_forward": 2.2,
    "walk_backward": 2.2,
    "spin_360": 3.4,
    # Bailes específicos y Go2 Edu
    "dance_macarena": 7.5,
    "moonwalk": 4.2,
    "dance_salsa": 6.0,
    "scrape": 3.5,
    "content": 3.5,
    "front_pounce": 3.2,
    # Cinemática personalizada Euler
    "nod_yes": 2.4,
    "shake_no": 2.4,
    "bow": 2.8,
    "sniff": 3.2,
    "look_around": 3.6,
    "stealth_walk": 4.0,
    "none": 0.2,
}

# Etiquetas legibles en español para el panel y los logs
ACTION_LABELS_ES: Dict[str, str] = {
    "hello": "Saludar con la pata",
    "stretch": "Estirarse",
    "wiggle_hips": "Menear la cadera",
    "heart": "Hacer un corazón",
    "dance1": "Baile Urbano 1",
    "dance2": "Baile Fiesta 2",
    "front_jump": "Salto frontal",
    "sit": "Sentarse",
    "stand_up": "Levantarse",
    "turn_left": "Girar a la izquierda",
    "turn_right": "Girar a la derecha",
    "walk_forward": "Avanzar al frente",
    "walk_backward": "Retroceder",
    "spin_360": "Giro completo 360°",
    "dance_macarena": "Bailar La Macarena",
    "moonwalk": "Paso Lunar (Moonwalk)",
    "dance_salsa": "Bailar Salsa / Reggaetón",
    "scrape": "Escarbar / Reverencia",
    "content": "Celebrar con alegría",
    "front_pounce": "Salto de acecho",
    "nod_yes": "Asentir (Decir SÍ)",
    "shake_no": "Negar (Decir NO)",
    "bow": "Reverencia elegante",
    "sniff": "Olfatear el suelo",
    "look_around": "Vigilar / Mirar alrededor",
    "stealth_walk": "Caminar en modo sigilo",
    "none": "Mantener posición",
}

# Códigos de API del SportClient de Unitree Go2 (protocolo DDS / WebRTC SPORT_MOD)
UNITREE_SPORT_API_IDS: Dict[str, int] = {
    "damp": 1001,
    "balance_stand": 1002,
    "stop_move": 1003,
    "stand_up": 1004,
    "stand_down": 1005,
    "recovery_stand": 1006,
    "euler": 1007,
    "move": 1008,
    "sit": 1009,
    "rise_sit": 1010,
    "switch_gait": 1011,
    "body_height": 1013,
    "foot_raise_height": 1014,
    "speed_level": 1015,
    "hello": 1016,
    "stretch": 1017,
    "content": 1020,
    "wallow": 1021,
    "dance1": 1022,
    "dance2": 1023,
    "pose": 1028,
    "scrape": 1029,
    "front_jump": 1031,
    "front_pounce": 1032,
    "wiggle_hips": 1033,
    "heart": 1036,
    "cross_step": 1302,
    "onesided_step": 1303,
    "bound": 1304,
    "moonwalk": 1305,
}


@dataclass
class RobotTelemetry:
    """Estado de telemetría en tiempo real del Unitree Go2."""

    connected: bool = False
    mode: str = "mock"
    battery_level: int = 88
    temperature_c: float = 36.5
    imu_accel: List[float] = field(default_factory=lambda: [0.0, 0.0, 9.81])
    imu_gyro: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    imu_rpy: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    current_action: str = "idle"
    posture: str = "standing"
    led_color: str = "cyan"
    is_moving: bool = False
    emergency_active: bool = False
    last_touch_timestamp: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


TouchCallback = Callable[[float], Awaitable[None]]


class BaseRobotController(ABC):
    """Interfaz abstracta común para el controlador WebRTC real y el simulador Mock."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.telemetry = RobotTelemetry(mode=self.settings.robot_mode)
        self._emergency_event = asyncio.Event()
        self._action_lock = asyncio.Lock()
        self._current_sequence_task: Optional[asyncio.Task] = None
        self._touch_callbacks: List[TouchCallback] = []
        self._audio_callbacks: List[Callable[[Any], Awaitable[None]]] = []
        self._last_touch_time: float = 0.0
        self._last_teleop_time: float = 0.0
        self._deadman_task: Optional[asyncio.Task] = None
        self.latest_video_frame: Any = None
        self.latest_video_ts: float = 0.0

    def register_touch_callback(self, callback: TouchCallback) -> None:
        """Registra un callback asíncrono que se dispara cuando el IMU detecta un toque físico."""
        self._touch_callbacks.append(callback)

    def register_audio_frame_callback(self, callback: Callable[[Any], Awaitable[None]]) -> None:
        """Registra un callback asíncrono para recibir frames del micrófono integrado del robot."""
        if callback not in self._audio_callbacks:
            self._audio_callbacks.append(callback)

    async def set_speaker_volume(self, volume: int = 10) -> None:
        """Ajusta el volumen del altavoz físico integrado del robot (0 a 10)."""

    async def speak_on_robot(self, audio_bytes: bytes, mime_type: str = "audio/mpeg") -> None:
        """Reproduce audio TTS directamente en el altavoz integrado del robot."""

    async def _notify_touch_detected(self, delta_accel: float) -> None:
        """Notifica a los listeners registrados que se detectó un toque físico en el lomo."""
        now = time.time()
        if (now - self._last_touch_time) < self.settings.imu_touch_cooldown_sec:
            return
        if self.telemetry.is_moving or self.telemetry.emergency_active:
            return

        self._last_touch_time = now
        self.telemetry.last_touch_timestamp = now
        logger.info("¡Toque físico detectado en IMU! (Delta=%.2f m/s²)", delta_accel)

        for cb in self._touch_callbacks:
            try:
                asyncio.create_task(cb(delta_accel))
            except Exception as exc:
                logger.error("Error en callback de toque IMU: %s", exc)

    @abstractmethod
    async def connect(self) -> bool:
        """Establece conexión con el robot o inicializa el simulador."""

    @abstractmethod
    async def disconnect(self) -> None:
        """Cierra limpiamente la conexión con el robot."""

    @abstractmethod
    async def _send_hardware_action(self, action: str) -> bool:
        """Envía el comando o rutina cinemática de bajo nivel al robot (WebRTC o Mock)."""

    @abstractmethod
    async def _send_hardware_emergency_stop(self) -> None:
        """Envía parada inmediata y postura segura al hardware."""

    async def set_head_led(self, color: str, duration: int = 3) -> None:
        """Cambia el color del visor LED frontal del Unitree Go2 (opcional en subclases)."""

    async def _send_hardware_velocity(self, vx: float, vy: float, vyaw: float) -> None:
        """Envía velocidad instantánea (vx, vy, vyaw) o parada si son 0 (implementado en subclases)."""

    async def teleop_drive(self, vx: float, vy: float, vyaw: float) -> Dict[str, Any]:
        """
        Teleoperación continua FPV estilo Rover (WASD / Joystick móvil) con Deadman's Switch (0.48s):
        Si dejan de llegar pulsos del operador o se corta la Wi-Fi, el robot frena automáticamente.
        """
        if self._emergency_event.is_set():
            self._emergency_event.clear()
            self.telemetry.emergency_active = False

        vx_c = round(max(-0.65, min(0.75, float(vx))), 2)
        vy_c = round(max(-0.45, min(0.45, float(vy))), 2)
        vyaw_c = round(max(-1.20, min(1.20, float(vyaw))), 2)

        is_stopping = abs(vx_c) < 0.02 and abs(vy_c) < 0.02 and abs(vyaw_c) < 0.02
        self._last_teleop_time = time.monotonic()

        if is_stopping:
            self.telemetry.is_moving = False
            self.telemetry.current_action = "idle"
            self.telemetry.imu_rpy = [0.0, 0.0, 0.0]
            await self._send_hardware_velocity(0.0, 0.0, 0.0)
            return {"status": "stopped", "vx": 0.0, "vy": 0.0, "vyaw": 0.0}

        # Si estaba sentado, levantarlo antes de teleoperar
        if self.telemetry.posture == "sitting":
            await self._send_hardware_action("stand_up")
            self.telemetry.posture = "standing"

        self.telemetry.is_moving = True
        if abs(vx_c) >= abs(vy_c) and abs(vx_c) > 0.02:
            self.telemetry.current_action = "walk_forward" if vx_c > 0 else "walk_backward"
        elif abs(vyaw_c) > 0.05:
            self.telemetry.current_action = "turn_left" if vyaw_c > 0 else "turn_right"
        else:
            self.telemetry.current_action = "walk_forward"

        self.telemetry.led_color = "cyan"
        self.telemetry.imu_rpy = [round(-vy_c * 0.35, 3), round(-vx_c * 0.18, 3), round(vyaw_c * 0.3, 3)]
        await self._send_hardware_velocity(vx_c, vy_c, vyaw_c)

        if self._deadman_task is None or self._deadman_task.done():
            self._deadman_task = asyncio.create_task(self._teleop_deadman_watchdog())

        return {"status": "driving", "vx": vx_c, "vy": vy_c, "vyaw": vyaw_c}

    async def _teleop_deadman_watchdog(self) -> None:
        """Hombre muerto (Deadman's Switch): frena automáticamente si pasan 480 ms sin pulso de teleop."""
        try:
            while True:
                await asyncio.sleep(0.12)
                if (time.monotonic() - self._last_teleop_time) > 0.48:
                    if self.telemetry.is_moving and self.telemetry.current_action in (
                        "walk_forward",
                        "walk_backward",
                        "turn_left",
                        "turn_right",
                    ):
                        self.telemetry.is_moving = False
                        self.telemetry.current_action = "idle"
                        self.telemetry.imu_rpy = [0.0, 0.0, 0.0]
                        await self._send_hardware_velocity(0.0, 0.0, 0.0)
                    break
        except asyncio.CancelledError:
            pass

    async def simulate_touch(self, intensity: float = 5.2) -> None:
        """Permite simular un toque en el lomo desde la UI (en modo mock o pruebas)."""
        self.telemetry.imu_accel = [0.4, -0.3, 9.81 + intensity]
        await self._notify_touch_detected(intensity)
        await asyncio.sleep(0.3)
        self.telemetry.imu_accel = [0.0, 0.0, 9.81]

    async def _interruptible_sleep(self, duration: float) -> bool:
        """
        Espera `duration` segundos comprobando cada 60 ms si se activó la parada de emergencia.
        Devuelve True si completó la espera normalmente, False si fue interrumpida.
        """
        end_time = time.monotonic() + duration
        while time.monotonic() < end_time:
            if self._emergency_event.is_set():
                return False
            remaining = end_time - time.monotonic()
            await asyncio.sleep(min(0.06, max(0.01, remaining)))
        return not self._emergency_event.is_set()

    async def execute_action(self, action: str) -> Dict[str, Any]:
        """
        Ejecuta una acción o coreografía validando seguridad (batería, emergencia y catálogo).
        """
        action = action.strip().lower()
        if action not in VALID_ACTIONS:
            logger.warning("Acción desconocida '%s', ignorando.", action)
            return {"action": action, "status": "ignored", "reason": "Acción no válida"}

        if action == "none":
            return {"action": "none", "status": "completed", "label": ACTION_LABELS_ES["none"]}

        if self._emergency_event.is_set():
            self._emergency_event.clear()
            self.telemetry.emergency_active = False

        # Regla crítica de seguridad: bloquear saltos con batería < 25%
        if (
            action in HIGH_ENERGY_JUMP_ACTIONS
            and self.telemetry.battery_level < self.settings.min_safe_jump_battery
        ):
            msg = (
                f"Salto bloqueado por seguridad: batería al {self.telemetry.battery_level}% "
                f"(mínimo requerido: {self.settings.min_safe_jump_battery}%)."
            )
            logger.warning(msg)
            return {
                "action": action,
                "status": "blocked_low_battery",
                "reason": msg,
                "label": ACTION_LABELS_ES[action],
            }

        duration = ACTION_DURATIONS.get(action, 2.5)
        self.telemetry.is_moving = True
        self.telemetry.current_action = action

        # Si el robot estaba sentado y va a moverse, levantarlo primero
        if action != "sit" and self.telemetry.posture == "sitting":
            logger.info("El robot estaba sentado; levantándolo antes de '%s'...", action)
            await self._send_hardware_action("stand_up")
            if not await self._interruptible_sleep(1.8):
                self.telemetry.is_moving = False
                self.telemetry.current_action = "emergency_stopped"
                return {"action": action, "status": "aborted_emergency"}
            self.telemetry.posture = "standing"

        logger.info(
            "Ejecutando acción física: %s (%s) [duración estimada: %.1fs]",
            action,
            ACTION_LABELS_ES.get(action, action),
            duration,
        )

        t_start = time.monotonic()
        ok = await self._send_hardware_action(action)
        elapsed = time.monotonic() - t_start

        # Si _send_hardware_action fue un comando instantáneo (ej. Dance1 nativo), esperamos el resto de la duración.
        # Si fue una coreografía compuesta que ya hizo sus propios sleeps internos, solo esperamos el remanente.
        remaining_wait = max(0.05, duration - elapsed)
        completed = await self._interruptible_sleep(remaining_wait)

        if not completed:
            self.telemetry.is_moving = False
            self.telemetry.current_action = "emergency_stopped"
            return {"action": action, "status": "aborted_emergency"}

        # Actualizar postura resultante
        if action == "sit":
            self.telemetry.posture = "sitting"
        elif action == "stand_up":
            self.telemetry.posture = "standing"

        self.telemetry.is_moving = False
        self.telemetry.current_action = "idle"
        return {
            "action": action,
            "status": "completed" if ok else "failed",
            "label": ACTION_LABELS_ES.get(action, action),
            "duration": duration,
        }

    async def execute_action_sequence(
        self,
        actions: List[str],
        on_action_start: Optional[Callable[[str], Awaitable[None]]] = None,
        on_action_end: Optional[Callable[[Dict[str, Any]], Awaitable[None]]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Ejecuta una secuencia ordenada de acciones esperando tiempos realistas entre cada una.
        Puede ser interrumpida instantáneamente por `emergency_stop()`.
        """
        results: List[Dict[str, Any]] = []
        filtered = [a.strip().lower() for a in actions if a and a.strip().lower() != "none"]
        if not filtered:
            return [{"action": "none", "status": "completed", "label": ACTION_LABELS_ES["none"]}]

        if self._emergency_event.is_set():
            self._emergency_event.clear()
            self.telemetry.emergency_active = False

        async with self._action_lock:
            for idx, action in enumerate(filtered):
                if self._emergency_event.is_set():
                    logger.warning("Secuencia abortada por parada de emergencia.")
                    break

                if on_action_start:
                    await on_action_start(action)

                res = await self.execute_action(action)
                results.append(res)

                if on_action_end:
                    await on_action_end(res)

                if res.get("status") == "aborted_emergency":
                    break

                if idx < len(filtered) - 1:
                    if not await self._interruptible_sleep(0.4):
                        break

        return results

    async def emergency_stop(self) -> Dict[str, Any]:
        """
        PARADA DE EMERGENCIA INMEDIATA:
        1. Activa el flag de emergencia para abortar cualquier sleep o coreografía en curso.
        2. Envía comando de parada de movimiento, restaura orientación Euler a 0 y pone BalanceStand.
        """
        logger.critical("¡¡¡PARADA DE EMERGENCIA ACTIVADA!!!")
        self._emergency_event.set()
        self.telemetry.emergency_active = True
        self.telemetry.is_moving = False
        self.telemetry.current_action = "emergency_stopped"
        self.telemetry.posture = "standing"

        await self._send_hardware_emergency_stop()
        return {
            "status": "emergency_stop_executed",
            "posture": self.telemetry.posture,
            "timestamp": time.time(),
        }

    def get_telemetry(self) -> RobotTelemetry:
        """Devuelve la instantánea actual de telemetría del robot."""
        return self.telemetry


class MockRobotController(BaseRobotController):
    """
    Simulador completo del Unitree Go2 para desarrollo y demos sin el robot físico.
    """

    def __init__(self, settings: Optional[Settings] = None) -> None:
        super().__init__(settings)
        self._bg_task: Optional[asyncio.Task] = None

    async def connect(self) -> bool:
        logger.info("🤖 [MOCK] Inicializando simulador del Unitree Go2...")
        await asyncio.sleep(0.2)
        self.telemetry.connected = True
        self.telemetry.mode = "mock"
        self.telemetry.battery_level = 92
        self.telemetry.temperature_c = 37.0
        self.telemetry.posture = "standing"
        self.telemetry.current_action = "idle"
        if self._bg_task is None or self._bg_task.done():
            self._bg_task = asyncio.create_task(self._simulate_telemetry_loop())
        logger.info("🤖 [MOCK] Unitree Go2 Simulado CONECTADO (Batería: %d%%).", self.telemetry.battery_level)
        return True

    async def disconnect(self) -> None:
        if self._bg_task and not self._bg_task.done():
            self._bg_task.cancel()
        self.telemetry.connected = False
        logger.info("🤖 [MOCK] Simulador desconectado.")

    async def _simulate_telemetry_loop(self) -> None:
        t0 = time.monotonic()
        try:
            while True:
                await asyncio.sleep(0.25)
                elapsed = time.monotonic() - t0
                act = self.telemetry.current_action
                if self.telemetry.is_moving:
                    ax = round(random.uniform(-1.4, 1.4), 2)
                    ay = round(random.uniform(-1.4, 1.4), 2)
                    az = round(9.81 + random.uniform(-1.8, 2.1), 2)
                    self.telemetry.temperature_c = round(min(48.0, self.telemetry.temperature_c + 0.02), 1)

                    # Simular ángulos Euler RPY [roll, pitch, yaw] realistas según la acción activa
                    if act == "nod_yes":
                        self.telemetry.imu_rpy = [0.0, round(0.38 * math.sin(elapsed * 9.0), 3), 0.0]
                    elif act == "shake_no":
                        self.telemetry.imu_rpy = [0.0, 0.0, round(0.42 * math.sin(elapsed * 9.0), 3)]
                    elif act == "bow":
                        self.telemetry.imu_rpy = [0.0, 0.45, 0.0]
                    elif act == "sniff":
                        self.telemetry.imu_rpy = [0.0, 0.42, round(0.28 * math.sin(elapsed * 10.0), 3)]
                    elif act == "look_around":
                        self.telemetry.imu_rpy = [round(0.15 * math.sin(elapsed * 3.0), 3), -0.28, round(0.45 * math.cos(elapsed * 3.0), 3)]
                    elif act in ("dance_macarena", "dance_salsa", "wiggle_hips"):
                        self.telemetry.imu_rpy = [
                            round(0.40 * math.sin(elapsed * 8.0), 3),
                            round(0.18 * math.cos(elapsed * 4.0), 3),
                            round(0.32 * math.sin(elapsed * 4.0), 3),
                        ]
                    else:
                        self.telemetry.imu_rpy = [
                            round(0.12 * math.sin(elapsed * 6.0), 3),
                            round(0.12 * math.cos(elapsed * 6.0), 3),
                            0.0,
                        ]
                else:
                    ax = round(0.04 * math.sin(elapsed), 2)
                    ay = round(0.04 * math.cos(elapsed), 2)
                    az = round(9.81 + 0.03 * math.sin(elapsed * 2), 2)
                    self.telemetry.temperature_c = round(max(36.5, self.telemetry.temperature_c - 0.01), 1)
                    self.telemetry.imu_rpy = [0.0, 0.0, 0.0]
                self.telemetry.imu_accel = [ax, ay, az]
        except asyncio.CancelledError:
            pass

    async def _send_hardware_action(self, action: str) -> bool:
        label = ACTION_LABELS_ES.get(action, action)
        led_map = {
            "hello": "green",
            "heart": "red",
            "dance1": "purple",
            "dance2": "purple",
            "dance_macarena": "purple",
            "dance_salsa": "red",
            "moonwalk": "cyan",
            "wiggle_hips": "yellow",
            "nod_yes": "green",
            "shake_no": "red",
            "bow": "cyan",
            "sniff": "yellow",
            "look_around": "yellow",
            "stealth_walk": "purple",
            "content": "green",
            "front_jump": "yellow",
            "front_pounce": "red",
        }
        self.telemetry.led_color = led_map.get(action, "cyan")
        logger.info(
            "🐕 [MOCK -> SPORT_CLIENT] Ejecutando comando/coreografía: %s (%s) [LED=%s]",
            action.upper(),
            label,
            self.telemetry.led_color,
        )
        if action in {"front_jump", "front_pounce", "dance1", "dance2", "dance_macarena", "dance_salsa", "moonwalk"}:
            if self.telemetry.battery_level > 5:
                self.telemetry.battery_level = max(5, self.telemetry.battery_level - 1)
        return True

    async def _send_hardware_emergency_stop(self) -> None:
        self.telemetry.led_color = "red"
        self.telemetry.imu_rpy = [0.0, 0.0, 0.0]
        logger.warning("🛑 [MOCK -> SPORT_CLIENT] StopMove (1003) + BalanceStand (1002) enviados al simulador.")

    async def _send_hardware_velocity(self, vx: float, vy: float, vyaw: float) -> None:
        if abs(vx) < 0.02 and abs(vy) < 0.02 and abs(vyaw) < 0.02:
            return
        logger.debug("🎮 [MOCK TELEOP] Move(vx=%.2f, vy=%.2f, vyaw=%.2f)", vx, vy, vyaw)

    def set_mock_battery(self, level: int) -> None:
        self.telemetry.battery_level = max(1, min(100, int(level)))
        logger.info("🔋 [MOCK] Nivel de batería ajustado manualmente a %d%%", self.telemetry.battery_level)


class WebRTCRobotController(BaseRobotController):
    """
    Controlador real para Unitree Go2 (Air / Pro / Edu) mediante `unitree_webrtc_connect`.
    Incluye motor de coreografías personalizadas con `Euler`, `Pose`, `BodyHeight`, `Move` y LEDs `VUI`.
    """

    def __init__(self, settings: Optional[Settings] = None) -> None:
        super().__init__(settings)
        self.conn: Any = None
        self._connect_lock = asyncio.Lock()
        self._RTC_TOPIC: Dict[str, str] = {}
        self._SPORT_CMD: Dict[str, int] = UNITREE_SPORT_API_IDS.copy()

    async def connect(self) -> bool:
        async with self._connect_lock:
            if self.telemetry.connected and self.conn is not None and getattr(self.conn, "isConnected", False):
                return True
            return await self._connect_unlocked()

    async def _connect_unlocked(self) -> bool:
        try:
            from unitree_webrtc_connect.webrtc_driver import (
                UnitreeWebRTCConnection,
                WebRTCConnectionMethod,
            )
            from unitree_webrtc_connect.constants import RTC_TOPIC, SPORT_CMD
            import aioice.ice as _aioice_ice

            # Fix Windows + multi-NIC (Ethernet + 169.254.x.x): evitar cuelgue infinito en StunProtocol.close()
            if not getattr(_aioice_ice.StunProtocol.close, "_usj_patched", False):
                _orig_stun_close = _aioice_ice.StunProtocol.close

                async def _safe_stun_close(proto_self: Any) -> None:
                    try:
                        await asyncio.wait_for(_orig_stun_close(proto_self), timeout=0.35)
                    except Exception:
                        pass

                _safe_stun_close._usj_patched = True  # type: ignore[attr-defined]
                _aioice_ice.StunProtocol.close = _safe_stun_close  # type: ignore[method-assign]

            self._RTC_TOPIC = RTC_TOPIC
            if isinstance(SPORT_CMD, dict):
                self._SPORT_CMD.update({k.lower(): v for k, v in SPORT_CMD.items()})
        except ImportError as exc:
            logger.error(
                "No se pudo cargar 'unitree_webrtc_connect' (%s). "
                "En Windows 11 desactiva 'Control de aplicaciones inteligentes' si bloquea 'pylibsrtp'.",
                exc,
            )
            return False

        method_str = self.settings.unitree_connection_method
        logger.info(
            "📡 Conectando al Unitree Go2 vía WebRTC (Método=%s, IP=%s)...",
            method_str,
            self.settings.unitree_ip,
        )

        try:
            import requests

            target_ip = self.settings.unitree_ip

            def _find_reachable_go2_ip(configured_ip: str) -> str:
                import socket

                candidates = [configured_ip, "192.168.123.161", "192.168.123.18"]
                try:
                    import re
                    import subprocess

                    arp_out = subprocess.check_output(
                        ["arp", "-a"], encoding="utf-8", errors="ignore", timeout=2
                    )
                    for match in re.findall(r"(\d+\.\d+\.\d+\.\d+)", arp_out):
                        if not match.startswith(("127.", "224.", "231.", "239.", "255.")) and not match.endswith(".255"):
                            if match not in candidates:
                                candidates.append(match)
                except Exception:
                    pass

                for cand in candidates:
                    if not cand:
                        continue
                    for port in (9991, 8081):
                        try:
                            with socket.create_connection((cand, port), timeout=0.65):
                                return cand
                        except OSError:
                            continue

                # Si la IP cambió en el hotspot móvil (ej. 10.148.101.x), escanear la subred /24 en paralelo
                try:
                    import concurrent.futures
                    import socket
                    from src.network_utils import get_local_lan_ips

                    local_ip = get_local_lan_ips()[0]
                    parts = local_ip.split(".")
                    if len(parts) == 4 and not local_ip.startswith(("127.", "172.")):
                        prefix = f"{parts[0]}.{parts[1]}.{parts[2]}."

                        def _probe_go2(h: int) -> Optional[str]:
                            ip_c = f"{prefix}{h}"
                            if ip_c == local_ip:
                                return None
                            try:
                                with socket.create_connection((ip_c, 9991), timeout=0.25):
                                    return ip_c
                            except OSError:
                                return None

                        with concurrent.futures.ThreadPoolExecutor(max_workers=48) as pool:
                            for found in pool.map(_probe_go2, range(1, 255)):
                                if found:
                                    return found
                except Exception:
                    pass

                return configured_ip

            target_ip = await asyncio.to_thread(_find_reachable_go2_ip, target_ip)
            logger.info("🎯 IP del Unitree Go2 verificada en puerto 9991: %s", target_ip)

            aes_key = (self.settings.unitree_aes_key or "").strip()
            if not aes_key and self.settings.unitree_email and self.settings.unitree_password:
                aes_key = await asyncio.to_thread(
                    self._fetch_aes_key_from_cloud,
                    self.settings.unitree_email.strip(),
                    self.settings.unitree_password.strip(),
                )

            if method_str == "LocalAP" and target_ip == "192.168.12.1":
                self.conn = UnitreeWebRTCConnection(
                    WebRTCConnectionMethod.LocalAP,
                    aes_128_key=aes_key or None,
                )
            elif method_str == "Remote":
                self.conn = UnitreeWebRTCConnection(
                    WebRTCConnectionMethod.Remote,
                    serialNumber=self.settings.unitree_serial_number or None,
                    username=self.settings.unitree_email or None,
                    password=self.settings.unitree_password or None,
                    aes_128_key=aes_key or None,
                )
            else:
                self.conn = UnitreeWebRTCConnection(
                    WebRTCConnectionMethod.LocalSTA,
                    ip=target_ip,
                    aes_128_key=aes_key or None,
                )

            await asyncio.wait_for(self.conn.connect(), timeout=20.0)
            self.telemetry.connected = True
            self.telemetry.mode = "webrtc"

            # Activar canal de vídeo H.264 del Unitree Go2 y arrancar lector sobre el transceiver activo
            try:
                logging.getLogger("aiortc.rtcrtpreceiver").setLevel(logging.ERROR)
                if hasattr(self.conn, "video") and self.conn.video is not None:
                    self.conn.video.add_track_callback(self._on_webrtc_video_track)
                    self.conn.video.switchVideoChannel(True)
                    logger.info("📹 Canal de vídeo HD (1280x720) del Unitree Go2 activado.")
                if getattr(self.conn, "pc", None) is not None:
                    for transceiver in self.conn.pc.getTransceivers():
                        if (
                            transceiver.kind == "video"
                            and transceiver.receiver is not None
                            and transceiver.receiver.track is not None
                        ):
                            asyncio.create_task(self._on_webrtc_video_track(transceiver.receiver.track))
                            break
            except Exception as vid_exc:
                logger.warning("Aviso activando cámara WebRTC del Go2: %s", vid_exc)

            # Activar canal de micrófono integrado del Go2 y subir altavoz al máximo (10)
            try:
                if hasattr(self.conn, "audio") and self.conn.audio is not None:
                    self.conn.audio.add_track_callback(self._on_webrtc_audio_frame)
                    self.conn.audio.switchAudioChannel(True)
                    logger.info("🎙️ Micrófono integrado del Unitree Go2 activado (WebRTC Audio ON).")
                asyncio.create_task(self.set_speaker_volume(10))
            except Exception as aud_exc:
                logger.warning("Aviso activando audio WebRTC del Go2: %s", aud_exc)

            # Asegurar que el MOTION_SWITCHER esté en modo "normal"
            motion_topic = self._RTC_TOPIC.get("MOTION_SWITCHER", "rt/api/motion_switcher/request")
            try:
                await asyncio.wait_for(
                    self.conn.datachannel.pub_sub.publish_request_new(
                        motion_topic,
                        {"api_id": 1002, "parameter": {"name": "normal"}},
                    ),
                    timeout=2.5,
                )
            except Exception as ms_exc:
                logger.debug("Aviso configurando MOTION_SWITCHER en 'normal': %s", ms_exc)

            # Suscribirse a canales de telemetría (Batería + IMU)
            low_state_topic = self._RTC_TOPIC.get("LOW_STATE", "rt/lf/lowstate")
            sport_state_topic = self._RTC_TOPIC.get("LF_SPORT_MOD_STATE", "rt/lf/sportmodestate")

            self.conn.datachannel.pub_sub.subscribe(low_state_topic, self._on_low_state_message)
            self.conn.datachannel.pub_sub.subscribe(sport_state_topic, self._on_sport_state_message)

            # Encender LED frontal en cian para indicar conexión lista
            asyncio.create_task(self.set_head_led("cyan", duration=4))

            logger.info("✅ Conexión WebRTC establecida con éxito con el Unitree Go2.")
            return True

        except Exception as exc:
            logger.error("❌ Error al conectar con el Unitree Go2 vía WebRTC: %s", exc)
            self.telemetry.connected = False
            return False

    def _fetch_aes_key_from_cloud(self, email: str, password: str) -> str:
        """Obtiene la clave AES-128 del Unitree Go2 desde UnitreeCloud usando perfil TLS compatible."""
        try:
            import hashlib
            from curl_cffi import requests as cffi_requests

            ts = str(int(round(time.time() * 1000)))
            nonce = hashlib.md5(ts.encode()).hexdigest()
            sign = hashlib.md5(f"XyvkwK45hp5PHfA8{ts}{nonce}".encode()).hexdigest()

            def _headers(tok: str = "") -> Dict[str, str]:
                t_now = str(int(round(time.time() * 1000)))
                n_now = hashlib.md5(t_now.encode()).hexdigest()
                s_now = hashlib.md5(f"XyvkwK45hp5PHfA8{t_now}{n_now}".encode()).hexdigest()
                return {
                    "Content-Type": "application/x-www-form-urlencoded",
                    "DeviceId": "Samsung/GalaxyS20/SM-G981B/s20/10/29",
                    "AppTimezone": "GMT+01:00",
                    "DevicePlatform": "Android",
                    "DeviceModel": "SM-G981B",
                    "SystemVersion": "29",
                    "AppVersion": "1.11.4",
                    "AppLocale": "en_US",
                    "AppTimestamp": t_now,
                    "AppNonce": n_now,
                    "AppSign": s_now,
                    "Channel": "UMENG_CHANNEL",
                    "Token": tok,
                    "AppName": "Go2",
                    "User-Agent": (
                        "Mozilla/5.0 (Linux; Android 14; SM-S931B Build/AP3A.240905.015.A2; wv) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) Version/4.0 Chrome/127.0.6533.103 Mobile Safari/537.36"
                    ),
                }

            body = {
                "email": email,
                "password": hashlib.md5(password.encode()).hexdigest(),
            }
            r1 = cffi_requests.post(
                "https://global-robot-api.unitree.com/login/email",
                data=body,
                headers=_headers(),
                impersonate="safari15_5",
                timeout=6,
            )
            if r1.status_code == 200:
                tok = r1.json().get("data", {}).get("accessToken", "")
                if tok:
                    r2 = cffi_requests.get(
                        "https://global-robot-api.unitree.com/device/bind/list",
                        headers=_headers(tok),
                        impersonate="safari15_5",
                        timeout=6,
                    )
                    if r2.status_code == 200:
                        for dev in r2.json().get("data", []) or []:
                            key = dev.get("key")
                            if key:
                                logger.info("🔑 Clave AES-128 descargada para SN=%s", dev.get("sn"))
                                return str(key)
        except Exception as exc:
            logger.error("No se pudo obtener la clave AES-128 desde UnitreeCloud: %s", exc)
        return ""

    async def _on_webrtc_video_track(self, track: Any) -> None:
        """Recibe en continuo los fotogramas H264 (1280x720) de la cámara frontal del Unitree Go2."""
        if getattr(self, "_video_reader_active", False):
            return
        self._video_reader_active = True
        logger.info("📹 ¡Stream de vídeo WebRTC de la cámara frontal del Unitree Go2 EN LÍNEA!")
        try:
            while self.telemetry.connected:
                frame = await track.recv()
                self.latest_video_frame = frame.to_ndarray(format="bgr24")
                self.latest_video_ts = time.monotonic()
        except Exception as exc:
            logger.debug("Stream de vídeo WebRTC del Go2 finalizado: %s", exc)
        finally:
            self._video_reader_active = False

    async def disconnect(self) -> None:
        self.telemetry.connected = False
        self._video_reader_active = False
        self.latest_video_frame = None
        if self.conn is not None:
            try:
                if hasattr(self.conn, "disconnect"):
                    await self.conn.disconnect()
            except Exception as exc:
                logger.debug("Aviso al cerrar conexión WebRTC: %s", exc)
        self.telemetry.connected = False
        logger.info("🔌 Conexión WebRTC con Unitree Go2 cerrada.")

    def _on_low_state_message(self, message: Dict[str, Any]) -> None:
        try:
            data = message.get("data", message)
            if isinstance(data, str):
                data = json.loads(data)

            bms = data.get("bms_state") or data.get("bms") or {}
            soc = bms.get("soc")
            if isinstance(soc, (int, float)) and 0 <= soc <= 100:
                self.telemetry.battery_level = int(soc)

            motors = data.get("motor_state", [])
            if isinstance(motors, list) and motors:
                temps = [m.get("temperature", 0) for m in motors if isinstance(m, dict) and "temperature" in m]
                if temps:
                    self.telemetry.temperature_c = round(sum(temps) / len(temps), 1)

            imu = data.get("imu_state") or data.get("imu") or {}
            accel = imu.get("accelerometer")
            gyro = imu.get("gyroscope")
            rpy = imu.get("rpy")

            if isinstance(gyro, list) and len(gyro) == 3:
                self.telemetry.imu_gyro = [round(float(x), 3) for x in gyro]
            if isinstance(rpy, list) and len(rpy) == 3:
                self.telemetry.imu_rpy = [round(float(x), 3) for x in rpy]

            if isinstance(accel, list) and len(accel) == 3:
                ax, ay, az = float(accel[0]), float(accel[1]), float(accel[2])
                self.telemetry.imu_accel = [round(ax, 2), round(ay, 2), round(az, 2)]
                norm = math.sqrt(ax * ax + ay * ay + az * az)
                delta = abs(norm - 9.81)
                if (
                    self.settings.imu_touch_enabled
                    and delta >= self.settings.imu_touch_threshold
                    and not self.telemetry.is_moving
                ):
                    asyncio.create_task(self._notify_touch_detected(delta))

        except Exception as exc:
            logger.debug("Error procesando LOW_STATE: %s", exc)

    def _on_sport_state_message(self, message: Dict[str, Any]) -> None:
        try:
            data = message.get("data", message)
            if isinstance(data, str):
                data = json.loads(data)

            imu = data.get("imu_state")
            if isinstance(imu, dict) and "accelerometer" in imu:
                accel = imu["accelerometer"]
                if isinstance(accel, list) and len(accel) == 3:
                    ax, ay, az = float(accel[0]), float(accel[1]), float(accel[2])
                    self.telemetry.imu_accel = [round(ax, 2), round(ay, 2), round(az, 2)]
                    norm = math.sqrt(ax * ax + ay * ay + az * az)
                    delta = abs(norm - 9.81)
                    if (
                        self.settings.imu_touch_enabled
                        and delta >= self.settings.imu_touch_threshold
                        and not self.telemetry.is_moving
                    ):
                        asyncio.create_task(self._notify_touch_detected(delta))
        except Exception as exc:
            logger.debug("Error procesando LF_SPORT_MOD_STATE: %s", exc)

    # ==========================================================================
    # PUBLICACIÓN DE COMANDOS SPORT_MOD Y LEDS VUI
    # ==========================================================================

    async def _on_webrtc_audio_frame(self, frame: Any) -> None:
        """Reenvía los frames de audio del micrófono integrado del Go2 a los listeners registrados."""
        for cb in list(self._audio_callbacks):
            try:
                await cb(frame)
            except Exception:
                pass

    async def set_head_led(self, color: str, duration: int = 3) -> None:
        """Cambia el color del foco LED RGB físico de la cabeza del Unitree Go2 (`VUI`)."""
        if not self.conn or not getattr(self.conn, "isConnected", False):
            return
        self.telemetry.led_color = color
        vui_topic = self._RTC_TOPIC.get("VUI", "rt/api/vui/request")
        try:
            await asyncio.wait_for(
                self.conn.datachannel.pub_sub.publish_request_new(
                    vui_topic,
                    {"api_id": 1007, "parameter": {"color": color, "time": duration}},
                ),
                timeout=1.0,
            )
        except Exception:
            pass

    async def set_speaker_volume(self, volume: int = 10) -> None:
        """Ajusta el volumen del altavoz integrado del Unitree Go2 (0 = silencio, 10 = máximo)."""
        if not self.conn or not getattr(self.conn, "isConnected", False):
            return
        vol = max(0, min(10, int(volume)))
        vui_topic = self._RTC_TOPIC.get("VUI", "rt/api/vui/request")
        try:
            await asyncio.wait_for(
                self.conn.datachannel.pub_sub.publish_request_new(
                    vui_topic,
                    {"api_id": 1003, "parameter": {"volume": vol}},
                ),
                timeout=1.5,
            )
            logger.info("🔊 Volumen del altavoz del Unitree Go2 fijado al máximo (%d/10).", vol)
        except Exception as exc:
            logger.debug("Aviso ajustando volumen VUI del Go2: %s", exc)

    async def speak_on_robot(self, audio_bytes: bytes, mime_type: str = "audio/mpeg") -> None:
        """
        Convierte audio MP3/WAV a WAV 44.1 kHz en memoria (usando PyAV) y lo reproduce
        por el altavoz integrado del Unitree Go2 vía AudioHub Megaphone (`4001/4003/4002`).
        """
        if not audio_bytes or not self.conn or not getattr(self.conn, "isConnected", False):
            return

        def _convert_to_wav44k(raw: bytes, fmt_hint: str) -> bytes:
            import io
            import wave
            import av
            import numpy as np

            inp_buf = io.BytesIO(raw)
            container = av.open(inp_buf, format="mp3" if "mpeg" in fmt_hint else "wav")
            resampler = av.AudioResampler(format="s16", layout="mono", rate=44100)
            pcm_chunks = []
            for frame in container.decode(audio=0):
                for rf in resampler.resample(frame):
                    pcm_chunks.append(rf.to_ndarray().tobytes())
            for rf in resampler.resample(None):
                pcm_chunks.append(rf.to_ndarray().tobytes())
            pcm_data = b"".join(pcm_chunks)

            out_buf = io.BytesIO()
            with wave.open(out_buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(44100)
                wf.writeframes(pcm_data)
            return out_buf.getvalue()

        try:
            import base64
            import hashlib

            wav_bytes = await asyncio.to_thread(_convert_to_wav44k, audio_bytes, mime_type)
            if len(wav_bytes) <= 44:
                return

            ah_topic = self._RTC_TOPIC.get("AUDIO_HUB_REQ", "rt/api/audiohub/request")
            await asyncio.wait_for(
                self.conn.datachannel.pub_sub.publish_request_new(
                    ah_topic, {"api_id": 4001, "parameter": json.dumps({})}
                ),
                timeout=1.5,
            )

            file_md5 = hashlib.md5(wav_bytes).hexdigest()
            b64_data = base64.b64encode(wav_bytes).decode("ascii")
            chunk_size = 4096
            chunks = [b64_data[i : i + chunk_size] for i in range(0, len(b64_data), chunk_size)]
            total_chunks = len(chunks)

            for idx, chunk in enumerate(chunks, 1):
                param = {
                    "file_name": "tts_voice",
                    "file_type": "wav",
                    "file_size": len(wav_bytes),
                    "current_block_index": idx,
                    "total_block_number": total_chunks,
                    "block_content": chunk,
                    "current_block_size": len(chunk),
                    "file_md5": file_md5,
                    "create_time": int(time.time() * 1000),
                }
                await asyncio.wait_for(
                    self.conn.datachannel.pub_sub.publish_request_new(
                        ah_topic,
                        {"api_id": 4003, "parameter": json.dumps(param, ensure_ascii=True)},
                    ),
                    timeout=1.5,
                )
                await asyncio.sleep(0.03)

            await asyncio.sleep(0.25)
            await asyncio.wait_for(
                self.conn.datachannel.pub_sub.publish_request_new(
                    ah_topic, {"api_id": 4002, "parameter": json.dumps({})}
                ),
                timeout=1.5,
            )
        except Exception as exc:
            logger.debug("Aviso enviando voz TTS al altavoz del Go2: %s", exc)

    async def _publish_sport_command(
        self, api_id: int, parameter: Optional[Dict[str, Any]] = None
    ) -> bool:
        """Envía una petición RPC al tópico `SPORT_MOD` del Unitree Go2."""
        if not self.conn or not self.telemetry.connected or not getattr(self.conn, "isConnected", False):
            logger.info("Reconectando automáticamente por WebRTC al Unitree Go2 antes de enviar comando...")
            connected = await self.connect()
            if not connected:
                logger.error("No hay conexión WebRTC activa con el Unitree Go2.")
                return False

        sport_topic = self._RTC_TOPIC.get("SPORT_MOD", "rt/api/sport/request")
        payload: Dict[str, Any] = {"api_id": api_id}
        if parameter is not None:
            payload["parameter"] = parameter

        try:
            logger.info("📡 [WEBRTC -> SPORT_MOD] Enviando api_id=%d param=%s", api_id, parameter)
            await asyncio.wait_for(
                self.conn.datachannel.pub_sub.publish_request_new(sport_topic, payload),
                timeout=1.5,
            )
            return True
        except asyncio.TimeoutError:
            return True
        except Exception as exc:
            logger.error("Error enviando comando SPORT_MOD (api_id=%d): %s", api_id, exc)
            return False

    async def _set_euler_pose(self, roll: float, pitch: float, yaw: float, hold_sec: float) -> bool:
        """
        Inclina el cuerpo del Unitree Go2 en los 3 ejes (Roll, Pitch, Yaw en radianes)
        enviando pulsos suaves de `Euler` (1007) + `BalanceStand` (1002).
        """
        euler_id = UNITREE_SPORT_API_IDS["euler"]
        end_t = time.monotonic() + hold_sec
        while time.monotonic() < end_t:
            if self._emergency_event.is_set():
                return False
            await self._publish_sport_command(
                euler_id,
                parameter={"x": round(roll, 3), "y": round(pitch, 3), "z": round(yaw, 3)},
            )
            if not await self._interruptible_sleep(0.15):
                return False
        return True

    async def _reset_neutral_stand(self) -> None:
        """Devuelve el torso a orientación neutra (0, 0, 0) y postura BalanceStand."""
        await self._publish_sport_command(
            UNITREE_SPORT_API_IDS["euler"],
            parameter={"x": 0.0, "y": 0.0, "z": 0.0},
        )
        await self._publish_sport_command(UNITREE_SPORT_API_IDS["balance_stand"])

    async def _execute_timed_velocity(
        self, vx: float, vy: float, vyaw: float, duration: float
    ) -> bool:
        """Envía pulsos periódicos de velocidad al comando Move (1008) y luego detiene el movimiento."""
        move_api_id = UNITREE_SPORT_API_IDS["move"]
        stop_api_id = UNITREE_SPORT_API_IDS["stop_move"]
        end_time = time.monotonic() + duration

        while time.monotonic() < end_time:
            if self._emergency_event.is_set():
                await self._publish_sport_command(stop_api_id)
                return False
            await self._publish_sport_command(
                move_api_id,
                parameter={"x": vx, "y": vy, "z": vyaw},
            )
            if not await self._interruptible_sleep(0.18):
                await self._publish_sport_command(stop_api_id)
                return False

        await self._publish_sport_command(stop_api_id)
        return True

    # ==========================================================================
    # COREOGRAFÍAS PERSONALIZADAS Y EXPRESIÓN CORPORAL (NO PREDEFINIDAS)
    # ==========================================================================

    async def _choreography_macarena(self) -> bool:
        """
        Coreografía personalizada 'La Macarena':
        1. Brazo derecho / izquierdo al frente (giros rápidos de torso + inclinación).
        2. Manos a la cabeza (mirar arriba con Euler pitch negativo/positivo).
        3. Manos a la cadera + Meneo de cadera (WiggleHips / Roll oscilante).
        4. Salto con giro lateral de 90 grados ('¡Eh, Macarena, aight!').
        """
        asyncio.create_task(self.set_head_led("purple", duration=7))
        await self._publish_sport_command(UNITREE_SPORT_API_IDS["balance_stand"])

        # Compás 1: "Dale a tu cuerpo alegría Macarena" (Inclinaciones laterales + guiñada a derecha e izquierda)
        steps = [
            (0.28, -0.15, 0.35, 0.45),   # Lado derecho adelante
            (-0.28, -0.15, -0.35, 0.45), # Lado izquierdo adelante
            (0.32, 0.20, 0.30, 0.45),    # Hombro derecho arriba
            (-0.32, 0.20, -0.30, 0.45),  # Hombro izquierdo arriba
        ]
        for roll, pitch, yaw, dur in steps:
            if not await self._set_euler_pose(roll, pitch, yaw, dur):
                return False

        # Compás 2: "Que tu cuerpo es pa' darle alegría y cosa buena" (Meneo rápido de caderas con Roll)
        asyncio.create_task(self.set_head_led("yellow", duration=3))
        for _ in range(3):
            if not await self._set_euler_pose(0.42, -0.10, 0.20, 0.28):
                return False
            if not await self._set_euler_pose(-0.42, -0.10, -0.20, 0.28):
                return False

        await self._reset_neutral_stand()

        # Compás 3: WiggleHips nativo + Giro final de 90° ("¡Eh, Macarena!")
        asyncio.create_task(self.set_head_led("green", duration=3))
        await self._publish_sport_command(UNITREE_SPORT_API_IDS["wiggle_hips"])
        if not await self._interruptible_sleep(2.4):
            return False

        await self._execute_timed_velocity(vx=0.0, vy=0.0, vyaw=1.35, duration=1.1)
        await self._reset_neutral_stand()
        return True

    async def _choreography_salsa(self) -> bool:
        """
        Coreografía personalizada 'Salsa / Reggaetón':
        Combina pasos laterales cruzados (CrossStep / vy lateral), oscilación de cadera Euler y giro con swing.
        """
        asyncio.create_task(self.set_head_led("red", duration=6))
        await self._publish_sport_command(UNITREE_SPORT_API_IDS["balance_stand"])

        # Paso lateral izquierda + cadera
        if not await self._execute_timed_velocity(vx=0.0, vy=0.32, vyaw=0.3, duration=0.9):
            return False
        if not await self._set_euler_pose(0.40, 0.18, 0.35, 0.45):
            return False

        # Paso lateral derecha + cadera
        if not await self._execute_timed_velocity(vx=0.0, vy=-0.32, vyaw=-0.3, duration=0.9):
            return False
        if not await self._set_euler_pose(-0.40, -0.18, -0.35, 0.45):
            return False

        # Paso cruzado Go2 Edu (CrossStep 1302) o WiggleHips (1033)
        asyncio.create_task(self.set_head_led("purple", duration=3))
        await self._publish_sport_command(UNITREE_SPORT_API_IDS["cross_step"])
        if not await self._interruptible_sleep(2.5):
            return False

        await self._reset_neutral_stand()
        return True

    async def _gesture_nod_yes(self) -> bool:
        """Mueve la cabeza/torso arriba y abajo diciendo que SÍ (Pitch Euler)."""
        asyncio.create_task(self.set_head_led("green", duration=3))
        await self._publish_sport_command(UNITREE_SPORT_API_IDS["balance_stand"])
        for _ in range(3):
            if not await self._set_euler_pose(0.0, 0.38, 0.0, 0.32):
                return False
            if not await self._set_euler_pose(0.0, -0.35, 0.0, 0.32):
                return False
        await self._reset_neutral_stand()
        return True

    async def _gesture_shake_no(self) -> bool:
        """Gira la cabeza/torso a izquierda y derecha diciendo que NO (Yaw Euler)."""
        asyncio.create_task(self.set_head_led("red", duration=3))
        await self._publish_sport_command(UNITREE_SPORT_API_IDS["balance_stand"])
        for _ in range(3):
            if not await self._set_euler_pose(0.0, 0.0, 0.42, 0.32):
                return False
            if not await self._set_euler_pose(0.0, 0.0, -0.42, 0.32):
                return False
        await self._reset_neutral_stand()
        return True

    async def _gesture_bow(self) -> bool:
        """Hace una reverencia elegante inclinando el torso hacia adelante."""
        asyncio.create_task(self.set_head_led("cyan", duration=3))
        await self._publish_sport_command(UNITREE_SPORT_API_IDS["balance_stand"])
        if not await self._set_euler_pose(0.0, 0.45, 0.0, 1.8):
            return False
        await self._reset_neutral_stand()
        return True

    async def _gesture_sniff(self) -> bool:
        """Baja el hocico al suelo y hace barridos cortos simulando olfatear como un sabueso."""
        asyncio.create_task(self.set_head_led("yellow", duration=3))
        await self._publish_sport_command(UNITREE_SPORT_API_IDS["balance_stand"])
        for yaw in (0.25, -0.25, 0.30, -0.30, 0.0):
            if not await self._set_euler_pose(0.0, 0.44, yaw, 0.45):
                return False
        await self._reset_neutral_stand()
        return True

    async def _gesture_look_around(self) -> bool:
        """Escanea la sala mirando hacia arriba a la izquierda, centro y arriba a la derecha."""
        asyncio.create_task(self.set_head_led("yellow", duration=4))
        await self._publish_sport_command(UNITREE_SPORT_API_IDS["balance_stand"])
        poses = [
            (-0.15, -0.28, 0.45, 0.8),
            (0.0, -0.32, 0.0, 0.6),
            (0.15, -0.28, -0.45, 0.8),
            (0.0, 0.0, 0.0, 0.4),
        ]
        for r, p, y, d in poses:
            if not await self._set_euler_pose(r, p, y, d):
                return False
        await self._reset_neutral_stand()
        return True

    async def _gesture_stealth_walk(self) -> bool:
        """Baja el centro de gravedad (BodyHeight) y camina despacio en modo sigilo/acecho."""
        asyncio.create_task(self.set_head_led("purple", duration=4))
        await self._publish_sport_command(
            UNITREE_SPORT_API_IDS["body_height"],
            parameter={"data": -0.10},
        )
        if not await self._interruptible_sleep(0.4):
            return False
        await self._execute_timed_velocity(vx=0.25, vy=0.0, vyaw=0.0, duration=2.4)
        await self._publish_sport_command(
            UNITREE_SPORT_API_IDS["body_height"],
            parameter={"data": 0.0},
        )
        await self._reset_neutral_stand()
        return True

    # ==========================================================================
    # DESPACHADOR DE ACCIONES FÍSICAS
    # ==========================================================================

    async def _send_hardware_action(self, action: str) -> bool:
        """Mapea cada acción o coreografía del catálogo al Unitree Go2."""
        # 1. Desplazamientos por vector de velocidad
        if action == "walk_forward":
            asyncio.create_task(self.set_head_led("cyan", duration=2))
            return await self._execute_timed_velocity(vx=0.45, vy=0.0, vyaw=0.0, duration=1.8)
        if action == "walk_backward":
            asyncio.create_task(self.set_head_led("yellow", duration=2))
            return await self._execute_timed_velocity(vx=-0.38, vy=0.0, vyaw=0.0, duration=1.8)
        if action == "turn_left":
            return await self._execute_timed_velocity(vx=0.0, vy=0.0, vyaw=0.95, duration=1.6)
        if action == "turn_right":
            return await self._execute_timed_velocity(vx=0.0, vy=0.0, vyaw=-0.95, duration=1.6)
        if action == "spin_360":
            asyncio.create_task(self.set_head_led("purple", duration=3))
            return await self._execute_timed_velocity(vx=0.0, vy=0.0, vyaw=1.85, duration=3.2)

        # 2. Coreografías compuestas y Expresión Corporal Euler
        if action == "dance_macarena":
            return await self._choreography_macarena()
        if action == "dance_salsa":
            return await self._choreography_salsa()
        if action == "nod_yes":
            return await self._gesture_nod_yes()
        if action == "shake_no":
            return await self._gesture_shake_no()
        if action == "bow":
            return await self._gesture_bow()
        if action == "sniff":
            return await self._gesture_sniff()
        if action == "look_around":
            return await self._gesture_look_around()
        if action == "stealth_walk":
            return await self._gesture_stealth_walk()

        # 3. Levantarse desde sentado o agachado
        if action == "stand_up":
            asyncio.create_task(self.set_head_led("green", duration=2))
            if self.telemetry.posture == "sitting":
                await self._publish_sport_command(UNITREE_SPORT_API_IDS["rise_sit"])
            else:
                await self._publish_sport_command(UNITREE_SPORT_API_IDS["stand_up"])
                await asyncio.sleep(0.8)
                await self._publish_sport_command(UNITREE_SPORT_API_IDS["balance_stand"])
            return True

        # 4. Comandos directos de SPORT_CMD (Hello, Heart, Dance1, Dance2, MoonWalk, Scrape, Content, etc.)
        led_colors = {
            "hello": "green",
            "heart": "red",
            "dance1": "purple",
            "dance2": "purple",
            "moonwalk": "cyan",
            "wiggle_hips": "yellow",
            "content": "green",
            "scrape": "cyan",
            "front_jump": "yellow",
            "front_pounce": "red",
        }
        if action in led_colors:
            asyncio.create_task(self.set_head_led(led_colors[action], duration=3))

        api_id = UNITREE_SPORT_API_IDS.get(action)
        if api_id is None:
            logger.warning("Sin mapeo SPORT_CMD para '%s'", action)
            return False

        return await self._publish_sport_command(api_id)

    async def _send_hardware_emergency_stop(self) -> None:
        """Detiene inmediatamente cualquier movimiento, enciende LED rojo y pone BalanceStand seguro."""
        if not self.conn or not self.telemetry.connected:
            return
        asyncio.create_task(self.set_head_led("red", duration=5))
        await self._publish_sport_command(UNITREE_SPORT_API_IDS["stop_move"])
        await asyncio.sleep(0.08)
        await self._reset_neutral_stand()

    async def _send_hardware_velocity(self, vx: float, vy: float, vyaw: float) -> None:
        if not self.conn or not self.telemetry.connected:
            return
        if abs(vx) < 0.02 and abs(vy) < 0.02 and abs(vyaw) < 0.02:
            await self._publish_sport_command(UNITREE_SPORT_API_IDS["stop_move"])
        else:
            await self._publish_sport_command(
                UNITREE_SPORT_API_IDS["move"],
                parameter={"x": vx, "y": vy, "z": vyaw},
            )


def create_robot_controller(settings: Optional[Settings] = None) -> BaseRobotController:
    """Factoría que instancia el controlador adecuado según `ROBOT_MODE` en `.env`."""
    cfg = settings or get_settings()
    if cfg.robot_mode.lower() == "webrtc":
        logger.info("Modo seleccionado: WEBRTC (Robot Unitree Go2 real).")
        return WebRTCRobotController(cfg)
    logger.info("Modo seleccionado: MOCK (Simulador de Unitree Go2).")
    return MockRobotController(cfg)
