"""
Controlador del Robot Cuadrúpedo Unitree Go2.
Incluye:
- Clase abstracta BaseRobotController.
- Implementación real WebRTCRobotController con unitree_webrtc_connect (SportClient + Telemetría + IMU Touch).
- Implementación simulada MockRobotController para pruebas completas sin hardware.
- Parada de emergencia inmediata y bloqueo de acrobacias con batería baja (<25%).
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

# Catálogo cerrado de acciones permitidas por el cerebro y la UI
VALID_ACTIONS: tuple[str, ...] = (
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
    "none",
)

# Duración estimada (en segundos) de cada acción física para encadenar secuencias con seguridad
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
    "turn_left": 2.0,
    "turn_right": 2.0,
    "walk_forward": 2.2,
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
    "none": "Mantener posición",
}

# Códigos de API del SportClient de Unitree Go2 ( protocolo DDS / WebRTC SPORT_MOD )
UNITREE_SPORT_API_IDS: Dict[str, int] = {
    "damp": 1001,
    "balance_stand": 1002,
    "stop_move": 1003,
    "stand_up": 1004,
    "stand_down": 1005,
    "recovery_stand": 1006,
    "move": 1008,
    "sit": 1009,
    "rise_sit": 1010,
    "hello": 1016,
    "stretch": 1017,
    "dance1": 1022,
    "dance2": 1023,
    "front_jump": 1031,
    "wiggle_hips": 1033,
    "heart": 1036,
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
    posture: str = "standing"  # "standing", "sitting", "down", "emergency_stopped"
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
        self._last_touch_time: float = 0.0

    def register_touch_callback(self, callback: TouchCallback) -> None:
        """Registra un callback asíncrono que se dispara cuando el IMU detecta un toque físico."""
        self._touch_callbacks.append(callback)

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
        """Envía el comando de bajo nivel al robot (WebRTC o Mock)."""

    @abstractmethod
    async def _send_hardware_emergency_stop(self) -> None:
        """Envía parada inmediata y postura segura al hardware."""

    async def simulate_touch(self, intensity: float = 5.2) -> None:
        """Permite simular un toque en el lomo desde la UI (en modo mock o pruebas)."""
        self.telemetry.imu_accel = [0.4, -0.3, 9.81 + intensity]
        await self._notify_touch_detected(intensity)
        await asyncio.sleep(0.3)
        self.telemetry.imu_accel = [0.0, 0.0, 9.81]

    async def _interruptible_sleep(self, duration: float) -> bool:
        """
        Espera `duration` segundos comprobando cada 80 ms si se activó la parada de emergencia.
        Devuelve True si completó la espera normalmente, False si fue interrumpida.
        """
        end_time = time.monotonic() + duration
        while time.monotonic() < end_time:
            if self._emergency_event.is_set():
                return False
            remaining = end_time - time.monotonic()
            await asyncio.sleep(min(0.08, max(0.01, remaining)))
        return not self._emergency_event.is_set()

    async def execute_action(self, action: str) -> Dict[str, Any]:
        """
        Ejecuta una única acción validando seguridad (batería, emergencia y catálogo).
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
        if action == "front_jump" and self.telemetry.battery_level < self.settings.min_safe_jump_battery:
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

        # Si el robot estaba sentado y va a caminar, girar, bailar o saltar, lo levantamos antes
        needs_standing = action in {
            "walk_forward",
            "turn_left",
            "turn_right",
            "dance1",
            "dance2",
            "front_jump",
            "wiggle_hips",
        }
        if needs_standing and self.telemetry.posture == "sitting":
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

        ok = await self._send_hardware_action(action)
        completed = await self._interruptible_sleep(duration)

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

                # Pausa de estabilización entre acrobacias encadenadas
                if idx < len(filtered) - 1:
                    if not await self._interruptible_sleep(0.45):
                        break

        return results

    async def emergency_stop(self) -> Dict[str, Any]:
        """
        PARADA DE EMERGENCIA INMEDIATA:
        1. Activa el flag de emergencia para abortar cualquier sleep o secuencia en curso.
        2. Envía comando de parada de movimiento y postura segura (BalanceStand / StandDown).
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
    Simula batería, oscilaciones suaves del IMU, tiempos reales de acrobacias y logs en consola.
    """

    def __init__(self, settings: Optional[Settings] = None) -> None:
        super().__init__(settings)
        self._bg_task: Optional[asyncio.Task] = None

    async def connect(self) -> bool:
        logger.info("🤖 [MOCK] Inicializando simulador del Unitree Go2...")
        await asyncio.sleep(0.3)
        self.telemetry.connected = True
        self.telemetry.mode = "mock"
        self.telemetry.battery_level = 92
        self.telemetry.temperature_c = 37.0
        self.telemetry.posture = "standing"
        self.telemetry.current_action = "idle"
        self._bg_task = asyncio.create_task(self._simulate_telemetry_loop())
        logger.info("🤖 [MOCK] Unitree Go2 Simulado CONECTADO (Batería: %d%%).", self.telemetry.battery_level)
        return True

    async def disconnect(self) -> None:
        if self._bg_task and not self._bg_task.done():
            self._bg_task.cancel()
        self.telemetry.connected = False
        logger.info("🤖 [MOCK] Simulador desconectado.")

    async def _simulate_telemetry_loop(self) -> None:
        """Actualiza suavemente los sensores simulados de IMU y temperatura."""
        t0 = time.monotonic()
        try:
            while True:
                await asyncio.sleep(0.5)
                elapsed = time.monotonic() - t0
                if self.telemetry.is_moving:
                    ax = round(random.uniform(-1.4, 1.4), 2)
                    ay = round(random.uniform(-1.4, 1.4), 2)
                    az = round(9.81 + random.uniform(-1.8, 2.1), 2)
                    self.telemetry.temperature_c = round(min(48.0, self.telemetry.temperature_c + 0.03), 1)
                else:
                    ax = round(0.05 * math.sin(elapsed), 2)
                    ay = round(0.05 * math.cos(elapsed), 2)
                    az = round(9.81 + 0.04 * math.sin(elapsed * 2), 2)
                    self.telemetry.temperature_c = round(max(36.5, self.telemetry.temperature_c - 0.01), 1)

                self.telemetry.imu_accel = [ax, ay, az]
        except asyncio.CancelledError:
            pass

    async def _send_hardware_action(self, action: str) -> bool:
        label = ACTION_LABELS_ES.get(action, action)
        logger.info("🐕 [MOCK -> SPORT_CLIENT] Ejecutando comando: %s (%s)", action.upper(), label)
        # Simular un pequeño consumo de batería en acrobacias intensas
        if action in {"front_jump", "dance1", "dance2"} and self.telemetry.battery_level > 5:
            self.telemetry.battery_level = max(5, self.telemetry.battery_level - 1)
        return True

    async def _send_hardware_emergency_stop(self) -> None:
        logger.warning("🛑 [MOCK -> SPORT_CLIENT] StopMove (1003) + BalanceStand (1002) enviados al simulador.")

    def set_mock_battery(self, level: int) -> None:
        """Permite cambiar el nivel de batería en el simulador para probar el bloqueo de seguridad (<25%)."""
        self.telemetry.battery_level = max(1, min(100, int(level)))
        logger.info("🔋 [MOCK] Nivel de batería ajustado manualmente a %d%%", self.telemetry.battery_level)


class WebRTCRobotController(BaseRobotController):
    """
    Controlador real para Unitree Go2 (Air / Pro / Edu) mediante `unitree_webrtc_connect`.
    Soporta modos LocalSTA, LocalAP y Remote, telemetría BMS/IMU y detección de toques físicos.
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
            return await self._connect_Unlocked()

    async def _connect_Unlocked(self) -> bool:
        try:
            from unitree_webrtc_connect.webrtc_driver import (
                UnitreeWebRTCConnection,
                WebRTCConnectionMethod,
            )
            from unitree_webrtc_connect.constants import RTC_TOPIC, SPORT_CMD

            self._RTC_TOPIC = RTC_TOPIC
            if isinstance(SPORT_CMD, dict):
                self._SPORT_CMD.update({k.lower(): v for k, v in SPORT_CMD.items()})
        except ImportError as exc:
            logger.error(
                "No se pudo cargar 'unitree_webrtc_connect' (%s). "
                "Nota Windows 11: Si aparece '[WinError 4551] Control de aplicaciones inteligentes bloqueó este archivo' "
                "al cargar 'pylibsrtp', desactiva 'Control de aplicaciones inteligentes' en Seguridad de Windows -> "
                "Control de aplicaciones y navegadores para usar WebRTC real, o usa ROBOT_MODE=mock.",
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

            # Verificar si la IP configurada responde en el puerto 9991; si no, buscar en la tabla ARP
            def _find_reachable_go2_ip(configured_ip: str) -> str:
                candidates = [configured_ip]
                try:
                    import subprocess, re
                    arp_out = subprocess.check_output(["arp", "-a"], encoding="cp850", errors="ignore", timeout=2)
                    for match in re.findall(r"(\d+\.\d+\.\d+\.\d+)", arp_out):
                        if not match.startswith(("127.", "224.", "231.", "239.", "255.")) and not match.endswith(".255"):
                            if match not in candidates:
                                candidates.append(match)
                except Exception:
                    pass

                for cand in candidates:
                    try:
                        r = requests.post(f"http://{cand}:9991/con_notify", timeout=0.8)
                        if r.status_code == 200:
                            return cand
                    except Exception:
                        continue
                return configured_ip

            target_ip = await asyncio.to_thread(_find_reachable_go2_ip, target_ip)
            logger.info("🎯 IP del Unitree Go2 verificada en puerto 9991: %s", target_ip)

            # Obtener clave AES-128 (necesaria para Go2 con firmware >= 1.1.15 que responde data2=3)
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
                # Si tenemos la IP verificada en el puerto 9991, conectamos directo por IP (evita multicast lento)
                self.conn = UnitreeWebRTCConnection(
                    WebRTCConnectionMethod.LocalSTA,
                    ip=target_ip,
                    aes_128_key=aes_key or None,
                )

            await self.conn.connect()
            self.telemetry.connected = True
            self.telemetry.mode = "webrtc"

            # Asegurar que el MOTION_SWITCHER del Unitree Go2 esté en modo "normal"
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

            logger.info("✅ Conexión WebRTC establecida con éxito con el Unitree Go2.")
            return True

        except Exception as exc:
            logger.error("❌ Error al conectar con el Unitree Go2 vía WebRTC: %s", exc)
            self.telemetry.connected = False
            return False

    def _fetch_aes_key_from_cloud(self, email: str, password: str) -> str:
        """
        Obtiene automáticamente la clave AES-128 del Unitree Go2 (requerida en firmware >= 1.1.15 con data2=3)
        usando el email y contraseña de la app móvil Unitree Go2.
        """
        try:
            from unitree_webrtc_connect.unitree_cloud import UnitreeCloud

            for region in ("global", "cn"):
                try:
                    cloud = UnitreeCloud(region=region, device_type="Go2")
                    cloud.login_email(email, password)
                    devices = cloud.list_devices()
                    for dev in devices:
                        if dev.key:
                            logger.info(
                                "🔑 Clave AES-128 obtenida de UnitreeCloud para el robot SN=%s (%s): %s",
                                dev.sn,
                                dev.alias or dev.model,
                                dev.key,
                            )
                            return dev.key
                except Exception as reg_exc:
                    logger.debug("Intento UnitreeCloud (%s): %s", region, reg_exc)
        except Exception as exc:
            logger.error("No se pudo obtener la clave AES-128 desde UnitreeCloud: %s", exc)
        return ""

    async def disconnect(self) -> None:
        if self.conn is not None:
            try:
                if hasattr(self.conn, "disconnect"):
                    await self.conn.disconnect()
            except Exception as exc:
                logger.debug("Aviso al cerrar conexión WebRTC: %s", exc)
        self.telemetry.connected = False
        logger.info("🔌 Conexión WebRTC con Unitree Go2 cerrada.")

    def _on_low_state_message(self, message: Dict[str, Any]) -> None:
        """
        Callback del canal `LOW_STATE`: extrae estado de batería (BMS), temperatura e IMU.
        Detecta picos bruscos en el acelerómetro cuando el robot está en reposo (reacción al toque).
        """
        try:
            data = message.get("data", message)
            if isinstance(data, str):
                data = json.loads(data)

            # 1. Batería (BMS state)
            bms = data.get("bms_state") or data.get("bms") or {}
            soc = bms.get("soc")
            if isinstance(soc, (int, float)) and 0 <= soc <= 100:
                self.telemetry.battery_level = int(soc)

            # 2. Temperatura media de motores si está disponible
            motors = data.get("motor_state", [])
            if isinstance(motors, list) and motors:
                temps = [m.get("temperature", 0) for m in motors if isinstance(m, dict) and "temperature" in m]
                if temps:
                    self.telemetry.temperature_c = round(sum(temps) / len(temps), 1)

            # 3. IMU y detección de toque físico en el lomo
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

                # Magnitud total de aceleración respecto a la gravedad (~9.81 m/s²)
                norm = math.sqrt(ax * ax + ay * ay + az * az)
                delta = abs(norm - 9.81)
                if delta >= self.settings.imu_touch_threshold and not self.telemetry.is_moving:
                    asyncio.create_task(self._notify_touch_detected(delta))

        except Exception as exc:
            logger.debug("Error procesando LOW_STATE: %s", exc)

    def _on_sport_state_message(self, message: Dict[str, Any]) -> None:
        """Callback del canal `LF_SPORT_MOD_STATE`."""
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
                    if delta >= self.settings.imu_touch_threshold and not self.telemetry.is_moving:
                        asyncio.create_task(self._notify_touch_detected(delta))
        except Exception as exc:
            logger.debug("Error procesando LF_SPORT_MOD_STATE: %s", exc)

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
                timeout=2.5,
            )
            return True
        except asyncio.TimeoutError:
            # El mensaje ya fue enviado por channel.send(); el timeout es solo del ACK opcional
            return True
        except Exception as exc:
            logger.error("Error enviando comando SPORT_MOD (api_id=%d): %s", api_id, exc)
            return False

    async def _send_hardware_action(self, action: str) -> bool:
        """Mapea cada acción del catálogo a su correspondiente comando en `SportClient`."""
        # Acciones de desplazamiento con vector de velocidad (Move: api_id 1008)
        if action == "walk_forward":
            return await self._execute_timed_velocity(vx=0.45, vy=0.0, vyaw=0.0, duration=1.8)
        if action == "turn_left":
            return await self._execute_timed_velocity(vx=0.0, vy=0.0, vyaw=0.85, duration=1.6)
        if action == "turn_right":
            return await self._execute_timed_velocity(vx=0.0, vy=0.0, vyaw=-0.85, duration=1.6)

        # Si se pide levantarse desde sentado, enviamos RiseSit (1010) o StandUp (1004) + BalanceStand (1002)
        if action == "stand_up":
            if self.telemetry.posture == "sitting":
                await self._publish_sport_command(UNITREE_SPORT_API_IDS["rise_sit"])
            else:
                await self._publish_sport_command(UNITREE_SPORT_API_IDS["stand_up"])
                await asyncio.sleep(0.8)
                await self._publish_sport_command(UNITREE_SPORT_API_IDS["balance_stand"])
            return True

        api_id = UNITREE_SPORT_API_IDS.get(action)
        if api_id is None:
            logger.warning("Sin mapeo SPORT_CMD para '%s'", action)
            return False

        return await self._publish_sport_command(api_id)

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
            await asyncio.sleep(0.2)

        await self._publish_sport_command(stop_api_id)
        return True

    async def _send_hardware_emergency_stop(self) -> None:
        """Detiene inmediatamente cualquier movimiento y coloca al robot en BalanceStand seguro."""
        if not self.conn or not self.telemetry.connected:
            return
        await self._publish_sport_command(UNITREE_SPORT_API_IDS["stop_move"])
        await asyncio.sleep(0.1)
        await self._publish_sport_command(UNITREE_SPORT_API_IDS["balance_stand"])


def create_robot_controller(settings: Optional[Settings] = None) -> BaseRobotController:
    """Factoría que instancia el controlador adecuado según `ROBOT_MODE` en `.env`."""
    cfg = settings or get_settings()
    if cfg.robot_mode.lower() == "webrtc":
        logger.info("Modo seleccionado: WEBRTC (Robot Unitree Go2 real).")
        return WebRTCRobotController(cfg)
    logger.info("Modo seleccionado: MOCK (Simulador de Unitree Go2).")
    return MockRobotController(cfg)
