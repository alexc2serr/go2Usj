"""
Controlador Aislado para el Cuadrúpedo Industrial con Ruedas Unitree A2-W (Wheeled Quadruped).
Autor: Alejandro Serrano - Universidad San Jorge (USJ)

GARANTÍA DE AISLAMIENTO RESPECTO AL UNITREE GO2:
- Este módulo NO modifica ni comparte ninguna variable de conexión, IP, sesión ni clave con el Go2.
- Lee exclusivamente las variables `A2W_*` de `Settings`, manteniendo intacta la configuración del Go2.

Modos soportados (`A2W_MODE`):
1. `mock`   : Simulador completo del cuadrúpedo con ruedas Unitree A2-W.
2. `webrtc` : Conexión inalámbrica Wi-Fi al punto de acceso directo del robot (ej. `A2_11900` -> `192.168.12.1`)
              o en red local `LocalSTA` mediante `unitree_webrtc_connect` (auto-detectando puertos `9991` y `8081`
              y soportando handshake legacy, `data2=2` y `data2=3` con `A2W_AES_KEY`).
3. `dds`    : Conexión por cable Ethernet (`192.168.123.x`) mediante `unitree_sdk2py.a2.sport.sport_client.SportClient`.
"""

import asyncio
import json
import logging
import math
import random
import time
from typing import Any, Dict, Optional

from src.config import Settings, get_settings
from src.robot_controller import ACTION_LABELS_ES, UNITREE_SPORT_API_IDS, BaseRobotController

logger = logging.getLogger("unitree.a2w")

# Códigos RPC del servicio `sport` (`rt/api/sport/request`) en Unitree A2 / A2-W
A2W_SPORT_API_IDS: Dict[str, int] = {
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
    "speed_level": 1015,
}


class MockA2WController(BaseRobotController):
    """Simulador completo del cuadrúpedo con ruedas Unitree A2-W."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        super().__init__(settings)
        self.telemetry.mode = "mock"
        self._bg_task: Optional[asyncio.Task] = None

    async def connect(self) -> bool:
        logger.info("🛞 [A2W-MOCK] Inicializando simulador del Unitree A2-W (Wheeled Quadruped)...")
        await asyncio.sleep(0.15)
        self.telemetry.connected = True
        self.telemetry.mode = "mock"
        self.telemetry.battery_level = 94
        self.telemetry.temperature_c = 35.0
        self.telemetry.posture = "standing"
        self.telemetry.current_action = "idle"
        self.telemetry.led_color = "yellow"
        if self._bg_task is None or self._bg_task.done():
            self._bg_task = asyncio.create_task(self._simulate_a2w_loop())
        logger.info("🛞 [A2W-MOCK] Unitree A2-W Simulado CONECTADO (Batería: %d%%).", self.telemetry.battery_level)
        return True

    async def disconnect(self) -> None:
        if self._bg_task and not self._bg_task.done():
            self._bg_task.cancel()
        self.telemetry.connected = False
        logger.info("🛞 [A2W-MOCK] Simulador del Unitree A2-W desconectado.")

    async def _simulate_a2w_loop(self) -> None:
        t0 = time.monotonic()
        try:
            while True:
                await asyncio.sleep(0.25)
                elapsed = time.monotonic() - t0
                act = self.telemetry.current_action
                if self.telemetry.is_moving:
                    self.telemetry.imu_accel = [
                        round(random.uniform(-1.1, 1.1), 2),
                        round(random.uniform(-1.1, 1.1), 2),
                        round(9.81 + random.uniform(-1.2, 1.4), 2),
                    ]
                    self.telemetry.temperature_c = round(min(47.0, self.telemetry.temperature_c + 0.02), 1)
                    if act == "nod_yes":
                        self.telemetry.imu_rpy = [0.0, round(0.32 * math.sin(elapsed * 8.0), 3), 0.0]
                    elif act in ("shake_no", "look_around"):
                        self.telemetry.imu_rpy = [0.0, 0.0, round(0.38 * math.sin(elapsed * 8.0), 3)]
                    elif act in ("bow", "sniff"):
                        self.telemetry.imu_rpy = [0.0, 0.36, 0.0]
                    elif act in ("dance_macarena", "dance_salsa", "dance1", "dance2", "wiggle_hips"):
                        self.telemetry.imu_rpy = [
                            round(0.34 * math.sin(elapsed * 7.5), 3),
                            round(0.16 * math.cos(elapsed * 4.0), 3),
                            round(0.28 * math.sin(elapsed * 4.0), 3),
                        ]
                else:
                    self.telemetry.imu_accel = [
                        round(0.03 * math.sin(elapsed), 2),
                        round(0.03 * math.cos(elapsed), 2),
                        9.81,
                    ]
                    self.telemetry.imu_rpy = [0.0, 0.0, 0.0]
        except asyncio.CancelledError:
            pass

    async def _send_hardware_action(self, action: str) -> bool:
        label = ACTION_LABELS_ES.get(action, action)
        logger.info("🛞 [A2W-MOCK -> SPORT_CLIENT] Ejecutando en A2-W: %s (%s)", action.upper(), label)
        return True

    async def _send_hardware_emergency_stop(self) -> None:
        self.telemetry.led_color = "red"
        self.telemetry.imu_rpy = [0.0, 0.0, 0.0]
        logger.warning("🛑 [A2W-MOCK] StopMove (1003) + BalanceStand (1002) ejecutados en A2-W.")

    async def _send_hardware_velocity(self, vx: float, vy: float, vyaw: float) -> None:
        logger.debug("🛞 [A2W-MOCK TELEOP] Move sobre ruedas(vx=%.2f, vy=%.2f, vyaw=%.2f)", vx, vy, vyaw)

    def set_mock_battery(self, level: int) -> None:
        self.telemetry.battery_level = max(1, min(100, int(level)))


class A2WRobotController(BaseRobotController):
    """
    Controlador real para el Cuadrúpedo Industrial con Ruedas Unitree A2-W.
    Soporta tanto conexión inalámbrica `webrtc` (Wi-Fi `A2_XXXXX` / `192.168.12.1` o Hotspot)
    como conexión directa `dds` por Ethernet (`unitree_sdk2py.a2.sport.sport_client.SportClient`).
    """

    def __init__(self, settings: Optional[Settings] = None, transport_mode: str = "webrtc") -> None:
        super().__init__(settings)
        self.transport_mode = transport_mode.lower()
        self.telemetry.mode = self.transport_mode
        self.conn: Any = None
        self._dds_sport_client: Any = None
        self._connect_lock = asyncio.Lock()
        self._RTC_TOPIC: Dict[str, str] = {}

    async def connect(self) -> bool:
        async with self._connect_lock:
            if self.telemetry.connected:
                return True
            if self.transport_mode == "dds":
                return await self._connect_dds()
            return await self._connect_webrtc()

    def prefetch_cloud_key(self) -> tuple[str, str]:
        """
        Descarga y guarda en `.env` la `A2W_AES_KEY` usando exclusivamente `A2W_EMAIL` y `A2W_PASSWORD`
        (mientras el PC aún tiene internet), sin tocar nada de `UNITREE_*`.
        """
        aes_key = (self.settings.a2w_aes_key or "").strip()
        sn = (self.settings.a2w_serial_number or "").strip()
        if aes_key:
            return aes_key, sn
        if self.settings.a2w_email and self.settings.a2w_password:
            key, cloud_sn = self._fetch_a2w_aes_key_from_cloud(
                self.settings.a2w_email.strip(),
                self.settings.a2w_password.strip(),
                sn,
            )
            if key:
                self._save_a2w_key_to_env(key, cloud_sn)
                return key, cloud_sn
        return "", ""

    # ==========================================================================
    # TRANSPORTE 1: ETHERNET / CYCLONEDDS (`unitree_sdk2py.a2`)
    # ==========================================================================

    async def _connect_dds(self) -> bool:
        try:
            from unitree_sdk2py.a2.sport.sport_client import SportClient
            from unitree_sdk2py.core.channel import ChannelFactoryInitialize

            iface = self.settings.a2w_dds_interface.strip() or "eth0"
            logger.info("🔌 [A2W-DDS] Inicializando CycloneDDS para A2-W en interfaz '%s'...", iface)
            await asyncio.to_thread(ChannelFactoryInitialize, 0, iface)

            self._dds_sport_client = SportClient()
            self._dds_sport_client.SetTimeout(5.0)
            await asyncio.to_thread(self._dds_sport_client.Init)

            self.telemetry.connected = True
            self.telemetry.mode = "dds"
            logger.info("✅ [A2W-DDS] SportClient de Unitree A2-W conectado por DDS.")
            return True
        except Exception as exc:
            logger.error(
                "❌ Error conectando al Unitree A2-W por DDS (%s). "
                "Verifica `unitree_sdk2py` o usa modo `webrtc` conectado a la Wi-Fi A2_XXXXX.",
                exc,
            )
            self.telemetry.connected = False
            return False

    # ==========================================================================
    # TRANSPORTE 2: WI-FI WEBRTC (`A2_11900` -> `192.168.12.1` o `LocalSTA`)
    # ==========================================================================

    async def _connect_webrtc(self) -> bool:
        try:
            from unitree_webrtc_connect.constants import RTC_TOPIC
            from unitree_webrtc_connect.webrtc_driver import (
                UnitreeWebRTCConnection,
                WebRTCConnectionMethod,
            )
            import aioice.ice as _aioice_ice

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
        except ImportError as exc:
            logger.error("No se pudo importar 'unitree_webrtc_connect' para A2-W: %s", exc)
            return False

        method_str = self.settings.a2w_connection_method
        configured_ip = self.settings.a2w_ip.strip() or "192.168.12.1"
        sn = self.settings.a2w_serial_number.strip()

        logger.info(
            "📡 [A2W-WEBRTC] Buscando Unitree A2-W por Wi-Fi (Método=%s, IP inicial=%s)...",
            method_str,
            configured_ip,
        )

        try:
            import socket

            # Sondear los candidatos habituales del A2-W (AP 192.168.12.1, subred interna 192.168.123.x y ARP)
            # ignorando la IP configurada del Go2 si fuera distinta de 192.168.12.1
            go2_sta_ip = self.settings.unitree_ip.strip()

            def _discover_a2w_signaling_ip() -> Optional[str]:
                candidates = [configured_ip, "192.168.12.1", "192.168.123.161", "192.168.123.18"]
                try:
                    import re
                    import subprocess

                    arp_out = subprocess.check_output(
                        ["arp", "-a"], encoding="cp850", errors="ignore", timeout=2
                    )
                    for m in re.findall(r"(\d+\.\d+\.\d+\.\d+)", arp_out):
                        if (
                            not m.startswith(("127.", "224.", "231.", "239.", "255."))
                            and not m.endswith(".255")
                            and m not in candidates
                        ):
                            if m == go2_sta_ip and go2_sta_ip != "192.168.12.1":
                                continue
                            candidates.append(m)
                except Exception:
                    pass

                for cand in candidates:
                    if not cand:
                        continue
                    for port in (9991, 8081):
                        try:
                            with socket.create_connection((cand, port), timeout=0.65):
                                logger.info("🎯 [A2W] Puerto de señalización WebRTC %d abierto en %s", port, cand)
                                return cand
                        except OSError:
                            continue

                # Escaneo paralelo rápido de la subred Wi-Fi activa (ej. cuando A2-W está en un hotspot móvil 10.x o 192.168.x)
                try:
                    import concurrent.futures
                    from src.network_utils import get_local_lan_ips

                    local_ip = get_local_lan_ips()[0]
                    parts = local_ip.split(".")
                    if len(parts) == 4 and not local_ip.startswith("127."):
                        prefix = f"{parts[0]}.{parts[1]}.{parts[2]}."

                        def _probe_host(h: int) -> Optional[str]:
                            ip_c = f"{prefix}{h}"
                            if ip_c == local_ip or (ip_c == go2_sta_ip and go2_sta_ip != "192.168.12.1"):
                                return None
                            for p in (9991, 8081):
                                try:
                                    with socket.create_connection((ip_c, p), timeout=0.28):
                                        return ip_c
                                except OSError:
                                    pass
                            return None

                        with concurrent.futures.ThreadPoolExecutor(max_workers=48) as pool:
                            for found in pool.map(_probe_host, range(1, 255)):
                                if found:
                                    logger.info("🎯 [A2W] Robot A2-W descubierto automáticamente en la subred: %s", found)
                                    return found
                except Exception:
                    pass

                return None

            reachable_ip = await asyncio.to_thread(_discover_a2w_signaling_ip)
            if not reachable_ip and method_str != "Remote":
                logger.warning(
                    "⚠️ [A2W] No se encontró ningún puerto WebRTC (9991/8081) abierto para el A2-W. "
                    "Conecta el Wi-Fi del PC a la red del robot (ej. 'A2_11900') o vincúlalo a tu hotspot."
                )
                self.telemetry.connected = False
                return False

            aes_key = (self.settings.a2w_aes_key or "").strip()
            if not aes_key and self.settings.a2w_email and self.settings.a2w_password:
                aes_key, cloud_sn = await asyncio.to_thread(
                    self._fetch_a2w_aes_key_from_cloud,
                    self.settings.a2w_email.strip(),
                    self.settings.a2w_password.strip(),
                    sn,
                )
                if aes_key:
                    # Persistir en .env bajo A2W_AES_KEY (sin tocar jamás UNITREE_AES_KEY)
                    self._save_a2w_key_to_env(aes_key, cloud_sn)
                if not sn and cloud_sn:
                    sn = cloud_sn

            if reachable_ip == "192.168.12.1" and method_str == "LocalAP":
                self.conn = UnitreeWebRTCConnection(
                    WebRTCConnectionMethod.LocalAP,
                    aes_128_key=aes_key or None,
                )
            elif method_str == "Remote":
                self.conn = UnitreeWebRTCConnection(
                    WebRTCConnectionMethod.Remote,
                    serialNumber=sn or None,
                    username=self.settings.a2w_email or None,
                    password=self.settings.a2w_password or None,
                    aes_128_key=aes_key or None,
                    device_type="G1",  # AppName: B2 (Unitree Explore Enterprise)
                )
            else:
                self.conn = UnitreeWebRTCConnection(
                    WebRTCConnectionMethod.LocalSTA,
                    ip=reachable_ip,
                    aes_128_key=aes_key or None,
                )

            await self.conn.connect()
            self.telemetry.connected = True
            self.telemetry.mode = "webrtc"

            try:
                logging.getLogger("aiortc.rtcrtpreceiver").setLevel(logging.ERROR)
                if hasattr(self.conn, "video") and self.conn.video is not None:
                    self.conn.video.add_track_callback(self._on_a2w_video_track)
                    self.conn.video.switchVideoChannel(True)
                if getattr(self.conn, "pc", None) is not None:
                    for transceiver in self.conn.pc.getTransceivers():
                        if (
                            transceiver.kind == "video"
                            and transceiver.receiver is not None
                            and transceiver.receiver.track is not None
                        ):
                            asyncio.create_task(self._on_a2w_video_track(transceiver.receiver.track))
                            break
            except Exception:
                pass

            # Suscribir telemetría BMS e IMU del A2-W
            low_state_topic = self._RTC_TOPIC.get("LOW_STATE", "rt/lf/lowstate")
            sport_state_topic = self._RTC_TOPIC.get("LF_SPORT_MOD_STATE", "rt/lf/sportmodestate")
            self.conn.datachannel.pub_sub.subscribe(low_state_topic, self._on_a2w_state)
            self.conn.datachannel.pub_sub.subscribe(sport_state_topic, self._on_a2w_state)

            logger.info("✅ [A2W-WEBRTC] Conexión WebRTC establecida con éxito con el Unitree A2-W (%s).", reachable_ip)
            return True

        except Exception as exc:
            logger.error("❌ Error conectando con el Unitree A2-W vía WebRTC: %s", exc)
            self.telemetry.connected = False
            return False

    def _fetch_a2w_aes_key_from_cloud(self, email: str, password: str, target_sn: str = "") -> tuple[str, str]:
        """Busca la clave AES-128 exclusiva del A2-W probando los namespaces `B2`, `A2` y `Go2`."""
        try:
            import hashlib
            from curl_cffi import requests as cffi_requests

            for app_ns in ("B2", "A2", "Go2"):
                def _headers(tok: str = "", ns: str = app_ns) -> Dict[str, str]:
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
                        "AppName": ns,
                        "User-Agent": (
                            "Mozilla/5.0 (Linux; Android 14; SM-S931B Build/AP3A.240905.015.A2; wv) "
                            "AppleWebKit/537.36 (KHTML, like Gecko) Version/4.0 Chrome/127.0.6533.103 Mobile Safari/537.36"
                        ),
                    }

                body = {"email": email, "password": hashlib.md5(password.encode()).hexdigest()}
                r1 = cffi_requests.post(
                    "https://global-robot-api.unitree.com/login/email",
                    data=body,
                    headers=_headers(),
                    impersonate="safari15_5",
                    timeout=6,
                )
                if r1.status_code != 200:
                    continue
                tok = r1.json().get("data", {}).get("accessToken", "")
                if not tok:
                    continue
                r2 = cffi_requests.get(
                    "https://global-robot-api.unitree.com/device/bind/list",
                    headers=_headers(tok),
                    impersonate="safari15_5",
                    timeout=6,
                )
                if r2.status_code != 200:
                    continue
                for dev in r2.json().get("data", []) or []:
                    series = str(dev.get("series", "")).upper()
                    sn_val = str(dev.get("sn", ""))
                    if target_sn and sn_val != target_sn:
                        continue
                    if not target_sn and "GO2" in series:
                        continue
                    if dev.get("key"):
                        logger.info("🔑 [A2W] Clave AES-128 descargada para %s (SN=%s)", series, sn_val)
                        return str(dev["key"]), sn_val
        except Exception as exc:
            logger.error("Error consultando clave AES del A2-W en la nube: %s", exc)
        return "", ""

    def _save_a2w_key_to_env(self, aes_key: str, sn_val: str = "") -> None:
        """Guarda A2W_AES_KEY en .env para que funcione offline cuando te conectes a A2_11900 (sin internet)."""
        try:
            from pathlib import Path

            env_path = Path(__file__).resolve().parent.parent / ".env"
            if not env_path.exists():
                return
            lines = env_path.read_text(encoding="utf-8").splitlines()
            new_lines = []
            replaced_key = False
            replaced_sn = False
            for line in lines:
                if line.startswith("A2W_AES_KEY="):
                    new_lines.append(f"A2W_AES_KEY={aes_key}")
                    replaced_key = True
                elif sn_val and line.startswith("A2W_SERIAL_NUMBER=") and not line.split("=", 1)[1].strip():
                    new_lines.append(f"A2W_SERIAL_NUMBER={sn_val}")
                    replaced_sn = True
                else:
                    new_lines.append(line)
            if not replaced_key:
                new_lines.append(f"A2W_AES_KEY={aes_key}")
            if sn_val and not replaced_sn and not any(l.startswith("A2W_SERIAL_NUMBER=") for l in new_lines):
                new_lines.append(f"A2W_SERIAL_NUMBER={sn_val}")
            env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
            self.settings.a2w_aes_key = aes_key
            logger.info("💾 [A2W] A2W_AES_KEY guardada en .env (lista para funcionar sin internet en A2_11900).")
        except Exception as exc:
            logger.debug("No se pudo guardar A2W_AES_KEY en .env: %s", exc)

    def _on_a2w_state(self, message: Dict[str, Any]) -> None:
        try:
            data = message.get("data", message)
            if isinstance(data, str):
                data = json.loads(data)
            bms = data.get("bms_state") or data.get("bms") or {}
            soc = bms.get("soc")
            if isinstance(soc, (int, float)) and 0 <= soc <= 100:
                self.telemetry.battery_level = int(soc)
            imu = data.get("imu_state") or data.get("imu") or {}
            accel = imu.get("accelerometer")
            rpy = imu.get("rpy")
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
        except Exception:
            pass

    async def _on_a2w_video_track(self, track: Any) -> None:
        if getattr(self, "_video_reader_active", False):
            return
        self._video_reader_active = True
        logger.info("📹 ¡Stream de vídeo WebRTC de la cámara frontal del Unitree A2-W EN LÍNEA!")
        try:
            while self.telemetry.connected:
                frame = await track.recv()
                self.latest_video_frame = frame.to_ndarray(format="bgr24")
                self.latest_video_ts = time.monotonic()
        except Exception:
            pass
        finally:
            self._video_reader_active = False

    async def disconnect(self) -> None:
        self.telemetry.connected = False
        self._video_reader_active = False
        self.latest_video_frame = None
        if self.conn is not None:
            try:
                await self.conn.disconnect()
            except Exception:
                pass
            self.conn = None
        self.telemetry.connected = False
        logger.info("🔌 Conexión con el Unitree A2-W cerrada.")

    # ==========================================================================
    # PUBLICACIÓN DE COMANDOS AL UNITREE A2-W (WEBRTC O DDS)
    # ==========================================================================

    async def _publish_a2w_sport(self, api_id: int, parameter: Optional[Dict[str, Any]] = None) -> bool:
        if self.transport_mode == "dds" and self._dds_sport_client is not None:
            return await self._dispatch_dds_sport(api_id, parameter)

        if not self.conn or not getattr(self.conn, "isConnected", False):
            if not await self.connect():
                return False

        sport_topic = self._RTC_TOPIC.get("SPORT_MOD", "rt/api/sport/request")
        payload: Dict[str, Any] = {"api_id": api_id}
        if parameter is not None:
            payload["parameter"] = parameter

        try:
            logger.info("🛞 [A2W -> SPORT_MOD] api_id=%d param=%s", api_id, parameter)
            await asyncio.wait_for(
                self.conn.datachannel.pub_sub.publish_request_new(sport_topic, payload),
                timeout=1.5,
            )
            return True
        except asyncio.TimeoutError:
            return True
        except Exception as exc:
            logger.error("[A2W] Error enviando api_id=%d: %s", api_id, exc)
            return False

    async def _dispatch_dds_sport(self, api_id: int, parameter: Optional[Dict[str, Any]]) -> bool:
        sc = self._dds_sport_client
        if sc is None:
            return False
        try:
            if api_id == 1001:
                await asyncio.to_thread(sc.Damp)
            elif api_id == 1002:
                await asyncio.to_thread(sc.BalanceStand)
            elif api_id == 1003:
                await asyncio.to_thread(sc.StopMove)
            elif api_id == 1004:
                await asyncio.to_thread(sc.StandUp)
            elif api_id == 1005:
                await asyncio.to_thread(sc.StandDown)
            elif api_id == 1006:
                await asyncio.to_thread(sc.RecoveryStand)
            elif api_id == 1007 and parameter:
                await asyncio.to_thread(
                    sc.Euler,
                    float(parameter.get("x", 0.0)),
                    float(parameter.get("y", 0.0)),
                    float(parameter.get("z", 0.0)),
                )
            elif api_id == 1008 and parameter:
                await asyncio.to_thread(
                    sc.Move,
                    float(parameter.get("x", 0.0)),
                    float(parameter.get("y", 0.0)),
                    float(parameter.get("z", 0.0)),
                )
            return True
        except Exception as exc:
            logger.error("[A2W-DDS] Error en método SportClient (api_id=%d): %s", api_id, exc)
            return False

    async def _set_a2w_euler(self, roll: float, pitch: float, yaw: float, hold_sec: float) -> bool:
        end_t = time.monotonic() + hold_sec
        while time.monotonic() < end_t:
            if self._emergency_event.is_set():
                return False
            await self._publish_a2w_sport(
                A2W_SPORT_API_IDS["euler"],
                {"x": round(roll, 3), "y": round(pitch, 3), "z": round(yaw, 3)},
            )
            if not await self._interruptible_sleep(0.15):
                return False
        return True

    async def _reset_a2w_neutral(self) -> None:
        await self._publish_a2w_sport(A2W_SPORT_API_IDS["euler"], {"x": 0.0, "y": 0.0, "z": 0.0})
        await self._publish_a2w_sport(A2W_SPORT_API_IDS["balance_stand"])

    async def _timed_wheel_move(self, vx: float, vy: float, vyaw: float, duration: float) -> bool:
        end_t = time.monotonic() + duration
        while time.monotonic() < end_t:
            if self._emergency_event.is_set():
                await self._publish_a2w_sport(A2W_SPORT_API_IDS["stop_move"])
                return False
            await self._publish_a2w_sport(
                A2W_SPORT_API_IDS["move"],
                {"x": round(vx, 2), "y": round(vy, 2), "z": round(vyaw, 2)},
            )
            if not await self._interruptible_sleep(0.18):
                await self._publish_a2w_sport(A2W_SPORT_API_IDS["stop_move"])
                return False
        await self._publish_a2w_sport(A2W_SPORT_API_IDS["stop_move"])
        return True

    async def _send_hardware_action(self, action: str) -> bool:
        # 1. Desplazamientos suaves sobre las ruedas motorizadas del A2-W
        if action == "walk_forward":
            return await self._timed_wheel_move(0.55, 0.0, 0.0, 1.8)
        if action == "walk_backward":
            return await self._timed_wheel_move(-0.45, 0.0, 0.0, 1.8)
        if action == "moonwalk":
            # En el A2-W el Moonwalk desliza hacia atrás sobre las ruedas inclinando el chasis
            await self._publish_a2w_sport(A2W_SPORT_API_IDS["euler"], {"x": 0.0, "y": 0.22, "z": 0.0})
            ok = await self._timed_wheel_move(-0.50, 0.0, 0.0, 2.4)
            await self._reset_a2w_neutral()
            return ok
        if action == "turn_left":
            return await self._timed_wheel_move(0.0, 0.0, 0.90, 1.5)
        if action == "turn_right":
            return await self._timed_wheel_move(0.0, 0.0, -0.90, 1.5)
        if action == "spin_360":
            return await self._timed_wheel_move(0.0, 0.0, 1.65, 3.6)

        # 2. Posturas base A2-W
        if action == "stand_up":
            await self._publish_a2w_sport(A2W_SPORT_API_IDS["stand_up"])
            await asyncio.sleep(0.8)
            return await self._publish_a2w_sport(A2W_SPORT_API_IDS["balance_stand"])
        if action == "sit":
            return await self._publish_a2w_sport(A2W_SPORT_API_IDS["stand_down"])

        # 3. Expresión corporal y Coreografías sobre ruedas usando Euler + giros (100% compatible con A2-W)
        if action == "nod_yes":
            await self._publish_a2w_sport(A2W_SPORT_API_IDS["balance_stand"])
            for _ in range(3):
                if not await self._set_a2w_euler(0.0, 0.30, 0.0, 0.32):
                    return False
                if not await self._set_a2w_euler(0.0, -0.28, 0.0, 0.32):
                    return False
            await self._reset_a2w_neutral()
            return True

        if action == "shake_no":
            await self._publish_a2w_sport(A2W_SPORT_API_IDS["balance_stand"])
            for _ in range(3):
                if not await self._set_a2w_euler(0.0, 0.0, 0.36, 0.32):
                    return False
                if not await self._set_a2w_euler(0.0, 0.0, -0.36, 0.32):
                    return False
            await self._reset_a2w_neutral()
            return True

        if action in ("bow", "hello", "heart", "scrape"):
            # En el A2-W industrial (más pesado y con ruedas) saludamos con reverencia + guiño lateral Euler seguro
            await self._publish_a2w_sport(A2W_SPORT_API_IDS["balance_stand"])
            if not await self._set_a2w_euler(0.22, 0.32, 0.18, 0.8):
                return False
            if not await self._set_a2w_euler(-0.22, 0.32, -0.18, 0.8):
                return False
            await self._reset_a2w_neutral()
            return True

        if action == "sniff":
            await self._publish_a2w_sport(A2W_SPORT_API_IDS["balance_stand"])
            for y in (0.24, -0.24, 0.24, -0.24):
                if not await self._set_a2w_euler(0.0, 0.34, y, 0.45):
                    return False
            await self._reset_a2w_neutral()
            return True

        if action in ("look_around", "stretch"):
            await self._publish_a2w_sport(A2W_SPORT_API_IDS["balance_stand"])
            for r, p, y in ((-0.15, -0.22, 0.38), (0.0, 0.25, 0.0), (0.15, -0.22, -0.38)):
                if not await self._set_a2w_euler(r, p, y, 0.75):
                    return False
            await self._reset_a2w_neutral()
            return True

        if action == "stealth_walk":
            await self._publish_a2w_sport(A2W_SPORT_API_IDS["body_height"], {"data": -0.08})
            await self._timed_wheel_move(0.35, 0.0, 0.0, 2.2)
            await self._publish_a2w_sport(A2W_SPORT_API_IDS["body_height"], {"data": 0.0})
            await self._reset_a2w_neutral()
            return True

        if action in ("dance_macarena", "dance_salsa", "dance1", "dance2", "wiggle_hips", "content"):
            # Coreografía sobre ruedas del A2-W: oscilaciones rítmicas de chasis + derrape/giro controlado
            await self._publish_a2w_sport(A2W_SPORT_API_IDS["balance_stand"])
            for _ in range(3):
                if not await self._set_a2w_euler(0.32, -0.14, 0.26, 0.38):
                    return False
                if not await self._set_a2w_euler(-0.32, 0.14, -0.26, 0.38):
                    return False
            await self._timed_wheel_move(0.25, 0.0, 1.15, 1.4)
            await self._timed_wheel_move(-0.25, 0.0, -1.15, 1.4)
            await self._reset_a2w_neutral()
            return True

        # Fallback a ID directo si existe
        api_id = UNITREE_SPORT_API_IDS.get(action)
        if api_id is not None:
            return await self._publish_a2w_sport(api_id)
        return True

    async def _send_hardware_velocity(self, vx: float, vy: float, vyaw: float) -> None:
        if abs(vx) < 0.02 and abs(vy) < 0.02 and abs(vyaw) < 0.02:
            await self._publish_a2w_sport(A2W_SPORT_API_IDS["stop_move"])
        else:
            await self._publish_a2w_sport(
                A2W_SPORT_API_IDS["move"],
                {"x": vx, "y": vy, "z": vyaw},
            )

    async def _send_hardware_emergency_stop(self) -> None:
        await self._publish_a2w_sport(A2W_SPORT_API_IDS["stop_move"])
        await asyncio.sleep(0.08)
        await self._reset_a2w_neutral()


def create_a2w_controller(settings: Optional[Settings] = None) -> BaseRobotController:
    """Factoría exclusiva para el Unitree A2-W según `A2W_MODE` en `.env`."""
    cfg = settings or get_settings()
    mode = cfg.a2w_mode.strip().lower()
    if mode in ("webrtc", "dds"):
        logger.info("Modo A2-W seleccionado: %s (Unitree A2-W real).", mode.upper())
        return A2WRobotController(cfg, transport_mode=mode)
    logger.info("Modo A2-W seleccionado: MOCK (Simulador Unitree A2-W).")
    return MockA2WController(cfg)
