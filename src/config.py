"""
Gestión centralizada de configuración usando pydantic-settings.
100% Local: Sin necesidad de API Keys ni conexión a la nube.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal
from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=_ENV_PATH, override=True)


class Settings(BaseSettings):
    """Parámetros de configuración de la aplicación Unitree Go2 AI Voice Assistant."""

    model_config = SettingsConfigDict(
        env_file=str(_ENV_PATH),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- Cerebro IA Local (Sin API Keys) ---
    # Opciones de BRAIN_MODE:
    #   - "local"  : Motor IA Conversacional y Semántico integrado en Python (0 ms red, 100% offline, sin instalar nada extra)
    #   - "ollama" : Usa un LLM local en Ollama (http://localhost:11434) si está corriendo, con fallback instantáneo a "local"
    brain_mode: Literal["local", "ollama"] = Field(
        default="local",
        description="Modo del cerebro IA: 'local' (instantáneo integrado) u 'ollama' (LLM local).",
    )
    ollama_base_url: str = Field(
        default="http://127.0.0.1:11434",
        description="URL local de Ollama si se usa BRAIN_MODE=ollama.",
    )
    ollama_model: str = Field(
        default="qwen2.5:3b",
        description="Modelo local de Ollama (ej. qwen2.5:3b, llama3.2).",
    )

    # --- Control del Robot Unitree Go2 ---
    robot_mode: Literal["webrtc", "mock"] = Field(
        default="mock",
        description="Modo de operación: 'webrtc' para robot físico o 'mock' para simulador.",
    )
    unitree_connection_method: Literal["LocalSTA", "LocalAP", "Remote"] = Field(
        default="LocalSTA",
        description="Método de conexión WebRTC con el Unitree Go2.",
    )
    unitree_ip: str = Field(
        default="192.168.12.1",
        description="Dirección IP del robot Unitree Go2 en la red Wi-Fi.",
    )
    unitree_serial_number: str = Field(
        default="",
        description="Número de serie del Unitree Go2 (opcional en LocalSTA/LocalAP).",
    )
    unitree_aes_key: str = Field(
        default="",
        description="Clave AES-128 (32 hex chars) para firmware Unitree Go2 >= 1.1.15 (data2=3).",
    )
    unitree_email: str = Field(
        default="",
        description="Email de la cuenta de la app Unitree Go2 para obtener automáticamente la clave AES-128.",
    )
    unitree_password: str = Field(
        default="",
        description="Contraseña de la cuenta de la app Unitree Go2 para obtener automáticamente la clave AES-128.",
    )

    # --- Plataforma Activa y Control Aislado Unitree A2-W (Wheeled Quadruped) ---
    active_platform: Literal["go2", "a2w"] = Field(
        default="go2",
        description="Plataforma robótica activa al iniciar ('go2' o 'a2w'). Ambas configuraciones conviven aisladas.",
    )
    a2w_mode: Literal["mock", "webrtc", "dds"] = Field(
        default="mock",
        description="Modo de control del Unitree A2-W ('mock', 'webrtc' por Wi-Fi A2_XXXXX o 'dds' por Ethernet).",
    )
    a2w_connection_method: Literal["LocalAP", "LocalSTA", "Remote"] = Field(
        default="LocalAP",
        description="Método WebRTC del Unitree A2-W ('LocalAP' cuando te conectas a la Wi-Fi A2_11900).",
    )
    a2w_ip: str = Field(
        default="192.168.12.1",
        description="Dirección IP del Unitree A2-W (192.168.12.1 en su Wi-Fi AP A2_XXXXX o 192.168.123.161 por LAN).",
    )
    a2w_serial_number: str = Field(
        default="",
        description="Número de serie opcional del Unitree A2-W.",
    )
    a2w_aes_key: str = Field(
        default="",
        description="Clave AES-128 opcional del Unitree A2-W (si su firmware usa handshake data2=3).",
    )
    a2w_email: str = Field(
        default="",
        description="Email opcional de Unitree Cloud exclusivo para A2-W (si difiere del Go2).",
    )
    a2w_password: str = Field(
        default="",
        description="Contraseña opcional de Unitree Cloud exclusiva para A2-W.",
    )
    a2w_dds_interface: str = Field(
        default="eth0",
        description="Interfaz de red Ethernet para CycloneDDS en Unitree A2-W (ej. eth0, eno1).",
    )

    # --- Seguridad e Interacción Física (IMU) ---
    imu_touch_enabled: bool = Field(
        default=False,
        description="Si es True, reacciona automáticamente a golpes fuertes en el lomo (desactivado por defecto para evitar falsos positivos por vibración de motores).",
    )
    imu_touch_threshold: float = Field(
        default=6.5,
        description="Delta de aceleración en m/s² respecto a 1G (9.81) para detectar un toque físico deliberado.",
    )
    imu_touch_cooldown_sec: float = Field(
        default=8.0,
        description="Tiempo mínimo en segundos entre reacciones automáticas por toque en el IMU.",
    )
    min_safe_jump_battery: int = Field(
        default=25,
        description="Nivel mínimo de batería (%) requerido para permitir saltos (front_jump).",
    )

    # --- Reconocimiento de Voz (STT - faster-whisper) ---
    whisper_model: str = Field(
        default="small",
        description="Tamaño del modelo Faster-Whisper ('tiny', 'base', 'small', 'medium').",
    )
    whisper_device: str = Field(
        default="auto",
        description="Dispositivo de inferencia para Whisper: 'auto', 'cuda' o 'cpu'.",
    )
    whisper_language: str = Field(
        default="es",
        description="Código de idioma para transcripción Whisper.",
    )
    audio_sample_rate: int = Field(
        default=16000,
        description="Frecuencia de muestreo de grabación de micrófono en Hz.",
    )
    vad_silence_duration_sec: float = Field(
        default=1.1,
        description="Segundos de silencio tras hablar para finalizar grabación automática por VAD.",
    )
    vad_energy_threshold: float = Field(
        default=0.018,
        description="Umbral RMS (0.0 a 1.0) para considerar que hay voz activa.",
    )

    # --- Síntesis de Voz (TTS - edge-tts) ---
    tts_voice: str = Field(
        default="es-ES-AlvaroNeural",
        description="Voz neuronal de Microsoft Edge TTS en español.",
    )
    tts_rate: str = Field(
        default="+5%",
        description="Velocidad de locución en formato Edge-TTS (ej. '+5%', '-10%').",
    )
    tts_pitch: str = Field(
        default="+0Hz",
        description="Tono de voz en formato Edge-TTS (ej. '+0Hz', '+5Hz').",
    )

    # --- Servidor Web y Personalidad ---
    host: str = Field(default="0.0.0.0", description="Host del servidor FastAPI.")
    port: int = Field(default=8000, description="Puerto HTTP del servidor FastAPI (portátil/proyector).")
    https_port: int = Field(
        default=8443,
        description="Puerto HTTPS del servidor FastAPI (necesario para usar el micrófono desde el móvil).",
    )
    default_personality: str = Field(
        default="mascota_juguetona",
        description="Identificador de la personalidad inicial del robot.",
    )
    operator_pin: str = Field(
        default="",
        description="PIN opcional de operador OT para bloquear actuaciones no autorizadas (vacío = abierto).",
    )


@lru_cache
def get_settings() -> Settings:
    """Devuelve una instancia cacheada de la configuración."""
    return Settings()
