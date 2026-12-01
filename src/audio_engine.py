"""
Motor de Audio Asíncrono (STT + TTS):
- Captura de micrófono limpia con `sounddevice` y `numpy` (modos Push-to-Talk y VAD automático).
- Transcripción local en español con `faster-whisper` (CUDA float16 si hay GPU disponible o CPU int8 como fallback).
- Síntesis de voz neuronal expresiva con `edge-tts` y reproducción asíncrona no bloqueante con `pygame`.
"""

import asyncio
import base64
import io
import logging
import os
import tempfile
import time
import wave
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Optional

import edge_tts
import numpy as np

from src.config import Settings, get_settings

logger = logging.getLogger("unitree.audio")

AudioLevelCallback = Callable[[float, str], Awaitable[None]]


class AudioEngine:
    """Gestiona la captura de voz, transcripción local con Faster-Whisper y síntesis con Edge-TTS."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self._whisper_model: Any = None
        self._whisper_lock = asyncio.Lock()
        self._tts_lock = asyncio.Lock()

        # Estado de grabación Push-to-Talk (PTT)
        self._is_recording_ptt: bool = False
        self._ptt_frames: list[np.ndarray] = []
        self._ptt_stream: Any = None

        # Estado de reproducción TTS
        self._is_speaking: bool = False
        self._pygame_initialized: bool = False
        self._level_callback: Optional[AudioLevelCallback] = None
        self._temp_dir = Path(tempfile.gettempdir()) / "unitree_go2_tts"
        self._temp_dir.mkdir(parents=True, exist_ok=True)

        # Estado de escucha continua por micrófono integrado del robot (Wake-Word "Byte")
        self._robot_resampler: Any = None
        self._robot_vad_active: bool = False
        self._robot_vad_chunks: list[np.ndarray] = []
        self._robot_vad_speech_start: float = 0.0
        self._robot_vad_last_voice: float = 0.0
        self._robot_active_listen_until: float = 0.0
        self._robot_mute_until: float = 0.0
        self._robot_transcribing: bool = False

    def set_level_callback(self, callback: AudioLevelCallback) -> None:
        """Registra un callback asíncrono para emitir el nivel RMS de audio (0.0 a 1.0) a la UI web."""
        self._level_callback = callback

    async def _emit_level(self, level: float, source: str = "mic") -> None:
        if self._level_callback:
            try:
                await self._level_callback(round(min(1.0, max(0.0, float(level))), 3), source)
            except Exception:
                pass

    def _init_pygame_mixer(self) -> bool:
        """Inicializa `pygame.mixer` para reproducción de voz sin bloquear el bucle de eventos."""
        if self._pygame_initialized:
            return True
        try:
            os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
            import pygame

            pygame.mixer.init(frequency=24000, size=-16, channels=1, buffer=2048)
            self._pygame_initialized = True
            logger.info("🔊 Reproductor de audio local (pygame.mixer) inicializado.")
            return True
        except Exception as exc:
            logger.warning(
                "No se pudo inicializar pygame.mixer en el servidor (%s). "
                "El audio TTS se reproducirá directamente en el navegador web.",
                exc,
            )
            return False

    def _load_whisper_sync(self) -> Any:
        """Carga el modelo `faster-whisper` detectando GPU NVIDIA (CUDA) o usando CPU int8 como fallback."""
        if self._whisper_model is not None:
            return self._whisper_model

        from faster_whisper import WhisperModel

        requested_device = self.settings.whisper_device.lower()
        model_size = self.settings.whisper_model

        if requested_device in ("auto", "cuda"):
            try:
                logger.info(
                    "🧠 Cargando modelo Faster-Whisper '%s' en GPU (CUDA float16)...",
                    model_size,
                )
                self._whisper_model = WhisperModel(
                    model_size,
                    device="cuda",
                    compute_type="float16",
                )
                logger.info("✅ Faster-Whisper '%s' cargado en CUDA GPU.", model_size)
                return self._whisper_model
            except Exception as cuda_exc:
                logger.info(
                    "ℹ️ CUDA no disponible (%s). Usando CPU con cuantización int8...",
                    cuda_exc,
                )

        logger.info("🧠 Cargando modelo Faster-Whisper '%s' en CPU (int8)...", model_size)
        self._whisper_model = WhisperModel(
            model_size,
            device="cpu",
            compute_type="int8",
        )
        logger.info("✅ Faster-Whisper '%s' cargado en CPU (int8).", model_size)
        return self._whisper_model

    async def initialize(self) -> None:
        """Pre-inicializa el reproductor de audio y opcionalmente prepara el motor STT."""
        self._init_pygame_mixer()

    async def warmup_whisper(self) -> None:
        """Carga el modelo Faster-Whisper en un hilo de fondo para evitar latencia en el primer comando."""
        async with self._whisper_lock:
            await asyncio.to_thread(self._load_whisper_sync)

    # ==========================================================================
    # GRABACIÓN DE MICRÓFONO LOCAL (Push-to-Talk y VAD)
    # ==========================================================================

    async def start_ptt_recording(self) -> Dict[str, Any]:
        """Inicia la captura del micrófono local del servidor en modo Push-to-Talk."""
        if self._is_recording_ptt:
            return {"status": "already_recording"}

        try:
            import sounddevice as sd
        except Exception as exc:
            logger.error("sounddevice no está disponible: %s", exc)
            return {"status": "error", "message": f"sounddevice no disponible: {exc}"}

        self._ptt_frames = []
        self._is_recording_ptt = True
        loop = asyncio.get_running_loop()

        def _audio_callback(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
            if not self._is_recording_ptt:
                return
            chunk = indata.copy().flatten()
            self._ptt_frames.append(chunk)
            rms = float(np.sqrt(np.mean(np.square(chunk))))
            scaled = min(1.0, rms * 12.0)
            loop.call_soon_threadsafe(asyncio.create_task, self._emit_level(scaled, "mic"))

        try:
            self._ptt_stream = sd.InputStream(
                samplerate=self.settings.audio_sample_rate,
                channels=1,
                dtype="float32",
                blocksize=int(self.settings.audio_sample_rate * 0.08),
                callback=_audio_callback,
            )
            self._ptt_stream.start()
            logger.info("🎙️ Grabación Push-to-Talk iniciada en micrófono local.")
            return {"status": "recording_started"}
        except Exception as exc:
            self._is_recording_ptt = False
            logger.error("No se pudo abrir el micrófono local: %s", exc)
            return {"status": "error", "message": f"No se pudo abrir el micrófono: {exc}"}

    async def stop_ptt_and_transcribe(self) -> str:
        """Detiene la grabación Push-to-Talk y transcribe el audio capturado."""
        if not self._is_recording_ptt:
            return ""

        self._is_recording_ptt = False
        try:
            if self._ptt_stream is not None:
                self._ptt_stream.stop()
                self._ptt_stream.close()
                self._ptt_stream = None
        except Exception as exc:
            logger.debug("Aviso cerrando stream de micrófono: %s", exc)

        await self._emit_level(0.0, "mic")

        if not self._ptt_frames:
            return ""

        audio_np = np.concatenate(self._ptt_frames, axis=0).astype(np.float32)
        self._ptt_frames = []

        duration = len(audio_np) / float(self.settings.audio_sample_rate)
        if duration < 0.25:
            logger.info("Grabación demasiado corta (%.2fs), descartando.", duration)
            return ""

        logger.info("🎙️ Audio PTT capturado (%.2f s). Transcribiendo con Faster-Whisper...", duration)
        return await self.transcribe_numpy(audio_np)

    async def listen_once_vad(self, max_duration_sec: float = 10.0) -> str:
        """
        Escucha del micrófono con Detección de Actividad de Voz (VAD por energía RMS):
        Espera a que el usuario empiece a hablar y corta automáticamente tras `vad_silence_duration_sec` de silencio.
        """
        try:
            import sounddevice as sd
        except Exception as exc:
            logger.error("No se pudo importar sounddevice para VAD: %s", exc)
            return ""

        sample_rate = self.settings.audio_sample_rate
        block_duration = 0.08  # 80 ms por bloque
        block_size = int(sample_rate * block_duration)
        threshold = self.settings.vad_energy_threshold
        silence_blocks_needed = int(self.settings.vad_silence_duration_sec / block_duration)
        max_blocks = int(max_duration_sec / block_duration)

        recorded_chunks: list[np.ndarray] = []
        speech_started = False
        silence_counter = 0

        q: asyncio.Queue[np.ndarray] = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def _callback(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
            loop.call_soon_threadsafe(q.put_nowait, indata.copy().flatten())

        try:
            with sd.InputStream(
                samplerate=sample_rate,
                channels=1,
                dtype="float32",
                blocksize=block_size,
                callback=_callback,
            ):
                logger.info("👂 Escuchando por VAD (habla cuando quieras)...")
                for _ in range(max_blocks):
                    chunk = await q.get()
                    rms = float(np.sqrt(np.mean(np.square(chunk))))
                    await self._emit_level(min(1.0, rms * 12.0), "mic")

                    if rms >= threshold:
                        if not speech_started:
                            logger.info("🗣️ Voz detectada (RMS=%.4f)...", rms)
                            speech_started = True
                        recorded_chunks.append(chunk)
                        silence_counter = 0
                    elif speech_started:
                        recorded_chunks.append(chunk)
                        silence_counter += 1
                        if silence_counter >= silence_blocks_needed:
                            logger.info("🤫 Fin de frase detectado por silencio.")
                            break
        except Exception as exc:
            logger.error("Error durante captura VAD: %s", exc)
            return ""
        finally:
            await self._emit_level(0.0, "mic")

        if not speech_started or not recorded_chunks:
            return ""

        audio_np = np.concatenate(recorded_chunks, axis=0).astype(np.float32)
        return await self.transcribe_numpy(audio_np)

    # ==========================================================================
    # TRANSCRIPCIÓN CON FASTER-WHISPER
    # ==========================================================================

    async def transcribe_numpy(self, audio_np: np.ndarray) -> str:
        """Transcribe un array numpy mono float32 a 16 kHz usando Faster-Whisper."""
        async with self._whisper_lock:
            return await asyncio.to_thread(self._transcribe_sync, audio_np)

    async def transcribe_wav_bytes(self, wav_bytes: bytes) -> str:
        """
        Recibe bytes WAV (por ejemplo enviados desde el micrófono del navegador web),
        los convierte a float32 mono a 16 kHz y los transcribe con Faster-Whisper.
        """
        try:
            with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
                channels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                framerate = wf.getframerate()
                raw_frames = wf.readframes(wf.getnframes())

            if sampwidth == 2:
                audio = np.frombuffer(raw_frames, dtype=np.int16).astype(np.float32) / 32768.0
            elif sampwidth == 4:
                audio = np.frombuffer(raw_frames, dtype=np.int32).astype(np.float32) / 2147483648.0
            else:
                audio = np.frombuffer(raw_frames, dtype=np.uint8).astype(np.float32)
                audio = (audio - 128.0) / 128.0

            if channels > 1:
                audio = audio.reshape(-1, channels).mean(axis=1)

            if framerate != self.settings.audio_sample_rate and len(audio) > 0:
                from scipy.signal import resample

                target_len = int(len(audio) * self.settings.audio_sample_rate / framerate)
                audio = resample(audio, target_len).astype(np.float32)

            return await self.transcribe_numpy(audio)
        except Exception as exc:
            logger.error("Error procesando audio WAV del navegador: %s", exc)
            return ""

    def _transcribe_sync(self, audio_np: np.ndarray) -> str:
        """Ejecución síncrona de Faster-Whisper en un hilo del pool."""
        t0 = time.perf_counter()
        model = self._load_whisper_sync()

        # Normalizar volumen si la señal es válida
        peak = float(np.max(np.abs(audio_np))) if len(audio_np) > 0 else 0.0
        if peak > 0.01:
            audio_np = (audio_np / peak) * 0.9

        segments, _info = model.transcribe(
            audio_np,
            language=self.settings.whisper_language,
            beam_size=5,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 400},
            initial_prompt=(
                "Comandos de voz en español para un perro robot cuadrúpedo Unitree Go2: "
                "saluda, siéntate, levántate, baila, salta, haz un corazón, estírate, "
                "gira a la izquierda, gira a la derecha, avanza, menea la cadera."
            ),
        )

        text = " ".join(seg.text.strip() for seg in segments).strip()
        elapsed = time.perf_counter() - t0
        logger.info("📝 Whisper transcribió en %.2fs: '%s'", elapsed, text)
        return text

    # ==========================================================================
    # SÍNTESIS DE VOZ NEURONAL (EDGE-TTS)
    # ==========================================================================

    async def synthesize_and_speak(
        self,
        text: str,
        voice: Optional[str] = None,
        play_locally: bool = True,
    ) -> Dict[str, Any]:
        """
        Genera voz neuronal en español con `edge-tts`, devuelve el audio codificado en Base64
        para el navegador web y lo reproduce de forma asíncrona en los altavoces locales
        sin bloquear las acrobacias del robot.
        """
        clean_text = text.strip()
        if not clean_text:
            return {"audio_base64": "", "duration_est": 0.0}

        selected_voice = voice or self.settings.tts_voice
        output_file = self._temp_dir / f"speech_{int(time.time() * 1000)}.mp3"

        try:
            communicate = edge_tts.Communicate(
                text=clean_text,
                voice=selected_voice,
                rate=self.settings.tts_rate,
                pitch=self.settings.tts_pitch,
            )
            await asyncio.wait_for(communicate.save(str(output_file)), timeout=3.5)

            audio_bytes = output_file.read_bytes()
            audio_b64 = base64.b64encode(audio_bytes).decode("ascii")
            mime_type = "audio/mpeg"

            # Estimación de duración basada en longitud del texto (~15 caracteres/seg en español)
            duration_est = max(1.2, len(clean_text) / 14.5)

            if play_locally:
                asyncio.create_task(self._play_mp3_async(output_file, duration_est))
            else:
                self._safe_remove(output_file)

            return {
                "audio_base64": audio_b64,
                "audio_bytes": audio_bytes,
                "mime_type": mime_type,
                "voice": selected_voice,
                "duration_est": round(duration_est, 2),
            }
        except Exception as exc:
            logger.warning(
                "edge-tts no disponible o sin Internet en la red del robot (%s). "
                "Usando síntesis de voz local offline del sistema...",
                exc,
            )
            self._safe_remove(output_file)
            return await self._synthesize_offline_fallback(clean_text, play_locally)

    async def _synthesize_offline_fallback(
        self, clean_text: str, play_locally: bool
    ) -> Dict[str, Any]:
        """
        Fallback de voz 100% offline usando el sintetizador nativo de Windows (System.Speech)
        para cuando el PC está conectado directamente al Wi-Fi AP del Unitree Go2 sin Internet.
        """
        wav_file = self._temp_dir / f"speech_offline_{int(time.time() * 1000)}.wav"
        duration_est = max(1.2, len(clean_text) / 14.0)
        try:
            import subprocess

            escaped = clean_text.replace("'", "''").replace('"', " ")
            ps_cmd = (
                "Add-Type -AssemblyName System.Speech; "
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                f"$s.SetOutputToWaveFile('{wav_file}'); "
                f"$s.Speak('{escaped}'); "
                "$s.Dispose();"
            )
            await asyncio.to_thread(
                subprocess.run,
                ["powershell", "-NoProfile", "-Command", ps_cmd],
                check=True,
                capture_output=True,
                timeout=5,
            )
            if wav_file.exists():
                audio_bytes = wav_file.read_bytes()
                audio_b64 = base64.b64encode(audio_bytes).decode("ascii")
                if play_locally:
                    asyncio.create_task(self._play_mp3_async(wav_file, duration_est))
                else:
                    self._safe_remove(wav_file)
                return {
                    "audio_base64": audio_b64,
                    "audio_bytes": audio_bytes,
                    "mime_type": "audio/wav",
                    "voice": "windows-offline-es",
                    "duration_est": round(duration_est, 2),
                }
        except Exception as fallback_exc:
            logger.debug("Fallback TTS offline no disponible: %s", fallback_exc)
            self._safe_remove(wav_file)

        return {"audio_base64": "", "duration_est": round(duration_est, 2)}

    async def _play_mp3_async(self, mp3_path: Path, duration_est: float) -> None:
        """Reproduce el archivo MP3 localmente con `pygame.mixer` y emite niveles de onda a la UI."""
        async with self._tts_lock:
            self._is_speaking = True
            try:
                if self._init_pygame_mixer():
                    import pygame

                    pygame.mixer.music.load(str(mp3_path))
                    pygame.mixer.music.play()

                    while pygame.mixer.music.get_busy() and self._is_speaking:
                        # Generar envolvente de onda expresiva mientras el robot habla
                        level = 0.35 + 0.55 * abs(np.sin(time.monotonic() * 14.0))
                        await self._emit_level(float(level), "tts")
                        await asyncio.sleep(0.07)

                    pygame.mixer.music.stop()
                    try:
                        pygame.mixer.music.unload()
                    except Exception:
                        pass
                else:
                    # Simular la envolvente de voz para la UI si no hay dispositivo de salida en el servidor
                    end_t = time.monotonic() + duration_est
                    while time.monotonic() < end_t and self._is_speaking:
                        level = 0.35 + 0.55 * abs(np.sin(time.monotonic() * 14.0))
                        await self._emit_level(float(level), "tts")
                        await asyncio.sleep(0.07)
            except Exception as exc:
                logger.debug("Aviso reproduciendo audio local: %s", exc)
            finally:
                self._is_speaking = False
                await self._emit_level(0.0, "tts")
                self._safe_remove(mp3_path)

    async def stop_speaking(self) -> None:
        """Detiene inmediatamente cualquier locución en curso (usado en Parada de Emergencia)."""
        self._is_speaking = False
        if self._pygame_initialized:
            try:
                import pygame

                pygame.mixer.music.stop()
            except Exception:
                pass
        await self._emit_level(0.0, "tts")

    @staticmethod
    def _extract_wake_command(text: str) -> tuple[bool, str]:
        """Detecta la palabra de activación 'Byte' (incluyendo variantes fonéticas de Whisper) y extrae el resto."""
        import re
        import unicodedata

        norm = unicodedata.normalize("NFD", text.lower())
        norm = "".join(ch for ch in norm if unicodedata.category(ch) != "Mn")
        wake_pattern = r"\b(?:oye\s+|hola\s+)?(?:byte|bait|baite|vaite|bite|bight|bayt|bay)\b[,:\s]*"
        match = re.search(wake_pattern, norm)
        if not match:
            return False, text.strip()
        remainder = (norm[: match.start()] + " " + norm[match.end() :]).strip(" ,.!?¡¿")
        return True, remainder

    async def process_robot_audio_frame(
        self,
        frame: Any,
        on_wake_word: Optional[Callable[[], Awaitable[None]]] = None,
        on_command: Optional[Callable[[str], Awaitable[None]]] = None,
        on_listen_timeout: Optional[Callable[[], Awaitable[None]]] = None,
    ) -> None:
        """
        Procesa en streaming el audio del micrófono integrado del Unitree Go2:
        - Remuestrea a 16 kHz mono float32 con PyAV.
        - Aplica VAD y transcribe con Faster-Whisper.
        - Al detectar la palabra 'Byte', dispara `on_wake_word` (cambia el LED) y abre ventana
          de escucha activa de 7.5s (o ejecuta inmediatamente si el comando viene en la misma frase).
        """
        now = time.monotonic()
        if self._is_speaking or now < self._robot_mute_until or self._robot_transcribing:
            return

        if self._robot_active_listen_until > 0 and now > self._robot_active_listen_until:
            self._robot_active_listen_until = 0.0
            if on_listen_timeout:
                asyncio.create_task(on_listen_timeout())

        try:
            import av

            if self._robot_resampler is None:
                self._robot_resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
            resampled = self._robot_resampler.resample(frame)
            if not resampled:
                return
            chunks = [rf.to_ndarray().reshape(-1).astype(np.float32) for rf in resampled]
            pcm = np.concatenate(chunks) if len(chunks) > 1 else chunks[0]
        except Exception:
            return

        if pcm.size == 0:
            return

        rms = float(np.sqrt(np.mean(np.square(pcm))))
        vad_thresh = max(0.022, self.settings.vad_energy_threshold * 1.25)

        if rms >= vad_thresh:
            if not self._robot_vad_active:
                self._robot_vad_active = True
                self._robot_vad_chunks = []
                self._robot_vad_speech_start = now
            self._robot_vad_last_voice = now
            self._robot_vad_chunks.append(pcm)
            await self._emit_level(min(1.0, rms * 8.0), "mic")
        elif self._robot_vad_active:
            self._robot_vad_chunks.append(pcm)
            silence_elapsed = now - self._robot_vad_last_voice
            total_elapsed = now - self._robot_vad_speech_start
            if silence_elapsed >= 0.72 or total_elapsed >= 6.0:
                self._robot_vad_active = False
                full_audio = np.concatenate(self._robot_vad_chunks)
                self._robot_vad_chunks = []
                await self._emit_level(0.0, "mic")

                if len(full_audio) < int(0.40 * 16000):
                    return

                self._robot_transcribing = True
                try:
                    text = await self._transcribe_pcm(full_audio)
                    if not text:
                        return
                    has_wake, remainder = self._extract_wake_command(text)
                    in_window = time.monotonic() <= self._robot_active_listen_until

                    if has_wake:
                        logger.info("✨ Wake-Word 'Byte' detectado en micro del Go2: %r", text)
                        self._robot_active_listen_until = time.monotonic() + 7.5
                        if on_wake_word:
                            await on_wake_word()
                        if remainder and len(remainder) >= 2:
                            self._robot_active_listen_until = 0.0
                            if on_command:
                                await on_command(remainder)
                    elif in_window:
                        logger.info("🎙️ Orden recibida tras 'Byte': %r", text)
                        self._robot_active_listen_until = 0.0
                        if on_command:
                            await on_command(text)
                finally:
                    self._robot_transcribing = False

    @staticmethod
    def _safe_remove(path: Path) -> None:
        try:
            if path.exists():
                path.unlink()
        except Exception:
            pass
