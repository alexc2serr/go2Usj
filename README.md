# 🐕‍🦺 Unitree Go2 · Asistente Interactivo por Voz con IA en Español

Proyecto completo en **Python 3.10+** (compatible con **Windows y Linux**) para controlar un robot cuadrúpedo **Unitree Go2 (Air, Pro o Edu)** mediante comandos de voz en español en tiempo real durante una demostración en vivo.

Incluye reconocimiento de voz local (**Faster-Whisper**), cerebro conversacional con salidas estructuradas (**Google Gemini SDK `google-genai` + Pydantic**), síntesis de voz neuronal expresiva (**Edge-TTS**), reacción automática a toques físicos en el lomo del robot (**IMU Accelerometer Trigger**), modo simulador (**`mock`**) y un **Panel de Control Web en Tiempo Real** (FastAPI + WebSockets).

---

## ✨ Características Principales

1. **Doble Modo de Control (`ROBOT_MODE` en `.env`):**
   - `mock` *(por defecto en `.env.example` para pruebas)*: Simulador completo en consola y UI para probar voz, IA, telemetría, nivel de batería y acrobacias sin tener el robot encendido.
   - `webrtc`: Conexión real por Wi-Fi (`LocalSTA`, `LocalAP` o `Remote`) usando `unitree_webrtc_connect` y enviando comandos al `SportClient` del Unitree Go2.
2. **Reconocimiento de Voz Local (STT):**
   - `faster-whisper` configurado para español (`es`), con detección automática de GPU NVIDIA (`CUDA float16`) o fallback transparente a `CPU int8`.
   - Soporta tanto **Push-to-Talk** (manteniendo pulsada la **Barra Espaciadora** o el botón en la web) como escucha automática por **VAD** (Detección de Actividad de Voz).
3. **Cerebro e Intenciones con Structured Outputs (`google-genai`):**
   - Devuelve **siempre** un esquema Pydantic validado (`RobotDecision`) con:
     - `speech`: Respuesta corta, carismática y con humor en español (máximo 2 frases).
     - `actions`: Secuencia ordenada de acciones físicas del catálogo cerrado (`hello`, `stretch`, `wiggle_hips`, `heart`, `dance1`, `dance2`, `front_jump`, `sit`, `stand_up`, `turn_left`, `turn_right`, `walk_forward`, `none`).
     - `emotion`: Estado visual del visor cibernético (`happy`, `alert`, `acting`, `idle`).
   - Tres personalidades intercambiables en vivo: **Mascota Juguetona**, **Guía Tech** y **Guardia Sarcástico**.
4. **Interacción Física por IMU (Bonus Demo):**
   - Si alguien le da un toque o palmada en el lomo al robot mientras está en reposo, el listener del acelerómetro (`LOW_STATE` / `IMU`) detecta el pico de aceleración y el robot reacciona automáticamente con una frase graciosa y un gesto.
5. **Seguridad Integrada para Demos en Vivo:**
   - **Bloqueo automático de salto (`front_jump`)** si la batería reportada es inferior al **25%**.
   - **Botón Rojo de STOP DE EMERGENCIA (o tecla `ESC`)** que aborta instantáneamente cualquier secuencia en curso, silencia el TTS y envía `StopMove` + `BalanceStand` al robot.

---

## 📁 Estructura del Proyecto

```text
USJUnitree/
├── requirements.txt         # Dependencias exactas del proyecto
├── .env.example             # Plantilla de variables de entorno
├── README.md                # Guía de instalación, conexión Wi-Fi y seguridad
├── src/
│   ├── __init__.py
│   ├── config.py            # Configuración tipada con pydantic-settings
│   ├── robot_controller.py  # WebRTCRobotController + MockRobotController + IMU + E-Stop
│   ├── audio_engine.py      # Captura sounddevice, STT faster-whisper y TTS edge-tts
│   ├── brain.py             # Integración google-genai + Structured Outputs Pydantic
│   └── main.py              # Servidor FastAPI + WebSockets en tiempo real
└── web/
    ├── index.html           # Panel de control futurista para proyectar en la demo
    ├── styles.css           # Diseño oscuro minimalista con animaciones y visor LED
    └── app.js               # Cliente WebSocket, onda de audio 60 FPS y Push-to-Talk
```

---

## 🚀 Instalación Paso a Paso (Windows / Linux)

### 1. Crear y activar un entorno virtual (Python 3.10+)

**En Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**En Linux (Bash):**
```bash
sudo apt-get update && sudo apt-get install -y portaudio19-dev python3-venv
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Configurar el archivo `.env`

Copia el archivo `.env.example` a `.env`:

```powershell
# Windows PowerShell
Copy-Item .env.example .env
```

```bash
# Linux
cp .env.example .env
```

Edita `.env` y añade tu clave gratuita de [Google AI Studio](https://aistudio.google.com/):

```ini
GEMINI_API_KEY=AIzaSyTuClaveDeGoogleAIStudio...
ROBOT_MODE=mock
UNITREE_CONNECTION_METHOD=LocalSTA
UNITREE_IP=192.168.12.1
WHISPER_MODEL=small
TTS_VOICE=es-ES-AlvaroNeural
```

---

## 🧪 Paso 1: Probar Primero en Modo Simulador (`ROBOT_MODE=mock`)

Antes de encender el robot físico, verifica todo el flujo de micrófono, transcripción Whisper, Gemini, voz neuronal y panel web en modo simulador:

```powershell
python -m src.main
```

1. Abre tu navegador en **[http://localhost:8000](http://localhost:8000)**.
2. Mantén pulsada la **Barra Espaciadora** (o el botón **Mantén para Hablar**) y di en español:
   - *"¡Hola! Saluda al público y baila un poco"*
   - *"Siéntate y haznos un corazón"*
   - *"Levántate, gira a la izquierda y estírate"*
3. Prueba a mover el **slider de Batería Demo** por debajo del `25%` y pídele que salte: verás cómo el sistema de seguridad bloquea el comando `front_jump`.
4. Pulsa el botón **"🖐️ Simular Toque en Lomo (IMU)"** para ver cómo reacciona espontáneamente.

---

## 📡 Paso 2: Conectar el PC al Wi-Fi del Unitree Go2 (`ROBOT_MODE=webrtc`)

El Unitree Go2 soporta dos modos principales de conexión local por Wi-Fi:

### Opción A: Conexión Directa al Punto de Acceso del Robot (`LocalAP`)
1. Enciende el Unitree Go2 y espera a que termine su secuencia de arranque y se ponga de pie.
2. En tu PC (Windows/Linux), busca las redes Wi-Fi disponibles y conéctate a la red del robot (suele llamarse `Unitree_Go2_XXXX` o similar).
3. En este modo, la IP del robot es siempre `192.168.12.1`.
4. Configura en tu `.env`:
   ```ini
   ROBOT_MODE=webrtc
   UNITREE_CONNECTION_METHOD=LocalAP
   UNITREE_IP=192.168.12.1
   ```
   *(Nota: Si estás conectado por Wi-Fi al AP del robot y necesitas Internet para la API de Gemini, conecta tu PC a Internet por cable Ethernet o comparte Internet desde tu móvil por USB tethering).*

### Opción B: Robot y PC en la Misma Red Wi-Fi / Router (`LocalSTA` - Recomendado para Demos)
1. Desde la app oficial **Unitree Explore** en tu móvil, vincula el Go2 a la red Wi-Fi del salón/laboratorio (o al hotspot de tu móvil) y anota la **dirección IP** asignada al robot (por ejemplo `192.168.1.45`).
2. Conecta tu PC a esa **misma red Wi-Fi** (así el PC tendrá acceso simultáneo a Internet para Gemini + Edge-TTS y enlace local de baja latencia con el Go2).
3. Configura en tu `.env`:
   ```ini
   ROBOT_MODE=webrtc
   UNITREE_CONNECTION_METHOD=LocalSTA
   UNITREE_IP=192.168.1.45
   ```
4. Ejecuta `python -m src.main` y abre `http://localhost:8000`.

---

## 🛡️ Consejos de Seguridad para la Demo en Vivo

> [!IMPORTANT]
> - **Windows 11 · Control de aplicaciones inteligentes (`WinError 4551`):**
>   - El archivo `requirements.txt` incluye `--only-binary=:all:` para instalar únicamente paquetes `.whl` precompilados compatibles con Python 3.10–3.14 (`numpy`, `scipy`, `faster-whisper`, `sounddevice`, `pygame-ce`, `fastapi`, `google-genai`), evitando compilaciones locales en `%TEMP%`.
>   - Si al cambiar a `ROBOT_MODE=webrtc` Windows 11 muestra el aviso *"Control de aplicaciones inteligentes ha bloqueado parte de esta aplicación"* (debido a la librería nativa `pylibsrtp` de WebRTC que no lleva firma Authenticode de Microsoft), abre **Seguridad de Windows → Control de aplicaciones y navegadores → Configuración de Control de aplicaciones inteligentes** y desactívalo en el PC de desarrollo, o ejecuta la conexión WebRTC desde Linux/WSL2. En `ROBOT_MODE=mock` todo funciona directamente sin necesidad de cambiar esa directiva.
> - **Cierra la app móvil Unitree Explore** antes de conectar por WebRTC desde Python: el Go2 solo acepta una sesión de control WebRTC activa a la vez.
> - **Espacio despejado:** Asegúrate de dejar un radio libre de al menos **2 x 2 metros** alrededor del robot sobre suelo plano y antideslizante, especialmente antes de ejecutar `front_jump`, `dance1` o `dance2`.
> - **Parada de Emergencia (`ESC` o Botón Rojo):** Ten siempre una mano cerca de la tecla `ESC` o del botón rojo **STOP DE EMERGENCIA** en la interfaz web, así como el mando físico de Unitree encendido al lado.
> - **Supervisión de batería:** No ejecutes saltos ni bailes prolongados con la batería por debajo del **25%** (el software bloquea automáticamente `front_jump` por debajo de ese umbral).
