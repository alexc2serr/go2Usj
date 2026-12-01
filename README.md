# 🐕‍🦺🛞 Unitree Go2 & A2-W · Sistema Interactivo de Control por Voz, Cinemática y Visión Artificial

**Autor:** Alejandro Serrano  
**Institución:** Universidad San Jorge (USJ)  
**Repositorio:** [github.com/alexc2serr/go2Usj](https://github.com/alexc2serr/go2Usj)

---

## 📋 Descripción del Proyecto

Plataforma de software integral en **Python 3.10+** (compatible con **Windows y Linux**) para el control interactivo en tiempo real tanto del cuadrúpedo **Unitree Go2 (Air / Pro / Edu)** como del cuadrúpedo industrial con ruedas **Unitree A2-W (Wheeled Quadruped)** con perfiles **100% aislados entre sí**, mediante **lenguaje natural en español**, **cinemática corporal en 6 grados de libertad (`Euler` / `BodyHeight`)** y **seguimiento autónomo de personas y objetos por visión artificial (`Visual Servoing`)**.

El sistema ha sido diseñado con una arquitectura **100% local y autónoma** (sin dependencia de APIs en la nube ni suscripciones externas), garantizando latencia mínima y funcionamiento continuo incluso en entornos desconectados de Internet o conectados directamente a la red local del robot.

---

## 🏗️ Arquitectura del Sistema

```mermaid
flowchart LR
    subgraph Cliente["Panel Web & Mando Móvil (HTTP:8000 / HTTPS:8443)"]
        UI["Dashboard Tiempo Real + Simulador Visual 2D/SVG"]
        MIC_MOB["Micrófono Móvil / PC (Push-to-Talk & Tap-to-Talk)"]
    end

    subgraph Backend["Servidor Asíncrono FastAPI (src/main.py)"]
        STT["Faster-Whisper (STT Local Español CUDA/CPU)"]
        BRAIN["Cerebro IA Conversacional Local (src/brain.py)"]
        TTS["Síntesis de Voz Neuronal (Edge-TTS + Fallback SAPI5 Offline)"]
        VISION["Motor de Visión YuNet ONNX + Visual Servoing (src/vision_engine.py)"]
        CTRL["Controlador Cinemático & SportClient (src/robot_controller.py)"]
    end

    subgraph Hardware["Unitree Go2 Edu / Simulador Mock"]
        WEBRTC["Enlace WebRTC (SPORT_MOD / LOW_STATE / VUI / VIDEO)"]
        MOCK["MockRobotController (Telemetría & Cinemática RPY Simulada)"]
    end

    MIC_MOB -->|Audio WAV / Stream| STT
    STT -->|Texto Transcrito| BRAIN
    BRAIN -->|RobotDecision Pydantic| TTS
    BRAIN -->|Secuencia Acciones| CTRL
    BRAIN -->|Modo Visión| VISION
    VISION -->|MJPEG HUD + Tracking| UI
    VISION -->|Euler Pitch/Yaw o Move vx/vyaw| CTRL
    CTRL -->|ROBOT_MODE=webrtc| WEBRTC
    CTRL -->|ROBOT_MODE=mock| MOCK
    WEBRTC -->|Batería, Temp, IMU Touch, Vídeo| CTRL
```

---

## ✨ Funcionalidades Implementadas

### 1. Reconocimiento de Voz Local (`Faster-Whisper`) y Control Inalámbrico desde el Móvil
- **Transcripción en español en local (`src/audio_engine.py`):** Utiliza `faster-whisper` con detección automática de GPU NVIDIA (`CUDA float16`) o fallback optimizado a `CPU int8`.
- **Mando de Voz desde Smartphone (`src/network_utils.py`):** El servidor levanta simultáneamente `HTTP` en el puerto `8000` (para el portátil o proyector) y `HTTPS` con certificado TLS autofirmado dinámico en el puerto `8443` para que **Android (Chrome) e iOS (Safari)** habiliten el micrófono del móvil por Wi-Fi, permitiendo caminar junto al robot usando el teléfono como micrófono inalámbrico (*Tap-to-Talk* o *Walkie-Talkie*).
- **Síntesis de Voz con Respaldo Offline:** Locución neuronal expresiva con `edge-tts` (`es-ES-AlvaroNeural` / `es-ES-ElviraNeural`) y conmutación automática al sintetizador nativo offline del sistema si la red del robot no dispone de salida a Internet.

### 2. Cerebro Conversacional Local y Personalidades (`src/brain.py`)
- **Procesamiento Semántico Instantáneo (< 5 ms):** Sin necesidad de claves de API externas. Entiende conversación natural, preguntas de estado, chistes y **encadena secuencias de hasta 3 acciones físicas respetando el orden gramatical de la frase** (ej. *"Primero levántate, luego saluda y al final baila la Macarena"*).
- **Salidas Estructuradas (`RobotDecision` con Pydantic):** Valida estrictamente `speech`, `actions`, `emotion` y `vision_mode`.
- **3 Personalidades conmutables en tiempo real:**
  - 🐾 **Mascota Juguetona:** Entusiasta, cercano y expresivo.
  - 🤖 **Guía Tech:** Divulgador técnico de robótica e ingeniería para demostraciones universitarias.
  - 🛡️ **Guardia Sarcástico:** Humor irónico y carismático.

### 3. Catálogo de 26 Acciones, Coreografías a Medida y Cinemática `Euler` (`src/robot_controller.py`)
- **Bailes Específicos y Acrobacias Go2 Edu:**
  - `dance_macarena` (*"Baila la Macarena"*): Coreografía compuesta en 3 compases combinando inclinaciones de torso `Euler`, meneo de cadera y giro final de 90°.
  - `moonwalk` (*"Haz el Moonwalk"*): Deslizamiento lunar nativo (`api_id=1305`).
  - `dance_salsa` (*"Baila salsa / reggaetón"*): Pasos laterales cruzados (`CrossStep` `1302`) con oscilación de cadera.
  - `dance1`, `dance2`, `wiggle_hips`, `front_jump`, `front_pounce`, `scrape`, `content`, `heart`, `hello`, `stretch`.
- **Expresión Corporal NO Predefinida (`Euler` `1007` + `BodyHeight` `1013` + `Move` `1008`):**
  - `nod_yes` (*"Di que sí"*): Cabeceo vertical afirmativo (`Pitch`).
  - `shake_no` (*"Di que no"*): Giro horizontal negativo (`Yaw`).
  - `bow` (*"Haz una reverencia"*): Inclinación frontal de cortesía.
  - `sniff` (*"Olfatea el suelo"*): Descenso de hocico con barrido angular de rastreo.
  - `look_around` (*"Vigila la sala"*): Escaneo perimetral en 3 ejes.
  - `stealth_walk` (*"Camina en modo sigilo"*): Descenso del centro de gravedad (`BodyHeight = -0.10 m`) con avance táctico lento.
  - `spin_360` (*"Da una vuelta de 360 grados"*), `walk_forward`, `walk_backward`, `turn_left`, `turn_right`, `sit`, `stand_up`.
- **Control del Visor LED RGB Físico (`VUI`):** Sincroniza el color del foco frontal de la cabeza del Unitree Go2 (`cyan`, `green`, `purple`, `yellow`, `red`) con cada emoción y coreografía.
- **Reacción al Toque Físico (IMU):** Detecta picos en el acelerómetro cuando alguien toca el lomo del robot en reposo y responde con una frase espontánea y un gesto.

### 4. Visión Artificial Autónoma v2: Cuerpo Completo (`YOLOv8n`) + Rostros (`YuNet`) + Re-ID (`src/vision_engine.py`)
- **Fusión Neuronal en Tiempo Real (`ONNX Runtime` + `OpenCV`):**
  - **`YOLOv8n ONNX` (`src/models/yolov8n.onnx`):** Detecta **personas de cuerpo completo (`persona`)** incluso de espaldas, de perfil o cuando la cámara baja del Unitree Go2 (~38 cm del suelo) solo encuadra piernas y torso, además de reconocer **80 clases de objetos cotidianos COCO** en español (*sillas, mochilas, botellas, portátiles, móviles*, etc.).
  - **`YuNet ONNX` (`src/models/face_detection_yunet_2023mar.onnx`):** Detecta rostros y sus 5 puntos faciales (ojos, nariz y comisuras), fusionándose automáticamente con la caja corporal de la persona.
- **Bloqueo de Objetivo con Re-Identificación Visual (*Target Lock Re-ID*):** Memoriza el histograma cromático HSV de la vestimenta/torso del usuario fijado y su continuidad espacial (IoU), evitando perder o confundir a la persona objetivo aunque camine de espaldas o se cruce otra gente en la sala.
- **Controlador Proporcional-Derivativo (PD) + Memoria Espacial de Búsqueda:**
  - 👀 **Modo "Mírame" (`watch_me`):** El robot orienta su cabeza/torso en 2 ejes (`Euler` Pitch y Yaw) con amortiguación derivativa.
  - 🏃 **Modo "Sígueme" (`follow_me`):** Control PD de velocidad angular (`vyaw`), velocidad lineal adaptativa (`vx`), freno preventivo ante obstáculos frontales + activación de `OBSTACLES_AVOID` en el Go2, y giro automático de búsqueda hacia el último borde visto si la persona dobla una esquina.
  - 🔎 **Búsqueda Autónoma de Objetos (`find_object`):** Al pedir *"Busca una botella"*, *"Dónde está mi móvil"* o *"Acércate a la mochila"*, el robot escanea 360° hasta detectar cualquiera de los 80 objetos COCO, lo centra, se aproxima hasta situarse frente a él, enciende el LED verde y registra una evidencia visual.
  - 🏭 **Patrulla e Inspección Perimetral OT (`patrol_ot`):** Ejecuta rondas autónomas por ciclos (escaneo óptico angular + avance por tramos + cambio de sector). Si detecta una **persona en zona restringida** o un **obstáculo en pasillo industrial**, activa alerta roja, emite aviso por voz y guarda automáticamente una **fotografía de evidencia con HUD, hora exacta y telemetría de batería/temperatura** en la galería del panel web.
  - 🗣️ **Conciencia Situacional por Voz (*"¿Qué ves?"*, *"Fíjame a mí"*, *"Cambia de persona"*):** Describe en voz alta cuántas personas y qué objetos concretos ve en la escena, y permite fijar o rotar el objetivo seguido.

### 5. Ciberseguridad de Red OT (IEC 62443) y Teleoperación FPV (`src/security_monitor.py`)
- **Monitor de Cifrado y Auditoría en Vivo:** Reporta en tiempo real los protocolos criptográficos activos (`AES-128-GCM` en handshake Go2 v1.1.15 + `DTLS-SRTP` WebRTC + `TLS 1.3 X.509` móvil), latencia media RPC en milisegundos, tasa de comandos por minuto, IPs conectadas y consola de auditoría en sesión.
- **Control de Acceso Zero-Trust por PIN + Rate-Limiter Anti-Inyección:** Permite activar en caliente desde la web un **PIN de Operador** para impedir que terceros en redes Wi-Fi compartidas envíen órdenes al robot, bloqueando además ráfagas anómalas por IP (*Rate-Limiting*). Siguiendo estándares de seguridad funcional industrial, la **Parada de Emergencia (`E-STOP`)** tiene prioridad absoluta y nunca es bloqueada.
- **Teleoperación FPV (`WASD/QE` + Pad Táctil) con *Deadman's Switch*:** Conducción continua longitudinal, lateral (*strafe*) y rotación con freno automático de hombre muerto a los `0.48 s` si se suelta el mando o cae la red.
- **Conmutación en Caliente `MOCK ⇄ WEBRTC` desde el Panel Web:** Permite alternar entre el simulador visual y el robot físico con un solo clic en la barra superior sin necesidad de editar `.env` ni entrar por SSH (con retorno automático seguro a `mock` si el robot está apagado).

### 6. Simulador Visual Articulado y Seguridad de Demo
- **Simulador Visual Integrado en la Web (`ROBOT_MODE=mock`):** Incluye un modelo articulado del Unitree Go2 en SVG/CSS que reproduce en pantalla todas las posturas, saludos, bailes, ángulos `Euler RPY` y colores del haz LED frontal para poder desarrollar y ensayar sin el robot físico.
- **Conexión WebRTC compatible con Firmware Go2 ≥ 1.1.15 (`data2=3`):** Descarga automática de la clave `AES-128` del dispositivo mediante `UnitreeCloud` o carga directa desde `.env` para operación 100% offline.
- **Protección de Batería (< 25%):** Bloqueo automático de acrobacias de salto (`front_jump`, `front_pounce`) cuando el BMS reporta menos del 25%.
- **Parada de Emergencia Inmediata (`ESC` / Botón Rojo):** Cancela al instante cualquier coreografía, seguimiento por visión o locución TTS y envía `StopMove` (`1003`) + `Euler(0,0,0)` + `BalanceStand` (`1002`).

---

## 📁 Estructura del Repositorio

```text
go2Usj/
├── requirements.txt                         # Dependencias precompiladas (--only-binary=:all:)
├── .env.example                             # Plantilla de configuración (sin datos privados)
├── .gitignore                               # Exclusión de .env, .venv, .certs y temporales
├── README.md                                # Documentación técnica del proyecto
├── src/
│   ├── __init__.py
│   ├── config.py                            # Configuración tipada con pydantic-settings (Go2 + A2-W aislados)
│   ├── robot_controller.py                  # Controlador WebRTC (SportClient + Euler + VUI) y Mock del Go2
│   ├── a2w_controller.py                    # Controlador aislado para Unitree A2-W (Wi-Fi WebRTC + Ethernet DDS + Mock)
│   ├── vision_engine.py                     # YOLOv8n + YuNet + Re-ID + Búsqueda de Objetos + Patrulla OT
│   ├── security_monitor.py                  # Auditoría de red OT, PIN Zero-Trust y Rate-Limiter anti-inyección
│   ├── audio_engine.py                      # Captura sounddevice, STT faster-whisper y TTS edge-tts + fallback offline
│   ├── brain.py                             # Cerebro IA local en español con Structured Outputs (Pydantic)
│   ├── network_utils.py                     # Detección de IP Wi-Fi y generación de certificados HTTPS para móvil
│   ├── main.py                              # Servidor FastAPI dual (HTTP:8000 / HTTPS:8443) + WebSockets
│   └── models/
│       └── face_detection_yunet_2023mar.onnx # Modelo neuronal ligero OpenCV YuNet (227 KB)
└── web/
    ├── index.html                           # Panel de control, visor de cámara IA y simulador articulado Go2
    ├── styles.css                           # Estilos futuristas, animaciones cinemáticas del cuadrúpedo y diseño móvil
    └── app.js                               # Cliente WebSocket, onda de audio 60 FPS y Push/Tap-to-Talk
```

---

## 🚀 Instalación y Puesta en Marcha

### 1. Crear entorno virtual e instalar dependencias (Python 3.10 – 3.14)

**En Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**En Linux (Bash):**
```bash
sudo apt-get update && sudo apt-get install -y portaudio19-dev python3-venv
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configurar variables de entorno (`.env`)

Copia la plantilla `.env.example` a `.env` (el archivo `.env` está protegido por `.gitignore` y nunca se sube al repositorio):

```powershell
Copy-Item .env.example .env
```

- **Para trabajar en el Simulador Visual (sin el robot físico):**
  ```ini
  BRAIN_MODE=local
  ROBOT_MODE=mock
  ```
- **Para conectar con el Unitree Go2 físico por Wi-Fi (`LocalSTA` o `LocalAP`):**
  ```ini
  BRAIN_MODE=local
  ROBOT_MODE=webrtc
  UNITREE_CONNECTION_METHOD=LocalSTA
  UNITREE_IP=192.168.12.1
  # En firmware Go2 >= 1.1.15 (data2=3), indica tu UNITREE_AES_KEY o las credenciales de la app Unitree:
  UNITREE_AES_KEY=tu_clave_aes_128_de_32_caracteres_hex
  ```

### 3. Ejecutar el servidor

```powershell
python -m src.main
```

- **Panel en Portátil / Proyector:** [http://localhost:8000](http://localhost:8000)
- **Mando de Voz desde el Móvil (conectado a la misma Wi-Fi):** `https://<IP_WIFI_DEL_PC>:8443` (la dirección exacta aparece en consola al arrancar y en el botón **`📱 Conectar Móvil`** de la barra superior).

---

## 🎙️ Ejemplos de Comandos de Voz Soportados

| Categoría | Ejemplos de comandos naturales en español | Acción ejecutada |
| :--- | :--- | :--- |
| **Bailes Específicos** | *"Baila la Macarena"*, *"Haz el Moonwalk como Michael Jackson"*, *"Baila salsa con ritmo"* | `dance_macarena`, `moonwalk`, `dance_salsa` |
| **Expresión Corporal (`Euler`)** | *"Di que sí con la cabeza"*, *"Di que no"*, *"Haz una reverencia"*, *"Olfatea el suelo"*, *"Vigila la sala"*, *"Camina en modo sigilo"* | `nod_yes`, `shake_no`, `bow`, `sniff`, `look_around`, `stealth_walk` |
| **Visión y Autonomía** | *"Mírame a la cara"*, *"Sígueme"*, *"Sigue a esta persona"*, *"¿Cuántas personas ves?"*, *"Deja de seguirme"* | `watch_me`, `follow_me`, descripción visual, `off` |
| **Secuencias Encadenadas** | *"Levántate, saluda al público y baila la Macarena"*, *"Haz una reverencia y un corazón"* | Ejecución secuencial sincronizada |

---

## 🛡️ Protocolo de Seguridad para Demostraciones en Vivo

> [!IMPORTANT]
> 1. **Sesión WebRTC única:** Cierra la aplicación móvil oficial **Unitree Explore** antes de iniciar el servidor en modo `webrtc`, ya que el robot solo admite un cliente de control activo simultáneamente.
> 2. **Perímetro despejado:** Mantén un área libre mínima de **2 × 2 metros** sobre suelo plano y antideslizante alrededor del robot antes de ejecutar saltos, giros de 360° o el modo autónomo *"Sígueme"*.
> 3. **Parada de Emergencia:** La tecla **`ESC`** del teclado o el botón rojo **`🛑 STOP DE EMERGENCIA`** del panel web/móvil abortan instantáneamente cualquier movimiento o seguimiento por cámara y estabilizan el robot en `BalanceStand`.

---

*Desarrollado y documentado por **Alejandro Serrano** — Universidad San Jorge (USJ).*
