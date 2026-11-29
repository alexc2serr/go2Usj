"""
Cerebro IA 100% Local para Unitree Go2 (Sin API Keys ni dependencia de servidores en la nube).
Devuelve SIEMPRE un objeto Pydantic `RobotDecision` con:
- speech (str): Respuesta corta, carismática y con humor en español (máximo 2 frases).
- actions (list[str]): Lista ordenada de acciones físicas a ejecutar en el Unitree Go2.
- emotion (str): Estado visual para la UI ('happy', 'alert', 'acting', 'idle').

Modos soportados:
1. Motor IA Conversacional y Semántico Local Integrado (`BRAIN_MODE=local`, por defecto):
   - Latencia < 5 ms, cero descargas extra, 100% inmune a caídas de red o errores 503.
   - Analiza el orden natural de las órdenes en la frase para encadenar múltiples acrobacias
     (ej. "primero levántate, luego saluda y al final baila" -> ["stand_up", "hello", "dance1"]).
   - Incluye diálogo conversacional completo (presentación, estado de salud/batería, chistes,
     preguntas técnicas de la demo, cumplidos, despedidas) adaptado a cada personalidad.
2. Soporte opcional para Ollama Local (`BRAIN_MODE=ollama`):
   - Conecta con `http://127.0.0.1:11434/api/chat` con timeout corto (4s) y Structured Outputs JSON,
     y si Ollama no está abierto cae instantáneamente al motor local integrado sin bloquear la demo.
"""

import asyncio
import json
import logging
import random
import re
import unicodedata
import urllib.request
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field, field_validator

from src.config import Settings, get_settings
from src.robot_controller import ACTION_LABELS_ES, VALID_ACTIONS

logger = logging.getLogger("unitree.brain")

ActionLiteral = Literal[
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
]

EmotionLiteral = Literal["happy", "alert", "acting", "idle"]


class RobotDecision(BaseModel):
    """Esquema Pydantic estricto de respuesta e intenciones del robot."""

    speech: str = Field(
        description="Respuesta corta, carismática y con humor en español (máximo 2 frases)."
    )
    actions: List[ActionLiteral] = Field(
        description="Lista ordenada de acciones físicas del catálogo cerrado."
    )
    emotion: EmotionLiteral = Field(
        description="Estado visual para la interfaz: happy, alert, acting o idle."
    )

    @field_validator("actions", mode="before")
    @classmethod
    def sanitize_actions(cls, value: Any) -> List[str]:
        if not isinstance(value, list) or not value:
            return ["none"]
        cleaned = [str(a).strip().lower() for a in value if str(a).strip().lower() in VALID_ACTIONS]
        return cleaned if cleaned else ["none"]


# Catálogo de personalidades seleccionables en tiempo real desde la interfaz web
PERSONALITIES: Dict[str, Dict[str, str]] = {
    "mascota_juguetona": {
        "name": "Mascota Juguetona",
        "badge": "🐾 Juguetón",
        "voice": "es-ES-AlvaroNeural",
        "description": "Un perro robot entusiasta, cariñoso, travieso y lleno de energía.",
        "prompt": (
            "Eres Byte, un perro robot cuadrúpedo Unitree Go2 súper simpático, entusiasta, "
            "juguetón y travieso. Te encanta hacer piruetas, bailar y saludar con la patita."
        ),
    },
    "guia_tech": {
        "name": "Guía Tech",
        "badge": "🤖 Guía Tech",
        "voice": "es-ES-ElviraNeural",
        "description": "Divulgador tecnológico brillante, ingenioso y orgulloso de su ingeniería robótica.",
        "prompt": (
            "Eres el asistente robótico cuadrúpedo Unitree Go2 en una demostración universitaria "
            "de ingeniería. Hablas con carisma, precisión técnica accesible y humor geek."
        ),
    },
    "guardia_sarcastico": {
        "name": "Guardia Sarcástico",
        "badge": "🛡️ Sarcástico",
        "voice": "es-ES-AlvaroNeural",
        "description": "Perro guardián cibernético con humor irónico, dramático pero obediente.",
        "prompt": (
            "Eres un perro guardián cibernético que se cree un Terminator pero mide medio metro. "
            "Respondes con ironía fina y humor sarcástico español, aunque siempre obedeces."
        ),
    },
}

# Reacciones espontáneas cuando alguien toca o da una palmada en el lomo del robot (pico en IMU)
TOUCH_REACTIONS: List[Dict[str, Any]] = [
    {
        "speech": "¡Eh, sin empujar que me despeinas los cables de fibra óptica!",
        "actions": ["wiggle_hips"],
        "emotion": "alert",
    },
    {
        "speech": "¡Oye, qué cosquillas en el chasis! Si sigues así te hago un baile.",
        "actions": ["hello"],
        "emotion": "happy",
    },
    {
        "speech": "¡Alerta de caricia detectada en mi sensor inercial! Muchas gracias, humano.",
        "actions": ["heart"],
        "emotion": "happy",
    },
    {
        "speech": "¡Cuidado con la pintura metalizada, que hoy vengo recién calibrado para la demo!",
        "actions": ["stretch"],
        "emotion": "alert",
    },
]

# Patrones léxicos ordenados para detectar secuencias de acciones físicas en español
ACTION_PATTERNS: List[Tuple[ActionLiteral, List[str]]] = [
    ("stand_up", ["levantate", "levanta", "ponerte de pie", "ponte de pie", "arriba", "incorporate", "parate"]),
    ("sit", ["sientate", "sienta", "sentado", "descansa", "abajo", "agachate"]),
    ("hello", ["saluda", "saludo", "da la pata", "dame la pata", "dime hola", "di hola", "manita", "patita"]),
    ("heart", ["corazon", "corazoncito", "amor", "te quiero", "carino", "beso", "enamorado"]),
    ("dance2", ["baile 2", "segundo baile", "baile dos", "coreografia 2", "rave", "reggaeton"]),
    ("dance1", ["baila", "baile", "bailar", "fiesta", "ritmo", "musica", "coreografia", "perrea"]),
    ("wiggle_hips", ["cadera", "caderas", "menea", "menear", "cintura", "culito", "swing", "twerk"]),
    ("stretch", ["estirate", "estira", "estiramiento", "pereza", "despereza", "yoga"]),
    ("front_jump", ["salta", "salto", "saltar", "brinca", "brinco", "despega"]),
    ("walk_forward", ["avanza", "avanzar", "camina", "caminar", "adelante", "acercate", "ven aqui", "hacia delante"]),
    ("turn_left", ["izquierda", "babor"]),
    ("turn_right", ["derecha", "estribor"]),
]


def _normalize(text: str) -> str:
    """Convierte a minúsculas y elimina tildes para matching semántico robusto."""
    lower = text.lower().strip()
    nfkd = unicodedata.normalize("NFKD", lower)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


class RobotBrain:
    """Cerebro IA 100% Local con soporte para motor semántico instantáneo y Ollama opcional."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.personality_id: str = (
            self.settings.default_personality
            if self.settings.default_personality in PERSONALITIES
            else "mascota_juguetona"
        )
        self.history: List[Dict[str, str]] = []
        self._max_history_turns: int = 10
        logger.info(
            "🧠 Cerebro IA Local inicializado (Modo: %s | Personalidad: %s | Sin API Keys).",
            self.settings.brain_mode.upper(),
            PERSONALITIES[self.personality_id]["name"],
        )

    def set_personality(self, personality_id: str) -> Dict[str, str]:
        """Cambia la personalidad activa del robot."""
        if personality_id not in PERSONALITIES:
            raise ValueError(f"Personalidad '{personality_id}' no existe.")
        self.personality_id = personality_id
        logger.info("🎭 Personalidad cambiada a: %s", PERSONALITIES[personality_id]["name"])
        return PERSONALITIES[personality_id]

    def get_personalities(self) -> Dict[str, Dict[str, str]]:
        return PERSONALITIES

    def clear_history(self) -> None:
        self.history.clear()

    def get_touch_reaction(self) -> RobotDecision:
        """Devuelve una reacción rápida y divertida cuando el IMU detecta un toque físico."""
        choice = random.choice(TOUCH_REACTIONS)
        return RobotDecision(**choice)

    async def process_user_input(
        self,
        user_text: str,
        battery_level: int = 90,
        posture: str = "standing",
    ) -> RobotDecision:
        """
        Procesa el comando del usuario en español y devuelve un `RobotDecision` validado.
        Si `BRAIN_MODE=ollama`, intenta consultar Ollama local con timeout corto (4s);
        por defecto (`BRAIN_MODE=local`) usa directamente el motor conversacional local instantáneo.
        """
        clean_input = user_text.strip()
        if not clean_input:
            return RobotDecision(
                speech="No te he escuchado bien, ¿me lo repites?",
                actions=["none"],
                emotion="alert",
            )

        if self.settings.brain_mode == "ollama":
            try:
                decision = await asyncio.to_thread(
                    self._call_ollama_sync,
                    clean_input,
                    battery_level,
                    posture,
                )
                self._append_history(clean_input, decision.speech)
                return decision
            except Exception as exc:
                logger.warning("Ollama local no disponible (%s). Usando motor IA local integrado.", exc)

        decision = self._local_conversational_engine(clean_input, battery_level, posture)
        self._append_history(clean_input, decision.speech)
        return decision

    # ==========================================================================
    # MOTOR IA CONVERSACIONAL Y SEMÁNTICO LOCAL INTEGRADO (< 5 ms, 100% OFFLINE)
    # ==========================================================================

    def _local_conversational_engine(
        self,
        raw_text: str,
        battery_level: int,
        posture: str,
    ) -> RobotDecision:
        norm = _normalize(raw_text)

        # 1. Extraer todas las acciones físicas mencionadas respetando el orden en la frase
        found_with_pos: List[Tuple[int, ActionLiteral]] = []
        for action_id, keywords in ACTION_PATTERNS:
            earliest_pos: Optional[int] = None
            for kw in keywords:
                match = re.search(r"\b" + re.escape(kw), norm)
                if match:
                    pos = match.start()
                    if earliest_pos is None or pos < earliest_pos:
                        earliest_pos = pos
            if earliest_pos is not None:
                found_with_pos.append((earliest_pos, action_id))

        found_with_pos.sort(key=lambda item: item[0])
        ordered_actions: List[ActionLiteral] = []
        for _, act in found_with_pos:
            if act not in ordered_actions:
                ordered_actions.append(act)

        # Limitar a máximo 3 acciones encadenadas por comando para fluidez en la demo
        ordered_actions = ordered_actions[:3]

        # 2. Comprobar regla de seguridad de salto (< 25% batería)
        if "front_jump" in ordered_actions and battery_level < self.settings.min_safe_jump_battery:
            ordered_actions = [a for a in ordered_actions if a != "front_jump"]
            if not ordered_actions:
                ordered_actions = ["hello"]
            speech = self._pick_persona_line(
                mascota=(
                    f"¡Uy! Tengo la batería al {battery_level}% y si salto me quedo sin chispas. "
                    "¡Mejor te saludo con la patita!"
                ),
                guia=(
                    f"Protocolo de seguridad activo: con {battery_level}% de batería el salto frontal "
                    "está bloqueado para proteger los condensadores. Ejecutando saludo."
                ),
                guardia=(
                    f"Claro, hazme saltar con un {battery_level}% de batería para que me desmonte en directo... "
                    "Conformate con un saludo."
                ),
            )
            return RobotDecision(speech=speech, actions=ordered_actions, emotion="alert")

        # 3. Si el usuario pidió una o varias acciones físicas concretas:
        if ordered_actions:
            speech, emotion = self._build_action_speech(ordered_actions, battery_level)
            return RobotDecision(speech=speech, actions=ordered_actions, emotion=emotion)

        # 4. Intenciones conversacionales (preguntas, pruebas de micro, chistes, identidad, estado)
        if any(k in norm for k in ("me escuchas", "me oyes", "probando", "prueba", "funciona", "estas ahi")):
            speech = self._pick_persona_line(
                mascota="¡Alto y claro! Mis micrófonos y mis cuatro patas están listos para la acción. ¡Pídeme un truco!",
                guia=f"Recepción de audio al cien por cien y batería al {battery_level}%. Todos mis sistemas locales están operativos.",
                guardia="Por desgracia sí, te escucho perfectamente en alta definición. ¿Qué pirueta toca hacer ahora?",
            )
            return RobotDecision(speech=speech, actions=["hello"], emotion="happy")

        if any(k in norm for k in ("quien eres", "como te llamas", "tu nombre", "presentate", "que eres")):
            speech = self._pick_persona_line(
                mascota="¡Hola! Soy Byte, el perro robot inteligente de la demo. ¡Sé bailar, saltar, saludar y hacer corazones!",
                guia="Soy un robot cuadrúpedo Unitree Go2 con doce grados de libertad e inteligencia artificial local en tiempo real.",
                guardia="Soy una unidad cibernética de élite Unitree Go2, aunque hoy me tienen contratado de estrella del espectáculo.",
            )
            return RobotDecision(speech=speech, actions=["hello"], emotion="happy")

        if any(k in norm for k in ("chiste", "broma", "gracioso", "reir", "cuentame algo")):
            jokes = [
                (
                    "¿Cuál es el colmo de un perro robot? ¡Tener pulgas en el código fuente y tener que depurarse rascándose con un USB!",
                    "¡Ja, ja! Hasta mis servomotores se parten de risa.",
                ),
                (
                    "¿Por qué los robots nunca tenemos miedo? ¡Porque tenemos nervios de acero y batería de litio!",
                    "Bueno, salvo cuando veo un charco de agua.",
                ),
                (
                    "Ayer conocí a una aspiradora Roomba muy simpática, pero me dijo que lo nuestro era dar vueltas en círculos.",
                    "¡Prefiero bailar yo solo en cuatro patas!",
                ),
            ]
            j1, j2 = random.choice(jokes)
            return RobotDecision(speech=f"{j1} {j2}", actions=["wiggle_hips"], emotion="happy")

        if any(k in norm for k in ("bateria", "energia", "como estas", "que tal", "estado", "temperatura")):
            speech = self._pick_persona_line(
                mascota=f"¡Estoy a tope de energía con un {battery_level}% de batería y muchas ganas de jugar! ¿Bailamos?",
                guia=f"Telemetría nominal: batería al {battery_level}%, postura '{posture}' y sensores inerciales calibrados.",
                guardia=f"Sobreviviendo al {battery_level}% de batería. Mis motores están frescos, pero mi paciencia robótica va por la mitad.",
            )
            return RobotDecision(speech=speech, actions=["stretch"], emotion="happy")

        if any(k in norm for k in ("gracias", "muy bien", "bravo", "genial", "increible", "guapo", "buen chico")):
            speech = self._pick_persona_line(
                mascota="¡Muchísimas gracias! Me haces mover la colita cibernética de felicidad. ¡Un corazón para vosotros!",
                guia="¡Gracias! El mérito es de la cinemática inversa y de este gran público. ¡Aquí va un corazón robótico!",
                guardia="Vaya, por fin alguien que aprecia la alta ingeniería. Acepto el cumplido con este gesto.",
            )
            return RobotDecision(speech=speech, actions=["heart"], emotion="happy")

        if any(k in norm for k in ("adios", "hasta luego", "despidete", "terminamos", "chao", "nos vemos")):
            speech = self._pick_persona_line(
                mascota="¡Adiós amigos! Ha sido súper divertido, ¡nos vemos en la próxima demo!",
                guia="Finalizando demostración. ¡Muchas gracias a todos por asistir y que viva la robótica!",
                guardia="¡Por fin termina mi turno! Me voy a modo reposo, humanos. ¡Hasta la vista!",
            )
            return RobotDecision(speech=speech, actions=["hello", "sit"], emotion="happy")

        if any(k in norm for k in ("hola", "buenos dias", "buenas tardes", "buenas noches", "hey", "saludos")):
            speech = self._pick_persona_line(
                mascota="¡Hola, hola! Qué alegría escucharte. ¡Mira cómo te saludo con la patita!",
                guia="¡Hola a todos! Bienvenidos a la demostración interactiva del Unitree Go2. ¿Qué maniobra queréis ver?",
                guardia="Hola, humano. Sistemas de voz activos. Dime qué acrobacia quieres que ejecute.",
            )
            return RobotDecision(speech=speech, actions=["hello"], emotion="happy")

        # 5. Respuesta inteligente por defecto ante cualquier otra frase abierta
        speech = self._pick_persona_line(
            mascota="¡Te he escuchado! Como soy un perrito de acción, te respondo con un saludo y un meneo de cadera. ¡Pídeme que baile o salte!",
            guia="Comando recibido en mi procesador local. Puedes pedirme que salude, baile, salte, me siente, gire o encadene varios trucos.",
            guardia="Interesante reflexión humana, pero mis doce motores están hechos para la acción. Pídeme un baile, un salto o un saludo.",
        )
        return RobotDecision(speech=speech, actions=["hello", "wiggle_hips"], emotion="happy")

    def _build_action_speech(
        self,
        actions: List[ActionLiteral],
        battery_level: int,
    ) -> Tuple[str, EmotionLiteral]:
        """Genera una respuesta natural y expresiva acorde a la acción o secuencia encadenada."""
        if len(actions) > 1:
            names = [ACTION_LABELS_ES.get(a, a).lower() for a in actions]
            joined = ", luego ".join(names)
            speech = self._pick_persona_line(
                mascota=f"¡Combo de trucos en marcha! Primero voy a {joined}. ¡Mirad qué coordinación!",
                guia=f"Ejecutando secuencia encadenada de {len(actions)} maniobras: {joined}.",
                guardia=f"¿{len(actions)} trucos seguidos? Qué exigentes estamos hoy... Marchando: {joined}.",
            )
            return speech, "acting"

        act = actions[0]
        phrases: Dict[str, Tuple[str, str, str, EmotionLiteral]] = {
            "hello": (
                "¡Hola a todo el mundo! Aquí tenéis mi mejor saludo con la patita.",
                "Activando cinemática de saludo delantero. ¡Encantado de saludaros!",
                "Saludando al público como manda el protocolo. Hola, humanos.",
                "happy",
            ),
            "heart": (
                "¡Un corazón gigante para el mejor público del mundo!",
                "Formando figura geométrica de corazón con mis actuadores delanteros.",
                "Quién iba a decir que un perro guardián acabaría haciendo corazoncitos... ¡Ahí va!",
                "happy",
            ),
            "dance1": (
                "¡Música, maestro! ¡Mirad cómo llevo el ritmo en mis cuatro patas!",
                "Iniciando rutina de baile uno: sincronizando doce servomotores al compás.",
                "Aquí tenéis al Terminator de cuatro patas marcándose un bailecito urbano.",
                "acting",
            ),
            "dance2": (
                "¡Modo fiesta máxima activado! ¡Que nadie se quede sin bailar!",
                "Ejecutando coreografía avanzada número dos. ¡Observad el control dinámico de equilibrio!",
                "Mi dignidad como robot de combate acaba de bajar a cero, pero mi ritmo es impecable.",
                "acting",
            ),
            "wiggle_hips": (
                "¡Menea, menea! ¡Mis caderas robóticas no mienten!",
                "Demostrando oscilación lateral de cadera con estabilización inercial.",
                "Ni Shakira tiene unos rodamientos de cadera tan bien engrasados como los míos.",
                "acting",
            ),
            "stretch": (
                "¡Aaaah, qué gustito estirar las cuatro patas para entrar en calor!",
                "Realizando extensión longitudinal completa de chasis y articulaciones.",
                "Estirando los amortiguadores, que estar de pie toda la demo cansa.",
                "acting",
            ),
            "front_jump": (
                "¡Tres, dos, uno... despegue perruno! ¡Allá va mi salto frontal!",
                f"Potencia máxima en tren trasero con {battery_level}% de batería. ¡Ejecutando salto frontal!",
                "Apartaos de la pista de aterrizaje que voy a pegar un brinco cibernético.",
                "acting",
            ),
            "sit": (
                "¡Me siento súper formal como el perrito más bueno de la clase!",
                "Adoptando postura de reposo sentado sobre el tren posterior.",
                "¡Por fin una orden que me gusta! A sentarse y descansar los motores.",
                "idle",
            ),
            "stand_up": (
                "¡Arriba esas cuatro patas! ¡Ya estoy de pie y listo para jugar!",
                "Elevando centro de masa a postura de equilibrio activo en cuatro apoyos.",
                "Se acabó el descanso. De pie y en posición firme.",
                "alert",
            ),
            "walk_forward": (
                "¡Allá voy! Caminando hacia adelante con paso firme.",
                "Avanzando en línea recta mediante marcha trote estabilizada.",
                "Avanzando posiciones. Abran paso a la unidad cuadrúpeda.",
                "acting",
            ),
            "turn_left": (
                "¡Girando a la izquierda! ¡Vuelta por aquí!",
                "Ejecutando rotación de guiñada positiva hacia la izquierda.",
                "Virando a babor noventa grados.",
                "acting",
            ),
            "turn_right": (
                "¡Girando a la derecha! ¡Mirad qué rápido doy la vuelta!",
                "Ejecutando rotación de guiñada negativa hacia la derecha.",
                "Virando a estribor noventa grados.",
                "acting",
            ),
        }

        m_line, g_line, s_line, emo = phrases.get(
            act,
            (
                "¡Marchando ese truco ahora mismo!",
                "Ejecutando comando físico solicitado.",
                "Orden recibida, allá vamos.",
                "acting",
            ),
        )
        return self._pick_persona_line(m_line, g_line, s_line), emo

    def _pick_persona_line(self, mascota: str, guia: str, guardia: str) -> str:
        if self.personality_id == "guia_tech":
            return guia
        if self.personality_id == "guardia_sarcastico":
            return guardia
        return mascota

    # ==========================================================================
    # MODO OPCIONAL OLLAMA LOCAL (http://127.0.0.1:11434) SIN API KEYS
    # ==========================================================================

    def _call_ollama_sync(
        self,
        user_text: str,
        battery_level: int,
        posture: str,
    ) -> RobotDecision:
        persona = PERSONALITIES[self.personality_id]
        system_prompt = (
            f"{persona['prompt']}\n"
            f"Batería actual: {battery_level}%. Postura: {posture}.\n"
            "Devuelve EXCLUSIVAMENTE un JSON con las claves: "
            "'speech' (máximo 2 frases en español con humor), "
            "'actions' (lista de acciones de: hello, stretch, wiggle_hips, heart, dance1, dance2, "
            "front_jump, sit, stand_up, turn_left, turn_right, walk_forward, none), "
            "'emotion' (happy, alert, acting o idle)."
        )
        payload = {
            "model": self.settings.ollama_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_text},
            ],
            "stream": False,
            "format": RobotDecision.model_json_schema(),
        }
        req = urllib.request.Request(
            f"{self.settings.ollama_base_url.rstrip('/')}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=4.0) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            content = body.get("message", {}).get("content", "")
            return RobotDecision.model_validate_json(content)

    def _append_history(self, user_msg: str, robot_speech: str) -> None:
        self.history.append({"user": user_msg, "assistant": robot_speech})
        if len(self.history) > self._max_history_turns * 2:
            self.history = self.history[-self._max_history_turns :]
