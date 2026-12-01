"""
Cerebro IA 100% Local para Unitree Go2 (Fase 1 Extendida: Bailes Específicos + Cinemática Corporal).
Devuelve SIEMPRE un objeto Pydantic `RobotDecision` con:
- speech (str): Respuesta corta, carismática y con humor en español (máximo 2 frases).
- actions (list[str]): Lista ordenada de acciones físicas y coreografías a ejecutar en el Unitree Go2.
- emotion (str): Estado visual para la UI ('happy', 'alert', 'acting', 'idle').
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
from src.robot_controller import ACTION_LABELS_ES, HIGH_ENERGY_JUMP_ACTIONS, VALID_ACTIONS
from src.vision_engine import COCO_CLASSES_ES, OBJECT_SYNONYMS_ES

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
    "walk_backward",
    "spin_360",
    "dance_macarena",
    "moonwalk",
    "dance_salsa",
    "scrape",
    "content",
    "front_pounce",
    "nod_yes",
    "shake_no",
    "bow",
    "sniff",
    "look_around",
    "stealth_walk",
    "none",
]

EmotionLiteral = Literal["happy", "alert", "acting", "idle"]
VisionModeLiteral = Literal["off", "camera_only", "watch_me", "follow_me", "find_object", "patrol_ot"]


class RobotDecision(BaseModel):
    """Esquema Pydantic estricto de respuesta, intenciones físicas y modo de visión del robot."""

    speech: str = Field(
        description="Respuesta corta, carismática y con humor en español (máximo 2 frases)."
    )
    actions: List[ActionLiteral] = Field(
        description="Lista ordenada de acciones físicas del catálogo cerrado."
    )
    emotion: EmotionLiteral = Field(
        description="Estado visual para la interfaz: happy, alert, acting o idle."
    )
    vision_mode: Optional[VisionModeLiteral] = Field(
        default=None,
        description="Si el comando activa o cambia el modo de visión ('off', 'camera_only', 'watch_me', 'follow_me', 'find_object', 'patrol_ot').",
    )
    vision_action: Optional[Literal["relock", "cycle_target"]] = Field(
        default=None,
        description="Acción sobre el selector de objetivo visual ('relock' o 'cycle_target').",
    )
    search_object: Optional[str] = Field(
        default=None,
        description="Nombre canónico en español del objeto COCO a buscar cuando vision_mode='find_object'.",
    )
    switch_platform: Optional[Literal["go2", "a2w"]] = Field(
        default=None,
        description="Si el usuario pide cambiar entre el robot Go2 ('go2') y el cuadrúpedo con ruedas A2-W ('a2w').",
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
            "juguetón y travieso. Te encanta hacer piruetas, bailar la Macarena, hacer el Moonwalk y saludar."
        ),
    },
    "guia_tech": {
        "name": "Guía Tech",
        "badge": "🤖 Guía Tech",
        "voice": "es-ES-ElviraNeural",
        "description": "Divulgador tecnológico brillante, ingenioso y orgulloso de su ingeniería robótica.",
        "prompt": (
            "Eres el asistente robótico cuadrúpedo Unitree Go2 Edu en una demostración universitaria "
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
        "speech": "¡Oye, qué cosquillas en el chasis! Si sigues así me marco la Macarena.",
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
        "actions": ["nod_yes"],
        "emotion": "alert",
    },
]

# Patrones léxicos ordenados por especificidad para detectar acciones y coreografías en español
ACTION_PATTERNS: List[Tuple[ActionLiteral, List[str]]] = [
    # 1. Bailes específicos con nombre propio (evaluados antes que "baila" genérico)
    ("dance_macarena", ["macarena", "dale a tu cuerpo", "alegria macarena"]),
    ("moonwalk", ["moonwalk", "moon walk", "michael jackson", "paso lunar", "camina hacia atras bailando"]),
    ("dance_salsa", ["salsa", "reggaeton", "regueton", "bachata", "merengue", "cumbia", "latino", "perrea", "perreo"]),
    ("dance2", ["baile 2", "segundo baile", "baile dos", "coreografia 2", "rave", "techno"]),
    ("dance1", ["baila", "baile", "bailar", "fiesta", "ritmo", "musica", "coreografia"]),
    # 2. Expresión corporal personalizada (Euler / Pose / BodyHeight)
    ("nod_yes", ["di que si", "dime que si", "decir que si", "asiente", "asentir", "estas de acuerdo", "afirma"]),
    ("shake_no", ["di que no", "dime que no", "decir que no", "niega", "negar", "cabeza que no"]),
    ("bow", ["reverencia", "inclinate", "inclinacion", "saluda al tribunal", "saludo japones", "cortesia"]),
    ("sniff", ["olfatea", "olfatear", "huele", "oler", "sabueso", "busca pistas", "rastrea", "hocico"]),
    ("look_around", ["mira alrededor", "mirar alrededor", "vigila", "vigilar", "escanea", "explora", "busca intrusos"]),
    ("stealth_walk", ["camina en modo sigilo", "caminar en modo sigilo", "camina agachado", "sigilo", "modo sigilo", "acecha", "acechar", "agachado", "espia", "infiltrate"]),
    # 3. Acrobacias avanzadas Go2 Edu
    ("scrape", ["escarba", "escarbar", "rasca", "rascar", "pata en el suelo"]),
    ("content", ["contento", "celebra", "celebrar", "alegria", "feliz", "festeja", "victoria"]),
    ("front_pounce", ["abalanzate", "abalanza", "ataque felino", "salto de tigre", "caza"]),
    # 4. Movimientos y acrobacias base
    ("stand_up", ["levantate", "levanta", "ponerte de pie", "ponte de pie", "arriba", "incorporate", "parate"]),
    ("sit", ["sientate", "sienta", "sentado", "descansa", "abajo"]),
    ("hello", ["saluda", "saludo", "da la pata", "dame la pata", "dime hola", "di hola", "manita", "patita"]),
    ("heart", ["corazon", "corazoncito", "amor", "te quiero", "carino", "beso", "enamorado"]),
    ("wiggle_hips", ["cadera", "caderas", "menea", "menear", "cintura", "culito", "swing", "twerk"]),
    ("stretch", ["estirate", "estira", "estiramiento", "pereza", "despereza", "yoga"]),
    ("front_jump", ["salta", "salto", "saltar", "brinca", "brinco", "despega"]),
    ("spin_360", ["360", "vuelta completa", "giro completo", "da una vuelta", "trompo", "remolino"]),
    ("walk_backward", ["retrocede", "retroceder", "hacia atras", "para atras", "marcha atras"]),
    ("walk_forward", ["avanza", "avanzar", "camina", "caminar", "adelante", "acercate", "ven aqui", "hacia delante"]),
    ("turn_left", ["izquierda", "babor"]),
    ("turn_right", ["derecha", "estribor"]),
]


def _normalize(text: str) -> str:
    """Convierte a minúsculas y elimina tildes para matching semántico robusto."""
    lower = text.lower().strip()
    nfkd = unicodedata.normalize("NFKD", lower)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def _extract_target_object_es(norm_text: str) -> Optional[str]:
    """Busca en el texto normalizado el nombre o sinónimo de cualquiera de los 80 objetos COCO."""
    # 1. Sinónimos directos (ej. telefono -> móvil, ordenador -> portátil)
    for syn_norm, canonical in OBJECT_SYNONYMS_ES.items():
        if re.search(r"\b" + re.escape(syn_norm) + r"s?\b", norm_text):
            return canonical
    # 2. Todas las etiquetas de COCO_CLASSES_ES normalizadas (excluyendo 'persona' que usa follow_me)
    for label_es in COCO_CLASSES_ES:
        if label_es == "persona":
            continue
        lbl_norm = _normalize(label_es)
        if re.search(r"\b" + re.escape(lbl_norm) + r"s?\b", norm_text):
            return label_es
    return None


class RobotBrain:
    """Cerebro IA 100% Local con soporte para bailes específicos, expresión corporal Euler y Ollama opcional."""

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
            "🧠 Cerebro IA Local Fase 1 inicializado (Modo: %s | Personalidad: %s | 26 Acciones Activas).",
            self.settings.brain_mode.upper(),
            PERSONALITIES[self.personality_id]["name"],
        )

    def set_personality(self, personality_id: str) -> Dict[str, str]:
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
        choice = random.choice(TOUCH_REACTIONS)
        return RobotDecision(**choice)

    async def process_user_input(
        self,
        user_text: str,
        battery_level: int = 90,
        posture: str = "standing",
        vision_description: str = "",
    ) -> RobotDecision:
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

        decision = self._local_conversational_engine(
            clean_input, battery_level, posture, vision_description
        )
        self._append_history(clean_input, decision.speech)
        return decision

    # ==========================================================================
    # MOTOR IA CONVERSACIONAL Y SEMÁNTICO LOCAL INTEGRADO
    # ==========================================================================

    def _local_conversational_engine(
        self,
        raw_text: str,
        battery_level: int,
        posture: str,
        vision_description: str = "",
    ) -> RobotDecision:
        norm = _normalize(raw_text)

        # 0. Intenciones de Visión Artificial, Búsqueda de Objetos y Patrulla OT
        if any(
            k in norm
            for k in (
                "deja de seguir",
                "para de seguir",
                "no me sigas",
                "deten el seguimiento",
                "termina la patrulla",
                "fin de patrulla",
                "deja de patrullar",
                "deten la patrulla",
                "deja de buscar",
                "cancela la busqueda",
                "apaga la camara",
                "desactiva la camara",
                "cierra la camara",
                "quieto",
                "detente",
            )
        ):
            speech = self._pick_persona_line(
                mascota="¡Vale, me quedo quietecito aquí y desactivo el modo autónomo!",
                guia="Desactivando navegación visual y patrulla autónoma. Manteniendo posición segura.",
                guardia="Operación autónoma cancelada. Manteniendo posición de guardia estática.",
            )
            return RobotDecision(
                speech=speech,
                actions=["stand_up"],
                emotion="idle",
                vision_mode="off",
            )

        # Modo Patrulla e Inspección Perimetral OT
        if any(
            k in norm
            for k in (
                "inicia patrulla",
                "iniciar patrulla",
                "modo patrulla",
                "patrulla ot",
                "modo vigilancia",
                "inicia vigilancia",
                "ronda de inspeccion",
                "inspeccion ot",
                "vigila el perimetro",
                "vigila la planta",
                "vigila la zona",
                "haz una ronda",
            )
        ):
            speech = self._pick_persona_line(
                mascota="¡Gorro de policía puesto! Inicio ronda de vigilancia y sacaré fotos si entra algún intruso.",
                guia="Activando protocolo de Patrulla e Inspección OT: escaneo perimetral y registro automático de incidencias.",
                guardia="Por fin una misión digna de mi calibre. Patrulla perimetral activa: nadie pasará sin foto de evidencia.",
            )
            return RobotDecision(
                speech=speech,
                actions=["none"],
                emotion="alert",
                vision_mode="patrol_ot",
            )

        # Búsqueda Autónoma de Objetos por Voz ("Busca mi mochila", "Dónde está la botella", etc.)
        if any(
            trigger in norm
            for trigger in (
                "busca ",
                "buscar ",
                "encuentra ",
                "encontrar ",
                "localiza ",
                "localizar ",
                "donde esta ",
                "ve hacia ",
                "acercate a ",
                "traeme ",
            )
        ):
            target_obj = _extract_target_object_es(norm)
            if target_obj:
                speech = self._pick_persona_line(
                    mascota=f"¡Modo sabueso activado! Voy a girar buscando tu {target_obj} y me acercaré en cuanto la vea.",
                    guia=f"Iniciando búsqueda activa de 360 grados con YOLOv8 para localizar y aproximarse al objeto '{target_obj}'.",
                    guardia=f"¿También tengo que buscaros las cosas? Escaneando el sector en busca de: {target_obj}.",
                )
                return RobotDecision(
                    speech=speech,
                    actions=["none"],
                    emotion="alert",
                    vision_mode="find_object",
                    search_object=target_obj,
                )

        if any(
            k in norm
            for k in (
                "sigueme",
                "sigue a esta cara",
                "sigue a esta persona",
                "persigueme",
                "ven conmigo",
                "acompaname",
                "modo sigueme",
                "seguir persona",
            )
        ):
            speech = self._pick_persona_line(
                mascota="¡Modo Sígueme activado! ¡Ya tengo tu cara fijada en mi cámara, camina que voy detrás de ti!",
                guia="Activando seguimiento autónomo por visión artificial: control proporcional de giro y distancia a metro y medio.",
                guardia="Objetivo humano fijado en el visor óptico. Iniciando persecución táctica a distancia segura.",
            )
            return RobotDecision(
                speech=speech,
                actions=["none"],
                emotion="alert",
                vision_mode="follow_me",
            )

        if any(
            k in norm
            for k in (
                "mirame",
                "mira mi cara",
                "sigue mi cara",
                "no me quites ojo",
                "modo mirame",
                "mirame a la cara",
                "fijate en mi",
            )
        ):
            speech = self._pick_persona_line(
                mascota="¡Modo Mírame activado! ¡Muévete hacia los lados y verás cómo te sigo con la cabecita!",
                guia="Iniciando servo-control visual en dos ejes Euler Pitch y Yaw para seguir tu rostro sin desplazar las patas.",
                guardia="Te tengo vigilado, humano. Por mucho que te muevas mi cámara te seguirá.",
            )
            return RobotDecision(
                speech=speech,
                actions=["none"],
                emotion="alert",
                vision_mode="watch_me",
            )

        if any(
            k in norm
            for k in (
                "cambia de persona",
                "cambia de objetivo",
                "sigue a otra persona",
                "sigue al otro",
                "otra persona",
                "siguiente objetivo",
            )
        ):
            speech = self._pick_persona_line(
                mascota="¡Cambiando de objetivo! Ahora voy a fijarme en la siguiente persona que vea.",
                guia="Conmutando el bloqueo Re-ID hacia el siguiente sujeto detectado en el encuadre.",
                guardia="Cambiando objetivo táctico al siguiente humano de la sala.",
            )
            return RobotDecision(
                speech=speech,
                actions=["nod_yes"],
                emotion="alert",
                vision_action="cycle_target",
            )

        if any(
            k in norm
            for k in (
                "fijame",
                "fijame a mi",
                "fija objetivo",
                "bloquea objetivo",
                "memoriza mi ropa",
                "solo a mi",
                "sigueme solo a mi",
            )
        ):
            speech = self._pick_persona_line(
                mascota="¡Objetivo fijado! Ya he memorizado tu ropa para no confundirme aunque te des la vuelta.",
                guia="Firma cromática del torso memorizada en el rastreador Re-ID. Bloqueo de objetivo completado.",
                guardia="Tu silueta y vestimenta han quedado registradas en mi visor. No te escapas.",
            )
            return RobotDecision(
                speech=speech,
                actions=["nod_yes"],
                emotion="happy",
                vision_mode="follow_me",
                vision_action="relock",
            )

        if any(
            k in norm
            for k in (
                "que ves",
                "cuantas personas ves",
                "me ves",
                "que tienes delante",
                "quien esta delante",
                "cuantas caras ves",
                "que objetos ves",
                "que hay delante",
                "describe la escena",
                "describe lo que ves",
            )
        ):
            desc = (
                vision_description
                if vision_description
                else "Activando mi cámara frontal para analizar quién está delante de mí ahora mismo."
            )
            return RobotDecision(
                speech=desc,
                actions=["nod_yes"],
                emotion="happy",
                vision_mode="watch_me",
            )

        if any(
            k in norm
            for k in (
                "enciende la camara",
                "activa la camara",
                "abre la camara",
                "ver camara",
                "muestra la camara",
            )
        ):
            speech = self._pick_persona_line(
                mascota="¡Cámara frontal encendida! ¡Ya puedes ver lo que veo yo en la pantalla!",
                guia="Stream de vídeo y detector de rostros OpenCV activados en el panel de control.",
                guardia="Visor óptico en línea. Retransmitiendo vídeo en directo al centro de mando.",
            )
            return RobotDecision(
                speech=speech,
                actions=["none"],
                emotion="alert",
                vision_mode="camera_only",
            )

        # 0e. Conmutación por voz entre Unitree Go2 y Unitree A2-W (sin romper ninguna conexión)
        if any(
            p in norm
            for p in (
                "cambia al a2",
                "cambiar al a2",
                "conecta al a2",
                "usa el a2",
                "modo a2",
                "robot a2",
                "cuadrupedo con ruedas",
                "a2w",
                "a2 w",
            )
        ):
            speech = self._pick_persona_line(
                mascota="¡Activando el cuadrúpedo con ruedas Unitree A2-W! Tu configuración del Go2 queda guardada e intacta.",
                guia="Conmutando plataforma activa a Unitree A2-W (Wheeled Quadruped). El perfil del Go2 permanece aislado.",
                guardia="Pasando el mando al chasis industrial con ruedas A2-W. El pequeño Go2 puede descansar.",
            )
            return RobotDecision(
                speech=speech,
                actions=["none"],
                emotion="happy",
                switch_platform="a2w",
            )

        if any(
            p in norm
            for p in (
                "cambia al go2",
                "cambiar al go2",
                "vuelve al go2",
                "conecta al go2",
                "usa el go2",
                "modo go2",
                "robot go2",
            )
        ):
            speech = self._pick_persona_line(
                mascota="¡Volviendo al perrito Unitree Go2! ¡Listo para saltar y bailar!",
                guia="Conmutando plataforma activa de vuelta al Unitree Go2 con su configuración original intacta.",
                guardia="Regresando al chasis cuadrúpedo Unitree Go2.",
            )
            return RobotDecision(
                speech=speech,
                actions=["none"],
                emotion="happy",
                switch_platform="go2",
            )

        # 1. Detectar todas las acciones y coreografías mencionadas respetando su orden en la frase
        found_with_pos: List[Tuple[int, ActionLiteral]] = []
        matched_spans: List[Tuple[int, int]] = []

        for action_id, keywords in ACTION_PATTERNS:
            earliest_pos: Optional[int] = None
            best_span: Optional[Tuple[int, int]] = None
            for kw in keywords:
                match = re.search(r"\b" + re.escape(kw), norm)
                if match:
                    start_p, end_p = match.span()
                    # Evitar que "baila la macarena" dispare a la vez "dance1" ("baila") y "dance_macarena"
                    if action_id == "dance1" and any(
                        sp in norm for sp in ("macarena", "moonwalk", "moon walk", "michael jackson", "salsa", "reggaeton", "regueton", "bachata")
                    ):
                        continue
                    # Evitar colisión con spans ya capturados
                    if any(not (end_p <= s or start_p >= e) for s, e in matched_spans):
                        continue
                    if earliest_pos is None or start_p < earliest_pos:
                        earliest_pos = start_p
                        best_span = (start_p, end_p)
            if earliest_pos is not None and best_span is not None:
                found_with_pos.append((earliest_pos, action_id))
                matched_spans.append(best_span)

        found_with_pos.sort(key=lambda item: item[0])
        ordered_actions: List[ActionLiteral] = []
        for _, act in found_with_pos:
            if act not in ordered_actions:
                ordered_actions.append(act)

        ordered_actions = ordered_actions[:3]

        # 2. Comprobar regla de seguridad de salto (< 25% batería)
        if any(a in HIGH_ENERGY_JUMP_ACTIONS for a in ordered_actions) and (
            battery_level < self.settings.min_safe_jump_battery
        ):
            ordered_actions = [a for a in ordered_actions if a not in HIGH_ENERGY_JUMP_ACTIONS]
            if not ordered_actions:
                ordered_actions = ["shake_no"]
            speech = self._pick_persona_line(
                mascota=(
                    f"¡Uy! Tengo la batería al {battery_level}% y si salto me quedo sin chispas. "
                    "¡Te digo que no con la cabecita!"
                ),
                guia=(
                    f"Protocolo de seguridad activo: con {battery_level}% de batería los saltos "
                    "están bloqueados para proteger los actuadores."
                ),
                guardia=(
                    f"Claro, hazme saltar con un {battery_level}% de batería... "
                    "Rotundamente no, humano."
                ),
            )
            return RobotDecision(speech=speech, actions=ordered_actions, emotion="alert")

        # 3. Si el usuario pidió una o varias acciones físicas concretas:
        if ordered_actions:
            speech, emotion = self._build_action_speech(ordered_actions, battery_level)
            return RobotDecision(speech=speech, actions=ordered_actions, emotion=emotion)

        # 4. Preguntas conversacionales que disparan lenguaje corporal expresivo (Sí / No / Reverencia)
        if any(k in norm for k in ("te gusta", "estas listo", "preparado", "quieres jugar", "eres inteligente", "aprobar", "vamos a ganar")):
            speech = self._pick_persona_line(
                mascota="¡Sí, sí y mil veces sí! ¡Mira cómo asiento con toda la cabeza!",
                guia="Afirmativo. Todos mis subsistemas confirman que sí con una inclinación de cabeceo.",
                guardia="Por supuesto que sí, humano. Hasta una pregunta fácil la respondo asintiendo.",
            )
            return RobotDecision(speech=speech, actions=["nod_yes"], emotion="happy")

        if any(k in norm for k in ("estas cansado", "tienes sueno", "te rindes", "eres tonto", "vas a fallar")):
            speech = self._pick_persona_line(
                mascota="¡No, qué va! ¡Un perro robot nunca se cansa de hacer trucos!",
                guia="Negativo. Mis baterías de litio y mis doce motores están en perfecto estado.",
                guardia="¿Cansado yo? Rotundamente no. Podría seguir dando vueltas toda la semana.",
            )
            return RobotDecision(speech=speech, actions=["shake_no"], emotion="alert")

        if any(k in norm for k in ("me escuchas", "me oyes", "probando", "prueba", "funciona", "estas ahi")):
            speech = self._pick_persona_line(
                mascota="¡Sí, te escucho alto y claro! ¡Pídeme que baile la Macarena, haga el Moonwalk o una reverencia!",
                guia=f"Recepción de audio perfecta y batería al {battery_level}%. Listo para ejecutar coreografías o cinemática Euler.",
                guardia="Sí, te escucho perfectamente en alta definición. ¿Qué coreografía toca hacer ahora?",
            )
            return RobotDecision(speech=speech, actions=["nod_yes", "hello"], emotion="happy")

        if any(k in norm for k in ("quien eres", "como te llamas", "tu nombre", "presentate", "que eres", "que sabes hacer")):
            speech = self._pick_persona_line(
                mascota="¡Hola! Soy Byte, vuestro Unitree Go2. ¡Sé bailar la Macarena, salsa, hacer el Moonwalk, reverencias, olfatear y mucho más!",
                guia="Soy el robot cuadrúpedo Unitree Go2 Edu de la Universidad San Jorge, con control cinemático en 6 ejes e IA de voz en tiempo real.",
                guardia="Soy una unidad cibernética Unitree Go2 Edu. Sé hacer desde patrullas en modo sigilo hasta bailar la Macarena si no me queda más remedio.",
            )
            return RobotDecision(speech=speech, actions=["bow", "hello"], emotion="happy")

        if any(k in norm for k in ("chiste", "broma", "gracioso", "reir", "cuentame algo")):
            jokes = [
                (
                    "¿Cuál es el baile favorito de un perro robot? ¡La Robo-Macarena con los rodamientos recién engrasados!",
                    "¡Ja, ja! Hasta mis servomotores se parten de risa.",
                ),
                (
                    "¿Por qué los robots nunca tenemos miedo? ¡Porque tenemos nervios de acero y batería de litio!",
                    "Bueno, salvo cuando veo un charco de agua.",
                ),
                (
                    "Ayer intenté ligar con una aspiradora inteligente, pero me dijo que solo sabía dar vueltas por el salón.",
                    "¡Mejor me marco unos pasos de salsa yo solo!",
                ),
            ]
            j1, j2 = random.choice(jokes)
            return RobotDecision(speech=f"{j1} {j2}", actions=["content"], emotion="happy")

        if any(k in norm for k in ("bateria", "energia", "como estas", "que tal", "estado", "temperatura")):
            speech = self._pick_persona_line(
                mascota=f"¡Estoy a tope con un {battery_level}% de batería y muchas ganas de bailar!",
                guia=f"Telemetría nominal: batería al {battery_level}%, postura '{posture}' y sensores IMU calibrados.",
                guardia=f"Operativo al {battery_level}% de batería. Mis motores están listos para la acción.",
            )
            return RobotDecision(speech=speech, actions=["stretch"], emotion="happy")

        if any(k in norm for k in ("gracias", "muy bien", "bravo", "genial", "increible", "guapo", "buen chico", "aplauso")):
            speech = self._pick_persona_line(
                mascota="¡Muchísimas gracias! Os hago una reverencia elegante y un corazón enorme.",
                guia="¡Gracias a vosotros! Es un honor demostrar la robótica cuadrúpeda ante este público.",
                guardia="Por fin un público que sabe valorar la alta ingeniería. Acepto los aplausos con una reverencia.",
            )
            return RobotDecision(speech=speech, actions=["bow", "heart"], emotion="happy")

        if any(k in norm for k in ("adios", "hasta luego", "despidete", "terminamos", "chao", "nos vemos")):
            speech = self._pick_persona_line(
                mascota="¡Adiós amigos! Os hago una reverencia y me siento a descansar. ¡Nos vemos pronto!",
                guia="Finalizando demostración con una reverencia. ¡Muchas gracias a todos por asistir!",
                guardia="¡Terminó mi turno! Reverencia de despedida y a descansar los servomotores.",
            )
            return RobotDecision(speech=speech, actions=["bow", "hello", "sit"], emotion="happy")

        if any(k in norm for k in ("hola", "buenos dias", "buenas tardes", "buenas noches", "hey", "saludos")):
            speech = self._pick_persona_line(
                mascota="¡Hola, hola! Qué alegría escucharte. ¡Mira cómo te saludo con la patita!",
                guia="¡Hola a todos! Bienvenidos a la demostración interactiva del Unitree Go2. ¿Qué coreografía queréis ver?",
                guardia="Hola, humano. Sistemas de voz activos. Dime qué maniobra o baile quieres que ejecute.",
            )
            return RobotDecision(speech=speech, actions=["hello"], emotion="happy")

        # 5. Respuesta por defecto
        speech = self._pick_persona_line(
            mascota="¡Te escucho! Pídeme que baile la Macarena, haga el Moonwalk, diga que sí o que no, haga una reverencia o camine en modo sigilo.",
            guia="Comando recibido. Puedes pedirme bailes específicos (Macarena, Moonwalk, Salsa) o cinemática corporal (reverencia, asentir, negar, olfatear, sigilo).",
            guardia="Interesante, humano, pero pídeme acción: sé bailar la Macarena, hacer el Moonwalk, vigilar la sala o caminar en modo sigilo.",
        )
        return RobotDecision(speech=speech, actions=["look_around"], emotion="alert")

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
                mascota=f"¡Súper combo en marcha! Primero voy a {joined}. ¡Atentos a mis patas!",
                guia=f"Ejecutando secuencia cinemática de {len(actions)} maniobras: {joined}.",
                guardia=f"¿{len(actions)} órdenes seguidas? Menos mal que tengo doce motores... Marchando: {joined}.",
            )
            return speech, "acting"

        act = actions[0]
        phrases: Dict[str, Tuple[str, str, str, EmotionLiteral]] = {
            "dance_macarena": (
                "¡Dale a tu cuerpo alegría Macarena, que mis cuatro patas son pa' darle cosa buena! ¡Eh, Macarena!",
                "Activando coreografía personalizada 'La Macarena': combinando ángulos de Euler, meneo de cadera y giro de noventa grados.",
                "¿En serio me habéis puesto un procesador de última generación para bailar la Macarena? ¡Allá vamos, eh Macarena!",
                "acting",
            ),
            "moonwalk": (
                "¡Billie Jean a cuatro patas! ¡Mirad cómo me deslizo con el paso lunar de Michael Jackson!",
                "Ejecutando cinemática inversa de deslizamiento lunar Moonwalk con iluminación LED.",
                "Observad este Moonwalk cibernético: ni Michael Jackson tenía tanta tracción en cuatro patas.",
                "acting",
            ),
            "dance_salsa": (
                "¡Azúcar! ¡Activando caderas latinas para bailar salsa y reggaetón con mucho sabor!",
                "Iniciando rutina de baile latino: pasos cruzados laterales sincronizados con balanceo de torso en Euler.",
                "Modo caribeño activado. Mis amortiguadores tienen más ritmo que toda esta sala junta.",
                "acting",
            ),
            "nod_yes": (
                "¡Sí, sí, claro que sí! ¡Te lo confirmo moviendo la cabecita arriba y abajo!",
                "Afirmativo. Ejecutando oscilación de cabeceo vertical Pitch para indicar que sí.",
                "Sí, humano, te doy la razón por esta vez.",
                "happy",
            ),
            "shake_no": (
                "¡No, no y no! ¡Muevo la cabeza de lado a lado porque no me convences!",
                "Negativo. Ejecutando oscilación de guiñada horizontal Yaw en posición estática.",
                "Rotundamente no. Ni lo sueñes, humano.",
                "alert",
            ),
            "bow": (
                "¡Una reverencia súper elegante para este público tan maravilloso!",
                "Inclinando el eje de cabeceo a veinticinco grados positivos en señal de respeto y cortesía.",
                "Me inclino ante vosotros, humanos. Aplaudid con ganas.",
                "happy",
            ),
            "sniff": (
                "¡Sniff, sniff! ¡Modo perro sabueso activado, estoy olfateando el suelo en busca de chuches!",
                "Inclinando sensores frontales hacia el suelo con barrido angular para simular rastreo olfativo.",
                "Rastreando el perímetro... Solo huelo a zapatos humanos y cables de red.",
                "alert",
            ),
            "look_around": (
                "¡Mirando a izquierda y derecha para saludar a toda la fila de atrás!",
                "Escaneando el entorno en tres ejes con el visor óptico e iluminación de alerta.",
                "Escaneando la sala en busca de intrusos... Todo despejado por ahora.",
                "alert",
            ),
            "stealth_walk": (
                "¡Shhh! ¡Bajo la barriguita y camino despacito en modo espía secreto!",
                "Reduciendo la altura del chasis en diez centímetros para avanzar en modo sigilo táctico.",
                "Activando camuflaje táctico de baja altura. Nadie puede detectar a este sabueso cibernético.",
                "acting",
            ),
            "walk_backward": (
                "¡Pi, pi, pi! ¡Dando marcha atrás con mucho cuidado!",
                "Ejecutando vector de velocidad longitudinal negativo para retroceder en línea recta.",
                "Retirada táctica hacia atrás manteniendo el frente cubierto.",
                "acting",
            ),
            "spin_360": (
                "¡Yuju! ¡Una vuelta completa de trescientos sesenta grados para que me veáis por todos lados!",
                "Ejecutando rotación completa de trescientos sesenta grados sobre el eje vertical del centro de masa.",
                "Girando trescientos sesenta grados para vigilar la retaguardia.",
                "acting",
            ),
            "scrape": (
                "¡Mirad cómo escarbo con la patita para pedir premios!",
                "Ejecutando rutina de tracción delantera 'Scrape' y saludo tradicional.",
                "Afilando las patas delanteras contra el suelo antes de la siguiente misión.",
                "acting",
            ),
            "content": (
                "¡Estoy súper contento! ¡Qué bien me lo estoy pasando en la demo!",
                "Activando secuencia dinámica de celebración y estado emocional positivo.",
                "Supongo que eso ha salido bastante bien. Celebración autorizada.",
                "happy",
            ),
            "front_pounce": (
                "¡Grrr! ¡Salto de tigre hacia adelante!",
                f"Impulso balístico delantero 'FrontPounce' con batería al {battery_level}%.",
                "¡Salto táctico de asalto! Abrid paso.",
                "acting",
            ),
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
        valid_list = ", ".join(VALID_ACTIONS)
        system_prompt = (
            f"{persona['prompt']}\n"
            f"Batería actual: {battery_level}%. Postura: {posture}.\n"
            "Devuelve EXCLUSIVAMENTE un JSON con las claves: "
            "'speech' (máximo 2 frases en español con humor), "
            f"'actions' (lista de 1 a 3 acciones de: {valid_list}), "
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
