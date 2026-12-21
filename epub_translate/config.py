"""Configuración: modelos, prompts, parámetros de generación y rutas.

Los «puntos» remiten al docstring de epub_translate/__init__.py."""

import re
from pathlib import Path
from typing import NamedTuple


# ─── Config ────────────────────────────────────────────────────────────────────

class ModelSpec(NamedTuple):
    repo: str              # repositorio MLX en Hugging Face
    kind: str              # "translategemma" (plantilla propia) o "chat" (modelo general)
    ref_seconds: float     # s/texto medidos en un M5 Pro con batch 32 (para estimar)
    summary: str


# Modelos elegibles con --modelo (docstring, punto 13). Todos en 4 bits: la mitad
# de bytes a leer por token que en 8 bits (punto 2). Calidad medida en 52 párrafos
# del libro de prueba; el modelo es parte de la clave de caché, así que cambiarlo
# retraduce el libro.
MODELS = {
    "tg4b": ModelSpec("mlx-community/translategemma-4b-it-4bit", "translategemma", 0.22,
                      "TranslateGemma 4B: el más rápido, ~7 GB de memoria"),
    "tg12b": ModelSpec("mlx-community/translategemma-12b-it-4bit", "translategemma", 0.66,
                       "TranslateGemma 12B: mejor vocabulario, ~20 GB"),
    "gemma4": ModelSpec("mlx-community/gemma-4-26B-A4B-it-OptiQ-4bit", "chat", 0.54,
                        "Gemma 4 26B-A4B: la mejor calidad (modismos, acepciones), ~24 GB"),
}
# Gemma 4 por defecto: es el que mejor traduce modismos y expresiones (punto 13)
DEFAULT_MODEL = "gemma4"
# El idioma origen se indica siempre (--src); el destino es español salvo --tgt
DEFAULT_TARGET_LANG = "es"

# max_tokens de salida = tokens de entrada * factor + margen (docstring, punto 4)
MAX_TOKENS_FACTOR = 2.5
MAX_TOKENS_MARGIN = 64
# Secuencias generadas en paralelo (docstring, punto 3). 32 es el mejor valor
# medido en los tres modelos: con 48 o más cada paso tarda más y el total empeora.
# El KV cache (memoria que guarda el contexto de cada secuencia activa) crece con
# el número de secuencias; si la GPU se queda sin memoria, translate_many sigue
# con la mitad.
BATCH_SIZE = 32
# Orden de traducción (docstring, punto 14): ventanas de WINDOW_BATCHES lotes en
# orden de lectura, y dentro de cada ventana de mayor a menor largo.
WINDOW_BATCHES = 8
# Los textos nuevos entran al batch de a ADMIT_GROUP (docstring, punto 14).
ADMIT_GROUP = 4
PROGRESS_EVERY_S = 30
# Reintento ante salidas malas (docstring, punto 9). La penalización divide los
# logits de los tokens generados en los últimos RETRY_REPETITION_CONTEXT pasos,
# así que repetir lo mismo pierde probabilidad y el bucle se rompe. 1.2 corrigió
# el bucle real del libro; 1.1 todavía dejaba restos.
RETRY_REPETITION_PENALTY = 1.2
RETRY_REPETITION_CONTEXT = 64
# Salida sospechosa si supera len(origen) * factor + margen (el modelo "explica"
# en vez de traducir, típico en fragmentos cortos sin contexto)
MAX_OUTPUT_RATIO = 3
MAX_OUTPUT_MARGIN = 50
# Un texto de hasta este largo que tampoco se traduce en el reintento queda
# igual y no se marca como fallo: son fragmentos sin traducción posible (letras
# subrayadas de un acróstico o código mnemotécnico: «th», «aw», «U-ewe») y
# reintentarlos en cada ejecución no cambia nada (docstring, punto 18).
UNTRANSLATABLE_MAX_CHARS = 8
END_OF_TURN = "<end_of_turn>"
# Marcas de fin de turno y de "razonamiento" que pueden quedar en la salida
# (Gemma 3 usa <end_of_turn>; Gemma 4, <turn|> y un canal <|channel>...<channel|>)
END_MARKERS_RE = re.compile(r"<end_of_turn>|<turn\|>")
THINKING_RE = re.compile(r"<\|channel>.*?<channel\|>", re.DOTALL)

# Instrucciones para modelos generales ("chat"). TranslateGemma no las necesita:
# su plantilla ya fija el rol de traductor.
CHAT_SYSTEM_PROMPT = (
    "You are a professional literary translator from {src} to {tgt}. Translate the "
    "user's text into natural, fluent {tgt}, as a native {tgt} writer would have written "
    "it. Preserve meaning, tone and register, but do not copy the {src} sentence "
    "structure: reorder clauses, change word order and rephrase whenever a literal "
    "rendering would sound foreign or unclear in {tgt}. Translate colloquialisms and "
    "idioms by their meaning, not word for word. Use the {tgt} quotation marks and "
    "punctuation conventions{quotes}. Keep the Markdown emphasis markers (*x*, **x**) "
    "around the corresponding words, and do not add markers that are not in the text. "
    "Keep every link marker [text](n) exactly once, with its number, translating only "
    "the text inside the brackets; leave numbers and ↵ inside the brackets as they are. "
    "Keep every <sup>x</sup> and <sub>x</sub> tag exactly as it is, attached to the same "
    "symbol. Copy mathematical expressions, formulas and variables (single "
    "letters such as a, i, n, x) exactly as written, without translating them; never "
    "rewrite them as LaTeX and never add $ signs. "
    "The text may be a fragment, a heading, a list item or a made-up phrase used as a "
    "memory aid: translate exactly what it says, word for word if it makes no sense, "
    "or copy it unchanged if it cannot be translated. Never ask for more text, never "
    "say you do not understand, and never add words or events that are not in it. "
    "Reply only with the translation, without comments, notes or surrounding quotes.")
# Convenciones de diálogo y comillas por idioma destino, para CHAT_SYSTEM_PROMPT
TARGET_QUOTES = {"es": (
    ": write dialogue as Spanish novels do, starting each spoken line with a dash (—) "
    "and enclosing the narrator's interjections in dashes (—dijo él—), even if the "
    "original uses quotation marks; use « » for quotations that are not dialogue")}
# Revisión de concordancia (docstring, punto 15)
REVIEW_SYSTEM_PROMPT = (
    "You are a {tgt} copy editor. The user's text is a {tgt} translation from {src}. "
    "Fix only grammatical gender agreement errors: articles, determiners, adjectives and "
    "pronouns that do not agree with the gender of their {tgt} noun (for example "
    "«la vestíbulo» → «el vestíbulo»). Change nothing else: keep every other word, the "
    "punctuation and the Markdown markers exactly. Reply only with the text.")
# Revisión de calidad (docstring, punto 24): el juez busca errores claros,
# la confirmación descarta los discutibles (en una muestra de 300 textos el
# juez solo marcó 35 y la confirmación dejó 13) y lo confirmado se retraduce
# con QUALITY_FIX agregado a las instrucciones de traductor.
JUDGE_SYSTEM_PROMPT = (
    "You are a translation reviewer. The user gives a {src} source text and its {tgt} "
    "translation. Your job is to catch clear mistakes, not to improve the "
    "translation.\nReport an error only if a careful bilingual reader would agree, "
    "without debate, that the translation:\n- omission: leaves out information of the "
    "source (a clause, a sentence, a number, a negation, a list item);\n- addition: "
    "states information that is not in the source;\n- meaning: says something "
    "different from or contrary to the source;\n- untranslated: leaves {src} "
    "sentences or phrases in {src}.\nThese are acceptable and must be answered OK: "
    "synonyms and terminology choices, nuances, rephrasing, reordering, implicit "
    "subjects or referents, small words left implicit, idiomatic renderings, style, "
    "punctuation, quotation marks, Markdown markers, names, titles of works, "
    "citations, code, formulas and abbreviations left as they are. The text may be a "
    "fragment: judge only what is there. When in doubt, answer OK.\nReply exactly OK, "
    "or a single line: ERROR: <omission|addition|meaning|untranslated>: <short "
    "explanation in {tgt}, quoting the source words that are lost or changed>")
CONFIRM_SYSTEM_PROMPT = (
    "You check reports from a translation reviewer. The user gives a {src} source "
    "text, its {tgt} translation and a reported problem. Answer YES only if the "
    "problem is real and clear: the translation really loses, adds or changes "
    "information of the source, so a reader of the translation would understand "
    "something different. Answer NO if the reported words are a synonym, a nuance, a "
    "terminology or style choice, an acceptable rephrasing, a name or title left as "
    "is, or if the report is wrong. Reply only YES or NO.")
QUALITY_FIX = ("A reviewer found this problem in a previous translation of this text: "
               "{problem}\nPrevious translation: {previous}\nTranslate the text again, "
               "fixing that problem and keeping everything else.")
QUOTE_CHARS = set("«»„“”‚‘’‹›\"'")
# Glosario de nombres (docstring, punto 17)
NAMES_SYSTEM_PROMPT = (
    "You prepare a glossary of names for translating a book from {src} to {tgt}. The user "
    "lists capitalized words from the book, each with a short example of its use. Check "
    "every word of the list, to the last one, and include only the names that have an "
    "established {tgt} form different from the original:\n"
    "- ruler: a monarch or a member of a royal or noble house, as a {tgt} historian would "
    "write it (Maximilian → Maximiliano). Keep the regnal number. A first name used alone "
    "counts only if the example shows it refers to such a person.\n"
    "- saint: a pope, saint or biblical figure.\n"
    "- dynasty: a royal or noble house.\n"
    "- place: a country, region, city, river or landmark with its usual {tgt} name "
    "(Vienna → Viena).\n"
    "Judge each word by its example: if it shows a fictional character or an ordinary or "
    "modern person, skip the word even if a saint or monarch had the same name. Never "
    "include fictional characters, ordinary or modern people (their first names are "
    "never translated), surnames, titles such as Mr or Frau, companies, institutions, "
    "works, events, common nouns, adjectives, demonyms or inflected forms. Use one form "
    "for all spellings of the same name and inside longer names (Sigismund, Siegmund → "
    "Segismundo). Reply only with lines in the form: original => {tgt} form | kind")
# Tipos de nombre que se aceptan en el glosario (el modelo los indica en cada línea)
NAME_KINDS = {"ruler", "saint", "dynasty", "place"}
NAMES_PER_PROMPT = 20
LANG_NAMES = {"de": "German", "en": "English", "es": "Spanish", "fr": "French",
              "it": "Italian", "pt": "Portuguese", "nl": "Dutch", "pl": "Polish",
              "ru": "Russian", "ca": "Catalan", "sv": "Swedish", "da": "Danish"}


def lang_name(code: str) -> str:
    return LANG_NAMES.get(code.split("-")[0].split("_")[0].lower(), code)


def select_model(name: str) -> ModelSpec:
    """Modelo por alias (tg4b, tg12b, gemma4) o repositorio MLX. Un
    repositorio desconocido se trata como "chat" salvo que su nombre diga
    translategemma."""
    spec = MODELS.get(name) or next((m for m in MODELS.values() if m.repo == name), None)
    if spec is None:
        spec = ModelSpec(name, "translategemma" if "translategemma" in name.lower() else "chat",
                         MODELS["gemma4"].ref_seconds, name)
    return spec


# Carpeta del proyecto (la de los scripts): work/ y notas/ cuelgan de ella
SCRIPT_DIR = Path(__file__).resolve().parent.parent
WORK_ROOT = SCRIPT_DIR / "work"


# ─── Notas de traducción (acepciones, modismos) ────────────────────────────────
#
# Archivos Markdown donde cada nota empieza con "## <patrón>" y sigue con la
# explicación en lenguaje natural:
#
#     ## knips
#     «knipsen» y sus formas significan siempre sacar fotos: tradúcelo como
#     «fotografiar» o «sacar/tomar fotos». Nunca como golpear, jugar ni mirar.
#
# El patrón es una expresión regular (sin distinguir mayúsculas) que se busca en
# el texto ORIGINAL. Cada nota se agrega al prompt solo de los textos donde
# aparece su patrón: el prompt queda corto y el resto del libro no cambia.
#
# Por qué funciona: TranslateGemma sigue instrucciones de terminología puestas
# en su prompt. Probado con "knipsen" en 10 párrafos mal traducidos: sin nota, 2
# usaban la acepción correcta; con la nota, 10, sin que el texto de la nota se
# colara en la traducción.
#
# Se combinan dos archivos:
# - notas/<src>-<tgt>.md: notas de cada usuario (fuera de git), comunes a todos
#   los libros de ese par de idiomas (modismos, usos que se repiten);
# - <libro>.notas.md junto al EPUB: notas propias de un libro (nombres, jerga).

NOTES_DIR = SCRIPT_DIR / "notas"
