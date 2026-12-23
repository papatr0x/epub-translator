"""Utilidades de texto y HTML compartidas: etiquetas, espacios, validación de salidas.

Los «puntos» remiten al docstring de epub_translate/__init__.py."""

import re
from typing import Callable

from bs4 import NavigableString, Tag

from .config import MAX_OUTPUT_MARGIN, MAX_OUTPUT_RATIO, UNTRANSLATABLE_MAX_CHARS


HTML_EXTENSIONS = {".html", ".xhtml", ".htm"}
SKIP_TAGS = {"style", "script", "head", "title", "link", "meta", "svg", "math"}
BLOCK_TAGS = {
    "p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "dt", "dd", "td", "th",
    "caption", "blockquote", "div", "figcaption", "pre", "section", "article",
    "aside", "header", "footer", "nav", "ul", "ol", "dl", "table", "tr",
    "tbody", "thead", "tfoot", "figure", "body", "html",
}
INLINE_TAGS = {
    "a", "abbr", "b", "bdi", "bdo", "cite", "code", "dfn", "em", "i", "kbd",
    "mark", "q", "s", "samp", "small", "span", "strong", "sub", "sup", "time",
    "u", "var", "font", "del", "ins",
}

# lookup(texto) -> traducción o None. Es la única forma en que el código de HTML
# accede a las traducciones: según qué lookup se le pase, el mismo código sirve
# para planificar (anotar lo que falta) o para aplicar (docstring, punto 6).
Lookup = Callable[[str], "str | None"]

# Inline que se traduce como Markdown (y se reconstruye)
MD_TAGS = {"em": "*", "i": "*", "cite": "*", "dfn": "*", "var": "*",
           "b": "**", "strong": "**"}
# Inline que obliga a traducir fragmento por fragmento para no perderlo
# (links, notas al pie, saltos de línea e imágenes no se pueden expresar en
# Markdown de forma que el modelo los respete)
PRESERVE_TAGS = {"a", "sup", "sub", "br", "img", "wbr", "code", "kbd", "samp"}
# Elementos sin texto que igual se ven: no son "anclas" que se puedan mover
VISIBLE_EMPTY_TAGS = ["br", "img", "wbr", "hr", "svg", "image", "math"]


# ─── Utilidades de texto ───────────────────────────────────────────────────────

def split_ws(text: str) -> tuple[str, str, str]:
    """Separa (espacio inicial, núcleo, espacio final)."""
    core = text.strip()
    if not core:
        return text, "", ""
    start = text.index(core)
    return text[:start], core, text[start + len(core):]


def has_letters(text: str) -> bool:
    return any(c.isalpha() for c in text)


def output_problem(src: str, out: str) -> str | None:
    """Motivo por el que una traducción parece mala, o None si parece correcta.

    Heurísticas baratas para los fallos reales observados (docstring, punto 9):
    - la misma palabra 8+ veces seguidas: bucle de la decodificación greedy;
    - salida > 3x el original + 50: el modelo "explica" en vez de traducir
      (pasa con fragmentos cortos como "th" o "WiE ES"). En el libro de prueba
      ninguna traducción normal de más de 40 caracteres superó 1.9x; el margen
      evita falsos positivos en textos cortos. Crece con el largo del original
      (10 + 4 por carácter, hasta 50): con un margen fijo, «th» → «Please
      provide the text you would like me to translate.» (55) pasaba.
    Un relleno apenas más largo que el original («And these:» → «Please
    provide…») no se puede distinguir así sin marcar traducciones buenas (los
    compuestos alemanes dan 3-4 palabras por una): lo evita el prompt, que pide
    traducir o copiar los fragmentos sin sentido en vez de pedir más texto.
    Se usa al generar y también al leer la caché, para corregir entradas malas
    de ejecuciones anteriores. Sobre las 3237 traducciones del libro de prueba
    marcó solo los 3 casos malos reales.
    """
    if not out:
        return "salida vacía"
    if re.search(r"\b(\w+)(?:\W+\1\b){7,}", out):
        return "bucle de repetición"
    # El margen crece con el original hasta MAX_OUTPUT_MARGIN: un fragmento de
    # 2 letras no puede dar 55 caracteres («th» → «Please provide the text you
    # would like me to translate.» pasaba con el margen fijo de 50)
    if len(out) > len(src) * MAX_OUTPUT_RATIO + min(MAX_OUTPUT_MARGIN, 10 + 4 * len(src)):
        return "salida demasiado larga"
    # Fórmulas reescritas en LaTeX («$f(n) = n$», «\pmod p»): en un libro de
    # matemáticas el modelo lo hacía con párrafos enteros
    if any(re.search(pat, out) and not re.search(pat, src) for pat in LATEX_MARKS):
        return "fórmulas en LaTeX"
    return None


LATEX_MARKS = (r"\$", r"\\[A-Za-z]{2,}")
INLINE_MATH_RE = re.compile(r"\$([^$\n]{1,120})\$")
# LaTeX simple que se puede escribir en Unicode (unwrap_math)
_GREEK = dict(zip(("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu "
                   "xi omicron pi rho sigma tau upsilon phi chi psi omega").split(),
                  "αβγδεζηθικλμνξοπρστυφχψω"))
LATEX_SYMBOLS = {
    **_GREEK, **{g.capitalize(): c.upper() for g, c in _GREEK.items()},
    "times": "×", "cdot": "·", "pm": "±", "le": "≤", "leq": "≤", "ge": "≥",
    "geq": "≥", "ne": "≠", "neq": "≠", "approx": "≈", "infty": "∞", "to": "→",
    "rightarrow": "→", "ldots": "…", "dots": "…", "in": "∈",
    # Flechas lógicas: «=⇒» de un libro hecho desde PDF salía «$\\implies$»
    "implies": "⟹", "Rightarrow": "⇒", "Leftarrow": "⇐", "iff": "⟺",
    "Leftrightarrow": "⇔", "leftarrow": "←", "mapsto": "↦", "cdots": "⋯",
    "equiv": "≡", "sim": "∼", "forall": "∀", "exists": "∃", "subset": "⊂",
    "subseteq": "⊆", "cup": "∪", "cap": "∩", "notin": "∉", "partial": "∂",
}
LATEX_ACCENTS = {"vec": "\u20d7", "bar": "\u0304", "hat": "\u0302", "tilde": "\u0303"}
LATEX_STYLE_RE = re.compile(r"\\(?:mathrm|mathit|mathbf|mathbb|mathcal|text|operatorname)\{([^{}]*)\}")
LATEX_ACCENT_RE = re.compile(r"\\(vec|bar|hat|tilde)\s*(?:\{(\w)\}|(\w))")
LATEX_SCRIPT_RE = re.compile(r"([\^_])(?:\{([^{}]*)\}|(\w))")
SUPERSCRIPTS = dict(zip("0123456789+-=()in", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁱⁿ"))
SUBSCRIPTS = dict(zip("0123456789+-=()aehijklmnoprstuvx", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓ"))


def latex_text(expr: str, tags: bool = False) -> str | None:
    """Fórmula LaTeX simple en Unicode («\\chi^{2}» → «χ²», «\\vec{u}» →
    «u⃗»); None si queda algo que no se puede escribir así."""
    expr = LATEX_STYLE_RE.sub(r"\1", expr)
    expr = re.sub(r"\^\{?\\prime\}?", "′", expr).replace("\\ ", " ")
    # Primero los símbolos: así un acento sobre una letra griega (\\hat{\\omega})
    # ya la encuentra escrita
    expr = re.sub(r"\\([A-Za-z]+)", lambda m: LATEX_SYMBOLS.get(m[1], m[0]), expr)
    expr = LATEX_ACCENT_RE.sub(lambda m: (m[2] or m[3]) + LATEX_ACCENTS[m[1]], expr)

    def script(m: re.Match) -> str:
        body = (m[2] if m[2] is not None else m[3]).replace(" ", "")
        if tags:
            tag = "sup" if m[1] == "^" else "sub"
            return f"<{tag}>{body}</{tag}>"
        table = SUPERSCRIPTS if m[1] == "^" else SUBSCRIPTS
        return "".join(table[c] for c in body) if all(c in table for c in body) else m[0]

    expr = LATEX_SCRIPT_RE.sub(script, expr)
    return None if re.search(r"[\\{}^_]", expr) else expr


def unwrap_math(src: str, out: str) -> str:
    """Quita el $…$ que el modelo agrega a una fórmula simple si el original no
    tiene $: «funciones $f$» → «funciones f», «prueba de $\\chi^{2}$» (el
    original decía «Chi-2») → «prueba de χ²». Lo que no se puede escribir sin
    LaTeX (\\pmod, \\frac…) queda y lo marca output_problem."""
    if "$" in src:
        return out
    # Si el original trae los índices como <sub>/<sup> (así viajan al modelo,
    # punto 22), «x_{t}» vuelve a ser «x<sub>t</sub>»: el párrafo queda como
    # se espera y no se traduce por fragmentos
    tags = "<sub>" in src or "<sup>" in src
    return INLINE_MATH_RE.sub(lambda m: latex_text(m[1], tags) or m[0], out)


def math_fragment(node: NavigableString) -> bool:
    """¿Trozo de fórmula, que no se traduce? En cursiva, superíndice o
    subíndice y sin ninguna palabra de dos letras o más: «i» (de aᵢ), «f (»,
    «(a». Solo, el modelo los traducía: el subíndice i salía «yo»."""
    return (any(p.name in ("em", "i", "var", "sub", "sup") for p in node.parents if p.name)
            and not re.search(r"[^\W\d_]{2}", str(node)))


def is_skipped(node) -> bool:
    """¿Texto que no se traduce? (estilos, scripts... o un elemento en línea
    oculto, como el número de página <span hidden>i</span>: se traducía «yo»)"""
    return any(p.name in SKIP_TAGS or hidden_inline(p) for p in node.parents if p.name)


def hidden_inline(tag: Tag) -> bool:
    """Elemento en línea oculto. Las listas ocultas de nav.xhtml no cuentan:
    no se ven en la página, pero el lector las muestra en su índice."""
    return tag.name in INLINE_TAGS and tag.has_attr("hidden")


def cased_fragment(text: str) -> bool:
    """¿Es un fragmento corto de un alfabeto con mayúsculas («th», «U-ewe»)?
    Si el modelo no logra traducirlo ni en el reintento, queda igual y sin
    marca de fallo (docstring, punto 18). En chino o japonés 8 caracteres son
    una frase: ahí un fallo es un fallo de verdad y se reintenta."""
    letters = [c for c in text if c.isalpha()]
    return (len(text) <= UNTRANSLATABLE_MAX_CHARS
            and all(c.lower() != c.upper() for c in letters))
    # Sin texto donde ponerla (no debería pasar): se pierde solo el estilo


def cased_letter(ch: str) -> bool:
    """¿Es una letra de un alfabeto con mayúsculas (latino, cirílico, griego...)?"""
    return ch.isalpha() and ch.lower() != ch.upper()


def starts_lower(text: str) -> bool:
    """¿Empieza con minúscula? (continúa el párrafo anterior)"""
    first = next((c for c in text if not c.isspace()), "")
    return cased_letter(first) and first.islower()
