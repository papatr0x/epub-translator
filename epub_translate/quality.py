"""Revisión de calidad con el modelo (docstring, punto 24): un juez compara cada
original con su traducción, una confirmación descarta lo discutible, lo
confirmado se retraduce con el problema como indicación y lo que no se arregla
queda en un reporte.

Los «puntos» remiten al docstring de epub_translate/__init__.py."""

import re
import statistics
from pathlib import Path
from typing import Callable

from .book import apply_translations
from .cache import TranslationCache
from .config import CONFIRM_SYSTEM_PROMPT, JUDGE_SYSTEM_PROMPT, QUALITY_FIX, lang_name
from .epub import book_dirs
from .llm import Translator
from .text import has_letters

# Sospechas (docstring, punto 24): sin --revision-completa el juez solo ve
# los textos que una regla mecánica marca. Largo relativo a la mediana del
# libro (traducción / original) fuera de este rango, en textos de al menos
# SUSPECT_MIN_CHARS: omisión o agregado.
SUSPECT_RATIO = (0.75, 1.45)
SUSPECT_MIN_CHARS = 40
# Palabras en minúscula de 4+ letras: si la mitad o más sigue igual en la
# traducción, quedó sin traducir (los nombres propios no cuentan)
LOWER_WORD_RE = re.compile(r"(?<!\w)[^\W\d_]{4,}(?!\w)")
NUMBER_RE = re.compile(r"\d+")
VERDICT_RE = re.compile(r"ERROR\s*:\s*(\w+)\s*:\s*(.+)", re.DOTALL)
QUALITY_KINDS = {"omission", "addition", "meaning", "untranslated"}


def quality_report_path(input_epub: Path, src_lang: str, tgt_lang: str) -> Path:
    """Reporte de la revisión de calidad, en la carpeta de trabajo del libro."""
    return book_dirs(input_epub)[0] / f"revision_{src_lang}-{tgt_lang}.md"


def judge_input(src_lang: str, tgt_lang: str, text: str, translation: str,
                problem: str | None = None) -> str:
    """Lo que recibe el juez (y, con `problem`, la confirmación)."""
    msg = (f"{lang_name(src_lang)} source:\n{text}\n\n"
           f"{lang_name(tgt_lang)} translation:\n{translation}")
    return msg + (f"\n\nReported problem:\n{problem}" if problem else "")


def parse_verdict(reply: str) -> str | None:
    """«ERROR: meaning: …» → «meaning: …»; None si la traducción está bien.
    Una respuesta que no sigue el formato cuenta como bien: marcar de más
    retraduce textos buenos."""
    m = VERDICT_RE.match(reply.strip())
    if not m or m[1].lower() not in QUALITY_KINDS:
        return None
    return f"{m[1].lower()}: {' '.join(m[2].split())}"


def suspect(text: str, translation: str, median: float) -> str | None:
    """Por qué la traducción merece pasar por el juez, o None. Reglas
    independientes del idioma; en los libros de prueba marcan 3-4% de los textos."""
    if len(text) >= SUSPECT_MIN_CHARS:
        ratio = len(translation) / len(text) / median
        if not SUSPECT_RATIO[0] <= ratio <= SUSPECT_RATIO[1]:
            return "largo"
    lower = [w for w in LOWER_WORD_RE.findall(text.replace("*", "")) if w.islower()]
    kept = set(w.lower() for w in LOWER_WORD_RE.findall(translation))
    if len(lower) >= 3 and sum(w in kept for w in lower) * 2 >= len(lower):
        return "sin traducir"
    if sorted(NUMBER_RE.findall(text)) != sorted(NUMBER_RE.findall(translation)):
        return "números"
    return None


def find_problems(tr: Translator, pairs: dict[str, str],
                  approved: Callable[[str], None]) -> dict[str, str]:
    """{texto: traducción} → {texto: problema}, con lo que el juez marca y la
    confirmación acepta. Sin la confirmación el juez marcaba también matices y
    sinónimos (en una muestra, 95 de 300 textos). `approved(texto)` se llama
    apenas un texto queda aprobado, para guardarlo sin esperar al resto: si se
    interrumpe, lo ya revisado no se pierde."""
    src, tgt = tr.src_lang, tr.tgt_lang
    asked = {judge_input(src, tgt, t, r): t for t, r in pairs.items()}
    flagged: dict[str, str] = {}

    def judged(query: str, reply: str, failed: bool):
        problem = None if failed else parse_verdict(reply)
        if problem:
            flagged[asked[query]] = problem
        else:
            approved(asked[query])

    tr.translate_many(list(asked), set(), system=JUDGE_SYSTEM_PROMPT, save=judged)
    if not flagged:
        return {}
    asked = {judge_input(src, tgt, t, pairs[t], p): t for t, p in flagged.items()}
    confirmed: dict[str, str] = {}

    def checked(query: str, reply: str, failed: bool):
        if not failed and reply.strip().upper().startswith("YES"):
            confirmed[asked[query]] = flagged[asked[query]]
        else:
            approved(asked[query])

    tr.translate_many(list(asked), set(), system=CONFIRM_SYSTEM_PROMPT, save=checked)
    return confirmed


def write_report(path: Path, title: str, reviewed: int, found: int, fixed: int,
                 unresolved: list[tuple[str, str, str]]):
    """Reporte de la última revisión: lo que quedó sin corregir (problema,
    original, traducción). Se reescribe en cada revisión."""
    lines = [f"# Revisión de calidad: {title}", "",
             "Generado por translate_epub.py. Traducciones que la revisión con el modelo "
             "marcó como erróneas y que no logró corregir al retraducirlas: quedan como "
             "estaban. Se revisan de nuevo cada vez que se relanza la traducción; para "
             "corregir una, agrega una nota de traducción.", "",
             f"Última revisión: {reviewed} textos revisados, {found} con errores, "
             f"{fixed} corregidos, {len(unresolved)} sin corregir.", ""]
    for i, (problem, text, translation) in enumerate(unresolved, 1):
        lines += [f"## {i}. {problem}", "", f"- Original: {text}",
                  f"- Traducción: {translation}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def review_quality(tr: Translator, cache: TranslationCache, html_files: list[Path],
                   extra_texts: list[str], report: Path, full: bool = False):
    """Revisa las traducciones del libro que aún no pasaron por la revisión de
    calidad: con `full`, todas; si no, las sospechosas (suspect) y los títulos
    e índice (`extra_texts`, pocos y muy visibles). Las aprobadas y las
    corregidas se guardan con la marca "q"; las que no se logran corregir
    quedan sin marca (se revisan de nuevo al relanzar) y van al reporte."""
    pairs: dict[str, str] = {}

    def collect(text: str) -> str | None:
        result = cache.get(text)
        if (result and result != text and has_letters(text) and not cache.is_failed(text)
                and not cache.is_judged(text)):
            pairs[text] = result
        return result

    for t in extra_texts:
        collect(t)
    for f in html_files:
        apply_translations(f, collect)
    ratios = [len(r) / len(t) for t, r in pairs.items() if len(t) >= SUSPECT_MIN_CHARS]
    median = statistics.median(ratios) if ratios else 1.0
    titles = set(extra_texts)
    pending = {t: r for t, r in pairs.items()
               if full or t in titles or suspect(t, r, median)}
    if not pending:
        return
    print(f"[quality] Revisando {len(pending)} traducciones"
          + ("" if full else f" sospechosas (de {len(pairs)})") + "...", flush=True)
    problems = find_problems(tr, pending, lambda text: cache.put(
        text, pending[text], checked=cache.is_checked(text), judged=True))
    fixed: dict[str, str] = {}
    if problems:
        print(f"[quality] {len(problems)} con errores; se retraducen.", flush=True)

        def save(text: str, result: str, failed: bool):
            if not failed and result != pending[text]:
                fixed[text] = result

        feedback = {t: QUALITY_FIX.format(problem=p, previous=pending[t])
                    for t, p in problems.items()}
        tr.translate_many(list(problems), set(), save=save, feedback=feedback)
    # Sin "g": la revisión de concordancia revisa la traducción nueva
    still = find_problems(tr, fixed, lambda text: cache.put(text, fixed[text], judged=True)
                          ) if fixed else {}
    unresolved = [(still.get(t, p), t, pending[t]) for t, p in problems.items()
                  if t not in fixed or t in still]
    n_fixed = len(problems) - len(unresolved)
    print(f"[quality] {n_fixed} corregidos, {len(unresolved)} sin corregir"
          + (f" (ver {report})" if unresolved else "") + ".", flush=True)
    write_report(report, report.parent.name, len(pending), len(problems), n_fixed, unresolved)
