"""Revisión de concordancia de género (docstring, punto 15).

Los «puntos» remiten al docstring de epub_translate/__init__.py."""

import difflib
import re
from pathlib import Path

from .book import apply_translations
from .cache import TranslationCache
from .config import REVIEW_SYSTEM_PROMPT
from .llm import Translator


# ─── Revisión de concordancia (docstring, punto 15) ────────────────────────────

_MASC_DET = {"el", "un", "este", "ese", "aquel", "del", "al"}
_SUSPECT_PAIR = re.compile(r"\b(el|un|este|ese|aquel|del|al|la|una|esta|esa|aquella)"
                           r"\s+([a-záéíóúñü]+)\b", re.IGNORECASE)
_FEM_ENDING = re.compile(r"(ción|sión|dad|tad|tud|umbre|ie)$")
_MASC_EXCEPTIONS = {"pie", "tie"}  # masculinos con terminación femenina
_FEM_EXCEPTIONS = {"mano", "foto", "radio", "moto", "libido", "seo", "dinamo", "nao",
                   "polio", "modelo", "soprano", "testigo"}
# Palabras que la revisión puede agregar, quitar o cambiar libremente
_AGREEMENT_WORDS = {"el", "la", "los", "las", "lo", "un", "una", "unos", "unas", "del",
                    "al", "de", "a", "este", "esta", "estos", "estas", "ese", "esa",
                    "esos", "esas", "aquel", "aquella", "aquellos", "aquellas"}


def gender_suspect(text: str) -> bool:
    """¿Hay un artículo seguido de un sustantivo con terminación del otro género
    («el agitación», «la vestíbulo»)? Da falsos positivos («la tengo»): la
    revisión los deja como están."""
    for m in _SUSPECT_PAIR.finditer(text):
        article, noun = m.group(1).lower(), m.group(2).lower()
        if len(noun) < 4:
            continue
        if article in _MASC_DET:
            if _FEM_ENDING.search(noun) and noun not in _MASC_EXCEPTIONS:
                return True
        elif noun.endswith("o") and noun not in _FEM_EXCEPTIONS:
            return True
    return False


def agreement_only(old: str, new: str) -> bool:
    """¿`new` difiere de `old` solo en artículos y terminaciones? Cada cambio
    abarca como mucho 2 palabras, y las que no son artículos conservan sus
    primeras 3 letras («todo aquel» → «toda aquella»)."""
    a, b = old.split(), new.split()
    changes = [(a[i1:i2], b[j1:j2]) for op, i1, i2, j1, j2 in
               difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
               if op != "equal"]
    if len(changes) > 4:
        return False

    def words(ws):
        return [w for w in ws if w.strip(".,;:!?¡¿«»\"'()—-*").lower() not in _AGREEMENT_WORDS]

    for x, y in changes:
        if len(x) > 2 or len(y) > 2:
            return False
        wx, wy = words(x), words(y)
        if len(wx) != len(wy) or any(p[:3].lower() != q[:3].lower() for p, q in zip(wx, wy)):
            return False
    return True


def review_gender(tr: "Translator", cache: TranslationCache, html_files: list[Path],
                  extra_texts: list[str]):
    """Revisa la concordancia de las traducciones sospechosas del libro que aún
    no se revisaron y guarda cada una con la marca "g" (docstring, punto 15)."""
    # traducción -> textos originales que la tienen (normalmente uno)
    pending: dict[str, list[str]] = {}

    def collect(text: str) -> str | None:
        result = cache.get(text)
        if (result and not cache.is_failed(text) and not cache.is_checked(text)
                and gender_suspect(result)):
            pending.setdefault(result, []).append(text)
        return result

    for t in extra_texts:
        collect(t)
    for f in html_files:
        apply_translations(f, collect)
    if not pending:
        return
    print(f"[review] Revisando la concordancia de {len(pending)} textos sospechosos...",
          flush=True)
    fixed = rejected = 0

    def save(translation: str, result: str, problem: bool):
        nonlocal fixed, rejected
        changed = not problem and result != translation
        ok = changed and agreement_only(translation, result)
        fixed += ok
        rejected += changed and not ok
        for text in pending[translation]:
            # Corregir la concordancia no cambia el sentido: la marca de la
            # revisión de calidad se conserva
            cache.put(text, result if ok else translation, checked=True,
                      judged=cache.is_judged(text))

    tr.translate_many(list(pending), set(), system=REVIEW_SYSTEM_PROMPT, save=save)
    print(f"[review] {fixed} corregidos, {len(pending) - fixed - rejected} sin cambios"
          + (f", {rejected} descartados (cambiaban algo más que la concordancia)"
             if rejected else "") + ".", flush=True)
