"""Aplicar traducciones a un capítulo: lo comparten planificar, armar y las pasadas extra.

Los «puntos» remiten al docstring de epub_translate/__init__.py."""

from pathlib import Path

from .normalize import book_root, book_style, normalize_html
from .text import Lookup, is_skipped
from .units import collect_units, translate_alt, translate_units


# ─── Pipeline ──────────────────────────────────────────────────────────────────

def apply_translations(html_file: Path, lookup: Lookup, quotes: str | None = None):
    """Parsea un HTML y aplica las traducciones disponibles.
    Devuelve (soup, texto_original, unidades, unidades_incompletas).

    Lo usan las dos fases: run() para planificar (con un lookup que anota lo que
    falta) y build_epub.py para armar el libro (con cache.get). Compartir el
    código garantiza que las claves pedidas y las buscadas coincidan.
    Con quotes="es" (al armar un libro en español) normaliza las comillas de
    cada unidad (spanish_quotes)."""
    text = html_file.read_text(encoding="utf-8")
    soup = normalize_html(text, book_style(book_root(html_file)))
    units = collect_units(soup)
    incomplete = translate_units(soup, units, lookup, quotes)
    # Los alt no cuentan como incompletos: un libro traducido antes de que se
    # tradujeran se sigue armando entero (con esos alt en el original).
    for tag in soup.find_all(alt=True):
        if not is_skipped(tag):
            translate_alt(tag, lookup)
    return soup, text, len(units), incomplete
