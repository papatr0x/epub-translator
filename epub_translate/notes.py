"""Notas de traducción (docstring, punto 12): archivos, patrones y bloque del prompt.

Los «puntos» remiten al docstring de epub_translate/__init__.py."""

import re
from pathlib import Path
from typing import NamedTuple

from . import config
from .epub import book_dirs


# El encabezado del bloque de notas va en el idioma destino cuando se conoce
# (probado: en español da resultados algo mejores que en inglés para de → es).
NOTES_HEADER = {"es": "Terminología (respétala siempre):"}
NOTES_HEADER_DEFAULT = "Terminology (follow strictly):"
# Las notas se insertan en el prompt de TranslateGemma justo antes de esta frase
# de su plantilla, es decir, después de su descripción del rol de traductor.
PROMPT_NOTES_ANCHOR = "Produce only the"


class Note(NamedTuple):
    pattern: re.Pattern
    text: str
    origin: str  # "archivo:línea", para mensajes


def parse_notes(path: Path) -> list[Note]:
    """Lee un archivo de notas. El texto antes del primer "## " se ignora
    (sirve para explicar el archivo)."""
    notes: list[Note] = []
    current: tuple[re.Pattern, list[str], str] | None = None

    def close():
        if current:
            body = " ".join(" ".join(current[1]).split())
            if body:
                notes.append(Note(current[0], body, current[2]))

    # Los comentarios <!-- --> se ignoran (detect_terms.py los usa para dejar
    # estadísticas y ejemplos); se reemplazan por saltos de línea para que los
    # números de línea de los mensajes sigan coincidiendo con el archivo.
    raw_text = re.sub(r"<!--.*?-->", lambda m: "\n" * m.group(0).count("\n"),
                      path.read_text(encoding="utf-8"), flags=re.DOTALL)
    for n, line in enumerate(raw_text.splitlines(), 1):
        if line.startswith("## "):
            close()
            raw = line[3:].strip()
            try:
                current = (re.compile(raw, re.IGNORECASE), [], f"{path.name}:{n}")
            except re.error as e:
                raise SystemExit(f"❌ {path}:{n}: patrón inválido {raw!r}: {e}")
        elif current is not None:
            current[1].append(line)
    close()
    return notes


def names_path(input_epub: Path, src_lang: str, tgt_lang: str) -> Path:
    """Glosario de nombres del libro, en su carpeta de trabajo (punto 17)."""
    return book_dirs(input_epub)[0] / f"nombres_{src_lang}-{tgt_lang}.md"


def notes_files(input_epub: Path, src_lang: str, tgt_lang: str) -> list[Path]:
    """Archivos de notas que existen para este libro y par de idiomas."""
    candidates = [config.NOTES_DIR / f"{src_lang}-{tgt_lang}.md",
                  input_epub.with_name(f"{input_epub.stem}.notas.md"),
                  names_path(input_epub, src_lang, tgt_lang)]
    return [p for p in candidates if p.exists()]


def load_notes(input_epub: Path, src_lang: str, tgt_lang: str) -> list[Note]:
    return [n for p in notes_files(input_epub, src_lang, tgt_lang) for n in parse_notes(p)]


def notes_block(notes: list[Note], text: str, tgt_lang: str) -> str:
    """Bloque de notas para el prompt de `text`, o "" si ninguna aplica."""
    hits = [n for n in notes if n.pattern.search(text)]
    if not hits:
        return ""
    header = NOTES_HEADER.get(tgt_lang.split("-")[0].lower(), NOTES_HEADER_DEFAULT)
    return header + "\n" + "".join(f"- {n.text}\n" for n in hits)


def insert_notes(prompt: str, block: str) -> str:
    """Inserta el bloque de notas en el prompt ya renderizado por la plantilla."""
    i = prompt.find(PROMPT_NOTES_ANCHOR)
    if i < 0:
        raise RuntimeError(f"No encontré {PROMPT_NOTES_ANCHOR!r} en el prompt del modelo: "
                           "las notas de traducción no son compatibles con esta plantilla.")
    return prompt[:i] + block + prompt[i:]
