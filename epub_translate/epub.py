"""Estructura del EPUB: extracción, carpetas de trabajo, OPF, spine e índice.

Los «puntos» remiten al docstring de epub_translate/__init__.py."""

import hashlib
import posixpath
import shutil
import zipfile
from pathlib import Path
from urllib.parse import unquote

from lxml import etree

from . import config
from .config import DEFAULT_MODEL, ModelSpec, select_model
from .text import HTML_EXTENSIONS, has_letters, split_ws


# ─── Extracción EPUB ───────────────────────────────────────────────────────────

def epub_fingerprint(epub_path: Path) -> str:
    return hashlib.sha1(epub_path.read_bytes()).hexdigest()


def fingerprint_file(src_dir: Path) -> Path:
    """Huella del EPUB del que salió src/ (docstring, punto 25)."""
    return src_dir.parent / "origen.sha1"


def source_outdated(epub_path: Path, src_dir: Path) -> bool:
    """¿src/ salió de otra versión del EPUB (el usuario lo reemplazó)?"""
    if not epub_path.exists():
        return False  # sin el EPUB no hay con qué comparar
    fp = fingerprint_file(src_dir)
    if fp.exists():
        return fp.read_text(encoding="utf-8").strip() != epub_fingerprint(epub_path)
    # Carpetas de antes de la huella: el EPUB es más nuevo que lo extraído
    return epub_path.stat().st_mtime > (src_dir / "mimetype").stat().st_mtime


def extract_epub(epub_path: Path, src_dir: Path):
    """Descomprime el EPUB una vez. src/ nunca se modifica: es la fuente de
    verdad tanto para planificar la traducción como para armar el EPUB. Si el
    EPUB cambió desde que se extrajo, se extrae de nuevo; la caché se conserva,
    así que solo se traduce el texto nuevo o cambiado (punto 25)."""
    if (src_dir / "mimetype").exists():
        if not source_outdated(epub_path, src_dir):
            if not fingerprint_file(src_dir).exists() and epub_path.exists():
                fingerprint_file(src_dir).write_text(epub_fingerprint(epub_path) + "\n",
                                                     encoding="utf-8")
            print(f"[extract] Ya existe en {src_dir}, skip.")
            return
        print(f"[extract] {epub_path.name} cambió desde que se extrajo: se extrae de nuevo "
              "(lo ya traducido se reutiliza).")
        shutil.rmtree(src_dir)
    src_dir.mkdir(parents=True, exist_ok=True)
    print(f"[extract] {epub_path.name} → {src_dir}")
    with zipfile.ZipFile(epub_path) as zf:
        zf.extractall(src_dir)
    fingerprint_file(src_dir).write_text(epub_fingerprint(epub_path) + "\n", encoding="utf-8")
    count = sum(1 for f in src_dir.rglob("*") if f.is_file())
    print(f"[extract] {count} archivos.")


# ─── Estructura del EPUB ───────────────────────────────────────────────────────

def book_dirs(input_epub: Path) -> tuple[Path, Path]:
    """(work_dir, src_dir) del libro."""
    work_dir = config.WORK_ROOT / input_epub.stem
    return work_dir, work_dir / "src"


def model_file(work_dir: Path) -> Path:
    return work_dir / "modelo.txt"


def remembered_model(input_epub: Path) -> str | None:
    """Modelo con el que se tradujo este libro la última vez (o None). Lo usan
    los tres scripts por defecto, para que build_epub.py busque en la caché las
    traducciones del mismo modelo que las hizo."""
    f = model_file(book_dirs(input_epub)[0])
    return f.read_text(encoding="utf-8").strip() if f.exists() else None


def resolve_model(input_epub: Path, requested: str | None) -> ModelSpec:
    """--modelo si se indicó; si no, el recordado para el libro; si no, el default."""
    remembered = remembered_model(input_epub)
    spec = select_model(requested or remembered or DEFAULT_MODEL)
    if requested and remembered and spec.repo != remembered:
        print(f"⚠ Este libro se tradujo antes con {remembered}; con {spec.repo} se traduce "
              "de nuevo (las traducciones anteriores quedan en la caché).")
    return spec


def cache_path(work_dir: Path, src_lang: str, tgt_lang: str) -> Path:
    return work_dir / f"cache_{src_lang}-{tgt_lang}.jsonl"


def find_opf(src_dir: Path) -> Path:
    container = etree.parse(str(src_dir / "META-INF" / "container.xml"))
    full_path = container.find(".//{*}rootfile").get("full-path")
    return src_dir / unquote(full_path)


def resolve_href(base_file: Path, href: str) -> Path:
    """Ruta absoluta de un href relativo a `base_file` (sin #fragmento)."""
    return Path(posixpath.normpath(str(base_file.parent / unquote(href.split("#")[0]))))


def spine_files(src_dir: Path, include_rest: bool = True) -> list[Path]:
    """HTML en orden de lectura (spine); al final, los HTML fuera del spine.

    El orden importa (docstring, punto 7): traducir siguiendo el spine hace que
    los capítulos se completen de principio a fin, que es lo que necesita un
    EPUB parcial. El orden alfabético de archivos no sirve ("chapter10" va
    antes que "chapter2")."""
    opf = find_opf(src_dir)
    tree = etree.parse(str(opf))
    hrefs = {it.get("id"): it.get("href") for it in tree.iterfind(".//{*}manifest/{*}item")}
    ordered: list[Path] = []
    for ref in tree.iterfind(".//{*}spine/{*}itemref"):
        href = hrefs.get(ref.get("idref"))
        if href:
            path = resolve_href(opf, href)
            if path.suffix.lower() in HTML_EXTENSIONS and path.exists() and path not in ordered:
                ordered.append(path)
    if not include_rest:
        return ordered
    rest = sorted(f for f in src_dir.rglob("*")
                  if f.is_file() and f.suffix.lower() in HTML_EXTENSIONS and f not in ordered)
    return ordered + rest


def find_ncx(src_dir: Path) -> Path | None:
    opf = find_opf(src_dir)
    tree = etree.parse(str(opf))
    for it in tree.iterfind(".//{*}manifest/{*}item"):
        if it.get("media-type") == "application/x-dtbncx+xml":
            return resolve_href(opf, it.get("href"))
    return None


def ncx_label_nodes(ncx_tree) -> list:
    """Elementos <text> de títulos del índice NCX (docTitle y navLabel)."""
    return [t for t in ncx_tree.iterfind(".//{*}text")
            if t.text and has_letters(t.text)]


def opf_title_texts(src_dir: Path) -> list[str]:
    """Títulos del libro en el OPF (<dc:title>). Se piden aparte porque no
    están en ningún HTML: en un EPUB3 sin índice NCX nadie más los pediría y
    build_epub.py dejaría el título en el idioma original."""
    tree = etree.parse(str(find_opf(src_dir)))
    return [split_ws(t.text)[1] for t in tree.iterfind(".//{*}metadata/{*}title")
            if t.text and has_letters(t.text)]


def opf_descriptions(src_dir: Path) -> list[str]:
    """Descripciones del libro en el OPF (<dc:description>), como HTML: el
    lector las muestra en la ficha del libro (translate_fragment)."""
    tree = etree.parse(str(find_opf(src_dir)))
    return [t.text for t in tree.iterfind(".//{*}metadata/{*}description")
            if t.text and has_letters(t.text)]
