"""Tests de regresión sobre los libros ya traducidos en work/ (sin modelo).

Sirven para refactorizar: comparan el resultado de hoy con una foto tomada
antes del cambio. Por cada libro con caché en work/:
- identidad: cada HTML pasado por apply_translations con un "traductor" que
  devuelve el mismo texto (la segmentación y la reconstrucción no pierden ni
  cambian nada);
- pendientes: cuántos textos pediría translate_epub.py al modelo (un cambio
  en la segmentación cambia las claves de caché y los vuelve a pedir);
- EPUB: el libro armado con build_epub.py, archivo por archivo.

Las fotos se guardan en tests/snapshots/ (fuera de git: salen de los libros,
que pueden tener derechos de autor). Sin foto, el test la crea y se saltea.

Uso:
    .venv/bin/python -m unittest tests.test_books               # comparar
    UPDATE_SNAPSHOTS=1 .venv/bin/python -m unittest tests.test_books   # tomar la foto
"""

import contextlib
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import build_epub as B  # noqa: E402
import translate_epub as T  # noqa: E402

SNAPSHOTS = Path(__file__).resolve().parent / "snapshots"
UPDATE = os.environ.get("UPDATE_SNAPSHOTS") == "1"


def books() -> list[tuple[Path, str, str]]:
    """(EPUB original, idioma origen, destino) de cada libro traducido en work/."""
    found = []
    for d in sorted(T.WORK_ROOT.iterdir()) if T.WORK_ROOT.exists() else []:
        epub = T.SCRIPT_DIR / f"{d.name}.epub"
        if not (d / "src" / "mimetype").exists() or not (d / "modelo.txt").exists():
            continue
        for cache in sorted(d.glob("cache_*.jsonl")):
            m = re.fullmatch(r"cache_(.+)-(.+)\.jsonl", cache.name)
            if m:
                found.append((epub, m.group(1), m.group(2)))
    return found


def digest(data: bytes | str) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha1(data).hexdigest()[:16]


def identity(src_dir: Path) -> dict[str, str]:
    return {f.relative_to(src_dir).as_posix(): digest(str(T.apply_translations(f, lambda t: t)[0]))
            for f in T.spine_files(src_dir)}


def pending(epub: Path, src: str, tgt: str, src_dir: Path) -> int:
    """Textos que pediría la primera ronda de run() (misma regla que su lookup)."""
    cache = T.TranslationCache(T.cache_path(T.book_dirs(epub)[0], src, tgt), src, tgt,
                               read_only=True, notes=T.load_notes(epub, src, tgt))
    missing = set()

    def lookup(text):
        result = cache.get(text)
        if result is not None and T.output_problem(text, result):
            result = None
        if result is None or cache.is_failed(text):
            missing.add(text)
        return result

    for t in T.opf_title_texts(src_dir):
        T.lookup_core(t, lookup)
    for d in T.opf_descriptions(src_dir):
        T.translate_fragment(d, lookup)
    for f in T.spine_files(src_dir):
        T.apply_translations(f, lookup)
    return len(missing)


def built(epub: Path, src: str, tgt: str) -> tuple[dict[str, str], str]:
    """Archivos del EPUB armado (hash) y el resumen que imprime build_epub.py."""
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "book.epub"
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            B.build(epub, out, src, tgt)
        with zipfile.ZipFile(out) as z:
            files = {n: digest(z.read(n)) for n in z.namelist()}
    summary = " ".join(line for line in log.getvalue().splitlines()
                       if line.startswith("[build]"))
    return files, summary


def snapshot(epub: Path, src: str, tgt: str) -> dict:
    T.resolve_model(epub, None)
    src_dir = T.book_dirs(epub)[1]
    files, summary = built(epub, src, tgt)
    return {"identity": identity(src_dir), "pending": pending(epub, src, tgt, src_dir),
            "summary": summary, "epub": files}


def changed(old: dict[str, str], new: dict[str, str]) -> list[str]:
    return sorted(k for k in old.keys() | new.keys() if old.get(k) != new.get(k))


class Books(unittest.TestCase):
    def test_books_match_snapshots(self):
        found = books()
        if not found:
            self.skipTest("no hay libros traducidos en work/")
        SNAPSHOTS.mkdir(exist_ok=True)
        created = []
        for epub, src, tgt in found:
            with self.subTest(book=epub.stem, langs=f"{src}-{tgt}"):
                path = SNAPSHOTS / f"{epub.stem}.{src}-{tgt}.json"
                now = snapshot(epub, src, tgt)
                if UPDATE or not path.exists():
                    path.write_text(json.dumps(now, ensure_ascii=False, indent=1),
                                    encoding="utf-8")
                    created.append(epub.stem)
                    continue
                before = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(changed(before["identity"], now["identity"]), [],
                                 "la ida y vuelta sin traducir cambió estos HTML")
                self.assertEqual(before["pending"], now["pending"],
                                 "cambió cuántos textos se piden al modelo")
                self.assertEqual(before["summary"], now["summary"])
                self.assertEqual(changed(before["epub"], now["epub"]), [],
                                 "cambiaron estos archivos del EPUB armado")
        if created and not UPDATE:
            self.skipTest(f"foto nueva para {len(created)} libros: {', '.join(created)}")


if __name__ == "__main__":
    unittest.main()
