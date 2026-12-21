"""Casos de los problemas resueltos: un extracto por problema, de punta a punta.

Cada carpeta de tests/cases/ es un problema que se arregló: el HTML conserva
la estructura del libro donde apareció (etiquetas, clases, ids, CSS), con el
texto reescrito (los libros tienen derechos de autor). El runner:
1. arma con esos archivos un EPUB extraído mínimo (container, OPF, spine);
2. corre pipeline.run() de verdad, con un traductor falso que contesta
   lo que dice case.json (lo que respondía el modelo cuando apareció el
   problema) y anota qué textos le piden;
3. arma el EPUB con build.build() y revisa el resultado.

case.json:
    problem      qué pasaba y cómo se resolvió (texto libre)
    src, tgt     idiomas (por defecto en → es)
    spine        orden de los HTML (por defecto, alfabético; nav.xhtml va
                 aparte, como nav del EPUB3)
    title        <dc:title> del OPF; description: <dc:description> (HTML)
    notes        notas de traducción del libro (formato de <libro>.notas.md)
    replies      {texto pedido: respuesta del modelo}. Lo que no está se
                 contesta igual al pedido; null = el modelo no logra traducirlo
    judge        {traducción: veredicto del juez} (revisión de calidad); lo
                 que no está es "OK"
    confirm      {traducción: respuesta de la confirmación}; por defecto "NO"
    fixes        {texto: retraducción con la indicación del juez}; por defecto,
                 la misma de replies
    asked        textos que se le deben pedir al modelo (exactamente esos)
    asked_some   textos que se le deben pedir (entre otros)
    not_asked    textos que no se le deben pedir
    expect       {archivo del EPUB armado: {"contains": [...], "absent": [...]}};
                 "work/<archivo>" es un archivo de la carpeta de trabajo del
                 libro (el reporte de la revisión de calidad)
    pdf          true / false: si el libro se detecta como hecho desde PDF

Agregar un caso es agregar una carpeta: no hace falta tocar este archivo.
Correr con:  .venv/bin/python -m unittest tests.test_cases
"""

import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from epub_translate import config, pipeline  # noqa: E402
from epub_translate.build import build  # noqa: E402
from epub_translate.config import (  # noqa: E402
    CONFIRM_SYSTEM_PROMPT, DEFAULT_MODEL, JUDGE_SYSTEM_PROMPT, REVIEW_SYSTEM_PROMPT, select_model,
)
from epub_translate.llm import clean_output  # noqa: E402
from epub_translate.normalize import book_style  # noqa: E402
from epub_translate.pdf import pdf_layout  # noqa: E402
from epub_translate.pipeline import run  # noqa: E402
from epub_translate.text import output_problem, unwrap_math  # noqa: E402

CASES = Path(__file__).resolve().parent / "cases"

CONTAINER = """<?xml version="1.0"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
<rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles>
</container>"""

MEDIA = {".xhtml": "application/xhtml+xml", ".html": "application/xhtml+xml",
         ".css": "text/css", ".ncx": "application/x-dtbncx+xml",
         ".jpg": "image/jpeg", ".png": "image/png"}


def make_book(case_dir: Path, spec: dict, src_dir: Path):
    """EPUB extraído mínimo con los archivos del caso en OEBPS/."""
    oebps = src_dir / "OEBPS"
    shutil.copytree(case_dir, oebps, ignore=shutil.ignore_patterns("case.json", "*.md"))
    (src_dir / "mimetype").write_text("application/epub+zip", encoding="utf-8")
    (src_dir / "META-INF").mkdir()
    (src_dir / "META-INF" / "container.xml").write_text(CONTAINER, encoding="utf-8")
    files = sorted(p.relative_to(oebps).as_posix() for p in oebps.rglob("*") if p.is_file())
    pages = [f for f in files if Path(f).suffix in (".xhtml", ".html") and f != "nav.xhtml"]
    spine = spec.get("spine", pages)
    ids = {f: f"f{i}" for i, f in enumerate(files)}
    items = "\n".join(
        f'<item id="{ids[f]}" href="{f}" media-type="{MEDIA.get(Path(f).suffix, "application/octet-stream")}"'
        + (' properties="nav"' if f == "nav.xhtml" else "") + "/>" for f in files)
    ncx = next((f for f in files if f.endswith(".ncx")), None)
    meta = f"<dc:title>{escape(spec.get('title', 'Test Book'))}</dc:title>"
    if "description" in spec:
        meta += f"<dc:description>{escape(spec['description'])}</dc:description>"
    opf = f"""<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="id">
<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
<dc:identifier id="id">test</dc:identifier><dc:language>{spec.get("src", "en")}</dc:language>
{meta}
</metadata>
<manifest>
{items}
</manifest>
<spine{f' toc="{ids[ncx]}"' if ncx else ""}>
{"".join(f'<itemref idref="{ids[f]}"/>' for f in spine)}
</spine>
</package>"""
    (oebps / "content.opf").write_text(opf, encoding="utf-8")


def escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class FakeTranslator:
    """Hace de Translator: contesta con case.json y anota lo que le piden.
    Sigue las reglas de translate_many al guardar: limpieza de la salida,
    validación (output_problem) y fallo con el original."""
    asked: list[str] = []
    replies: dict = {}
    spec: dict = {}

    def __init__(self, src_lang, tgt_lang, cache, spec, batch):
        self.src_lang, self.tgt_lang = src_lang, tgt_lang
        self.cache = cache
        self.generated = 0

    def translate_many(self, texts, failed, system=None, save=None, feedback=None):
        for text in texts:
            judged = text.split(" translation:\n", 1)[-1].split("\n\nReported problem:")[0]
            if system is None and feedback and text in feedback:
                reply = self.spec.get("fixes", {}).get(text, self.replies.get(text, text))
            elif system is None:
                FakeTranslator.asked.append(text)
                reply = self.replies.get(text, text)
            elif system == JUDGE_SYSTEM_PROMPT:
                reply = self.spec.get("judge", {}).get(judged, "OK")
            elif system == CONFIRM_SYSTEM_PROMPT:
                reply = self.spec.get("confirm", {}).get(judged, "NO")
            elif system == REVIEW_SYSTEM_PROMPT:
                reply = self.replies.get(text, text)  # sin cambios
            else:
                reply = self.replies.get(text, "")  # glosario: sin nombres
            result = unwrap_math(text, clean_output(reply)) if reply else ""
            problem = bool(output_problem(text, result)) if reply is not None else True
            if save:
                save(text, result, problem)
                continue
            if problem:
                failed.add(text)
                result = text
            self.cache.put(text, result, failed=problem)
            self.generated += 1


def run_case(case_dir: Path) -> tuple[dict, list[str], dict[str, str], str]:
    """(case.json, textos pedidos, archivos del EPUB armado, salida por consola)."""
    spec = json.loads((case_dir / "case.json").read_text(encoding="utf-8"))
    src, tgt = spec.get("src", "en"), spec.get("tgt", "es")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        epub = tmp / f"{case_dir.name}.epub"
        work_root = tmp / "work"
        make_book(case_dir, spec, work_root / case_dir.name / "src")
        if "notes" in spec:
            epub.with_name(f"{epub.stem}.notas.md").write_text(spec["notes"], encoding="utf-8")
        FakeTranslator.asked, FakeTranslator.replies = [], spec.get("replies", {})
        FakeTranslator.spec = spec
        log = io.StringIO()
        model = select_model(DEFAULT_MODEL)
        with mock.patch.object(config, "WORK_ROOT", work_root), \
                mock.patch.object(config, "NOTES_DIR", tmp / "notas"), \
                mock.patch.object(pipeline, "Translator", FakeTranslator), \
                contextlib.redirect_stdout(log):
            book_style.cache_clear()
            run(epub, src, tgt, model, ask=False)
            out = tmp / "out.epub"
            build(epub, out, src, tgt, model.repo)
            pdf = pdf_layout(work_root / case_dir.name / "src") is not None
        with zipfile.ZipFile(out) as z:
            files = {n.removeprefix("OEBPS/"): z.read(n).decode("utf-8", "replace")
                     for n in z.namelist()}
        files.update({f"work/{f.name}": f.read_text(encoding="utf-8")
                      for f in (work_root / case_dir.name).glob("*.md")})
    spec["_pdf"] = pdf
    return spec, FakeTranslator.asked, files, log.getvalue()


def case_dirs() -> list[Path]:
    return sorted(d for d in CASES.iterdir() if (d / "case.json").exists())


class Cases(unittest.TestCase):
    def test_cases(self):
        for case_dir in case_dirs():
            with self.subTest(case=case_dir.name):
                spec, asked, files, log = run_case(case_dir)
                if "asked" in spec:
                    self.assertEqual(sorted(set(asked)), sorted(spec["asked"]),
                                     "textos pedidos al modelo")
                for text in spec.get("asked_some", []):
                    self.assertIn(text, asked, "debía pedirse al modelo")
                for text in spec.get("not_asked", []):
                    self.assertNotIn(text, asked, "no debía pedirse al modelo")
                if "pdf" in spec:
                    self.assertEqual(spec["_pdf"], spec["pdf"], "detección de libro PDF")
                for name, rules in spec.get("expect", {}).items():
                    self.assertIn(name, files, f"falta {name} en el EPUB armado")
                    for s in rules.get("contains", []):
                        self.assertIn(s, files[name], f"{name} debía contener")
                    for s in rules.get("absent", []):
                        self.assertNotIn(s, files[name], f"{name} no debía contener")


if __name__ == "__main__":
    # .venv/bin/python tests/test_cases.py <caso>: muestra lo pedido y el resultado
    if len(sys.argv) > 1:
        spec, asked, files, log = run_case(CASES / sys.argv[1])
        print("PDF:", spec["_pdf"])
        print("PEDIDOS:", *asked, sep="\n  ")
        for name in sys.argv[2:] or [n for n in files if n.endswith((".xhtml", ".html"))]:
            print(f"── {name}\n{files[name]}")
    else:
        unittest.main()
