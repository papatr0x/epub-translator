"""Traducción de un libro: plan, confirmación, rondas y pasadas extra.

Los «puntos» remiten al docstring de epub_translate/__init__.py."""

import os
import shutil
import sys
import time
from pathlib import Path

from lxml import etree

from .book import apply_translations
from .cache import TranslationCache
from . import config
from .config import (
    ModelSpec,
    BATCH_SIZE,
    SCRIPT_DIR,
)
from .epub import (
    book_dirs,
    cache_path,
    extract_epub,
    find_ncx,
    model_file,
    ncx_label_nodes,
    opf_descriptions,
    opf_title_texts,
    spine_files,
)
from .llm import Translator
from .names import build_names_glossary
from .notes import Note, load_notes, names_path, notes_files
from .quality import quality_report_path, review_quality
from .review import review_gender
from .text import output_problem, split_ws
from .units import lookup_core, translate_fragment


# ─── Confirmación ──────────────────────────────────────────────────────────────

def is_interactive() -> bool:
    """¿Se puede preguntar al usuario? Requiere terminal en la entrada y en la
    salida (si la salida va a un log, la pregunta no se vería) y que el proceso
    esté en primer plano: un proceso lanzado con `&` que lee la terminal queda
    suspendido por el sistema en vez de fallar."""
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return False
    try:
        return os.getpgrp() == os.tcgetpgrp(sys.stdin.fileno())
    except OSError:
        return False


def describe_notes(input_epub: Path, src_lang: str, tgt_lang: str, notes: list[Note]) -> str:
    files = notes_files(input_epub, src_lang, tgt_lang)
    if not files:
        return f"ninguna (puedes crear {config.NOTES_DIR.name}/{src_lang}-{tgt_lang}.md)"
    return f"{len(notes)} de " + ", ".join(
        f.relative_to(SCRIPT_DIR).as_posix() if f.is_relative_to(SCRIPT_DIR) else f.name
        for f in files)


def confirm_plan(input_epub: Path, src_lang: str, tgt_lang: str, work_dir: Path,
                 n_files: int, units: int, units_pending: int, texts_pending: int,
                 notes_desc: str, texts_with_notes: int, spec: ModelSpec, batch: int) -> bool:
    """Muestra qué se va a hacer y pregunta si empezar. Sin terminal, termina
    con un error que indica usar -q (nunca se queda esperando una respuesta)."""
    est_min = texts_pending * spec.ref_seconds / 60
    print("Plan de traducción")
    print(f"  Libro:      {input_epub.name} ({n_files} archivos HTML)")
    print(f"  Idiomas:    {src_lang} → {tgt_lang}")
    print(f"  Modelo:     {spec.repo} (batch {batch})")
    print(f"  Trabajo:    {work_dir}")
    print(f"  Notas:      {notes_desc}")
    print(f"  Unidades:   {units} en total, {units - units_pending} ya traducidas, "
          f"{units_pending} pendientes")
    print(f"  A traducir: {texts_pending} textos, ~{max(est_min, 1):.0f} min estimados "
          f"(referencia: {spec.ref_seconds} s/texto en M5 Pro, batch 32)")
    if texts_with_notes:
        print(f"              {texts_with_notes} de ellos llevan notas de traducción "
              "(incluye los que se rehacen por una nota nueva o cambiada)")
    print("  Se puede interrumpir con Ctrl+C y retomar después sin perder lo traducido.")
    if not is_interactive():
        print("\n❌ No hay una terminal para confirmar (¿en segundo plano o con la salida "
              "a un archivo?). Usa -q para empezar sin preguntar.")
        sys.exit(2)
    try:
        answer = input("\n¿Empezar la traducción? [s/N]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return False
    return answer in {"s", "si", "sí", "y", "yes"}


def run(input_epub: Path, src_lang: str, tgt_lang: str, spec: ModelSpec,
        batch: int = BATCH_SIZE, ask: bool = True, review: bool = True,
        review_all: bool = False) -> bool:
    """Extrae el EPUB y traduce a la caché todo lo que falte, con el modelo
    `spec` y `batch` secuencias en paralelo. Con `ask`, antes de cargar el
    modelo muestra el plan y pide confirmación. Con `review`, después revisa
    la calidad de las traducciones sospechosas, o de todas con `review_all`
    (punto 24). Devuelve False si el usuario
    decide no empezar."""
    work_dir, src_dir = book_dirs(input_epub)
    created_work_dir = not work_dir.exists()
    extract_epub(input_epub, src_dir)

    cache = TranslationCache(cache_path(work_dir, src_lang, tgt_lang), src_lang, tgt_lang,
                             model=spec.repo, notes=load_notes(input_epub, src_lang, tgt_lang))
    tr = Translator(src_lang, tgt_lang, cache, spec, batch)
    html_files = spine_files(src_dir)
    ncx = find_ncx(src_dir)
    ncx_texts = ([split_ws(t.text)[1] for t in ncx_label_nodes(etree.parse(str(ncx)))]
                 if ncx and ncx.exists() else [])
    title_texts = opf_title_texts(src_dir)
    descriptions = opf_descriptions(src_dir)
    # Glosario de nombres: se crea una vez por libro, antes de planificar, porque
    # cambia qué párrafos hay que traducir (punto 17). TranslateGemma no sigue
    # las instrucciones que hacen falta para crearlo.
    if spec.kind == "chat" and not names_path(input_epub, src_lang, tgt_lang).exists():
        try:
            build_names_glossary(tr, input_epub, src_lang, tgt_lang, html_files,
                                 title_texts + ncx_texts)
        except KeyboardInterrupt:
            cache.close()
            print("\n⏸  Interrumpido. El glosario de nombres se crea al relanzar.")
            sys.exit(130)
        cache.notes = load_notes(input_epub, src_lang, tgt_lang)
    notes = cache.notes
    notes_desc = describe_notes(input_epub, src_lang, tgt_lang, notes)
    if not ask:
        print(f"[notes] {notes_desc}", flush=True)

    # Rondas: cada una recorre el libro con un lookup que anota lo que falta en la
    # caché (en orden de lectura, sin duplicados) y lo traduce. Normalmente basta
    # una; otra ronda solo hace falta si alguna traducción se rehízo y cambió lo
    # que se pide. Máximo 3 para no ciclar.
    start = time.time()
    failed: set[str] = set()
    try:
        for round_no in range(1, 4):
            missing: dict[str, None] = {}  # dict = conjunto que conserva el orden

            def lookup(text: str) -> str | None:
                result = cache.get(text)
                if result is not None and output_problem(text, result):
                    # Traducción mala de una ejecución anterior (antes de existir
                    # la validación): se vuelve a pedir y la nueva la reemplaza.
                    result = None
                # `failed` evita pedir en cada ronda un texto que ya falló en esta.
                # Los que fallaron en una ejecución anterior (guardados con el
                # original) sí se piden de nuevo, una vez por ejecución.
                if (result is None or cache.is_failed(text)) and text not in failed:
                    missing[text] = None
                return result

            # Título del libro y títulos del índice primero (cortos, útiles en un parcial)
            for t in title_texts + ncx_texts:
                lookup_core(t, lookup)
            for d in descriptions:
                translate_fragment(d, lookup)
            total = incomplete = 0
            for f in html_files:
                _, _, n, inc = apply_translations(f, lookup)
                total += n
                incomplete += inc
            if not missing:
                break
            # La confirmación va después de planificar (para mostrar cuánto falta)
            # y antes de cargar el modelo, que es lo costoso.
            if ask and round_no == 1 and not confirm_plan(
                    input_epub, src_lang, tgt_lang, work_dir, len(html_files),
                    total, incomplete, len(missing), notes_desc,
                    sum(1 for t in missing if cache.notes_block(t)), spec, batch):
                cache.close()
                if created_work_dir:
                    shutil.rmtree(work_dir)  # no dejar rastros de un libro que no se tradujo
                print("Cancelado. No se tradujo nada.")
                return False
            print(f"[translate] ronda {round_no}: {total} unidades, "
                  f"{len(missing)} textos pendientes.", flush=True)
            model_file(work_dir).write_text(spec.repo + "\n", encoding="utf-8")
            tr.translate_many(list(missing), failed)
        translated_now = tr.generated
        # Antes que la concordancia: así esta revisa también lo que se retraduce.
        # TranslateGemma no sigue las instrucciones del juez.
        if review and spec.kind == "chat":
            review_quality(tr, cache, html_files, title_texts + ncx_texts,
                           quality_report_path(input_epub, src_lang, tgt_lang), review_all)
        if tgt_lang.split("-")[0].lower() == "es" and spec.kind == "chat":
            review_gender(tr, cache, html_files, title_texts + ncx_texts)
    except KeyboardInterrupt:
        # Ctrl+C es seguro: todo lo terminado ya está en disco (flush por entrada).
        cache.close()
        print("\n⏸  Interrumpido. El progreso está guardado; relanza el mismo comando para seguir.")
        sys.exit(130)
    cache.close()

    elapsed = time.time() - start
    print(f"\n✅ Traducción terminada en {elapsed / 60:.1f} min "
          f"({translated_now} textos traducidos ahora, {len(failed)} con error)")
    if failed:
        print("   ⚠ Esos textos quedan en el idioma original en el EPUB; "
              "relanza para reintentarlos.")
    return True
