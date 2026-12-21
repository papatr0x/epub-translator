"""Línea de comandos de translate_epub.py, build_epub.py y translate_and_build.py."""

import argparse
import shlex
import sys
from pathlib import Path

from .build import build
from .config import BATCH_SIZE, DEFAULT_MODEL, DEFAULT_TARGET_LANG, MODELS, ModelSpec
from .epub import book_dirs, resolve_model
from .pipeline import run


def add_model_argument(parser: argparse.ArgumentParser):
    choices = "; ".join(f"{k}: {m.summary}" for k, m in MODELS.items())
    parser.add_argument("--modelo", metavar="MODELO",
                        help=f"alias o repositorio MLX. {choices}. Por defecto, el último usado "
                             f"con este libro, o {DEFAULT_MODEL}")


def translation_arguments(description: str) -> argparse.ArgumentParser:
    """Argumentos comunes de translate_epub.py y translate_and_build.py."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("input", type=Path, help="EPUB de entrada")
    parser.add_argument("--src", required=True,
                        help="idioma origen, código ISO (ej. de, en, fr, pt-BR); obligatorio")
    parser.add_argument("--tgt", default=DEFAULT_TARGET_LANG, help="idioma destino (ej. es)")
    parser.add_argument("--batch", type=int, default=BATCH_SIZE,
                        help=f"párrafos en paralelo (default {BATCH_SIZE})")
    add_model_argument(parser)
    parser.add_argument("-q", "--quiet", action="store_true",
                        help="empezar sin mostrar el plan ni pedir confirmación "
                             "(necesario en segundo plano o con la salida a un log)")
    parser.add_argument("--sin-revision", action="store_true",
                        help="no revisar con el modelo las traducciones sospechosas")
    parser.add_argument("--revision-completa", action="store_true",
                        help="revisar con el modelo todas las traducciones, no solo las "
                             "sospechosas (tarda algo más de la mitad que traducir)")
    return parser


def start(parser: argparse.ArgumentParser) -> tuple[argparse.Namespace, Path, ModelSpec]:
    """Valida los argumentos, elige el modelo y muestra el encabezado.
    Devuelve (argumentos, EPUB de entrada, modelo)."""
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch debe ser >= 1")
    input_epub = args.input.resolve()
    if not input_epub.exists():
        print(f"❌ No existe: {input_epub}")
        sys.exit(1)
    spec = resolve_model(input_epub, args.modelo)
    print(f"Input:  {input_epub}")
    print(f"Idioma: {args.src} → {args.tgt}")
    print(f"Model:  {spec.repo} (MLX, batch {args.batch})")
    print(f"Work:   {book_dirs(input_epub)[0]}\n")
    return args, input_epub, spec


def translate_main():
    args, input_epub, spec = start(translation_arguments(
        "Extrae y traduce un EPUB con un modelo local (MLX). El EPUB se arma con build_epub.py."))
    if not run(input_epub, args.src, args.tgt, spec, args.batch, ask=not args.quiet,
               review=not args.sin_revision, review_all=args.revision_completa):
        return
    tgt = "" if args.tgt == DEFAULT_TARGET_LANG else f" --tgt {args.tgt}"
    print(f"   Para armar el EPUB: .venv/bin/python build_epub.py "
          f"{shlex.quote(str(args.input))} --src {args.src}{tgt}")


def build_main():
    parser = argparse.ArgumentParser(
        description="Arma un EPUB (completo o parcial) con las traducciones disponibles.")
    parser.add_argument("input", type=Path, help="EPUB original (el mismo de translate_epub.py)")
    parser.add_argument("output", type=Path, nargs="?", help="EPUB de salida")
    parser.add_argument("--src", required=True,
                        help="idioma origen, código ISO (ej. de, en, fr, pt-BR); obligatorio")
    parser.add_argument("--tgt", default=DEFAULT_TARGET_LANG, help="idioma destino (ej. es)")
    add_model_argument(parser)
    args = parser.parse_args()

    input_epub = args.input.resolve()
    if not input_epub.exists():
        print(f"❌ No existe: {input_epub}")
        sys.exit(1)
    spec = resolve_model(input_epub, args.modelo)
    print(f"Modelo: {spec.repo}")
    build(input_epub, args.output.resolve() if args.output else None, args.src, args.tgt,
          spec.repo)


def translate_and_build_main():
    args, input_epub, spec = start(translation_arguments(
        "Traduce un EPUB y, si la traducción termina, arma el EPUB traducido."))
    # run() devuelve False si se responde "no" al plan, y termina el proceso
    # (sys.exit) si se interrumpe con Ctrl+C: en ambos casos no se llega a build().
    if not run(input_epub, args.src, args.tgt, spec, args.batch, ask=not args.quiet,
               review=not args.sin_revision, review_all=args.revision_completa):
        print("No se arma el EPUB: la traducción no se hizo.")
        sys.exit(1)
    print()
    build(input_epub, None, args.src, args.tgt, spec.repo)
