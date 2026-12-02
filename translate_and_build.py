#!/usr/bin/env python3
"""
Proceso completo: traduce un EPUB (translate_epub.py) y, si la traducción
termina, arma el EPUB traducido (build_epub.py).

El EPUB no se arma si la traducción no termina:
- respondes "no" al plan que se muestra antes de empezar;
- la interrumpes con Ctrl+C (el progreso queda guardado: relanzar el mismo
  comando sigue donde quedó y, al terminar, arma el libro);
- el proceso se detiene por un error.

Si algunos párrafos no se pudieron traducir, la traducción igual termina: el
EPUB se arma con esos párrafos en el idioma original y build_epub.py avisa
cuántos son (se reintentan al relanzar).

Uso:
    .venv/bin/python translate_and_build.py <entrada.epub> --src <idioma> [--tgt es]
        [--modelo MODELO] [--batch N] [-q]

Ejemplo:
    .venv/bin/python translate_and_build.py input.epub --src de
"""

import argparse
import sys
from pathlib import Path

import translate_epub as T
from build_epub import build


def main():
    parser = argparse.ArgumentParser(
        description="Traduce un EPUB y, si la traducción termina, arma el EPUB traducido.")
    parser.add_argument("input", type=Path, help="EPUB de entrada")
    parser.add_argument("--src", required=True,
                        help="idioma origen, código ISO (ej. de, en, fr, pt-BR); obligatorio")
    parser.add_argument("--tgt", default=T.DEFAULT_TARGET_LANG, help="idioma destino (ej. es)")
    parser.add_argument("--batch", type=int, default=T.BATCH_SIZE,
                        help=f"párrafos en paralelo (default {T.BATCH_SIZE})")
    T.add_model_argument(parser)
    parser.add_argument("-q", "--quiet", action="store_true",
                        help="empezar sin mostrar el plan ni pedir confirmación "
                             "(necesario en segundo plano o con la salida a un log)")
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch debe ser >= 1")
    T.BATCH_SIZE = args.batch  # translate_many lee el valor global del módulo

    input_epub = args.input.resolve()
    if not input_epub.exists():
        print(f"❌ No existe: {input_epub}")
        sys.exit(1)

    T.resolve_model(input_epub, args.modelo)
    print(f"Input:  {input_epub}")
    print(f"Idioma: {args.src} → {args.tgt}")
    print(f"Model:  {T.MODEL_NAME} (MLX, batch {T.BATCH_SIZE})")
    print(f"Work:   {T.book_dirs(input_epub)[0]}\n")

    # run() devuelve False si se responde "no" al plan, y termina el proceso
    # (sys.exit) si se interrumpe con Ctrl+C: en ambos casos no se llega a build().
    if not T.run(input_epub, args.src, args.tgt, ask=not args.quiet):
        print("No se arma el EPUB: la traducción no se hizo.")
        sys.exit(1)
    print()
    build(input_epub, None, args.src, args.tgt)


if __name__ == "__main__":
    main()
