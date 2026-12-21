#!/usr/bin/env python3
"""
Extrae un EPUB y traduce su texto a la caché con un modelo local (MLX).
El EPUB traducido se arma con build_epub.py.

La lógica está en el paquete epub_translate/; su docstring explica el diseño
(los «puntos» que citan los comentarios).

Uso:
    .venv/bin/python translate_epub.py <entrada.epub> --src <idioma> [--tgt es] [--batch 32] [-q]

Antes de empezar muestra el plan (cuánto falta, tiempo estimado) y pide
confirmación. -q empieza sin preguntar; es obligatorio en segundo plano.

Ejemplos:
    .venv/bin/python translate_epub.py input.epub --src de
    .venv/bin/python -u translate_epub.py input.epub --src de -q > translation.log 2>&1 &
"""

from epub_translate.cli import translate_main

if __name__ == "__main__":
    translate_main()
