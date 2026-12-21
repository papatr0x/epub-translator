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

from epub_translate.cli import translate_and_build_main

if __name__ == "__main__":
    translate_and_build_main()
