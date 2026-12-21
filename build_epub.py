#!/usr/bin/env python3
"""
Arma un EPUB con las traducciones disponibles en la caché de translate_epub.py.

- Si el libro está completo: EPUB traducido completo.
- Si no: EPUB parcial con los capítulos traducidos en orden de lectura, cortando
  en el primer capítulo incompleto (spine, manifest e índice se ajustan).

Puede correr mientras translate_epub.py sigue traduciendo (lee la caché sin
modificarla).

El diseño está en el docstring de epub_translate/build.py.

Uso:
    .venv/bin/python build_epub.py <entrada.epub> [salida.epub] --src <idioma> [--tgt es]

Ejemplo:
    .venv/bin/python build_epub.py input.epub --src de
"""

from epub_translate.cli import build_main

if __name__ == "__main__":
    build_main()
