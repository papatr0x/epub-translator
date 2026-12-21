"""Caché de traducciones en JSONL (docstring, punto 5).

Los «puntos» remiten al docstring de epub_translate/__init__.py."""

import hashlib
import json
from pathlib import Path

from .notes import Note, notes_block


# ─── Caché de traducciones (resume) ────────────────────────────────────────────

class TranslationCache:
    """Caché append-only en JSONL: una línea {"k": hash, "t": traducción} por texto.

    Es el único estado persistente de la traducción (docstring, punto 5):
    - Append + flush por entrada: una interrupción pierde como mucho las
      secuencias que se estaban generando, nunca lo ya traducido.
    - Si un texto se vuelve a traducir (p. ej. para corregir una salida mala),
      la línea nueva se agrega al final y, al leer, la última gana.
    - Un texto que el modelo no logró traducir se guarda con "f": 1 y el texto
      original: el libro se puede armar igual (ese párrafo queda sin traducir),
      pero translate_epub.py lo vuelve a intentar en la próxima ejecución.
    - Una traducción ya revisada por la revisión de concordancia se guarda con
      "g": 1, para no revisarla de nuevo (docstring, punto 15); una ya
      aprobada por la revisión de calidad, con "q": 1 (punto 24).
    - read_only=True permite que build_epub.py la lea mientras translate_epub.py
      sigue escribiendo: solo se agregan líneas, nunca se reescribe el archivo.
    """

    def __init__(self, path: Path, src_lang: str, tgt_lang: str, *, model: str,
                 read_only: bool = False, notes: list[Note] | None = None):
        self.path = path
        # `model`: repositorio del modelo que traduce (parte de la clave)
        self.prefix = f"{model}|{src_lang}>{tgt_lang}\n"
        self.tgt_lang = tgt_lang
        self.notes = notes or []
        self.data: dict[str, str] = {}
        self.failed_keys: set[str] = set()  # claves guardadas con el original
        self.checked_keys: set[str] = set()  # concordancia ya revisada
        self.judged_keys: set[str] = set()  # calidad ya revisada (punto 24)
        if path.exists():
            with path.open(encoding="utf-8") as f:
                for line in f:
                    try:
                        entry = json.loads(line)
                        self.data[entry["k"]] = entry["t"]
                    except (json.JSONDecodeError, KeyError, TypeError):
                        continue  # línea truncada por una interrupción
                    # La última línea de cada clave gana, también para la marca
                    if entry.get("f"):
                        self.failed_keys.add(entry["k"])
                    else:
                        self.failed_keys.discard(entry["k"])
                    for flag, keys in (("g", self.checked_keys), ("q", self.judged_keys)):
                        if entry.get(flag):
                            keys.add(entry["k"])
                        else:
                            keys.discard(entry["k"])
        self._fh = None
        if read_only:
            return
        self._fh = path.open("a", encoding="utf-8")
        if path.stat().st_size and not path.read_bytes().endswith(b"\n"):
            self._fh.write("\n")  # cerrar línea truncada

    def notes_block(self, text: str) -> str:
        """Notas que aplican a `text` (las que van en su prompt), o ""."""
        return notes_block(self.notes, text, self.tgt_lang)

    def _key(self, text: str) -> str:
        # Incluir modelo e idiomas en la clave evita reutilizar traducciones de
        # otra configuración; el hash mantiene las claves cortas y de largo fijo.
        # Las notas que aplican al texto también son parte de la clave: si se
        # agrega o cambia una nota, solo se retraducen los textos que la usan.
        # Sin notas el bloque es "" y la clave es la de siempre.
        return hashlib.sha1((self.prefix + self.notes_block(text) + text)
                            .encode("utf-8")).hexdigest()

    def get(self, text: str) -> str | None:
        return self.data.get(self._key(text))

    def is_failed(self, text: str) -> bool:
        """¿Lo guardado para `text` es el original porque la traducción falló?"""
        return self._key(text) in self.failed_keys

    def is_checked(self, text: str) -> bool:
        """¿La traducción de `text` ya pasó por la revisión de concordancia?"""
        return self._key(text) in self.checked_keys

    def is_judged(self, text: str) -> bool:
        """¿La traducción de `text` ya pasó por la revisión de calidad?"""
        return self._key(text) in self.judged_keys

    def put(self, text: str, translated: str, failed: bool = False, checked: bool = False,
            judged: bool = False):
        key = self._key(text)
        self.data[key] = translated
        entry = {"k": key, "t": translated}
        if failed:
            entry["f"] = 1
            self.failed_keys.add(key)
        else:
            self.failed_keys.discard(key)
        for flag, on, keys in (("g", checked, self.checked_keys),
                               ("q", judged, self.judged_keys)):
            if on:
                entry[flag] = 1
                keys.add(key)
            else:
                keys.discard(key)
        self._fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        # flush por entrada: el costo es despreciable al lado de la generación
        # (~0.4 s por texto) y garantiza que el progreso quede en disco.
        self._fh.flush()

    def close(self):
        if self._fh:
            self._fh.close()
