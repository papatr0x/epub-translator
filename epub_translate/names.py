"""Glosario de nombres (docstring, punto 17).

Los «puntos» remiten al docstring de epub_translate/__init__.py."""

import collections
import re
from pathlib import Path

from .book import apply_translations
from .config import NAMES_PER_PROMPT, NAMES_SYSTEM_PROMPT, NAME_KINDS
from .llm import Translator
from .notes import Note, names_path
from .text import cased_letter


# ─── Glosario de nombres (docstring, punto 17) ─────────────────────────────────

_CAP_WORD = r"[A-ZÀ-ÖØ-Þ][\w'’-]*[a-zß-ÿ][\w'’-]*"
_NAME_RE = re.compile(rf"{_CAP_WORD}(?:\s+(?:(?:of|von|van|de|der|du|zu|the|la|le)\s+)?"
                      rf"{_CAP_WORD})*(?:\s+[IVX]{{1,4}}\b)?")
# En alemán todos los sustantivos van con mayúscula: los muy frecuentes
# (Bruder, Augen, Zeit) no son nombres. Escala zipf de wordfreq.
_COMMON_NOUN_ZIPF = 4.5


def name_candidates(texts: list[str], src_lang: str) -> list[tuple[str, str]]:
    """Palabras con mayúscula que se repiten en el libro, con un ejemplo de uso:
    [(nombre, contexto)], de más a menos frecuente. Se descartan las que solo
    aparecen al comienzo de una oración ("The", "However") y las que también se
    usan en minúscula (palabras comunes). Muchas no son nombres: las filtra el
    modelo."""
    counts: collections.Counter = collections.Counter()
    initial: collections.Counter = collections.Counter()
    context: dict[str, str] = {}
    for t in texts:
        for m in _NAME_RE.finditer(t):
            name = re.sub(r"[’']s$", "", m.group(0)).strip("'’-")
            counts[name] += 1
            before = t[:m.start()].rstrip()
            if not before or before[-1] in ".!?:»«\"“”—–(":
                initial[name] += 1
            elif name not in context:
                context[name] = " ".join(t[max(0, m.start() - 60):m.end() + 40].split())
    lower = set(re.findall(r"\b[a-zß-ÿ][\w'’-]*", "\n".join(texts)))
    zipf = None
    if src_lang.split("-")[0].lower() == "de":
        try:
            from wordfreq import zipf_frequency
            zipf = lambda w: zipf_frequency(w, "de")
        except ImportError:
            pass

    def is_candidate(name: str) -> bool:
        if counts[name] < 2 or name not in context:
            return False
        if " " in name:
            return True
        w = name.lower()
        return w not in lower and not (zipf and zipf(w) >= _COMMON_NOUN_ZIPF)

    return [(n, context[n]) for n, _ in counts.most_common() if is_candidate(n)]


def build_names_glossary(tr: "Translator", input_epub: Path, src_lang: str, tgt_lang: str,
                         html_files: list[Path], extra_texts: list[str]) -> Path:
    """Crea el glosario de nombres del libro (una sola vez) y lo guarda con el
    formato de las notas de traducción, para que se pueda revisar y editar."""
    texts: list[str] = list(extra_texts)

    def collect(text: str) -> None:
        texts.append(text)

    for f in html_files:
        apply_translations(f, collect)
    candidates = name_candidates(list(dict.fromkeys(texts)), src_lang)
    print(f"[names] Creando el glosario de nombres ({len(candidates)} candidatos)...",
          flush=True)
    known = {n for n, _ in candidates}
    chunks = ["\n".join(f"- {n}: {c}" for n, c in candidates[i:i + NAMES_PER_PROMPT])
              for i in range(0, len(candidates), NAMES_PER_PROMPT)]
    found: dict[str, str] = {}
    kinds: dict[str, str] = {}

    def save(chunk: str, result: str, problem: bool):
        if problem:
            return
        for line in result.splitlines():
            m = re.match(r"\s*[-*]?\s*(.+?)\s*=>\s*(.+?)\s*\|\s*(\w+)\s*$", line)
            if not m or m.group(1) not in known or m.group(3).lower() not in NAME_KINDS:
                continue
            original, form = m.group(1), m.group(2).strip("«»\"")
            # Un nombre empieza con mayúscula en cualquier alfabeto que la tenga:
            # «la señora Staiser» o «el Bronx» no son una forma establecida
            first = next((c for c in form if c.isalpha()), "")
            # El mismo nombre con algo agregado no es una traducción
            # («Washington» => «Washington, D.C.»: también es una persona)
            added = form.startswith(original) and not form[len(original)].isalnum() \
                if len(form) > len(original) else False
            if form != original and not added and not (cased_letter(first) and first.islower()):
                found[original] = form
                kinds[original] = m.group(3).lower()

    tr.translate_many(chunks, set(), system=NAMES_SYSTEM_PROMPT, save=save)
    # Un nombre de pila (rey o santo según el modelo) que el libro también usa
    # con apellido («Judith Sportz»)
    # es un personaje si el modelo rechazó la forma completa y ninguna entrada
    # aceptada lo contiene («Ferdinand» se queda: «Ferdinand I» está aceptado).
    # El modelo a veces lo tomaba por una santa o un rey (Judith → «Judit»).
    rejected = known - found.keys()
    characters = []
    for name in [n for n in found if " " not in n and kinds[n] in ("ruler", "saint")]:
        word = re.compile(rf"\b{re.escape(name)}\b")
        if (any(r.startswith(name + " ") for r in rejected)
                and not any(o != name and word.search(o) for o in found)):
            characters.append(f"{name} → {found.pop(name)}")
    if characters:
        print(f"[names] Descartados (el libro los usa con apellido): {', '.join(characters)}",
              flush=True)
    order = {n: i for i, (n, _) in enumerate(candidates)}
    lines = [f"# Nombres de «{input_epub.stem}» ({src_lang} → {tgt_lang})", "",
             "Generado por translate_epub.py la primera vez que se tradujo el libro.",
             "Cada nombre se traduce siempre con la forma indicada. Puedes corregir,",
             "agregar o borrar entradas: al relanzar la traducción se rehacen solo los",
             "párrafos con los nombres cambiados. Si borras este archivo se vuelve a",
             "generar; si lo dejas vacío (sin entradas), no se usa.", ""]
    for name in sorted(found, key=order.get):
        # Personas: sin mayúscula detrás, para que «Otto» no se aplique a «Otto
        # Bauer» ni a «Otto I», que tienen su propia entrada (o se dejan como
        # están). Lugares y dinastías: también seguidos de mayúscula, porque en
        # alemán el sustantivo que sigue la lleva («Westberlin CDU»). Las formas
        # derivadas («Westberliner») no: «Rom» tocaría «Roman» (novela).
        if kinds[name] in ("ruler", "saint"):
            pattern = f"\\b{re.escape(name)}\\b(?!(?-i:\\s+[A-Z]))"
        else:
            pattern = f"\\b{re.escape(name)}\\b"
        lines += [f"## {pattern}", f"Escribe «{name}» siempre como «{found[name]}».", ""]
    path = names_path(input_epub, src_lang, tgt_lang)
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[names] {len(found)} nombres en {path}", flush=True)
    return path


_GLOSSARY_NOTE = re.compile(r"Escribe «(.+?)» siempre como «(.+?)»\.?$")


def glossary_names(notes: list[Note]) -> list[tuple[re.Pattern, re.Pattern, str]]:
    """Entradas del glosario de nombres entre las notas: (patrón en el original,
    forma original suelta en la traducción, forma en el idioma destino)."""
    names = []
    for n in notes:
        m = _GLOSSARY_NOTE.match(n.text)
        if m:
            loose = re.compile(rf"\b{re.escape(m.group(1))}\b(?!\s+[A-ZÀ-ÖØ-Þ])")
            names.append((n.pattern, loose, m.group(2)))
    return names


def enforce_names(source: str, result: str, names) -> str:
    """Reemplaza en la traducción los nombres del glosario que el modelo dejó en
    su forma original pese a la nota («Ferdinand logró» → «Fernando logró»).
    Solo si el nombre está en el original, y nunca seguido de otra palabra con
    mayúscula (Ferdinand Raimund queda igual) ni detrás de una que no empiece
    la oración («Good Morning America» es un programa, no el continente). Si
    la forma destino contiene la original («Washington, D.C.»), donde ya está
    escrita no se toca."""
    def replace(m: re.Match, target: str) -> str:
        if m.string.startswith(target, m.start()) or IN_NAME_RE.search(m.string[:m.start()]):
            return m.group(0)
        return target

    for pattern, loose, target in names:
        if pattern.search(source):
            result = loose.sub(lambda m: replace(m, target), result)
    return result


# Palabra con mayúscula justo antes, que no empieza la oración: el nombre es
# parte de otro más largo («Good Morning America», «Bank of America» no)
IN_NAME_RE = re.compile(r"[^\s.!?¡¿:;«“\"(—–-]\s+[^\W\d_](?<=[A-ZÀ-ÖØ-Þ])\w*\s+$")
