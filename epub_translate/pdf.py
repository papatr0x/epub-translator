"""Reparación de libros hechos desde PDF (docstring, punto 21).

Los «puntos» remiten al docstring de epub_translate/__init__.py."""

import collections
import re
from pathlib import Path
from typing import NamedTuple
from urllib.parse import unquote

from bs4 import BeautifulSoup, NavigableString, Tag
from lxml import etree

from .epub import find_ncx, spine_files
from .text import cased_letter, has_letters, starts_lower
from .units import is_anchor


class PdfLayout(NamedTuple):
    heads: frozenset[str]     # cabeceras de página (clave de pdf_key)
    suffixes: frozenset[str]  # cabeceras que quedaron pegadas al final de un párrafo
    sections: frozenset[str] = frozenset()  # ids donde empieza una sección (índice NCX)



# ─── Reparación de libros hechos desde PDF (docstring, punto 21) ──────────────

PAGE_ALONE_RE = re.compile(r"\s*(\d{1,4})\s*")
PAGE_GLUED_RE = re.compile(r"(?<=[^\W\d_])-?(\d{1,4})\s*$")  # «rela-32», «oth-24»
PAGE_EDGE_RE = re.compile(r"^\d{1,4}\s+|\s+\d{1,4}$")
SENTENCE_END = ".!?…:;»”\")]"  # «’» no: casi siempre es un apóstrofo
PDF_HEAD_MAX = 80    # largo máximo de una cabecera de página
PDF_LINE_MIN = 60    # una línea de PDF partida mide al menos esto (un índice, menos)
PDF_MIN_REPEAT = 3   # veces que se repite una cabecera
PDF_MIN_PAGES = 20   # números de página en secuencia para considerarlo un PDF
PDF_MIN_CUTS = 0.03  # o esta parte de los párrafos cortados a mitad de oración


def pdf_key(text: str) -> str:
    """Texto de una posible cabecera, sin número de página y sin mayúsculas."""
    return PAGE_EDGE_RE.sub("", re.sub(r"\s+", " ", text).strip()).casefold()


def ends_sentence(text: str) -> bool:
    """¿Termina la oración? Una comilla de cierre detrás de una coma o una
    letra no la termina: «…because of ADHD,”» sigue con «he told me.», y
    «a “cure”» con «that parents…»."""
    if not text or text[-1] not in SENTENCE_END:
        return False
    return not (text[-1] in "”\"»" and len(text) > 1 and (text[-2] == "," or text[-2].isalpha()))


def numbered_line(text: str) -> bool:
    """¿Línea corta con un número al comienzo o al final? (índice del libro)"""
    text = re.sub(r"\s+", " ", text).strip()
    return len(text) <= PDF_HEAD_MAX + 10 and has_letters(text) and bool(PAGE_EDGE_RE.search(text))


def top_paragraphs(soup) -> list[Tag]:
    return [p for p in soup.find_all("p") if p.find_parent("p") is None]


def pdf_layout(root: Path) -> PdfLayout | None:
    """Detecta un libro hecho desde PDF: números de página en secuencia en
    medio del texto (al menos PDF_MIN_PAGES) y al menos 5% de los párrafos
    empezando en minúscula (continúan el anterior). Los índices también
    tienen líneas en minúscula; por eso hacen falta las dos cosas. Si la
    conversión quitó los números de página, cuentan en su lugar los cortes:
    un párrafo largo sin terminar seguido de uno en minúscula, en al menos
    PDF_MIN_CUTS de los párrafos (en un libro normal, menos de 2%). Solo
    cuenta un corte entre párrafos de la misma clase: en un libro hecho con
    LaTeX, una frase que sigue en una fórmula aparte («such that» → <p
    class="eq">f is continuous…</p> → <p class="noindent">and then…») es
    intencional y cambia de clase; el corte de una línea de PDF, no. Busca sus
    cabeceras de página: los textos cortos que se repiten, sueltos o pegados
    al final de un párrafo («chil-How Did Such a Smart Kid End Up So
    Scattered?»). None si no parece un PDF."""
    texts, pages, cuts = [], 0, 0
    heads = collections.Counter()
    for f in spine_files(root):
        soup = BeautifulSoup(f.read_text(encoding="utf-8", errors="ignore"), "html.parser")
        paras = top_paragraphs(soup)
        found = page_numbers(paras)
        pages += sum(kind != "head" for kind, _ in found.values())
        page_texts = [re.sub(r"\s+", " ", p.get_text()).strip() for p in paras]
        texts += page_texts
        lines = [(t, p.get("class")) for t, p in zip(page_texts, paras) if has_letters(t)]
        cuts += sum(len(a) >= PDF_LINE_MIN and a[-1] not in SENTENCE_END and starts_lower(b)
                    and ca == cb for (a, ca), (b, cb) in zip(lines, lines[1:]))
        # Cabecera: junto a un número de página (o con el número en la misma
        # línea), con mayúscula inicial, al menos dos palabras, sin cifras ni
        # coma final. Así no cuentan las entradas de un índice («games and,»)
        # ni las escalas de un cuestionario («Strongly disagree 1 Disagree 2»)
        for i, t in enumerate(page_texts):
            key = pdf_key(t)
            if (len(t) <= PDF_HEAD_MAX and " " in key and not re.search(r"\d", key)
                    and not key.endswith(",") and cased_letter(t.lstrip("0123456789 ")[:1])
                    and t.lstrip("0123456789 ")[:1].isupper()
                    and (any(abs(i - j) <= 1 for j in found) or PAGE_EDGE_RE.search(t))):
                heads[key] += 1
    texts = [t for t in texts if has_letters(t)]
    if (pages < PDF_MIN_PAGES and cuts < PDF_MIN_CUTS * len(texts)
            or sum(map(starts_lower, texts)) < 0.05 * len(texts)):
        return None
    suffixes = collections.Counter()
    for t in texts:
        words = re.sub(r"(?<=[^\W\d_]-)(?=[^\W\d_])", " ", PAGE_EDGE_RE.sub("", t)).split()
        for k in range(2, min(len(words), 12)):
            tail = " ".join(words[-k:])
            if len(tail) > PDF_HEAD_MAX:
                break
            if (cased_letter(tail[0]) and tail[0].isupper() and tail[-1] not in ".,;"
                    and words[-k - 1][-1] not in SENTENCE_END):
                suffixes[tail.casefold()] += 1
    # Inicio de cada sección: los destinos del índice NCX («…html#p22»). El
    # PDF no tiene saltos de página ni títulos como tales; con esto se reponen
    sections = set()
    ncx = find_ncx(root)
    if ncx and ncx.exists():
        for c in etree.parse(str(ncx)).iterfind(".//{*}content"):
            if frag := unquote(c.get("src", "")).partition("#")[2]:
                sections.add(frag)
    return PdfLayout(
        frozenset(k for k, n in heads.items() if n >= PDF_MIN_REPEAT and has_letters(k)),
        frozenset(k for k, n in suffixes.items() if n >= PDF_MIN_REPEAT),
        frozenset(sections))


def page_numbers(paras: list[Tag]) -> dict[int, tuple[str, int]]:
    """Números de página del capítulo: {párrafo: (tipo, número)}. Un número
    suelto («25») o pegado al final del texto («giv-252») cuenta solo si sigue
    la secuencia de páginas (de 1 a 4 más que el anterior, o menos que el
    siguiente): así no se toman los números de un índice («239», «248»)."""
    cands = []
    for i, p in enumerate(paras):
        text = p.get_text()
        if m := PAGE_ALONE_RE.fullmatch(text):
            cands.append((i, "alone", int(m.group(1))))
        elif m := PAGE_GLUED_RE.search(text):
            cands.append((i, "glued", int(m.group(1))))
        elif numbered_line(text):
            # Cabecera con su número («How Did… Scattered? 13», «90 Modifying
            # the Environment 91»); un título de capítulo («9 Advance
            # Organizer») no sigue la secuencia de páginas
            for m in PAGE_EDGE_RE.finditer(re.sub(r"\s+", " ", text).strip()):
                cands.append((i, "head", int(m.group(0))))
    found = {}
    for j, (i, kind, n) in enumerate(cands):
        if (j > 0 and 0 < n - cands[j - 1][2] <= 4
                or j + 1 < len(cands) and 0 < cands[j + 1][2] - n <= 4):
            found[i] = (kind, n)
    return found


def strip_tail(p: Tag, pattern: re.Pattern) -> bool:
    """Quita del último texto del párrafo lo que coincide con `pattern`."""
    last = next((s for s in reversed(p.find_all(string=True))
                 if type(s) is NavigableString and s.strip()), None)
    if last is None:
        return False
    new, n = pattern.subn("", str(last), count=1)
    if n:
        last.replace_with(NavigableString(new))
    return bool(n)


def repair_pdf_pages(soup, layout: PdfLayout):
    """Deshace los cortes de página de un libro hecho desde PDF (docstring,
    punto 21): quita números y cabeceras de página y vuelve a unir los
    párrafos, y las palabras con guion, que partió el corte."""
    paras = top_paragraphs(soup)
    pages = page_numbers(paras)
    removed, broken = set(), set()
    for i, (kind, n) in pages.items():
        if kind == "alone":
            removed.add(i)
        elif kind == "head":
            continue  # se decide abajo, si es una cabecera conocida
        elif strip_tail(paras[i], re.compile(rf"(?<=[^\W\d_]){n}\s*$|(?<=-){n}\s*$")):
            broken.add(i)
    for i, p in enumerate(paras):
        text = re.sub(r"\s+", " ", p.get_text()).strip()
        if i in removed or len(text) > PDF_HEAD_MAX or pdf_key(text) not in layout.heads:
            continue
        # Una cabecera interrumpe texto corrido: al lado de un número de página,
        # o entre un párrafo largo sin terminar y su continuación (las líneas
        # repetidas de un índice o una tabla son cortas y no se tocan)
        nxt = next((j for j in range(i + 1, len(paras)) if j not in removed), None)
        prv = next((j for j in range(i - 1, -1, -1) if j not in removed), None)
        prev_text = paras[prv].get_text().rstrip() if prv is not None else ""
        cut = (len(prev_text) >= PDF_LINE_MIN and prev_text[-1] not in SENTENCE_END
               and nxt is not None and starts_lower(paras[nxt].get_text()))
        # Las líneas del índice del libro («2 Identifying… 26») también llevan
        # número, pero van una tras otra; una cabecera queda entre texto
        in_toc = any(0 <= j < len(paras) and numbered_line(paras[j].get_text())
                     for j in (i - 1, i + 1))
        if not in_toc and (any(abs(i - j) <= 1 for j in pages) or cut):
            removed.add(i)
    for i in removed:
        prev = next((j for j in range(i - 1, -1, -1) if j not in removed), None)
        if prev is not None:
            broken.add(prev)
    # La forma más larga primero: «Increasing Goal-Directed Persistence», no
    # solo «Directed Persistence»
    # Las pegadas de dos palabras («your child») son demasiado comunes: solo
    # si además aparecen como cabecera junto a un número de página. Una
    # cabecera no termina en comillas o paréntesis de cierre: eso es el final
    # de una cita («…Attention Deficit Disorder.”»)
    tails = sorted({v for t in layout.heads | {x for x in layout.suffixes if x.count(" ") >= 2}
                    if t[-1] not in ".,;:\"”»)]" and " " in t and not re.search(r"\d", t)
                    for v in (t, t.replace("- ", "-"))}, key=len, reverse=True)
    for i, p in enumerate(paras):
        if i in removed:
            continue
        text = p.get_text().rstrip()
        folded = text.casefold()
        # Solo al final de texto corrido (un título suelto como «PUTTING IT
        # ALL TOGETHER» no se toca) y si lo que se quita empieza en mayúscula
        tail = next((t for t in tails
                     if len(text) - len(t) >= PDF_LINE_MIN and folded.endswith(t)
                     and text[-len(t)].isupper()), None)
        # y solo en un salto de página: el párrafo siguiente continúa la
        # oración o hay un número de página al lado
        nxt = next((j for j in range(i + 1, len(paras)) if j not in removed), None)
        at_break = (any(abs(i - j) <= 2 for j in pages)
                    or nxt is not None and starts_lower(paras[nxt].get_text()))
        if tail and at_break and text[-len(tail) - 1] not in SENTENCE_END and strip_tail(
                p, re.compile(r"\s?" + re.escape(text[-len(tail):]) + r"\s*$")):
            broken.add(i)
    for i in removed:
        paras[i].decompose()
    # Unir con el siguiente si empieza en minúscula y este no termina la
    # oración: después de un corte de página, o si es una línea de PDF
    # partida (larga: las entradas de un índice son cortas)
    kept = [k for k in range(len(paras)) if k not in removed]
    i = 0
    while i < len(kept):
        p = paras[kept[i]]
        last_len, j = len(p.get_text().strip()), i + 1
        while j < len(kept):
            # Un párrafo vacío entre las dos partes se salta (y se borra al unir)
            blanks = []
            while (j < len(kept) and not paras[kept[j]].get_text().strip()
                   and paras[kept[j]].find(True) is None):
                blanks.append(paras[kept[j]])
                j += 1
            if j == len(kept):
                break
            q = paras[kept[j]]
            ptext, qtext = p.get_text().rstrip(), q.get_text()
            # Una línea de índice termina en páginas tras una coma («Games,
            # 86–87»); una cifra con separador de miles («$60,000») no
            if (q.parent is not p.parent or not ptext or not starts_lower(qtext)
                    or ends_sentence(ptext) or re.search(r",\s+[\d–-]+$", ptext)
                    or kept[j - 1 - len(blanks)] not in broken and last_len < PDF_LINE_MIN):
                break
            hyphen = ptext.endswith("-") and len(ptext) > 1 and ptext[-2].isalpha()
            strip_tail(p, re.compile(r"-\s*$" if hyphen else r"\s+$"))
            p.append(NavigableString("" if hyphen else " "))
            for child in list(q.contents):
                p.append(child.extract())
            for b in blanks:
                b.decompose()
            last_len = len(qtext.strip())
            q.decompose()
            j += 1
        i = j
    mark_pdf_sections(soup, layout)


# Clases que repair_pdf_pages agrega a un libro hecho desde PDF; su estilo lo
# agrega build.py (PDF_LAYOUT_CSS)
PDF_SECTION_CLASS = "et-pdf-section"    # empieza en página nueva
PDF_TITLE_CLASS = "et-pdf-title"        # título de la sección
PDF_SUBTITLE_CLASS = "et-pdf-subtitle"  # línea corta debajo del título
PDF_TOC_CLASS = "et-pdf-toc"            # línea del índice del libro
PDF_TOC_MIN = 5  # líneas seguidas que son solo un link para considerarlas un índice


def add_class(tag: Tag, name: str):
    classes = tag.get("class", [])
    tag["class"] = (classes.split() if isinstance(classes, str) else list(classes)) + [name]


def mark_pdf_sections(soup, layout: PdfLayout):
    """Da forma a las páginas especiales de un libro hecho desde PDF, que
    quedaban como texto corrido (docstring, punto 21): cada sección del índice
    NCX empieza en página nueva, con su primera línea corta como título (y hasta
    dos siguientes, si también son cortas, como subtítulo), y el índice del libro
    pierde el subrayado de los links. Solo agrega clases: el texto no cambia."""
    paras = top_paragraphs(soup)

    def link_only(p: Tag) -> bool:
        links = p.find_all("a", href=True)
        text = p.get_text().strip()
        return (len(links) == 1 and bool(text) and links[0].get_text().strip() == text
                and not re.match(r"[a-z][\w+.-]*:", links[0]["href"], re.IGNORECASE))

    toc = set()
    run: list[int] = []
    for i, p in enumerate(paras + [None]):
        if p is not None and link_only(p):
            run.append(i)
            continue
        if len(run) >= PDF_TOC_MIN:
            toc.update(run)
        run = []
    for i in toc:
        add_class(paras[i], PDF_TOC_CLASS)

    def opens_section(p: Tag) -> bool:
        """¿El párrafo empieza con el ancla de una sección (antes del texto)?"""
        for c in p.contents:
            if type(c) is NavigableString and not c.strip():
                continue
            if not (isinstance(c, Tag) and is_anchor(c)):
                return False
            if c.get("id") in layout.sections:
                return True
        return False

    def short_line(p: Tag) -> bool:
        text = re.sub(r"\s+", " ", p.get_text()).strip()
        return (0 < len(text) <= PDF_HEAD_MAX and has_letters(text)
                and not ends_sentence(text) and not starts_lower(text))

    starts = [opens_section(p) for p in paras]
    for i, p in enumerate(paras):
        if not starts[i]:
            continue
        add_class(p, PDF_SECTION_CLASS)
        if i in toc or not short_line(p):
            continue
        add_class(p, PDF_TITLE_CLASS)
        # Hasta dos líneas cortas debajo («In the Zone» / «The ADHD Athlete»)
        for k in range(i + 1, min(i + 3, len(paras))):
            if starts[k] or k in toc or not short_line(paras[k]):
                break
            add_class(paras[k], PDF_SUBTITLE_CLASS)
