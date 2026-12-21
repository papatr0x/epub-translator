"""Normalización del HTML antes de traducir (docstring, punto 20).

Los «puntos» remiten al docstring de epub_translate/__init__.py."""

import functools
import re
from pathlib import Path
from typing import NamedTuple
from urllib.parse import unquote

from bs4 import BeautifulSoup, NavigableString, Tag

from .pdf import pdf_layout, repair_pdf_pages
from .text import INLINE_TAGS, MD_TAGS
from .units import is_anchor


# ─── Normalización del HTML (docstring, punto 20) ─────────────────────────────

CSS_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
CSS_RULE_RE = re.compile(r"([^{}@]+)\{([^{}]*)\}")
ITALIC_TAGS = {"i", "em", "cite", "dfn", "var"}
BOLD_TAGS = {"b", "strong"}


class BookStyle(NamedTuple):
    italic: frozenset[str]   # clases cuyo único estilo de fuente es cursiva
    bold: frozenset[str]     # ídem negrita
    typed: frozenset[str]    # clases usadas en selectores con etiqueta o contexto
    targets: frozenset[str]  # ids a los que apunta algún link o el CSS
    span_rules: bool         # el CSS tiene reglas para "span" (no se pueden quitar)
    pdf: "PdfLayout | None" = None  # cortes de página de un libro hecho desde PDF


def book_root(html_file: Path) -> Path:
    """Carpeta del EPUB extraído (la que tiene META-INF)."""
    for p in html_file.parents:
        if (p / "META-INF").is_dir():
            return p
    return html_file.parent


IDREF_ATTR_RE = re.compile(r'\b(?:aria-(?:labelledby|describedby|controls|owns|details|flowto|'
                           r'activedescendant|errormessage)|headers|for|list|form)="([^"]+)"')


@functools.lru_cache(maxsize=8)
def book_style(root: Path) -> BookStyle:
    """Lo que la normalización necesita saber del libro: qué clases del CSS
    son solo cursiva o negrita y qué ids se usan."""
    css, docs = [], []
    for f in root.rglob("*"):
        if f.suffix.lower() == ".css":
            css.append(f.read_text(encoding="utf-8", errors="ignore"))
        elif f.suffix.lower() in (".html", ".htm", ".xhtml", ".ncx", ".opf", ".xml"):
            text = f.read_text(encoding="utf-8", errors="ignore")
            docs.append(text)
            css += re.findall(r"<style[^>]*>(.*?)</style>", text, re.DOTALL | re.IGNORECASE)
    italic, bold, normal, typed, ids = set(), set(), set(), set(), set()
    span_rules = False
    for selectors, body in CSS_RULE_RE.findall(CSS_COMMENT_RE.sub("", " ".join(css))):
        props = {k.strip().lower(): v.strip().lower().replace("!important", "").strip()
                 for k, v in (d.split(":", 1) for d in body.split(";") if ":" in d)}
        for sel in (x.strip() for x in selectors.split(",")):
            ids.update(re.findall(r"#([\w-]+)", sel))
            span_rules |= bool(re.search(r"(?:^|[\s>+~])span(?![\w.#-])", sel))
            for cls in re.findall(r"\.([\w-]+)", sel):
                # «.x» sigue aplicándose a <i class="x">; «span.x» solo si no
                # hace más que poner cursiva o negrita, que <i>/<b> ya dan
                font_only = set(props) <= {"font-style", "font-weight"}
                if sel != f".{cls}" and not (sel == f"span.{cls}" and font_only):
                    typed.add(cls)
                    continue
                style = props.get("font-style")
                weight = props.get("font-weight", "")
                if style in ("italic", "oblique"):
                    italic.add(cls)
                elif style:
                    normal.add(cls)
                if weight in ("bold", "bolder") or weight.isdigit() and int(weight) >= 600:
                    bold.add(cls)
    for text in docs:
        ids.update(unquote(t) for t in re.findall(r'(?:href|src)="[^"]*#([^"]+)"', text))
        # Atributos que nombran ids sin #: borrar esos ids dejaba referencias
        # rotas (aria-labelledby="pg1" de cada marcador de página)
        for refs in IDREF_ATTR_RE.findall(text):
            ids.update(refs.split())
    return BookStyle(frozenset(italic - normal), frozenset(bold), frozenset(typed),
                     frozenset(ids), span_rules, pdf_layout(root))


def visual_signature(soup, style: BookStyle) -> list[tuple]:
    """Cada carácter visible con su formato (cursiva, negrita, link, sup/sub):
    lo que la normalización no puede cambiar."""
    out = []
    for node in soup.find_all(string=True):
        if type(node) is not NavigableString or not node.strip():
            continue
        names, classes = set(), set()
        for p in node.parents:
            if p.name:
                names.add(p.name)
                classes.update(p.get("class", []) if isinstance(p.get("class"), list) else [])
        if names & {"script", "style", "head", "title"}:
            continue
        flags = (bool(names & ITALIC_TAGS or classes & style.italic),
                 bool(names & BOLD_TAGS or classes & style.bold),
                 any(p.name == "a" and p.has_attr("href") for p in node.parents),
                 "sup" in names, "sub" in names)
        out += [(ch, flags) for ch in str(node) if not ch.isspace()]
    return out


def normalize_html(text: str, style: BookStyle):
    """Simplifica el HTML de un capítulo sin cambiar lo que se ve (docstring,
    punto 20). Devuelve el soup normalizado, o el original si la firma visual
    cambió (nunca debería pasar, pero un CSS raro no puede romper el libro)."""
    soup = BeautifulSoup(text, "html.parser")
    before = visual_signature(soup, style)
    body = soup.body or soup
    # 1. ids que nada usa: obligaban a traducir el párrafo por fragmentos.
    #    Un <a> vacío que queda sin id ni href no marca nada: se borra.
    for el in body.find_all(True):
        if el.name in INLINE_TAGS and el.has_attr("id") and el["id"] not in style.targets:
            del el["id"]
            if (el.name == "a" and set(el.attrs) <= {"class"} and is_anchor(el)
                    and el.find(True) is None):
                el.decompose()
    # 2. Cursiva o negrita hecha con una clase (<span class="italic">) → <i>/<b>
    #    con la misma clase: se ve igual y viaja como *x* / **x**.
    for el in body.find_all("span"):
        classes = set(el.get("class", []))
        it, bd = bool(classes & style.italic), bool(classes & style.bold)
        if not (it or bd) or classes & style.typed:
            continue
        tags = ITALIC_TAGS if it else BOLD_TAGS
        nearby = [*el.parents, *el.find_all(True)]
        if any(getattr(t, "name", None) in tags for t in nearby):
            continue  # anidado en otra cursiva: *a *b* c* no es Markdown válido
        el.name = "i" if it else "b"
        if it and bd and not any(getattr(t, "name", None) in BOLD_TAGS for t in nearby):
            inner = soup.new_tag("b")
            for child in list(el.contents):
                inner.append(child.extract())
            el.append(inner)
    # 3. <span> sin atributos: no hace nada (salvo que el CSS tenga reglas "span")
    if not style.span_rules:
        for el in body.find_all("span"):
            if not el.attrs:
                el.unwrap()
    # 4. Cursivas o negritas pegadas con los mismos atributos: <i>a</i><i>b</i>,
    #    o separadas solo por un espacio (<i>New</i> <i>York Times</i>, de un
    #    PDF): en dos trozos el modelo traducía «*Nuevo* *The New York Times*»
    def same_after(el: Tag):
        nxt = el.next_sibling
        space = None
        if type(nxt) is NavigableString and not nxt.strip():
            space, nxt = nxt, nxt.next_sibling
        if isinstance(nxt, Tag) and nxt.name == el.name and nxt.attrs == el.attrs:
            return space, nxt
        return None, None

    for el in body.find_all(list(MD_TAGS)):
        if el.parent is None:
            continue
        space, nxt = same_after(el)
        while nxt is not None:
            if space is not None:
                el.append(space.extract())
            for child in list(nxt.contents):
                el.append(child.extract())
            nxt.decompose()
            space, nxt = same_after(el)
        el.smooth()
    if visual_signature(soup, style) != before:
        soup = BeautifulSoup(text, "html.parser")
    # Esto sí cambia lo que se ve, a propósito: quita restos del PDF
    if style.pdf:
        repair_pdf_pages(soup, style.pdf)
    return soup
