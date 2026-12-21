"""Unidades de traducción: qué texto de cada bloque va al modelo y cómo vuelve al HTML
(docstring, puntos 8, 18, 19, 22 y 23).

Los «puntos» remiten al docstring de epub_translate/__init__.py."""

import collections
import html
import re
from collections import deque

from bs4 import BeautifulSoup, NavigableString, Tag

from .config import QUOTE_CHARS
from .text import (
    BLOCK_TAGS,
    INLINE_TAGS,
    Lookup,
    MD_TAGS,
    PRESERVE_TAGS,
    SKIP_TAGS,
    VISIBLE_EMPTY_TAGS,
    cased_letter,
    has_letters,
    hidden_inline,
    is_skipped,
    math_fragment,
    split_ws,
    starts_lower,
)


# ─── Unidades de traducción ────────────────────────────────────────────────────
#
# Estrategia por bloque (párrafo, título, celda...), de mejor a peor:
#   1. "md":    cursiva/negrita como Markdown (*x*, **x**), que el modelo respeta
#               en general; la salida se vuelve a convertir en las etiquetas
#               originales (md_to_nodes).
#   2. "plain": bloques sin cursiva/negrita: el texto entero. Si el modelo agrega
#               Markdown por su cuenta (p. ej. pone un título en cursiva), también
#               se convierte en etiquetas: nunca quedan asteriscos en el libro.
#   3. "nodes": bloques con links, notas, <br>, imágenes o ids con texto (las
#               anclas vacías u ocultas, como los marcadores de página, se
#               reinsertan), o hechos de partes separadas (separate_parts: título
#               y subtítulo, «Capítulo 1 ⎵ título» en un índice): cada fragmento
#               de texto por separado, para no perder nada.
#
# Por qué el párrafo es la unidad: el modelo traduce mejor con la oración
# completa (traducir fragmento por fragmento separaba sujeto y verbo cuando
# había una cursiva en el medio), y reemplazar el contenido de cada bloque
# conserva tal cual la estructura de párrafos, clases y estilos del original.
#
# Por qué Markdown: probado con el modelo real, las etiquetas tipo <g1>…</g1>
# o <em>…</em> se descartaban casi siempre, mientras que *…* se conservaba en
# la mayoría de los párrafos. El Markdown es solo el formato de ida y vuelta
# con el modelo: md_to_nodes lo convierte siempre en HTML, aunque el modelo
# haya cambiado algún marcador.

def collect_units(soup) -> list:
    """Devuelve unidades a traducir en orden de documento:
    - Tag: un bloque hoja (párrafo, título, celda...): bloque sin sub-bloques
    - NavigableString: texto suelto fuera de un bloque hoja

    Recorrido recursivo único, O(n): cada llamada devuelve si su subárbol
    contiene un bloque, así el padre sabe si es "hoja" sin volver a recorrer
    sus descendientes (hacerlo por cada bloque sería O(n²) en HTML anidado).
    """
    def walk(node, skipped: bool) -> tuple[bool, list]:
        """Devuelve (contiene un bloque, unidades)."""
        has_block, found = False, []
        for child in node.children:
            if isinstance(child, Tag):
                child_block, child_units = walk(
                    child, skipped or child.name in SKIP_TAGS or hidden_inline(child))
                has_block |= child_block or child.name in BLOCK_TAGS
                found.extend(child_units)
            elif type(child) is NavigableString and not skipped and has_letters(child):
                found.append(child)
        if (isinstance(node, Tag) and node.name in BLOCK_TAGS
                and not has_block and not skipped):
            return False, [node] if has_letters(node.get_text()) else []
        return has_block, found

    return walk(soup, False)[1]


def unwrap_target(block: Tag) -> Tag:
    """Si el bloque solo envuelve un elemento inline (<h4><span>17</span></h4>,
    <p><a href>Kapitel</a></p>), traduce el contenido de ese elemento.

    Así un envoltorio que abarca todo el bloque (un link del índice, un span
    de estilo) se conserva intacto y no obliga a usar el modo "nodes"."""
    target = block
    while True:
        sig = [c for c in target.children
               if not (type(c) is NavigableString and not c.strip())]
        if len(sig) == 1 and isinstance(sig[0], Tag) and sig[0].name in INLINE_TAGS:
            target = sig[0]
        else:
            return target


def is_anchor(tag: Tag) -> bool:
    """Elemento sin texto que solo marca una posición: marcador de página
    (<span epub:type="pagebreak" id="page-18"/>), destino de un link (<a id>)...
    No cuenta br/img/wbr, que sí cambian lo que se ve. Un elemento oculto
    (<span hidden>23</span>, el número de una página) tampoco se ve: se
    repone igual, con su texto sin traducir (si no, quedaba «23Aquí…»)."""
    if tag.has_attr("hidden"):
        return True
    return (tag.name not in VISIBLE_EMPTY_TAGS and not tag.get_text().strip()
            and tag.find(VISIBLE_EMPTY_TAGS) is None)


def anchors_in(target: Tag) -> list[tuple[Tag, float]]:
    """Anclas de primer nivel del bloque y su posición relativa (0-1) en el texto."""
    total = sum(len(s) for s in target.find_all(string=True)) or 1
    found, pos = [], 0
    for d in target.descendants:
        if isinstance(d, NavigableString):
            pos += len(d)
        elif is_anchor(d) and not any(is_anchor(p) for p in d.parents
                                      if p is not target and target in p.parents):
            found.append((d, pos / total))
    return found


def insert_at(target: Tag, element: Tag, ratio: float):
    """Inserta `element` en la posición relativa `ratio` del texto de `target`,
    al inicio de la palabra más cercana (nunca en medio de una palabra)."""
    strings = [s for s in target.find_all(string=True) if type(s) is NavigableString]
    total = sum(len(s) for s in strings)
    goal, acc = round(ratio * total), 0
    if goal == 0:  # al inicio del bloque, no dentro de su primer hijo
        target.insert(0, element)
        return
    for s in strings:
        text = str(s)
        if acc + len(text) >= goal:
            k = goal - acc
            if 0 < k < len(text) and not text[k - 1].isspace():
                nxt = re.search(r"\s", text[k:])
                k = k + nxt.end() if nxt else len(text)
            parts = [NavigableString(text[:k]), element, NavigableString(text[k:])]
            s.replace_with(*[x for x in parts if not isinstance(x, NavigableString) or x])
            return
        acc += len(text)
    target.append(element)


# Links y llamadas a notas dentro de un párrafo que se traduce entero: van
# como [texto](n) y después se reponen (docstring, punto 19)
LINK_RE = re.compile(r"\[([^\[\]]*)\]\((\d+)\)")


def link_kind(tag: Tag) -> str | None:
    """"keep" si el elemento se repone tal cual (llamada a nota, número de
    página: sin letras), "text" si es un link cuyo texto se traduce, None si
    obliga a traducir el bloque por fragmentos."""
    if is_anchor(tag):
        return None
    if tag.name in ("a", "sup", "sub", "br") and not has_letters(tag.get_text()):
        return "keep"
    if tag.name == "a" and tag.has_attr("href") and tag.find(True) is None:
        return "text"
    return None


def block_links(target: Tag) -> list[Tag]:
    """Links y llamadas a notas del bloque (los más externos), en orden."""
    found: list[Tag] = []
    seen: set[int] = set()
    for t in target.find_all(True):
        if any(id(p) in seen for p in t.parents):
            continue
        if not link_kind(t):
            continue
        # Un <br> dentro de un <span> con clase haría perder el span (el texto
        # traducido ya no coincide para restore_inline): ese párrafo sigue
        # por fragmentos
        if t.name == "br" and any(p.name not in MD_TAGS for p in t.parents
                                  if p is not target and target in p.parents):
            continue
        found.append(t)
        seen.add(id(t))
    return found


def drop_extra_links(source: str, result: str) -> str:
    """Deja como texto los marcadores [x](n) que el original no tiene: a veces
    el modelo inventa uno en un párrafo sin links (lo induce la instrucción del
    prompt, a veces con una «n» literal en vez del número). Un marcador
    repetido también: vale el primero."""
    wanted = collections.Counter(m.group(2) for m in LINK_RE.finditer(source))

    def keep(m: re.Match) -> str:
        if wanted[m.group(2)]:
            wanted[m.group(2)] -= 1
            return m.group(0)
        return m.group(1)
    # «[título](n)» con una n literal: copia el ejemplo del prompt
    return LINK_RE.sub(keep, re.sub(r"\[([^\[\]]*)\]\(n\)", r"\1", result))


# Superíndices y subíndices con letras (2ⁿ, aᵢ) viajan dentro del texto como
# <sup>x</sup> / <sub>x</sub>, igual que la cursiva como *x*. Por fragmentos,
# en un libro de matemáticas cada trozo entre fórmulas llegaba solo al modelo:
# frases rotas («recuerda eso f posee») y variables traducidas (i → «yo»). Con
# ^{x} el modelo pasaba el párrafo a LaTeX o lo dejaba sin traducir; las
# etiquetas HTML las respeta. Los que no tienen letras (b², llamadas a notas)
# siguen como [x](n) (link_kind).
SCRIPT_TAGS = ("sup", "sub")
SCRIPT_RE = re.compile(r"<(sup|sub)>([^<>]*)</\1>")


def is_script(t: Tag) -> bool:
    """¿<sup>/<sub> que puede ir como <sup>x</sup>? Solo texto, sin id ni < >."""
    text = t.get_text()
    return (t.name in SCRIPT_TAGS and t.find(True) is None and bool(text.strip())
            and not t.has_attr("id") and not re.search(r"[<>]", text))


def same_scripts(source: str, result: str) -> bool:
    """¿La traducción tiene los mismos <sup>x</sup> / <sub>x</sub> que el original?"""
    return sorted(SCRIPT_RE.findall(source)) == sorted(SCRIPT_RE.findall(result))


def same_links(source: str, result: str) -> bool:
    """¿La traducción tiene cada marcador [x](n) del original exactamente una vez?"""
    return (sorted(m.group(2) for m in LINK_RE.finditer(source))
            == sorted(m.group(2) for m in LINK_RE.finditer(result)))


def separate_parts(target: Tag) -> bool:
    """¿El bloque son partes separadas y no una frase? Dos <span> con clase
    seguidos (título y subtítulo: «<span>Thrive Socially…</span> <span
    class="subtitle">Shame-Busting…</span>») o partes con un separador vacío
    entre medio («<span>Chapter 1</span><span class="tsp2a"/>Shame-Buster»).
    Traducidas juntas, el modelo las unía en una frase y el separador volvía
    a caer en cualquier parte («El destructor ⎵ de la vergüenza»); cada una
    se traduce aparte (modo "nodes"). Un marcador de página no es separador,
    ni una parte que sigue en minúscula: la frase continúa."""
    def visible(c) -> bool:
        return not (isinstance(c, Tag) and c.has_attr("hidden")) and bool(c.get_text().strip())

    def spacer(c) -> bool:
        return (isinstance(c, Tag) and c.name == "span" and bool(c.get("class"))
                and not c.get_text().strip() and c.find(True) is None
                and "pagebreak" not in c.get("epub:type", "") + c.get("role", ""))

    parts = [c for c in target.children if not (type(c) is NavigableString and not c.strip())]
    text_at = [i for i, c in enumerate(parts) if visible(c)]
    if len(text_at) < 2:
        return False
    for i, j in zip(text_at, text_at[1:]):
        between = parts[i + 1:j]
        separated = (any(spacer(c) for c in between)
                     and not starts_lower(parts[j].get_text().strip()))
        two_spans = not between and all(isinstance(c, Tag) and c.name == "span"
                                        and bool(c.get("class")) for c in (parts[i], parts[j]))
        if not (separated or two_spans):
            return False
    return True


def block_mode(target: Tag) -> str:
    """Elige la estrategia del bloque: "md", "plain" o "nodes" (ver arriba).

    "nodes" se reserva para lo que no se puede perder (links, notas, anclas
    con texto), porque traduce peor: cada fragmento llega al modelo sin
    contexto. Las anclas vacías (marcadores de página) no cuentan: se sacan
    antes de traducir y se reinsertan después en la posición equivalente. Un
    texto que ya tiene "*" no puede usar Markdown (sería ambiguo). Los links
    simples y las llamadas a notas tampoco cuentan: van como [x](n) en el
    texto (docstring, punto 19)."""
    if separate_parts(target):
        return "nodes"
    anchors = {id(a) for a in target.find_all(True) if is_anchor(a)}
    links = {id(a) for a in block_links(target)}
    skip = anchors | links
    for t in target.find_all(True):
        if id(t) in skip or any(id(p) in skip for p in t.parents):
            continue
        if (t.name not in INLINE_TAGS or t.name in PRESERVE_TAGS and not is_script(t)
                or t.has_attr("id")):
            return "nodes"
    if any(type(c) is not NavigableString for c in target.find_all(string=True)):
        return "nodes"  # comentarios, CDATA...
    scripts = any(is_script(t) for t in target.find_all(True)
                  if not any(id(p) in skip for p in t.parents))
    if scripts and ("*" in target.get_text() or SCRIPT_RE.search(target.get_text())):
        return "nodes"  # el texto ya trae * o <sup>: el marcador sería ambiguo
    if links:
        # Un span con otros elementos adentro no se puede recuperar después de
        # traducir (restore_inline solo repone elementos sin hijos): ese bloque
        # sigue por fragmentos, como antes de los marcadores
        nested = any(t.name not in MD_TAGS and id(t) not in skip and t.find(True)
                     and not any(id(p) in skip for p in t.parents)
                     for t in target.find_all(True))
        # Las letras marcadas de una mnemotecnia («<u>R</u>ichard») también:
        # las conserva el modo por fragmentos (docstring, punto 18)
        text = target.get_text()
        return ("nodes" if nested or format_pieces(target) or any(c in text for c in "*[]")
                else "md")
    # Sin links también: un subrayado o un span que marca letras de una
    # palabra («bu<span class="underline">tt</span>on») no viaja como
    # Markdown y se perdía al traducir el párrafo entero. La cursiva y la
    # negrita sí viajan (*x*), y en fórmulas (<em>x</em><sup>n</sup>) no se
    # quieren fragmentos
    if any(mnemonic_mark(t, target) for t in format_pieces(target)):
        return "nodes"
    if scripts or any(t.name in MD_TAGS for t in target.find_all(True)):
        return "plain" if "*" in target.get_text() else "md"
    return "plain"


def md_elements(target: Tag) -> list[Tag]:
    return [t for t in target.find_all(True)
            if t.name in MD_TAGS and t.get_text().strip() or is_script(t)]


def plain_text(target: Tag) -> str:
    """Texto del bloque sin el de sus anclas (un <span> con solo espacios de
    sangría cuenta como ancla: fill_block lo repone aparte, y su texto salía
    duplicado)."""
    anchors = [a for a, _ in anchors_in(target)]
    return "".join(str(s) for s in target.find_all(string=True)
                   if not any(p in anchors for p in s.parents))


def encode_md(target: Tag) -> str:
    """Texto del bloque con cursiva/negrita como *x* / **x**.

    Los espacios del borde del elemento quedan fuera de los marcadores
    ("* Hotel*" no es Markdown válido y el modelo lo rompería). Los inline
    que no son de MD_TAGS (span, u, ...) se vuelven transparentes: su texto
    se traduce y restore_inline() intenta recuperar el elemento después.
    Los links y llamadas a notas van como [texto](n), numerados desde 1, y los
    superíndices y subíndices como <sup>x</sup> / <sub>x</sub> (SCRIPT_TAGS)."""
    links = {id(t): n for n, t in enumerate(block_links(target), 1)}

    def walk(node) -> str:
        parts = []
        for child in node.children:
            if isinstance(child, Tag) and is_anchor(child):
                continue  # se saca y se repone aparte (fill_block): su texto no va
            if isinstance(child, Tag) and id(child) in links:
                # Un salto de línea va como [↵](n): con el texto vacío el modelo
                # lo descartaba
                text = "↵" if child.name == "br" else child.get_text()
                lead, core, trail = split_ws(re.sub(r"\s+", " ", text))
                parts.append(f"{lead}[{core}]({links[id(child)]}){trail}")
            elif isinstance(child, Tag) and is_script(child):
                parts.append(f"<{child.name}>{child.get_text()}</{child.name}>")
            elif isinstance(child, Tag):
                inner = walk(child)
                if child.name in MD_TAGS and child.get_text().strip():
                    lead, core, trail = split_ws(inner)
                    mark = MD_TAGS[child.name]
                    parts.append(f"{lead}{mark}{core}{mark}{trail}")
                else:
                    parts.append(inner)  # inline transparente (span, u, ...)
            else:
                parts.append(str(child))
        return "".join(parts)
    return walk(target)


MD_RE = re.compile(r"\*\*|\*")
MD_RUN_RE = re.compile(r"\*+")


def parse_md(text: str) -> list | None:
    """Árbol [texto | (marca, hijos)] si los * de `text` están bien cerrados,
    o None si no (un * suelto o cierres cruzados como *a **b* c**)."""
    root: list = []
    stack: list[tuple[str, list]] = [("", root)]
    pos = 0
    for m in MD_RUN_RE.finditer(text):
        if text[pos:m.start()]:
            stack[-1][1].append(text[pos:m.start()])
        pos = m.end()
        # «***» es negrita y cursiva juntas: al cerrar, primero la que se abrió
        # última («***a***» de <b><i>a</i></b>)
        run = len(m.group(0))
        marks = ["**"] * (run // 2) + ["*"] * (run % 2)
        if run % 2 and stack[-1][0] == "*":
            marks = ["*"] + marks[:-1]
        for mark in marks:
            if stack[-1][0] == mark:
                stack[-2][1].append(stack.pop())
            elif any(open_mark == mark for open_mark, _ in stack[1:]):
                return None
            else:
                stack.append((mark, []))
    if text[pos:]:
        stack[-1][1].append(text[pos:])
    return root if len(stack) == 1 else None


def md_to_nodes(text: str, soup, elements: list[Tag]) -> tuple[list, set[int]]:
    """Convierte la salida del modelo (texto con Markdown) en nodos HTML.
    Devuelve (nodos, ids de los elementos de `elements` reutilizados).

    Tolerante a propósito: el modelo a menudo agrega, quita o mueve algún
    marcador (en el libro de prueba, en ~40% de los párrafos con cursiva).
    Exigir que coincidan exactamente con el original hacía descartar todo el
    formato del párrafo, y aceptar el texto tal cual dejaba asteriscos en el
    libro. En cambio:
    - Cada tramo *x* / **x** usa el siguiente elemento original del mismo tipo
      (copiando nombre y atributos, p. ej. <em class="titulo">); si ya no
      quedan, un <em>/<strong> genérico (el modelo puso en cursiva algo que
      el original marcaba de otra forma, como un título entre ›comillas‹).
    - Si los marcadores no están bien cerrados, se eliminan: se pierde ese
      formato, nunca el texto, y no queda ningún asterisco suelto.
    Los elementos originales que no se reutilizaron los puede recuperar
    restore_inline() si su texto aparece literal en la traducción."""
    pools = {mark: deque(e for e in elements if MD_TAGS.get(e.name) == mark)
             for mark in set(MD_TAGS.values())}
    scripts = {name: deque(e for e in elements if e.name == name) for name in SCRIPT_TAGS}
    used: set[int] = set()

    def text_nodes(text: str) -> list:
        """Texto con <sup>x</sup> / <sub>x</sub> → texto y elementos (solo si
        el original los tenía: si no, se deja como está)."""
        if not any(scripts.values()):
            return [NavigableString(text)]
        out, pos = [], 0
        for m in SCRIPT_RE.finditer(text):
            name = m.group(1)
            if text[pos:m.start()]:
                out.append(NavigableString(text[pos:m.start()]))
            if scripts[name]:
                src = scripts[name].popleft()
                used.add(id(src))
                tag = soup.new_tag(name, attrs=dict(src.attrs))
            else:
                tag = soup.new_tag(name)
            tag.string = m.group(2)
            out.append(tag)
            pos = m.end()
        if text[pos:]:
            out.append(NavigableString(text[pos:]))
        return out

    tree = parse_md(text)
    if tree is None:
        return text_nodes(MD_RE.sub("", text)), used

    def plain_text(items) -> str:
        return "".join(it if isinstance(it, str) else plain_text(it[1]) for it in items)

    def build(items) -> list:
        out = []
        for it in items:
            if isinstance(it, str):
                out.extend(text_nodes(it))
                continue
            mark, children = it
            inner = build(children)
            if not plain_text(children).strip():
                out.extend(inner)  # "**" vacío: no crear una etiqueta vacía
                continue
            if pools[mark]:
                src = pools[mark].popleft()
                used.add(id(src))
                tag = soup.new_tag(src.name, attrs=dict(src.attrs))
            else:
                tag = soup.new_tag("em" if mark == "*" else "strong")
            for n in inner:
                tag.append(n)
            out.append(tag)
        return out

    return build(tree), used


def leaf_inline(target: Tag) -> list[Tag]:
    """Elementos inline sin hijos y con texto: los candidatos a restore_inline()."""
    return [t for t in target.find_all(True) if not t.find(True) and t.get_text().strip()]


def inside(node, name: str, stop: Tag) -> bool:
    """¿`node` está dentro de un elemento `name`, sin pasar de `stop`?"""
    for p in node.parents:
        if p is stop:
            return False
        if p.name == name:
            return True
    return False


def restore_inline(target: Tag, originals: list[tuple[str, dict, str]], soup):
    """Re-aplica formato inline perdido cuando su texto aparece literal en la
    traducción (siglas en versalitas, números, nombres propios en cursiva...).

    Funciona porque lo que suele llevar formato tipográfico (siglas, cifras,
    títulos de obras) casi nunca se traduce: si el texto exacto aparece en la
    salida, es seguro volver a envolverlo. Si no aparece, se pierde solo el
    estilo, nunca el texto. No envuelve texto que ya está dentro de un
    elemento del mismo tipo (evita <em><em>x</em></em>)."""
    restored: set[int] = set()
    for name, attrs, text in originals:
        pat = re.compile(r"(?<!\w)" + re.escape(text.strip()) + r"(?!\w)")
        for node in target.find_all(string=True):
            if type(node) is not NavigableString or id(node.parent) in restored:
                continue
            if inside(node, name, target):
                continue
            m = pat.search(str(node))
            if not m:
                continue
            new = soup.new_tag(name, attrs=attrs)
            new.string = m.group(0)
            parts = [NavigableString(str(node)[:m.start()]), new,
                     NavigableString(str(node)[m.end():])]
            node.replace_with(*[x for x in parts if not isinstance(x, NavigableString) or x])
            restored.add(id(new))
            break


def fill_block(target: Tag, text: str, soup, source_has_stars: bool):
    """Reemplaza el contenido de `target` por la traducción `text`.

    Si el original no tenía asteriscos, los de la salida son Markdown (nuestro
    o agregado por el modelo) y se convierten en etiquetas; si los tenía (p. ej.
    marcas de notas al pie), se dejan como texto."""
    links = block_links(target)
    in_link = {id(t) for a in links for t in [a, *a.find_all(True)]}
    elements = [t for t in md_elements(target) if id(t) not in in_link]
    originals = [t for t in leaf_inline(target) if id(t) not in in_link]
    anchors = anchors_in(target)
    for anchor, _ in anchors:
        anchor.extract()
    for link in links:
        link.extract()
    if source_has_stars:
        nodes, used = [NavigableString(text)], set()
    else:
        # Una cursiva dentro del texto de un link partiría su marcador
        text = LINK_RE.sub(lambda m: f"[{MD_RE.sub('', m.group(1))}]({m.group(2)})", text)
        nodes, used = md_to_nodes(text, soup, elements)
    target.clear()
    for n in nodes:
        target.append(n)
    put_links(target, links)
    restore_inline(target, [(t.name, dict(t.attrs), t.get_text())
                            for t in originals if id(t) not in used], soup)
    # Marcadores de página y anclas: en la misma posición relativa del texto.
    # Sin esto, un párrafo con un marcador de página en medio se traducía por
    # fragmentos: oraciones partidas y palabras pegadas (en un libro hecho
    # desde PDF, 23% de los párrafos tenían uno).
    for anchor, ratio in anchors:
        insert_at(target, anchor, ratio)


def put_links(target: Tag, links: list[Tag]):
    """Reemplaza cada marcador [x](n) por el link n: con el texto traducido x,
    o tal cual si es una llamada a nota o un número (link_kind "keep")."""
    if not links:
        return
    for node in [s for s in target.find_all(string=True) if type(s) is NavigableString]:
        text = str(node)
        parts, pos = [], 0
        for m in LINK_RE.finditer(text):
            n = int(m.group(2))
            if not 1 <= n <= len(links):
                continue
            link = links[n - 1]
            if link_kind(link) == "text":
                link.string = m.group(1)
            parts += [NavigableString(text[pos:m.start()]), link]
            # Un salto de línea con texto en vez del ↵ («pero [dispersos](1)»):
            # el modelo puso ahí la palabra que sigue, y no se pierde
            if link.name == "br" and m.group(1).strip() not in ("", "↵"):
                parts.append(NavigableString(m.group(1)))
            pos = m.end()
        if parts:
            parts.append(NavigableString(text[pos:]))
            node.replace_with(*[x for x in parts if not isinstance(x, NavigableString) or x])


def keep_edge_punctuation(source: str, result: str) -> str:
    """Repone la puntuación de los bordes de un fragmento si el modelo la quitó.

    Al traducir un fragmento suelto (modo "nodes"), el modelo tiende a omitir
    la puntuación inicial: ", such as the family" → "como la familia". Sin la
    coma ni el espacio, la palabra anterior (p. ej. una cursiva) quedaba pegada
    ("ministerialescomo"). También repone comas, dos puntos o signos de
    apertura al final, que unen el fragmento con el siguiente.

    Una comilla cuenta como presente aunque el modelo la haya cambiado por la
    del idioma destino («»Quiero» salía de reponer » delante de «Quiero)."""
    lead = re.match(r"[,.;:!?)\]»”’]+\s*", source)
    if lead and not result.startswith(lead.group(0).rstrip()[0]) and not (
            lead.group(0)[0] in QUOTE_CHARS and result[:1] in QUOTE_CHARS):
        result = lead.group(0) + result.lstrip()
    trail = re.search(r"\s*[,;:(\[«“‘]$", source)
    if trail and not result.endswith(trail.group(0).strip()) and not (
            trail.group(0).strip() in QUOTE_CHARS and result.rstrip()[-1:] in QUOTE_CHARS):
        result = result.rstrip() + trail.group(0)
    return result


CUT_START_RE = re.compile(r"^\s*(?:\.\.\.|…)\s*")
CUT_END_RE = re.compile(r"\s*(?:\.\.\.|…)(?=[?!»”’\"')\]]*\s*$)")


def drop_cut_marks(source: str, result: str) -> str:
    """Quita los puntos suspensivos que el modelo agrega en el borde de un
    fragmento para marcar que la oración sigue en otro («una especie de *cosa*
    ...que poseen», «(véase mito 7); ...o dicen»). Solo si el original no los
    tiene en ese borde."""
    if not CUT_START_RE.match(source):
        result = CUT_START_RE.sub("", result, count=1)
    if not CUT_END_RE.search(source):
        result = CUT_END_RE.sub("", result, count=1)
    return result


def spanish_quotes(unit):
    """Comillas españolas en una unidad ya traducida: « » para las citas y “ ”
    para una cita dentro de otra.

    Hacía falta porque el modelo mezcla estilos (»«Quiero ir», dijo ella«) y
    porque en alemán »así« abre con el signo que en español cierra. Por eso no
    se mira qué signo es, sino dónde está: pegado a la palabra siguiente abre,
    pegado a la anterior cierra. Solo se tocan » y «; las demás comillas
    quedan como están."""
    nodes = [unit] if isinstance(unit, NavigableString) else [
        n for n in unit.descendants if type(n) is NavigableString]
    texts = [str(n) for n in nodes]
    full = "".join(texts)
    if "»" not in full and "«" not in full:
        return
    chars, depth = list(full), 0
    for i, ch in enumerate(full):
        if ch not in "»«":
            continue
        prev = full[i - 1] if i else " "
        nxt = full[i + 1] if i + 1 < len(full) else " "
        if prev in "»«":  # dos seguidas: decide lo que viene después
            opening = nxt.isalnum() or nxt in "¿¡*"
        elif prev.isspace() or prev in "([—–-/“‘" or not prev.isalnum() and nxt.isalnum():
            opening = True
        elif nxt.isspace() or nxt in ".,;:!?)]—–-»«”’…":
            opening = False
        else:
            opening = depth == 0
        if opening:
            chars[i] = "«" if depth % 2 == 0 else "“"
            depth += 1
        else:
            depth = max(0, depth - 1)
            chars[i] = "»" if depth % 2 == 0 else "”"
    pos = 0
    for node, text in zip(nodes, texts):
        new = "".join(chars[pos:pos + len(text)])
        pos += len(text)
        if new != text:
            node.replace_with(NavigableString(new))


def translate_string(node: NavigableString, lookup: Lookup, soup=None) -> bool:
    # Solo el núcleo va al modelo (que recorta espacios); los espacios del borde
    # se reponen, así no se pegan palabras con la etiqueta vecina.
    lead, core, trail = split_ws(str(node))
    result = lookup_core(core, lookup)
    if result is None:
        return False
    result = drop_extra_links(core, drop_cut_marks(core, result))
    text = lead + keep_edge_punctuation(core, result) + trail
    if "*" in str(node) or not MD_RE.search(result):
        node.replace_with(NavigableString(text))
    elif soup is None or any(p.name in MD_TAGS for p in node.parents if p.name):
        # Ya está dentro de una cursiva/negrita: el Markdown del modelo sobra
        node.replace_with(NavigableString(MD_RE.sub("", text)))
    else:
        node.replace_with(*md_to_nodes(text, soup, [])[0])
    return True


DROP_CAP_CLASS = re.compile(r"drop|initial|lettrine|versal|capitul", re.IGNORECASE)


def lookup_core(core: str, lookup: Lookup) -> str | None:
    """Traducción de un texto, salvo que sea una mayúscula sola (letras del
    índice, la «B» de «B₁», el «I» de un número romano): queda igual. El modelo
    no puede traducirla y respondía con una explicación (docstring, punto 18).
    Vale para cualquier alfabeto con mayúsculas. Una minúscula sola puede ser
    una palabra («a», «и», «w») y un carácter chino o árabe suelto también:
    esos van al modelo, y si no logra traducirlos quedan igual
    (cased_fragment)."""
    return core if len(core) == 1 and core.isupper() else lookup(core)


def take_drop_cap(target: Tag) -> Tag | None:
    """Saca la letra capital del comienzo del bloque y la une al resto de su
    palabra (docstring, punto 18). Devuelve el elemento de la capital, o None.

    Capital = elemento inline con una sola letra mayúscula (y, si acaso, el
    signo que la abre: “W), sin texto antes en el bloque y pegado (sin espacio)
    al texto siguiente: <span class="dropcap">W</span>hat.
    Seguida de un espacio («A number…») solo cuenta si su clase lo dice
    (dropcap, initial...): sin eso podría ser un rótulo (<b>A</b> Primera
    opción). No cuentan las letras sueltas en medio del párrafo (acrósticos),
    las minúsculas ni las marcas de nota (<sup>a</sup>Department)."""
    strings = [s for s in target.find_all(string=True)
               if type(s) is NavigableString and s.strip() and not is_skipped(s)]
    if len(strings) < 2 or not re.fullmatch(r"\s*[^\w\s]{0,2}[^\W\d_]", strings[0]):
        return None
    first = strings[0]
    letter = first.strip()
    # Texto que sigue a la capital: puede ser solo espacio (un salto de línea
    # entre la capital y el elemento con el resto de la palabra)
    after = first.find_next(string=True)
    if (not letter[-1].isupper() or first.parent is target
            or type(after) is not NavigableString or is_skipped(after)):
        return None
    cap = first.parent
    while cap.parent is not target and cap.parent.get_text().strip() == letter:
        cap = cap.parent
    # Dentro de la capital puede haber un ancla vacía (marcador de página)
    chain = [t for t in [cap, *cap.find_all(True)] if t is cap or not is_anchor(t)]
    if any(t.name not in INLINE_TAGS or t.name in PRESERVE_TAGS for t in chain):
        return None
    if not after[:1].isalpha():
        classes = " ".join(c for t in chain for c in t.get("class", []))
        if not (after[:1].isspace() and DROP_CAP_CLASS.search(classes)):
            return None
    cap.extract()
    after.replace_with(NavigableString(letter + after))
    return cap


def put_drop_cap(target: Tag, cap: Tag):
    """Devuelve la capital a un bloque sin traducir (o traducido solo en
    parte), con el primer carácter del texto y los signos de apertura que lo
    preceden. Si el bloque no se tradujo, queda exactamente como el original."""
    for s in target.find_all(string=True):
        if type(s) is not NavigableString or is_skipped(s):
            continue
        m = re.match(r"(\s*)([^\w\s]*\w)", s)
        if not m:
            continue
        inner = next(x for x in cap.find_all(string=True) if x.strip())
        inner.replace_with(NavigableString(m.group(2)))
        parts = [NavigableString(m.group(1)), cap, NavigableString(s[m.end():])]
        s.replace_with(*[x for x in parts if not isinstance(x, NavigableString) or x])
        return


def adjacent_string(node: NavigableString, target: Tag, forward: bool):
    """Texto pegado a `node` dentro de `target` (el siguiente o el anterior), o
    None si no hay o si los separa un elemento visible (<br>, <img>)."""
    elements = node.next_elements if forward else node.previous_elements
    for el in elements:
        if el is target or target not in el.parents:
            return None
        if isinstance(el, Tag):
            if el.name in VISIBLE_EMPTY_TAGS and el.name != "wbr":
                return None
            continue
        if type(el) is NavigableString and str(el):
            return el
    return None


def glued(node: NavigableString, target: Tag, forward: bool):
    """El texto vecino si está pegado a `node` por una letra de cada lado
    («station» + «ER»), o None."""
    other = adjacent_string(node, target, forward)
    if other is None:
        return None
    mine, theirs = (str(node)[-1:], str(other)[:1]) if forward else (str(node)[:1], str(other)[-1:])
    return other if cased_letter(mine) and cased_letter(theirs) else None


def format_pieces(target: Tag) -> list[Tag]:
    """Elementos de formato (cursiva, subrayado, span) que marcan un trozo de
    una palabra: sin espacios y pegados por una letra al texto vecino. Solo en
    alfabetos con mayúsculas, donde los espacios separan las palabras: en
    chino o japonés todo está «pegado»."""
    found = []
    for tag in target.find_all(True):
        if (tag.name not in INLINE_TAGS or tag.name in PRESERVE_TAGS
                or tag.has_attr("id") or tag.find(True) is not None):
            continue
        text = tag.get_text()
        strings = list(tag.find_all(string=True))
        if (not strings or not text.strip() or any(c.isspace() for c in text)
                or not all(cased_letter(c) for c in text if c.isalpha())):
            continue
        if glued(strings[0], target, False) or glued(strings[-1], target, True):
            found.append(tag)
    return found


def mnemonic_mark(tag: Tag, target: Tag) -> bool:
    """¿Letras marcadas de una mnemotecnia en un bloque sin links? Un trozo
    corto con formato que no viaja como Markdown (subrayado, span): «bu<u>tt</u>on»,
    «<u>H</u>ealthy». Varias mayúsculas cuentan solo al final de una palabra
    que empieza en minúscula («lett<u>ER</u>»): si no, son una sigla en
    versalitas («<span class="versal">LKW</span>s», «West<span
    class="versal">LB</span>») o versalitas de un título («J<small>OHN</small>»),
    que se traducen con el párrafo entero."""
    text = tag.get_text()
    if tag.name in MD_TAGS or sum(c.isalpha() for c in text) > WORD_PIECE_MAX_LETTERS:
        return False
    if sum(c.isupper() for c in text) < 2:
        return True
    prev = glued(tag.find_all(string=True)[0], target, False)
    word = str(prev).split()[-1] if prev is not None and str(prev).split() else ""
    return word[:1].islower()


# Trozo de palabra con formato (docstring, punto 18): hasta este largo se
# conserva (letras subrayadas de una mnemotecnia: «ER», «aw», «ain»); más
# largo, se quita el formato y se traduce la palabra entera (una compuesta:
# «Straßen<em>schlucht</em>»)
WORD_PIECE_MAX_LETTERS = 3


def join_split_words(target: Tag):
    """Quita el formato que parte una palabra en un bloque por fragmentos si
    el trozo es largo: «Straßen<em>schlucht</em>» → «Straßenschlucht».
    Traducidos aparte daban «calle?desfiladero»; enteros, el modelo traduce la
    palabra. Nunca toca links ni notas (no son formato)."""
    for tag in format_pieces(target):
        if sum(c.isalpha() for c in tag.get_text()) > WORD_PIECE_MAX_LETTERS:
            tag.unwrap()
    target.smooth()


def mnemonic_pieces(target: Tag) -> dict[int, tuple[str, str]]:
    """Partes que se dejan como en el original en un bloque por fragmentos:
    los trozos cortos con formato y las partes de palabra pegadas a ellos
    («station<u>ER</u>y», «d<u>aw</u>n»). Son letras marcadas de una
    mnemotecnia: traducidas aparte no significan nada («estaciónERy», «d¡Ay!n»)
    y el modelo a veces las descartaba («V<u>ain</u>» → «VEl Salmo»).
    Devuelve {id(texto): (comienzo, final)} a conservar; ("*", "") = entero."""
    keep: dict[int, list[str]] = {}

    def mark(node: NavigableString, edge: int):
        """edge 0: conservar la primera palabra; 1: la última."""
        text = str(node)
        if not any(c.isspace() for c in text.strip()):
            keep[id(node)] = ["*", ""]
            return
        word = (re.match(r"\s*\S+", text) if edge == 0 else re.search(r"\S+\s*$", text)).group(0)
        entry = keep.setdefault(id(node), ["", ""])
        if entry[0] != "*":
            entry[edge] = word

    for tag in format_pieces(target):
        strings = list(tag.find_all(string=True))
        for x in strings:
            keep[id(x)] = ["*", ""]
        prev = glued(strings[0], target, False)
        if prev is not None:
            mark(prev, 1)
        nxt = glued(strings[-1], target, True)
        if nxt is not None:
            mark(nxt, 0)
    return {k: tuple(v) for k, v in keep.items()}


def translate_block(block: Tag, lookup: Lookup, soup) -> bool:
    """Aplica la traducción a un bloque. `lookup(texto)` devuelve la traducción
    o None si todavía no existe (en ese caso el bloque queda sin cambios).
    Devuelve True si el bloque quedó completamente traducido."""
    target = unwrap_target(block)
    cap = take_drop_cap(target)
    if block_mode(target) == "nodes":
        join_split_words(target)
    mode = block_mode(target)
    if mode in ("md", "plain"):
        source = encode_md(target) if mode == "md" else plain_text(target)
        lead, core, trail = split_ws(source)
        result = lookup_core(core, lookup)
        ok = result is not None
        if ok:
            result = drop_extra_links(core, result)
        if ok and not (same_links(core, result) and same_scripts(core, result)):
            # El modelo perdió o repitió un link, un superíndice o un
            # subíndice: se traduce por fragmentos (la ronda siguiente pide los
            # que falten), para no perderlo
            join_split_words(target)
            mode = "nodes"
        elif ok:
            fill_block(target, lead + result + trail, soup,
                       source_has_stars="*" in target.get_text())
    if mode == "nodes":
        ok = True
        # Las partes a conservar se deciden antes de traducir: después el
        # texto vecino ya cambió
        keep = mnemonic_pieces(target)
        fragments = [s for s in target.find_all(string=True)
                     if type(s) is NavigableString and has_letters(s) and not is_skipped(s)
                     and not math_fragment(s)]
        for s in fragments:
            lead, trail = keep.get(id(s), ("", ""))
            if lead == "*":
                continue
            if lead or trail:
                text = str(s)
                middle = NavigableString(text[len(lead):len(text) - len(trail)])
                if not has_letters(middle):
                    continue
                s.replace_with(*[x for x in (NavigableString(lead), middle,
                                             NavigableString(trail)) if x])
                s = middle
            ok &= translate_string(s, lookup, soup)
    # La traducción va sin la capital: su letra grande flotando a la izquierda
    # se veía mal en los lectores (docstring, punto 18). Sin traducción, el
    # bloque vuelve a quedar como el original, con su capital.
    if cap is not None and not ok:
        put_drop_cap(target, cap)
    return ok


def translate_units(soup, units: list, lookup: Lookup, quotes: str | None) -> int:
    """Traduce las unidades; devuelve cuántas quedaron sin traducción. Pide
    todas aunque falte alguna: al planificar, el lookup anota cada una."""
    incomplete = 0
    for u in units:
        ok = (translate_block(u, lookup, soup) if isinstance(u, Tag)
              else translate_string(u, lookup, soup))
        incomplete += not ok
        if ok and quotes == "es":
            spanish_quotes(u)
    return incomplete


FILE_NAME_RE = re.compile(r"\S+\.\w{2,4}")


def describes(text: str) -> bool:
    """¿Un alt que describe la imagen con palabras? No lo son un nombre de
    archivo («cover_small.tif»), una palabra genérica («Figure», «PNG») ni una
    fórmula («∠EAF = 90◦ − ∠BAE», «sin(α/2) = sin(β)»): tiene un signo igual,
    y sus siglas y funciones repetidas no cuentan como palabras distintas. En
    un alfabeto sin mayúsculas, una palabra de 4+ letras ya es una frase."""
    if FILE_NAME_RE.fullmatch(text) or "=" in text:
        return False
    words = set(re.findall(r"[^\W\d_]{3,}", text))
    cased = [w for w in words if w.lower() != w.upper()]
    return (sum(not w.isupper() for w in cased) >= 2
            or any(len(w) >= 4 for w in words if w.lower() == w.upper()))


def alt_translation(alt: str, lookup: Lookup) -> str | None:
    """Traducción del texto alternativo de una imagen (lo leen los lectores de
    pantalla y se ve si la imagen no carga), o None si no se traduce."""
    lead, core, trail = split_ws(alt)
    if not describes(core):
        return None
    result = lookup_core(core, lookup)
    if not result:
        return None
    if "*" not in core:
        result = MD_RE.sub("", result)
    return lead + drop_cut_marks(core, result) + trail


def translate_alt(tag: Tag, lookup: Lookup):
    result = alt_translation(tag["alt"], lookup)
    if result is not None:
        tag["alt"] = result


ALT_ATTR_RE = re.compile(r"""(\salt=)(["'])(.*?)\2""", re.DOTALL)


def translate_alts_raw(text: str, lookup: Lookup) -> str:
    """Traduce los alt en el HTML sin parsearlo, para los archivos sin texto
    (portadas) que build_epub.py copia tal cual: re-serializarlos podía
    romper un SVG."""
    def replace(m: re.Match) -> str:
        result = alt_translation(html.unescape(m.group(3)), lookup)
        return (m.group(0) if result is None
                else m.group(1) + m.group(2) + html.escape(result) + m.group(2))
    return ALT_ATTR_RE.sub(replace, text)


def translate_fragment(fragment: str, lookup: Lookup, quotes: str | None = None) -> str | None:
    """HTML suelto que no está en los archivos del libro: la descripción del
    OPF (<dc:description>), que suele traer su HTML escapado. Devuelve el HTML
    traducido, o None si falta alguna traducción."""
    soup = BeautifulSoup(fragment, "html.parser")
    if translate_units(soup, collect_units(soup), lookup, quotes):
        return None
    return str(soup)
