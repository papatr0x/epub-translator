"""Tests unitarios: fragmentos HTML y funciones sueltas, sin modelo ni libros.

Correr con:  .venv/bin/python -m unittest discover tests
Un traductor falso (un diccionario) hace de modelo: lo que importa es qué
texto se le pide y cómo vuelve la respuesta al HTML.
"""

import json
import sys
import re
import tempfile
import unittest
from pathlib import Path

from bs4 import BeautifulSoup

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from epub_translate.cache import TranslationCache  # noqa: E402
from epub_translate.epub import extract_epub, fingerprint_file  # noqa: E402
from epub_translate.names import enforce_names, glossary_names  # noqa: E402
from epub_translate.notes import Note, notes_block, parse_notes  # noqa: E402
from epub_translate.quality import parse_verdict, review_quality, suspect  # noqa: E402
from epub_translate.review import agreement_only, gender_suspect  # noqa: E402
from epub_translate.text import output_problem, split_ws, unwrap_math  # noqa: E402
from epub_translate.units import (  # noqa: E402
    collect_units,
    describes,
    drop_extra_links,
    keep_edge_punctuation,
    translate_alt,
    translate_alts_raw,
    translate_fragment,
    translate_units,
)


def render(html: str, translate=lambda t: t, quotes=None):
    """Traduce un fragmento HTML. Devuelve (HTML, textos pedidos, incompletos)."""
    soup = BeautifulSoup(html, "html.parser")
    asked = []

    def lookup(text):
        asked.append(text)
        return translate(text)

    incomplete = translate_units(soup, collect_units(soup), lookup, quotes)
    return str(soup), asked, incomplete


def words(mapping: dict[str, str]):
    """Traductor falso: reemplaza palabras y frases, deja el marcado intacto."""
    def translate(text):
        for src, tgt in mapping.items():
            text = text.replace(src, tgt)
        return text
    return translate


class BlockModes(unittest.TestCase):
    """Qué texto recibe el modelo por cada bloque y cómo vuelve (punto 2 del README)."""

    def test_emphasis_travels_as_markdown(self):
        out, asked, _ = render("<p>Hello <i>world</i> and <b>more</b>.</p>",
                               words({"Hello": "Hola", "world": "mundo", "and": "y",
                                      "more": "más"}))
        self.assertEqual(asked, ["Hello *world* and **more**."])
        self.assertEqual(out, "<p>Hola <i>mundo</i> y <b>más</b>.</p>")

    def test_links_travel_as_numbered_markers(self):
        out, asked, _ = render('<p>See <a href="x.html#n1">the note</a> here.</p>',
                               words({"See": "Mira", "the note": "la nota", "here": "aquí"}))
        self.assertEqual(asked, ["See [the note](1) here."])
        self.assertEqual(out, '<p>Mira <a href="x.html#n1">la nota</a> aquí.</p>')

    def test_footnote_call_keeps_its_id(self):
        out, asked, _ = render('<p>Text<sup><a href="#f1" id="r1">1</a></sup> end.</p>',
                               words({"Text": "Texto", "end": "fin"}))
        self.assertEqual(asked, ["Text[1](1) end."])
        self.assertEqual(out, '<p>Texto<sup><a href="#f1" id="r1">1</a></sup> fin.</p>')

    def test_digit_superscript_is_a_marker(self):
        _, asked, _ = render("<p>Price is 2<sup>3</sup> dollars.</p>")
        self.assertEqual(asked, ["Price is 2[3](1) dollars."])

    def test_letter_scripts_travel_as_tags(self):
        out, asked, _ = render("<p>Let x<sup>n</sup> be.</p>",
                               words({"Let": "Sea", "be.": "así."}))
        self.assertEqual(asked, ["Let x<sup>n</sup> be."])
        self.assertEqual(out, "<p>Sea x<sup>n</sup> así.</p>")

    def test_line_break_travels_as_marker(self):
        out, asked, _ = render("<p>Line one<br/>line two</p>",
                               words({"Line one": "Línea uno", "line two": "línea dos"}))
        self.assertEqual(asked, ["Line one[↵](1)line two"])
        self.assertEqual(out, "<p>Línea uno<br/>línea dos</p>")

    def test_empty_anchor_is_kept(self):
        out, asked, _ = render('<p><span id="page5"></span>Page text here.</p>',
                               words({"Page text here.": "Texto de la página."}))
        self.assertEqual(asked, ["Page text here."])
        self.assertEqual(out, '<p><span id="page5"></span>Texto de la página.</p>')

    def test_loose_text_between_blocks_is_a_unit(self):
        _, asked, _ = render("<div><p>One</p>loose text<p>Two</p></div>")
        self.assertEqual(asked, ["One", "loose text", "Two"])

    def test_hidden_inline_is_not_translated(self):
        out, asked, _ = render("<p>A <span hidden=''>i</span> b</p>", str.upper)
        self.assertNotIn("i", "".join(asked))
        self.assertIn('<span hidden="">i</span>', out)

    def test_single_capital_is_not_sent(self):
        out, asked, incomplete = render("<p>I</p>")
        self.assertEqual((asked, out, incomplete), ([], "<p>I</p>", 0))

    def test_drop_cap_is_joined_and_dropped(self):
        out, asked, _ = render('<p><span class="dropcap">W</span>hat a day.</p>',
                               words({"What a day.": "Qué día."}))
        self.assertEqual(asked, ["What a day."])
        self.assertEqual(out, "<p>Qué día.</p>")

    def test_missing_translation_counts_as_incomplete(self):
        out, _, incomplete = render("<p>Hello</p>", lambda t: None)
        self.assertEqual((out, incomplete), ("<p>Hello</p>", 1))


class Fallbacks(unittest.TestCase):
    """Lo que pasa cuando el modelo no respeta el marcado."""

    def test_lost_link_falls_back_to_fragments(self):
        def translate(t):
            return "Mira la nota aquí." if "[" in t else {
                "See": "Mira", "the note": "la nota", "here.": "aquí."}.get(t.strip(), t)
        out, asked, _ = render('<p>See <a href="x.html">the note</a> here.</p>', translate)
        self.assertEqual(asked, ["See [the note](1) here.", "See", "the note", "here."])
        self.assertEqual(out, '<p>Mira <a href="x.html">la nota</a> aquí.</p>')

    def test_repeated_script_falls_back_to_fragments(self):
        def translate(t):
            return "Sea x<sup>n</sup><sup>n</sup>." if "<" in t else t
        out, asked, _ = render("<p>Let x<sup>n</sup> be.</p>", translate)
        self.assertEqual(asked[1:], ["Let x", "be."])
        self.assertEqual(out.count("<sup>"), 1)

    def test_added_markdown_becomes_tags_never_asterisks(self):
        out, _, _ = render("<h1>Title</h1>", lambda t: "*Título*")
        self.assertEqual(out, "<h1><em>Título</em></h1>")

    def test_lost_emphasis_keeps_the_text(self):
        out, _, _ = render("<p>Hello <i>world</i>.</p>", lambda t: "Hola mundo.")
        self.assertEqual(out, "<p>Hola mundo.</p>")


class OutputProblem(unittest.TestCase):
    def test_good_translation(self):
        self.assertIsNone(output_problem("Hello world.", "Hola mundo."))

    def test_empty(self):
        self.assertEqual(output_problem("Hello", ""), "salida vacía")

    def test_repetition_loop(self):
        self.assertEqual(output_problem("Go on.", "sigue " * 9), "bucle de repetición")

    def test_explanation_instead_of_translation(self):
        self.assertEqual(output_problem(
            "th", "Please provide the text you would like me to translate."),
            "salida demasiado larga")

    def test_latex_not_in_source(self):
        self.assertEqual(output_problem("x mod p", "x \\pmod p"), "fórmulas en LaTeX")
        self.assertIsNone(output_problem("It costs $5.", "Cuesta $5."))

    def test_unwrap_simple_math(self):
        self.assertEqual(unwrap_math("functions f", "funciones $f$"), "funciones f")
        self.assertEqual(unwrap_math("costs $5 or $6", "$5 o $6"), "$5 o $6")
        self.assertEqual(unwrap_math("a =⇒ b", "a $\\implies$ b"), "a ⟹ b")
        self.assertEqual(unwrap_math("x<sub>t</sub> ∼ p", "$x_{t} \\sim p(x_{t-1})$"),
                         "x<sub>t</sub> ∼ p(x<sub>t-1</sub>)")  # como el original
        self.assertEqual(unwrap_math("x_t", "$x_{t-1}$"), "xₜ₋₁")
        self.assertEqual(unwrap_math("v", "$\\hat{\\omega}$, $\\bar{\\mu}$, $b^{\\prime}$"), "ω̂, μ̄, b′")
        self.assertEqual(unwrap_math("Chi-2 test", "prueba de $\\chi^{2}$"), "prueba de χ²")
        self.assertEqual(unwrap_math("mod p", "$a \\pmod p$"), "$a \\pmod p$")  # queda: se rechaza


class TextHelpers(unittest.TestCase):
    def test_split_ws(self):
        self.assertEqual(split_ws("  a b \n"), ("  ", "a b", " \n"))
        self.assertEqual(split_ws("   "), ("   ", "", ""))

    def test_drop_extra_links(self):
        self.assertEqual(drop_extra_links("plain", "un [título](n) y [x](3)"),
                         "un título y x")
        self.assertEqual(drop_extra_links("[a](1)", "[a](1) [a](1)"), "[a](1) a")

    def test_keep_edge_punctuation(self):
        self.assertEqual(keep_edge_punctuation(", such as the family", "como la familia"),
                         ", como la familia")
        self.assertEqual(keep_edge_punctuation("and then:", "y luego"), "y luego:")


class AltAndDescription(unittest.TestCase):
    def test_describes(self):
        for text in ("Map 1. The Austrian Republic, 2006", "Карта Австрии", "这是一张地图"):
            self.assertTrue(describes(text), text)
        for text in ("Figure", "PNG", "cover_small.tif", "Figure 3",
                     "x = 2n + 7", "sin(α/2) |OD| = |OA| sin(γ + β/2)"):
            self.assertFalse(describes(text), text)

    def test_alt_in_parsed_page(self):
        soup = BeautifulSoup('<p>Text</p><img alt="Map of the city"/><img alt="PNG"/>',
                             "html.parser")
        for tag in soup.find_all(alt=True):
            translate_alt(tag, lambda t: "*Mapa* de la ciudad")
        self.assertEqual([t["alt"] for t in soup.find_all("img")],
                         ["Mapa de la ciudad", "PNG"])

    def test_alts_raw_keeps_the_rest_byte_for_byte(self):
        raw = '<svg viewBox="0 0 1 1"/>\r\n<img alt="Map of the river &amp; city"/>\r\n'
        out = translate_alts_raw(raw, lambda t: 'Mapa "del" río & ciudad')
        self.assertEqual(out, '<svg viewBox="0 0 1 1"/>\r\n'
                              '<img alt="Mapa &quot;del&quot; río &amp; ciudad"/>\r\n')

    def test_fragment(self):
        self.assertEqual(translate_fragment("<P><B>Bold</B> text</P>", str.upper),
                         "<p><b>BOLD</b> TEXT</p>")
        self.assertIsNone(translate_fragment("<p>One</p><p>Two</p>",
                                               lambda t: None if t == "Two" else t))


class Cache(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "cache.jsonl"

    def tearDown(self):
        self.dir.cleanup()

    def open(self, **kw):
        return TranslationCache(self.path, "en", "es", model=kw.pop("model", "m/x"), **kw)

    def test_last_entry_wins_and_flags_follow_it(self):
        c = self.open()
        c.put("Hello", "Hello", failed=True)
        c.put("Hello", "Hola", checked=True)
        c.close()
        c = self.open(read_only=True)
        self.assertEqual(c.get("Hello"), "Hola")
        self.assertFalse(c.is_failed("Hello"))
        self.assertTrue(c.is_checked("Hello"))

    def test_truncated_line_is_ignored_and_closed(self):
        c = self.open()
        c.put("a", "b")
        c.close()
        with self.path.open("a", encoding="utf-8") as f:
            f.write('{"k": "trunc')
        c = self.open()
        c.put("c", "d")
        c.close()
        lines = self.path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(json.loads(lines[-1])["t"], "d")
        self.assertEqual(self.open(read_only=True).get("a"), "b")

    def test_notes_are_part_of_the_key(self):
        note = Note(re.compile("Vienna", re.IGNORECASE), "Write Viena.", "x:1")
        plain = self.open()
        plain.put("Vienna is big.", "Vienna es grande.")
        plain.put("Rome is big.", "Roma es grande.")
        plain.close()
        noted = self.open(read_only=True, notes=[note])
        self.assertIsNone(noted.get("Vienna is big."))  # la nota pide retraducir
        self.assertEqual(noted.get("Rome is big."), "Roma es grande.")  # no aplica

    def test_model_is_part_of_the_key(self):
        c = self.open()
        c.put("Hello", "Hola")
        c.close()
        self.assertIsNone(self.open(read_only=True, model="other/model").get("Hello"))


class Notes(unittest.TestCase):
    def test_parse_and_select(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "n.md"
            p.write_text("Intro ignored\n## \\bknips\n<!-- stats\nmore -->\nUse «chasquear».\n"
                         "## Vienna\nWrite Viena.\n", encoding="utf-8")
            notes = parse_notes(p)
        self.assertEqual([(n.text, n.origin) for n in notes],
                         [("Use «chasquear».", "n.md:2"), ("Write Viena.", "n.md:6")])
        block = notes_block(notes, "In VIENNA", "es")
        self.assertIn("- Write Viena.", block)
        self.assertNotIn("chasquear", block)
        self.assertEqual(notes_block(notes, "Nothing here", "es"), "")

    def test_enforce_names(self):
        names = glossary_names([Note(re.compile(r"\bFerdinand\b"),
                                         "Escribe «Ferdinand» siempre como «Fernando».", "x")])
        self.assertEqual(enforce_names("Ferdinand won.", "Ferdinand ganó.", names),
                         "Fernando ganó.")
        self.assertEqual(enforce_names("Ferdinand Raimund wrote.",
                                         "Ferdinand Raimund escribió.", names),
                         "Ferdinand Raimund escribió.")
        self.assertEqual(enforce_names("He won.", "Ferdinand ganó.", names),
                         "Ferdinand ganó.")


class GenderReview(unittest.TestCase):
    def test_suspect(self):
        self.assertTrue(gender_suspect("el agitación"))
        self.assertTrue(gender_suspect("la vestíbulo"))
        self.assertFalse(gender_suspect("la mano y el pie"))

    def test_agreement_only(self):
        self.assertTrue(agreement_only("la vestíbulo oscuro", "el vestíbulo oscuro"))
        self.assertFalse(agreement_only("la vestíbulo oscuro", "el pasillo oscuro"))



class Quality(unittest.TestCase):
    def test_parse_verdict(self):
        self.assertIsNone(parse_verdict("OK"))
        self.assertIsNone(parse_verdict("OK."))
        self.assertEqual(parse_verdict("ERROR: Meaning:  «play» es juego,\n no obra"),
                         "meaning: «play» es juego, no obra")
        self.assertIsNone(parse_verdict("ERROR: style: suena raro"))  # tipo no válido
        self.assertIsNone(parse_verdict("La traducción es correcta."))

    def test_suspect(self):
        src = "The child must say the rule aloud before each turn of the game."
        self.assertIsNone(suspect(src, "El niño debe decir la regla en voz alta antes de "
                                       "cada turno del juego.", 1.1))
        self.assertEqual(suspect(src, "El niño debe decir la regla.", 1.1), "largo")
        self.assertEqual(suspect("we went home after school", "we went home after escuela",
                                 1.1), "sin traducir")
        self.assertEqual(suspect("Ages 3 to 5", "De 3 años", 1.1), "números")
        # Nombres propios repetidos no cuentan como palabras sin traducir
        self.assertIsNone(suspect("Vygotsky and Luria met", "Vygotsky y Luria se conocieron", 1.1))

    def test_interrupted_review_keeps_what_was_approved(self):
        class Stopping:
            """El juez aprueba el primer texto y se interrumpe (Ctrl+C)."""
            src_lang, tgt_lang = "en", "es"

            def translate_many(self, texts, failed, system=None, save=None, feedback=None):
                save(texts[0], "OK", False)
                raise KeyboardInterrupt

        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            cache = TranslationCache(d / "c.jsonl", "en", "es", model="m/x")
            cache.put("One cat.", "Un gato.")
            cache.put("Two dogs.", "Dos perros.")
            with self.assertRaises(KeyboardInterrupt):
                review_quality(Stopping(), cache, [], ["One cat.", "Two dogs."], d / "r.md")
            cache.close()
            again = TranslationCache(d / "c.jsonl", "en", "es", model="m/x", read_only=True)
            self.assertEqual([again.is_judged(t) for t in ("One cat.", "Two dogs.")],
                             [True, False])


class Extract(unittest.TestCase):
    def epub(self, path: Path, text: str):
        import zipfile
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("mimetype", "application/epub+zip")
            z.writestr("OEBPS/c.xhtml", f"<p>{text}</p>")

    def test_changed_epub_is_extracted_again(self):
        import contextlib, io, os
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            d = Path(d)
            book, src = d / "b.epub", d / "work" / "b" / "src"
            page = src / "OEBPS" / "c.xhtml"
            self.epub(book, "one")
            extract_epub(book, src)
            self.epub(book, "one")  # mismo contenido: no se extrae de nuevo
            page.write_text("<p>marca</p>")
            extract_epub(book, src)
            self.assertEqual(page.read_text(), "<p>marca</p>")
            self.epub(book, "two")  # versión nueva del libro
            extract_epub(book, src)
            self.assertEqual(page.read_text(), "<p>two</p>")
            # Carpeta de antes de la huella: decide la fecha del EPUB
            fingerprint_file(src).unlink()
            self.epub(book, "three")
            os.utime(src / "mimetype", (0, 0))
            extract_epub(book, src)
            self.assertEqual(page.read_text(), "<p>three</p>")

if __name__ == "__main__":
    unittest.main()
