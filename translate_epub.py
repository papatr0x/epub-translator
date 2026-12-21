#!/usr/bin/env python3
"""
Traduce un EPUB con un modelo local: Gemma 4 o TranslateGemma (MLX, Apple Silicon, gratis).

Características:
- Traduce párrafo por párrafo (bloque), conservando la estructura y el formato
  inline (cursiva/negrita vía Markdown; links y notas fragmento a fragmento).
- Batching continuo: traduce varios párrafos en paralelo en la GPU.
- Resume a nivel de párrafo: cada traducción se guarda al instante en una caché
  (JSONL). Si se interrumpe, al relanzar solo se traduce lo que falta.
- Traduce en orden de lectura (spine), así build_epub.py puede armar un EPUB
  parcial con los capítulos ya traducidos mientras esto sigue corriendo.
- Directorio de trabajo por libro: ./work/<nombre_epub>/

Este script solo extrae y traduce (a la caché). El EPUB lo arma build_epub.py.

Diseño y optimizaciones (por qué es rápido y retomable)
───────────────────────────────────────────────────────
La generación de texto con un LLM en Apple Silicon está limitada por el ancho de
banda de memoria, no por el cómputo: para producir CADA token hay que leer
todos los pesos del modelo desde la memoria. De ahí salen las tres mejoras
de velocidad más grandes:

1. Token de parada <end_of_turn>  (Translator._load)
   El tokenizer de Gemma solo declara <eos> como fin, pero el modelo cierra su
   respuesta con <end_of_turn>. Sin agregarlo como token de parada el modelo
   seguía generando basura hasta max_tokens: la mayor parte del tiempo se iba
   en tokens que después se descartaban (~10 s por párrafo largo).

2. Modelo cuantizado a 4 bits  (MODEL_NAME)
   Si cada token exige leer todos los pesos, leer la mitad de bytes (4 vs 8
   bits) da ~1.5-2x más tokens/s. En un modelo de 4B la pérdida de calidad
   es pequeña para traducción.

3. Batching continuo  (Translator.translate_many)
   Con una sola secuencia, la GPU pasa la mayor parte del tiempo esperando a
   la memoria. Con N secuencias en paralelo, los pesos leídos en cada paso
   sirven para producir N tokens a la vez: el costo por paso casi no crece y
   el rendimiento se multiplica. Es "continuo" porque cuando una secuencia
   termina entra otra al instante; un batch estático esperaría al párrafo más
   largo del grupo, y acá los largos varían mucho (de "1" a 500 palabras).
   Medido en un M5 Pro con TranslateGemma 4B: 1.30 s/párrafo secuencial →
   0.55 con 16 secuencias → 0.31 con 32 (cada paso tarda lo mismo con 16 que
   con 32). Con más de 32 cada paso se encarece y deja de rendir; en Gemma 4,
   que activa distintos "expertos" por secuencia, la ganancia es menor
   (0.77 → 0.70).

Otras decisiones:

4. max_tokens dinámico  (Translator._prompt)
   Proporcional al largo de la entrada (×2.5 + 64). Una traducción normal
   alemán→español rara vez llega a 2x el largo del original, así que no se
   corta; y si el modelo entra en un bucle, el costo queda acotado.

5. Caché JSONL append-only con clave hash  (TranslationCache)
   - Cada traducción se escribe y se hace flush al terminar: si el proceso
     muere se pierde como mucho lo que estaba generándose en ese momento.
   - La clave es sha1(modelo + idiomas + texto): textos repetidos (números
     de capítulo, títulos) se traducen una sola vez, y cambiar de modelo o de
     idioma no mezcla resultados.
   - Una línea truncada por un corte se ignora al leer y se cierra con "\\n"
     antes de seguir escribiendo.

6. Planificar = aplicar  (run + apply_translations)
   Para saber qué falta traducir se ejecuta el MISMO código que aplica las
   traducciones, con un `lookup` que anota los textos ausentes de la caché.
   Así las claves que se piden son exactamente las que después se buscan, sin
   llevar un registro aparte que pueda desincronizarse. Parsear HTML cuesta
   milisegundos; traducir, segundos: recalcular el plan es gratis.

7. Orden de lectura  (spine_files)
   Se traduce en el orden del spine, con los títulos del índice primero. Así
   cada capítulo queda completo apenas se traduce, y build_epub.py puede armar
   un EPUB parcial en cualquier momento. Cada párrafo necesita una sola
   traducción: aunque el modelo altere el Markdown, la salida se aprovecha.

8. Unidad = párrafo, formato como Markdown  (sección "Unidades de traducción")
   Traducir el párrafo entero da contexto al modelo y conserva la estructura.
   Las etiquetas inline se pasan como Markdown (*x*, **x**) porque el modelo
   lo vio mucho en su entrenamiento y lo respeta; las etiquetas tipo XML
   (<g1>...</g1>) las descartaba casi siempre. Al volver, el Markdown se
   convierte en HTML de forma tolerante (md_to_nodes): un marcador cambiado
   no tira el formato de todo el párrafo, y ningún asterisco llega al libro.

9. Validación y reintento  (output_problem, translate_many)
   La decodificación greedy a veces cae en bucles ("die die die...") o, ante
   fragmentos sin contexto, el modelo "explica" en vez de traducir. Se detecta
   por heurística y se reintenta una vez con penalización de repetición. La
   penalización solo se usa en el reintento porque en general también castiga
   repeticiones legítimas (nombres propios, estribillos). El reintento tiene
   además el doble de max_tokens, por si la salida se cortó siendo legítima.
   Si también falla, se guarda el original marcado como fallo: el EPUB se
   puede armar igual y la próxima ejecución lo vuelve a intentar.

10. Recorrido O(n) del HTML  (collect_units)
    Un solo recorrido recursivo decide qué bloques son "hoja" en vez de
    reescanear los descendientes de cada bloque (O(n²) en HTML anidado).

11. mlx_lm se importa solo dentro de Translator
    build_epub.py reutiliza este módulo sin cargar el modelo ni la GPU.

12. Notas de traducción  (sección "Notas de traducción")
    Explicaciones en lenguaje natural sobre qué acepción usar, que se insertan
    en el prompt solo de los textos donde aparece su patrón. Forman parte de la
    clave de caché de esos textos: cambiar una nota retraduce solo lo afectado,
    y los textos sin notas conservan la clave de siempre.

13. Modelos elegibles  (MODELS, --modelo)
    TranslateGemma 4B/12B usan su propia plantilla; Gemma 4 26B-A4B es un modelo
    general que recibe instrucciones de traductor literario (CHAT_SYSTEM_PROMPT)
    con el razonamiento desactivado. En 52 párrafos del libro de prueba, Gemma 4
    acertó la acepción en 30 de 32 casos difíciles (TG 12B: 21, TG 4B: 15) y
    tradujo los modismos por su sentido. Es más rápido que TG 12B pese a ser más
    grande porque es "mixture of experts": usa ~4B parámetros por token. Por
    eso es el modelo por defecto. El modelo usado se recuerda por libro (work/<libro>/modelo.txt) para que
    build_epub.py busque en la caché las traducciones de ese mismo modelo.

14. Menos trabajo al procesar los prompts  (Translator.translate_many)
    Con el batching ya afinado, procesar los prompts (prefill) era el 20% del
    tiempo. Tres cambios que juntos lo bajan a la mitad y, de paso, abaratan
    la generación. Medido con Gemma 4 en 300 párrafos: 201 s → 160 s (-21%;
    con TranslateGemma 4B, -30%);
    cada uno por separado rinde poco (-3% a -10%), se potencian entre sí.
    - Caché del prefijo: todos los prompts empiezan igual (las instrucciones de
      traductor, ~90 tokens de los ~200 de un prompt típico). Ese comienzo se
      procesa una sola vez y cada texto parte de una copia de su resultado (el
      KV cache). Un prompt con notas de traducción empieza distinto y se
      procesa entero, como antes.
    - Admisión en grupos: cada pasada del modelo cuesta casi lo mismo con 1
      prompt que con 4 (lo que cuesta es leer los pesos). En vez de procesar
      un prompt cada vez que termina un párrafo, se espera a tener 4 lugares
      libres y se procesan juntos.
    - Orden por largo en ventanas: dentro de un batch, las secuencias se
      rellenan hasta el largo de la mayor. Agrupar textos de largo parecido
      reduce ese relleno. Se ordena dentro de ventanas de 8 lotes (256 textos)
      y no el libro entero, para que los capítulos se sigan completando de
      principio a fin (punto 7): un EPUB parcial se atrasa como mucho una
      ventana.
    Cambiar qué textos comparten batch cambia levemente los cálculos, y con
    eso algunas palabras de la traducción (la calidad es la misma). Lo ya
    guardado en la caché no se toca.

15. Revisión de concordancia de género  (review_gender)
    El modelo a veces escribe el artículo con el género de la palabra en el
    idioma original: «la vestíbulo» (die Halle), «el agitación» (der Aufruhr).
    Pedirlo en el prompt de traducción casi no ayuda (6 de 9 seguían mal). Lo
    que funciona es una segunda pasada: se le da al modelo el texto en
    español y se le pide corregir solo la concordancia (9 de 9 corregidos, y
    0 cambios en 13 párrafos correctos).
    - Solo se revisan los párrafos sospechosos (gender_suspect: artículo
      seguido de un sustantivo con terminación del otro género, como -ción o
      -o): entre 3 y 28 por libro, menos de un minuto. No detecta todo: «la
      árbol» no tiene una terminación que lo delate.
    - La corrección se acepta solo si cambió artículos o terminaciones
      (agreement_only); si el modelo reescribió otra cosa, queda la traducción.
    - Revisado o no, se guarda con la marca "g" y no se vuelve a revisar.
      Como trabaja sobre la caché, también corrige libros ya traducidos.
    - Solo con destino español y modelos "chat" (Gemma 4): TranslateGemma
      tiene su propia plantilla y no acepta otras instrucciones.

16. Adaptación al idioma destino  (CHAT_SYSTEM_PROMPT, spanish_quotes)
    El prompt de los modelos "chat" pide un texto que suene escrito en el
    idioma destino: reordenar y reformular cuando la estructura del original
    sonaría ajena («al mismo partido y al mismo peso» → «compartían partido y
    pesaban lo mismo»), y usar sus convenciones de puntuación (TARGET_QUOTES).
    En español, los diálogos van con raya (—¿Qué? —dijo Lena) aunque el
    original use comillas: en la prueba, 20 de 20. El prompt no es
    parte de la clave de caché: lo ya traducido no cambia; para aplicarlo a un
    libro hay que borrar su caché.
    Al armar un libro en español, spanish_quotes deja « » (y “ ” para una cita
    dentro de otra) en todas las unidades, también las traducidas antes: el
    modelo mezclaba estilos y keep_edge_punctuation duplicaba comillas («»).

17. Glosario de nombres  (build_names_glossary)
    Cada párrafo se traduce por separado, así que un mismo nombre salía de
    formas distintas: en el libro de Austria, «Maximilian» 12 veces y
    «Maximiliano» 28; «Sigismundo» y «Segismundo». Sobre todo quedaba sin
    traducir al comienzo de un párrafo.
    - La primera vez que se traduce un libro (con un modelo "chat"), se buscan
      las palabras con mayúscula que se repiten (name_candidates) y el modelo
      da, en lotes de 20, la forma en el idioma destino de las que tienen una
      forma establecida, con su tipo: rey o noble, papa o santo, dinastía o
      lugar (NAME_KINDS). Solo se aceptan esos tipos y formas que empiezan con
      mayúscula, y no el mismo nombre con algo agregado («Washington» →
      «Washington, D.C.»). Nunca personajes ni personas modernas: en una novela alemana
      la primera versión renombraba a los personajes (Jakob → «Jacobo») y
      metía sustantivos comunes, que en alemán van con mayúscula (Krone →
      «corona»). Con lotes de 50 el modelo dejaba de revisar la lista a la
      mitad («Francis Joseph» quedaba afuera); con 20 la recorre entera.
    - Se guarda en work/<libro>/nombres_<src>-<tgt>.md con el formato de las
      notas: cada párrafo recibe en su prompt solo los nombres que contiene y,
      como las notas son parte de la clave de caché, en un libro ya traducido
      se rehacen solo esos párrafos. El archivo se puede editar.
    - En personas, el patrón no se aplica si sigue otra palabra con mayúscula:
      «Johann» → «Juan» no toca a «Johann Fries», y «Otto» no toca a «Otto I»,
      que tiene su propia entrada. En lugares sí, porque en alemán el
      sustantivo que sigue va con mayúscula («Westberlin CDU»): con esa
      exclusión, 12 de 30 «Westberlin…» de una novela quedaban sin la nota.
    - Al armar el libro, enforce_names reemplaza la forma original que el
      modelo haya dejado pese a la nota (pasaba en ~1% de los párrafos, sobre
      todo con el nombre al comienzo). Si la forma destino contiene la
      original, donde ya está escrita no se toca (antes «Washington, D.C.»
      quedaba «Washington, D.C., D.C.»). Tampoco detrás de otra palabra con
      mayúscula que no empieza la oración: es parte de un nombre más largo
      («Good Morning America» quedaba «Good Morning América»).

18. Letras capitales y letras solas  (take_drop_cap, put_drop_cap, lookup_core)
    Una capital (<span class="dropcap">W</span>hat) partía la primera palabra:
    en un párrafo por fragmentos el modelo recibía «W» y «hat is memory?».
    Con una letra sola no traduce, explica: «salida demasiado larga», y el
    libro quedaba con «W¿Qué es la memoria?». En modo "plain" la capital se
    perdía o caía en otra letra igual del párrafo. Ahora se saca la capital y
    se traduce la palabra completa. La traducción va sin la capital: la letra
    grande flotando a la izquierda se veía mal en los lectores (y con «¿Q» o
    «—¿Y» todavía peor). Sin traducción el bloque queda idéntico al original.
    Solo cuenta una mayúscula al comienzo del bloque y fuera de links y
    superíndices: una marca de nota (<sup>a</sup>Department) no es una capital.
    Un texto de hasta 8 caracteres de un alfabeto con mayúsculas que el modelo
    no logra traducir ni en el reintento («th», «U-ewe»: letras de un código
    mnemotécnico) queda igual y sin marca de fallo, para no reintentarlo en
    cada ejecución. En chino o japonés 8 caracteres son una frase: ahí no.
    Una mayúscula sola (letras del índice, la «B» de «B₁») no se manda al modelo:
    queda igual. Sí se mandan las minúsculas solas, que pueden ser una palabra
    («a», «и», «w»), y un carácter chino o árabe suelto.
    Palabras partidas por el formato en un párrafo por fragmentos: un trozo
    corto con formato (hasta 3 letras: las letras subrayadas de una
    mnemotecnia, «station<u>ER</u>y», «d<u>aw</u>n») queda como en el original
    junto con las partes de palabra pegadas a él; traducidas aparte daban
    «estaciónERy» y «d¡Ay!n». Un trozo más largo («Straßen<em>schlucht</em>»)
    pierde el formato y la palabra se traduce entera. Los links no se tocan.
    Un párrafo con esas letras marcadas va por fragmentos aunque no tenga
    links (mnemonic_mark): entero, el subrayado no viaja como Markdown y se
    perdía (146 en un libro de mnemotecnia). No cuentan la cursiva y la
    negrita (viajan como *x*; en fórmulas, <em>x</em><sup>n</sup>) ni las
    siglas o versalitas («West<span class="versal">LB</span>»,
    «J<small>OHN</small>»): varias mayúsculas cuentan solo al final de una
    palabra que empieza en minúscula («lett<u>ER</u>»).
    Todas estas reglas dependen del alfabeto (mayúsculas, espacios, signos),
    no del idioma: valen para cualquier idioma origen y destino.

19. Links, notas y saltos de línea como marcadores  (block_links, put_links)
    Un link, una llamada a nota o un <br> dentro de un párrafo obligaban a
    traducirlo por fragmentos, y los cortes no caían solo ahí: también en
    cada cursiva. El modelo recibía trozos de oración y marcaba el corte con
    «...» («una especie de *cosa* ...que poseen»), o traducía la cursiva
    suelta («las técnicas no... *reemplazar*»). En un libro con referencias
    internas era el 62% de los párrafos. Ahora van en el texto como
    [texto](n): el modelo traduce el texto de un link y deja igual los
    números, las llamadas a notas y el ↵ de un <br>; después cada marcador
    vuelve a ser su elemento, con sus atributos. Si el modelo pierde o repite
    un marcador, ese párrafo se traduce por fragmentos en la ronda siguiente.
    Si inventa uno que el original no tiene (pasó en un párrafo sin links,
    inducido por la instrucción del prompt), drop_extra_links lo deja como
    texto.
    Siguen por fragmentos los párrafos con un <span> que contiene otros
    elementos (no se podría reponer) y los que tienen letras marcadas de una
    mnemotecnia (punto 18). En modo fragmentos, drop_cut_marks quita los
    «...» que el modelo agrega en el borde de un trozo.

20. Normalización del HTML  (normalize_html, book_style)
    Lo que importa conservar es cómo se ve el libro, no su HTML. Antes de
    buscar las unidades, cada capítulo se simplifica:
    - ids que ningún link ni el CSS usa (y <a> vacíos que quedan sin nada):
      cada uno obligaba a traducir su párrafo por fragmentos. Cuentan como
      usados también los que nombran aria-labelledby, headers, for y
      similares (IDREF_ATTR_RE): quitarlos dejaba referencias rotas;
    - cursiva o negrita hecha con una clase (<span class="italic">) pasa a
      <i class="italic">: se ve igual y viaja como *x*. Antes ese formato se
      perdía en la traducción si el texto cambiaba (en un libro, 87 de 279);
    - <span> sin atributos se quitan; cursivas pegadas se unen.
    Una clase cuenta como cursiva solo si sus reglas son «.x» o «span.x» y no
    hacen más que poner cursiva o negrita (si no, al cambiar la etiqueta
    podría dejar de aplicarse otra propiedad). Para comprobarlo se compara
    una firma visual antes y después: cada carácter visible con su formato
    (cursiva, negrita, link, superíndice). Si cambia, el capítulo queda como
    el original. La normalización ocurre al leer el HTML (apply_translations),
    así que traducir y armar ven siempre lo mismo y work/<libro>/src no se toca.

21. Libros hechos desde PDF  (pdf_layout, repair_pdf_pages)
    Un EPUB convertido desde un PDF arrastra la página impresa: cada página
    corta el párrafo, y entre las dos partes quedan el número de página y la
    cabecera («…and show oth-24» / «WHAT MAKES YOUR CHILD SMART BUT
    SCATTERED» / «ers depending on…»); a veces cada línea es un párrafo. Cada
    trozo se traducía solo: oraciones partidas con «...», palabras cortadas
    («funcio-») y cabeceras en medio del texto. Estas reparaciones sí cambian
    lo que se ve, a propósito, y solo se aplican si el libro parece un PDF:
    al menos 20 números de página en secuencia (o, si la conversión los
    quitó, 3% de párrafos largos cortados a mitad de oración, entre párrafos
    de la misma clase) y 5% de párrafos que empiezan en minúscula. Un libro
    hecho con LaTeX también corta oraciones, pero en fórmulas aparte de otra
    clase («such that» / <p class="eq">…</p> / «and then…»): no cuenta.
    - Número de página: suelto o pegado al final del texto («giv-252»), solo
      si sigue la secuencia de páginas (así no se tocan índices ni tablas).
    - Cabecera: texto corto que aparece 3+ veces junto a un número de
      página, con mayúscula inicial, dos palabras o más, sin cifras ni coma
      final (así no cuentan las entradas de un índice ni las escalas de un
      cuestionario). Se quita junto a un número de página o entre un párrafo
      sin terminar y su continuación; también pegada al final de un párrafo
      («chil-How Did Such a Smart Kid End Up So Scattered?»). Las líneas
      seguidas con número (el índice del libro) y los títulos de capítulo
      (su número no sigue la secuencia de páginas) no se tocan.
    - Unión: un párrafo que no termina la oración se une con el siguiente
      si este empieza en minúscula, después de un corte de página o si es
      una línea de PDF partida (60+ caracteres: un índice tiene líneas más
      cortas). Una palabra cortada con guion se une sin el guion.
    - Secciones (mark_pdf_sections): el PDF no tiene saltos de página ni
      títulos, y portada, índice, dedicatoria y capítulos quedaban como
      texto corrido. Cada destino del índice NCX empieza en página nueva;
      su primera línea, si es corta, va como título centrado, y hasta dos
      líneas cortas siguientes como subtítulo. Las 5+ líneas seguidas que
      son solo un link (el índice del libro) pierden el subrayado. Solo se
      agregan clases (estilo en build_epub.py): el texto no cambia.
    En el libro de prueba quedaron 5331 párrafos de 5919. Lo que falta en
    el original (texto que el PDF perdió) no se puede recuperar.

22. Fórmulas  (is_script, math_fragment, unwrap_math, output_problem)
    En un libro de matemáticas con fórmulas en HTML (variables en cursiva,
    exponentes y subíndices en <sup>/<sub>):
    - Los <sup>/<sub> con letras van dentro del texto como <sup>x</sup> /
      <sub>x</sub> (modo "md"), no por fragmentos: cada trozo entre
      fórmulas llegaba solo al modelo («recuerda eso f posee»). Si la
      traducción pierde o repite uno, el bloque va por fragmentos.
    - Por fragmentos, un trozo en cursiva, superíndice o subíndice sin
      palabras de dos letras («i», «f (») no se traduce: el subíndice i
      salía «yo» y «n(n» salía «n(n(».
    - El prompt pide copiar fórmulas y variables tal cual. El modelo a veces
      las pasaba a LaTeX: un $f$ simple se desenvuelve (unwrap_math), y lo
      que sigue en LaTeX («\\pmod») se reintenta (output_problem).

23. Texto alternativo y descripción  (translate_alt, translate_fragment)
    - El alt de las imágenes se traduce si describe la imagen con palabras:
      no se mandan nombres de archivo, palabras genéricas («Figure», «PNG»)
      ni fórmulas (describes). No cuenta para el corte del EPUB parcial: un
      libro traducido antes se sigue armando entero, con esos alt en el
      original hasta que se relance la traducción. En las páginas sin texto
      (portadas), que build_epub.py copia tal cual, se cambia solo el
      atributo, sin re-serializar (translate_alts_raw).
    - <dc:description> del OPF (la ficha del libro en el lector) trae HTML
      escapado: se traduce como los párrafos del libro, unidad por unidad, y
      queda en el original si falta alguna.

Uso:
    .venv/bin/python translate_epub.py <entrada.epub> --src <idioma> [--tgt es] [--batch 32] [-q]

Antes de empezar muestra el plan (cuánto falta, tiempo estimado) y pide
confirmación. -q empieza sin preguntar; es obligatorio en segundo plano.

Ejemplos:
    .venv/bin/python translate_epub.py input.epub --src de
    .venv/bin/python -u translate_epub.py input.epub --src de -q > translation.log 2>&1 &
"""

import argparse
import collections
import copy
import difflib
import functools
import hashlib
import html
import json
import os
import posixpath
import re
import shlex
import shutil
import sys
import time
import zipfile
from collections import deque
from pathlib import Path
from typing import Callable, NamedTuple
from urllib.parse import unquote

from bs4 import BeautifulSoup, NavigableString, Tag
from lxml import etree

# ─── Config ────────────────────────────────────────────────────────────────────

class ModelSpec(NamedTuple):
    repo: str              # repositorio MLX en Hugging Face
    kind: str              # "translategemma" (plantilla propia) o "chat" (modelo general)
    ref_seconds: float     # s/texto medidos en un M5 Pro con batch 32 (para estimar)
    summary: str


# Modelos elegibles con --modelo (docstring, punto 13). Todos en 4 bits: la mitad
# de bytes a leer por token que en 8 bits (punto 2). Calidad medida en 52 párrafos
# del libro de prueba; el modelo es parte de la clave de caché, así que cambiarlo
# retraduce el libro.
MODELS = {
    "tg4b": ModelSpec("mlx-community/translategemma-4b-it-4bit", "translategemma", 0.22,
                      "TranslateGemma 4B: el más rápido, ~7 GB de memoria"),
    "tg12b": ModelSpec("mlx-community/translategemma-12b-it-4bit", "translategemma", 0.66,
                       "TranslateGemma 12B: mejor vocabulario, ~20 GB"),
    "gemma4": ModelSpec("mlx-community/gemma-4-26B-A4B-it-OptiQ-4bit", "chat", 0.54,
                        "Gemma 4 26B-A4B: la mejor calidad (modismos, acepciones), ~24 GB"),
}
# Gemma 4 por defecto: es el que mejor traduce modismos y expresiones (punto 13)
DEFAULT_MODEL = "gemma4"
# Modelo activo; lo cambia select_model()
MODEL_NAME = MODELS[DEFAULT_MODEL].repo
MODEL_KIND = MODELS[DEFAULT_MODEL].kind
# El idioma origen se indica siempre (--src); el destino es español salvo --tgt
DEFAULT_TARGET_LANG = "es"

# max_tokens de salida = tokens de entrada * factor + margen (docstring, punto 4)
MAX_TOKENS_FACTOR = 2.5
MAX_TOKENS_MARGIN = 64
# Secuencias generadas en paralelo (docstring, punto 3). 32 es el mejor valor
# medido en los tres modelos: con 48 o más cada paso tarda más y el total empeora.
# El KV cache (memoria que guarda el contexto de cada secuencia activa) crece con
# el número de secuencias; si la GPU se queda sin memoria, translate_many sigue
# con la mitad.
BATCH_SIZE = 32
# Orden de traducción (docstring, punto 14): ventanas de WINDOW_BATCHES lotes en
# orden de lectura, y dentro de cada ventana de mayor a menor largo.
WINDOW_BATCHES = 8
# Los textos nuevos entran al batch de a ADMIT_GROUP (docstring, punto 14).
ADMIT_GROUP = 4
PROGRESS_EVERY_S = 30
# Velocidad de referencia para estimar la duración antes de empezar (medida en un
# M5 Pro con batch 32). Es solo orientativa: depende de la máquina y del batch.
REF_SECONDS_PER_TEXT = MODELS[DEFAULT_MODEL].ref_seconds
# Reintento ante salidas malas (docstring, punto 9). La penalización divide los
# logits de los tokens generados en los últimos RETRY_REPETITION_CONTEXT pasos,
# así que repetir lo mismo pierde probabilidad y el bucle se rompe. 1.2 corrigió
# el bucle real del libro; 1.1 todavía dejaba restos.
RETRY_REPETITION_PENALTY = 1.2
RETRY_REPETITION_CONTEXT = 64
# Salida sospechosa si supera len(origen) * factor + margen (el modelo "explica"
# en vez de traducir, típico en fragmentos cortos sin contexto)
MAX_OUTPUT_RATIO = 3
MAX_OUTPUT_MARGIN = 50
# Un texto de hasta este largo que tampoco se traduce en el reintento queda
# igual y no se marca como fallo: son fragmentos sin traducción posible (letras
# subrayadas de un acróstico o código mnemotécnico: «th», «aw», «U-ewe») y
# reintentarlos en cada ejecución no cambia nada (docstring, punto 18).
UNTRANSLATABLE_MAX_CHARS = 8
END_OF_TURN = "<end_of_turn>"
# Marcas de fin de turno y de "razonamiento" que pueden quedar en la salida
# (Gemma 3 usa <end_of_turn>; Gemma 4, <turn|> y un canal <|channel>...<channel|>)
END_MARKERS_RE = re.compile(r"<end_of_turn>|<turn\|>")
THINKING_RE = re.compile(r"<\|channel>.*?<channel\|>", re.DOTALL)

# Instrucciones para modelos generales ("chat"). TranslateGemma no las necesita:
# su plantilla ya fija el rol de traductor.
CHAT_SYSTEM_PROMPT = (
    "You are a professional literary translator from {src} to {tgt}. Translate the "
    "user's text into natural, fluent {tgt}, as a native {tgt} writer would have written "
    "it. Preserve meaning, tone and register, but do not copy the {src} sentence "
    "structure: reorder clauses, change word order and rephrase whenever a literal "
    "rendering would sound foreign or unclear in {tgt}. Translate colloquialisms and "
    "idioms by their meaning, not word for word. Use the {tgt} quotation marks and "
    "punctuation conventions{quotes}. Keep the Markdown emphasis markers (*x*, **x**) "
    "around the corresponding words, and do not add markers that are not in the text. "
    "Keep every link marker [text](n) exactly once, with its number, translating only "
    "the text inside the brackets; leave numbers and ↵ inside the brackets as they are. "
    "Keep every <sup>x</sup> and <sub>x</sub> tag exactly as it is, attached to the same "
    "symbol. Copy mathematical expressions, formulas and variables (single "
    "letters such as a, i, n, x) exactly as written, without translating them; never "
    "rewrite them as LaTeX and never add $ signs. "
    "The text may be a fragment, a heading, a list item or a made-up phrase used as a "
    "memory aid: translate exactly what it says, word for word if it makes no sense, "
    "or copy it unchanged if it cannot be translated. Never ask for more text, never "
    "say you do not understand, and never add words or events that are not in it. "
    "Reply only with the translation, without comments, notes or surrounding quotes.")
# Convenciones de diálogo y comillas por idioma destino, para CHAT_SYSTEM_PROMPT
TARGET_QUOTES = {"es": (
    ": write dialogue as Spanish novels do, starting each spoken line with a dash (—) "
    "and enclosing the narrator's interjections in dashes (—dijo él—), even if the "
    "original uses quotation marks; use « » for quotations that are not dialogue")}
# Revisión de concordancia (docstring, punto 15)
REVIEW_SYSTEM_PROMPT = (
    "You are a {tgt} copy editor. The user's text is a {tgt} translation from {src}. "
    "Fix only grammatical gender agreement errors: articles, determiners, adjectives and "
    "pronouns that do not agree with the gender of their {tgt} noun (for example "
    "«la vestíbulo» → «el vestíbulo»). Change nothing else: keep every other word, the "
    "punctuation and the Markdown markers exactly. Reply only with the text.")
QUOTE_CHARS = set("«»„“”‚‘’‹›\"'")
# Glosario de nombres (docstring, punto 17)
NAMES_SYSTEM_PROMPT = (
    "You prepare a glossary of names for translating a book from {src} to {tgt}. The user "
    "lists capitalized words from the book, each with a short example of its use. Check "
    "every word of the list, to the last one, and include only the names that have an "
    "established {tgt} form different from the original:\n"
    "- ruler: a monarch or a member of a royal or noble house, as a {tgt} historian would "
    "write it (Maximilian → Maximiliano). Keep the regnal number. A first name used alone "
    "counts only if the example shows it refers to such a person.\n"
    "- saint: a pope, saint or biblical figure.\n"
    "- dynasty: a royal or noble house.\n"
    "- place: a country, region, city, river or landmark with its usual {tgt} name "
    "(Vienna → Viena).\n"
    "Judge each word by its example: if it shows a fictional character or an ordinary or "
    "modern person, skip the word even if a saint or monarch had the same name. Never "
    "include fictional characters, ordinary or modern people (their first names are "
    "never translated), surnames, titles such as Mr or Frau, companies, institutions, "
    "works, events, common nouns, adjectives, demonyms or inflected forms. Use one form "
    "for all spellings of the same name and inside longer names (Sigismund, Siegmund → "
    "Segismundo). Reply only with lines in the form: original => {tgt} form | kind")
# Tipos de nombre que se aceptan en el glosario (el modelo los indica en cada línea)
NAME_KINDS = {"ruler", "saint", "dynasty", "place"}
NAMES_PER_PROMPT = 20
LANG_NAMES = {"de": "German", "en": "English", "es": "Spanish", "fr": "French",
              "it": "Italian", "pt": "Portuguese", "nl": "Dutch", "pl": "Polish",
              "ru": "Russian", "ca": "Catalan", "sv": "Swedish", "da": "Danish"}


def lang_name(code: str) -> str:
    return LANG_NAMES.get(code.split("-")[0].split("_")[0].lower(), code)


def select_model(name: str) -> str:
    """Activa un modelo por alias (tg4b, tg12b, gemma4) o repositorio MLX.
    Un repositorio desconocido se trata como "chat" salvo que su nombre diga
    translategemma. Devuelve el repositorio."""
    global MODEL_NAME, MODEL_KIND, REF_SECONDS_PER_TEXT
    spec = MODELS.get(name) or next((m for m in MODELS.values() if m.repo == name), None)
    if spec is None:
        spec = ModelSpec(name, "translategemma" if "translategemma" in name.lower() else "chat",
                         MODELS["gemma4"].ref_seconds, name)
    MODEL_NAME, MODEL_KIND, REF_SECONDS_PER_TEXT = spec.repo, spec.kind, spec.ref_seconds
    return spec.repo


def is_oom(e: Exception) -> bool:
    """¿El error es falta de memoria de la GPU (Metal)?"""
    msg = str(e).lower()
    return any(k in msg for k in ("insufficient memory", "out of memory", "unable to allocate"))


def clean_output(text: str) -> str:
    """Quita marcas de control de la salida del modelo."""
    return END_MARKERS_RE.split(THINKING_RE.sub("", text))[0].strip()

SCRIPT_DIR = Path(__file__).resolve().parent
WORK_ROOT = SCRIPT_DIR / "work"

HTML_EXTENSIONS = {".html", ".xhtml", ".htm"}
SKIP_TAGS = {"style", "script", "head", "title", "link", "meta", "svg", "math"}
BLOCK_TAGS = {
    "p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "dt", "dd", "td", "th",
    "caption", "blockquote", "div", "figcaption", "pre", "section", "article",
    "aside", "header", "footer", "nav", "ul", "ol", "dl", "table", "tr",
    "tbody", "thead", "tfoot", "figure", "body", "html",
}
INLINE_TAGS = {
    "a", "abbr", "b", "bdi", "bdo", "cite", "code", "dfn", "em", "i", "kbd",
    "mark", "q", "s", "samp", "small", "span", "strong", "sub", "sup", "time",
    "u", "var", "font", "del", "ins",
}

# lookup(texto) -> traducción o None. Es la única forma en que el código de HTML
# accede a las traducciones: según qué lookup se le pase, el mismo código sirve
# para planificar (anotar lo que falta) o para aplicar (docstring, punto 6).
Lookup = Callable[[str], "str | None"]

# Inline que se traduce como Markdown (y se reconstruye)
MD_TAGS = {"em": "*", "i": "*", "cite": "*", "dfn": "*", "var": "*",
           "b": "**", "strong": "**"}
# Inline que obliga a traducir fragmento por fragmento para no perderlo
# (links, notas al pie, saltos de línea e imágenes no se pueden expresar en
# Markdown de forma que el modelo los respete)
PRESERVE_TAGS = {"a", "sup", "sub", "br", "img", "wbr", "code", "kbd", "samp"}
# Elementos sin texto que igual se ven: no son "anclas" que se puedan mover
VISIBLE_EMPTY_TAGS = ["br", "img", "wbr", "hr", "svg", "image", "math"]


# ─── Notas de traducción (acepciones, modismos) ────────────────────────────────
#
# Archivos Markdown donde cada nota empieza con "## <patrón>" y sigue con la
# explicación en lenguaje natural:
#
#     ## knips
#     «knipsen» y sus formas significan siempre sacar fotos: tradúcelo como
#     «fotografiar» o «sacar/tomar fotos». Nunca como golpear, jugar ni mirar.
#
# El patrón es una expresión regular (sin distinguir mayúsculas) que se busca en
# el texto ORIGINAL. Cada nota se agrega al prompt solo de los textos donde
# aparece su patrón: el prompt queda corto y el resto del libro no cambia.
#
# Por qué funciona: TranslateGemma sigue instrucciones de terminología puestas
# en su prompt. Probado con "knipsen" en 10 párrafos mal traducidos: sin nota, 2
# usaban la acepción correcta; con la nota, 10, sin que el texto de la nota se
# colara en la traducción.
#
# Se combinan dos archivos:
# - notas/<src>-<tgt>.md: notas de cada usuario (fuera de git), comunes a todos
#   los libros de ese par de idiomas (modismos, usos que se repiten);
# - <libro>.notas.md junto al EPUB: notas propias de un libro (nombres, jerga).

NOTES_DIR = SCRIPT_DIR / "notas"
# El encabezado del bloque de notas va en el idioma destino cuando se conoce
# (probado: en español da resultados algo mejores que en inglés para de → es).
NOTES_HEADER = {"es": "Terminología (respétala siempre):"}
NOTES_HEADER_DEFAULT = "Terminology (follow strictly):"
# Las notas se insertan en el prompt de TranslateGemma justo antes de esta frase
# de su plantilla, es decir, después de su descripción del rol de traductor.
PROMPT_NOTES_ANCHOR = "Produce only the"


class Note(NamedTuple):
    pattern: re.Pattern
    text: str
    origin: str  # "archivo:línea", para mensajes


def parse_notes(path: Path) -> list[Note]:
    """Lee un archivo de notas. El texto antes del primer "## " se ignora
    (sirve para explicar el archivo)."""
    notes: list[Note] = []
    current: tuple[re.Pattern, list[str], str] | None = None

    def close():
        if current:
            body = " ".join(" ".join(current[1]).split())
            if body:
                notes.append(Note(current[0], body, current[2]))

    # Los comentarios <!-- --> se ignoran (detect_terms.py los usa para dejar
    # estadísticas y ejemplos); se reemplazan por saltos de línea para que los
    # números de línea de los mensajes sigan coincidiendo con el archivo.
    raw_text = re.sub(r"<!--.*?-->", lambda m: "\n" * m.group(0).count("\n"),
                      path.read_text(encoding="utf-8"), flags=re.DOTALL)
    for n, line in enumerate(raw_text.splitlines(), 1):
        if line.startswith("## "):
            close()
            raw = line[3:].strip()
            try:
                current = (re.compile(raw, re.IGNORECASE), [], f"{path.name}:{n}")
            except re.error as e:
                raise SystemExit(f"❌ {path}:{n}: patrón inválido {raw!r}: {e}")
        elif current is not None:
            current[1].append(line)
    close()
    return notes


def names_path(input_epub: Path, src_lang: str, tgt_lang: str) -> Path:
    """Glosario de nombres del libro, en su carpeta de trabajo (punto 17)."""
    return book_dirs(input_epub)[0] / f"nombres_{src_lang}-{tgt_lang}.md"


def notes_files(input_epub: Path, src_lang: str, tgt_lang: str) -> list[Path]:
    """Archivos de notas que existen para este libro y par de idiomas."""
    candidates = [NOTES_DIR / f"{src_lang}-{tgt_lang}.md",
                  input_epub.with_name(f"{input_epub.stem}.notas.md"),
                  names_path(input_epub, src_lang, tgt_lang)]
    return [p for p in candidates if p.exists()]


def load_notes(input_epub: Path, src_lang: str, tgt_lang: str) -> list[Note]:
    return [n for p in notes_files(input_epub, src_lang, tgt_lang) for n in parse_notes(p)]


def notes_block(notes: list[Note], text: str, tgt_lang: str) -> str:
    """Bloque de notas para el prompt de `text`, o "" si ninguna aplica."""
    hits = [n for n in notes if n.pattern.search(text)]
    if not hits:
        return ""
    header = NOTES_HEADER.get(tgt_lang.split("-")[0].lower(), NOTES_HEADER_DEFAULT)
    return header + "\n" + "".join(f"- {n.text}\n" for n in hits)


def insert_notes(prompt: str, block: str) -> str:
    """Inserta el bloque de notas en el prompt ya renderizado por la plantilla."""
    i = prompt.find(PROMPT_NOTES_ANCHOR)
    if i < 0:
        raise RuntimeError(f"No encontré {PROMPT_NOTES_ANCHOR!r} en el prompt del modelo: "
                           "las notas de traducción no son compatibles con esta plantilla.")
    return prompt[:i] + block + prompt[i:]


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
      "g": 1, para no revisarla de nuevo (docstring, punto 15).
    - read_only=True permite que build_epub.py la lea mientras translate_epub.py
      sigue escribiendo: solo se agregan líneas, nunca se reescribe el archivo.
    """

    def __init__(self, path: Path, src_lang: str, tgt_lang: str, read_only: bool = False,
                 notes: list[Note] | None = None):
        self.path = path
        self.prefix = f"{MODEL_NAME}|{src_lang}>{tgt_lang}\n"
        self.tgt_lang = tgt_lang
        self.notes = notes or []
        self.data: dict[str, str] = {}
        self.failed_keys: set[str] = set()  # claves guardadas con el original
        self.checked_keys: set[str] = set()  # concordancia ya revisada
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
                    if entry.get("g"):
                        self.checked_keys.add(entry["k"])
                    else:
                        self.checked_keys.discard(entry["k"])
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

    def put(self, text: str, translated: str, failed: bool = False, checked: bool = False):
        key = self._key(text)
        self.data[key] = translated
        entry = {"k": key, "t": translated}
        if failed:
            entry["f"] = 1
            self.failed_keys.add(key)
        else:
            self.failed_keys.discard(key)
        if checked:
            entry["g"] = 1
            self.checked_keys.add(key)
        else:
            self.checked_keys.discard(key)
        self._fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        # flush por entrada: el costo es despreciable al lado de la generación
        # (~0.4 s por texto) y garantiza que el progreso quede en disco.
        self._fh.flush()

    def close(self):
        if self._fh:
            self._fh.close()


# ─── Modelo ────────────────────────────────────────────────────────────────────

class Translator:
    """Traduce listas de textos con batching continuo (BatchGenerator de mlx_lm):
    mantiene BATCH_SIZE secuencias activas y, cuando una termina, la guarda en la
    caché y entra la siguiente (docstring, punto 3).

    El modelo se carga recién al primer uso: si todo ya está en la caché, el
    script termina sin tocar la GPU."""

    def __init__(self, src_lang: str, tgt_lang: str, cache: TranslationCache):
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang
        self.cache = cache
        self.model = None
        self.tokenizer = None
        self.stop_ids: list[int] = []
        self.generated = 0  # textos traducidos en esta ejecución
        # Comienzo común de todos los prompts y su KV cache (docstring, punto 14)
        self.prefix: list[int] = []
        self.prefix_cache = None

    def _load(self):
        # Import diferido: build_epub.py importa este módulo y no debe cargar
        # mlx (ni inicializar la GPU) para armar un EPUB.
        from mlx_lm import load as mlx_load
        print(f"[model] Cargando {MODEL_NAME}...", flush=True)
        t0 = time.time()
        self.model, self.tokenizer = mlx_load(MODEL_NAME)
        # Gemma termina el turno con <end_of_turn>, que no está en eos_token_ids.
        # Sin esto la generación seguía hasta max_tokens produciendo tokens que
        # luego se descartaban: era la principal causa de lentitud (docstring, punto 1).
        stop = set(self.tokenizer.eos_token_ids)
        eot = self.tokenizer.convert_tokens_to_ids(END_OF_TURN)
        if isinstance(eot, int) and eot != self.tokenizer.unk_token_id:
            stop.add(eot)
        self.stop_ids = sorted(stop)
        self._build_prefix_cache()
        print(f"[model] Listo ({time.time() - t0:.1f}s)\n", flush=True)

    def _prompt(self, text: str, system: str | None = None) -> tuple[list[int], int]:
        """Devuelve (tokens del prompt, max_tokens para esta salida).

        TranslateGemma recibe los idiomas como campos del mensaje (no como una
        instrucción en texto libre); su plantilla de chat arma el prompt. Las
        notas de traducción que apliquen al texto se insertan en él. Un modelo
        general ("chat") recibe instrucciones de traductor como mensaje de
        sistema, con las notas al final, y el razonamiento desactivado.
        `system` reemplaza las instrucciones de traductor (revisión de
        concordancia); en ese caso no se agregan notas."""
        block = "" if system else self.cache.notes_block(text)
        n_in = len(self.tokenizer.encode(text))
        max_tokens = int(n_in * MAX_TOKENS_FACTOR) + MAX_TOKENS_MARGIN
        if MODEL_KIND == "chat":
            system = (system or CHAT_SYSTEM_PROMPT).format(
                src=lang_name(self.src_lang), tgt=lang_name(self.tgt_lang),
                quotes=TARGET_QUOTES.get(self.tgt_lang.split("-")[0].lower(), ""))
            if block:
                system += "\n\n" + block
            # enable_thinking=False: sin esto Gemma 4 "piensa" antes de responder
            # y gasta el límite de tokens (en la prueba, 52 de 52 salidas cortadas)
            prompt = self.tokenizer.apply_chat_template(
                [{"role": "system", "content": system}, {"role": "user", "content": text}],
                add_generation_prompt=True, enable_thinking=False)
            return prompt, max_tokens
        messages = [{
            "role": "user",
            "content": [{
                "type": "text",
                "source_lang_code": self.src_lang,
                "target_lang_code": self.tgt_lang,
                "text": text,
            }],
        }]
        if block:
            # Con notas se renderiza la plantilla como texto, se insertan y se
            # tokeniza (la plantilla ya incluye <bos>). Sin notas, el camino de
            # siempre: el prompt queda idéntico al de antes.
            rendered = self.tokenizer.apply_chat_template(messages, tokenize=False,
                                                          add_generation_prompt=True)
            prompt = self.tokenizer.encode(insert_notes(rendered, block),
                                           add_special_tokens=False)
        else:
            prompt = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True)
        # max_tokens proporcional a la entrada (docstring, punto 4): holgado para
        # una traducción normal, pero acota cuánto puede durar un bucle.
        return prompt, max_tokens

    def _build_prefix_cache(self):
        """Procesa una sola vez el comienzo común de los prompts (docstring,
        punto 14). El comienzo se obtiene comparando prompts de textos distintos:
        así sirve para cualquier plantilla sin conocer su formato."""
        import mlx.core as mx
        from mlx_lm.models.cache import make_prompt_cache
        samples = [self._prompt(t)[0] for t in ("Erster Text.", "zweiter", "»Dritter«")]
        n = 0
        while all(n < len(p) - 1 and p[n] == samples[0][n] for p in samples):
            n += 1
        if n < 8:  # no vale la pena
            return
        cache = make_prompt_cache(self.model)
        self.model(mx.array([samples[0][:n]]), cache=cache)
        mx.eval([c.state for c in cache])
        self.prefix, self.prefix_cache = samples[0][:n], cache

    def translate_many(self, texts: list[str], failed: set[str],
                       system: str | None = None, save=None):
        """Traduce `texts` y guarda cada resultado en la caché apenas termina.
        Si la salida es mala (bucle, cortada, demasiado larga) se reintenta una vez
        con penalización de repetición y el doble de max_tokens; si vuelve a
        fallar se guarda el texto original marcado como fallo (se reintenta en
        la próxima ejecución). Los textos con error se agregan a `failed`.

        Con `system` y `save(texto, resultado, fallo)` sirve para otras pasadas
        sobre el modelo (la revisión de concordancia): otro prompt y otra forma
        de guardar el resultado."""
        import mlx.core as mx
        from mlx_lm.generate import BatchGenerator
        from mlx_lm.sample_utils import make_logits_processors
        if self.model is None:
            self._load()
        retry_processors = make_logits_processors(
            repetition_penalty=RETRY_REPETITION_PENALTY,
            repetition_context_size=RETRY_REPETITION_CONTEXT)
        # Pila invertida: pop() saca del final en O(1) y respeta el orden original
        # (orden de lectura). Lo que se agrega al final sale primero (los
        # reintentos se atienden de inmediato).
        # Ventanas en orden de lectura; dentro de cada una, de mayor a menor largo:
        # los textos de largo parecido comparten batch (docstring, punto 14).
        window = BATCH_SIZE * WINDOW_BATCHES
        texts = [t for i in range(0, len(texts), window)
                 for t in sorted(texts[i:i + window], key=len, reverse=True)]
        queue: list[tuple[str, int]] = [(t, 0) for t in reversed(texts)]  # (texto, intento)
        # uid de BatchGenerator -> (texto, intento, tokens generados hasta ahora)
        active: dict[int, tuple[str, int, list[int]]] = {}
        total, done, kept_original = len(texts), 0, 0
        start = last_report = time.time()
        batch = BATCH_SIZE  # se reduce si la GPU se queda sin memoria
        gen = None

        def feed():
            """Rellena los lugares libres del batch. Se llama después de cada paso
            de generación: así ningún lugar queda esperando al párrafo más largo
            (lo que hace "continuo" al batching). Los textos entran de a
            ADMIT_GROUP: procesar 4 prompts juntos cuesta casi lo mismo que
            procesar 1, así que conviene esperar a tener 4 lugares libres."""
            if active and batch - len(active) < min(ADMIT_GROUP, batch, len(queue)):
                return
            while queue and len(active) < batch:
                text, attempt = queue.pop()
                try:
                    prompt, max_tokens = self._prompt(text, system)
                except Exception as e:
                    print(f"    ⚠ Error preparando prompt: {e}", flush=True)
                    failed.add(text)
                    continue
                # El reintento tiene el doble de margen: si la primera salida se
                # cortó por max_tokens siendo una traducción legítimamente larga,
                # repetir con el mismo límite la cortaría otra vez.
                max_tokens *= 1 + attempt
                # Penalización solo en el reintento: aplicada siempre, también
                # castigaría repeticiones legítimas en traducciones correctas.
                processors = [retry_processors] if attempt else None
                # Si el prompt empieza con el prefijo común, parte de una copia de
                # su KV cache y solo se procesa el resto. Con notas de traducción
                # el comienzo es otro y se procesa entero.
                caches = None
                n = len(self.prefix)
                if self.prefix_cache is not None and prompt[:n] == self.prefix:
                    prompt, caches = prompt[n:], [copy.deepcopy(self.prefix_cache)]
                uid = gen.insert([prompt], [max_tokens], caches=caches,
                                 logits_processors=processors)[0]
                active[uid] = (text, attempt, [])

        def step():
            """Avanza un token en TODAS las secuencias activas (los pesos se leen
            una vez por paso y sirven a todo el batch) y guarda las que terminan."""
            nonlocal done, kept_original, last_report
            for r in gen.next_generated():
                text, attempt, tokens = active[r.uid]
                if r.finish_reason != "stop":
                    tokens.append(r.token)
                if r.finish_reason is None:
                    continue
                del active[r.uid]
                result = unwrap_math(text, clean_output(self.tokenizer.decode(tokens)))
                problem = ("cortada por max_tokens" if r.finish_reason == "length"
                           else output_problem(text, result))
                if problem and attempt == 0:
                    if not cased_fragment(text) or save:
                        print(f"    ⟳ Reintento ({problem}): {text[:60]!r}...", flush=True)
                    queue.append((text, 1))
                    continue
                if problem and cased_fragment(text) and not save:
                    # Fragmento sin traducción posible: queda igual, sin fallo
                    print(f"    · Se deja igual (sin traducción posible): {text!r}", flush=True)
                    result, problem = text, None
                elif problem:
                    print(f"    ⚠ Se conserva el original ({problem}): {text[:60]!r}...",
                          flush=True)
                    result = text
                    kept_original += 1
                    failed.add(text)
                # Se guarda apenas termina, sin esperar al resto del batch.
                # Un fallo se guarda marcado: sirve para armar el libro, y
                # la próxima ejecución lo vuelve a intentar.
                if save:
                    save(text, result, bool(problem))
                else:
                    self.cache.put(text, result, failed=bool(problem))
                    self.generated += 1
                done += 1
                now = time.time()
                if now - last_report >= PROGRESS_EVERY_S or done == total:
                    last_report = now
                    eta = (now - start) / done * (total - done)
                    print(f"      {done}/{total} textos  "
                          f"({done / (now - start) * 60:.0f}/min, ETA ~{eta / 60:.0f} min)",
                          flush=True)

        while queue or active:
            # completion_batch_size: secuencias generando a la vez (lo que acelera).
            # prefill_batch_size: prompts que se procesan juntos al entrar; el
            # prefill ya es eficiente por sí solo (procesa todo el prompt en
            # paralelo), así que agruparlos de a 8 basta y evita picos de memoria
            # con prompts largos.
            gen = BatchGenerator(self.model, stop_tokens=[[t] for t in self.stop_ids],
                                 completion_batch_size=batch,
                                 prefill_batch_size=min(batch, 8))
            try:
                feed()
                while active:
                    step()
                    feed()
            except RuntimeError as e:
                # Sin memoria en la GPU: lo terminado ya está en la caché. Lo que
                # estaba en curso vuelve a la cola (en su orden) y se sigue con
                # la mitad de secuencias en paralelo.
                if not is_oom(e) or batch == 1:
                    raise
                queue.extend((text, attempt) for text, attempt, _ in
                             reversed(list(active.values())))
                active.clear()
                batch = max(1, batch // 2)
                print(f"    ⚠ GPU sin memoria: se sigue con batch {batch}", flush=True)
            finally:
                gen.close()
                gen = None
                mx.clear_cache()  # devuelve al sistema la memoria del batch
        if kept_original and not save:
            print(f"    ⚠ {kept_original} textos quedaron en el idioma original (ver arriba); "
                  "se reintentan al relanzar")


# ─── Utilidades de texto ───────────────────────────────────────────────────────

def split_ws(text: str) -> tuple[str, str, str]:
    """Separa (espacio inicial, núcleo, espacio final)."""
    core = text.strip()
    if not core:
        return text, "", ""
    start = text.index(core)
    return text[:start], core, text[start + len(core):]


def has_letters(text: str) -> bool:
    return any(c.isalpha() for c in text)


def output_problem(src: str, out: str) -> str | None:
    """Motivo por el que una traducción parece mala, o None si parece correcta.

    Heurísticas baratas para los fallos reales observados (docstring, punto 9):
    - la misma palabra 8+ veces seguidas: bucle de la decodificación greedy;
    - salida > 3x el original + 50: el modelo "explica" en vez de traducir
      (pasa con fragmentos cortos como "th" o "WiE ES"). En el libro de prueba
      ninguna traducción normal de más de 40 caracteres superó 1.9x; el margen
      evita falsos positivos en textos cortos. Crece con el largo del original
      (10 + 4 por carácter, hasta 50): con un margen fijo, «th» → «Please
      provide the text you would like me to translate.» (55) pasaba.
    Un relleno apenas más largo que el original («And these:» → «Please
    provide…») no se puede distinguir así sin marcar traducciones buenas (los
    compuestos alemanes dan 3-4 palabras por una): lo evita el prompt, que pide
    traducir o copiar los fragmentos sin sentido en vez de pedir más texto.
    Se usa al generar y también al leer la caché, para corregir entradas malas
    de ejecuciones anteriores. Sobre las 3237 traducciones del libro de prueba
    marcó solo los 3 casos malos reales.
    """
    if not out:
        return "salida vacía"
    if re.search(r"\b(\w+)(?:\W+\1\b){7,}", out):
        return "bucle de repetición"
    # El margen crece con el original hasta MAX_OUTPUT_MARGIN: un fragmento de
    # 2 letras no puede dar 55 caracteres («th» → «Please provide the text you
    # would like me to translate.» pasaba con el margen fijo de 50)
    if len(out) > len(src) * MAX_OUTPUT_RATIO + min(MAX_OUTPUT_MARGIN, 10 + 4 * len(src)):
        return "salida demasiado larga"
    # Fórmulas reescritas en LaTeX («$f(n) = n$», «\pmod p»): en un libro de
    # matemáticas el modelo lo hacía con párrafos enteros
    if any(re.search(pat, out) and not re.search(pat, src) for pat in LATEX_MARKS):
        return "fórmulas en LaTeX"
    return None


LATEX_MARKS = (r"\$", r"\\[A-Za-z]{2,}")
INLINE_MATH_RE = re.compile(r"\$([^$\\\n]{1,60})\$")


def unwrap_math(src: str, out: str) -> str:
    """Quita el $…$ que el modelo agrega a una fórmula simple («funciones $f$»)
    si el original no tiene $. Lo que sigue en LaTeX (\\pmod…) lo marca
    output_problem."""
    return out if "$" in src else INLINE_MATH_RE.sub(r"\1", out)


def math_fragment(node: NavigableString) -> bool:
    """¿Trozo de fórmula, que no se traduce? En cursiva, superíndice o
    subíndice y sin ninguna palabra de dos letras o más: «i» (de aᵢ), «f (»,
    «(a». Solo, el modelo los traducía: el subíndice i salía «yo»."""
    return (any(p.name in ("em", "i", "var", "sub", "sup") for p in node.parents if p.name)
            and not re.search(r"[^\W\d_]{2}", str(node)))


def is_skipped(node) -> bool:
    """¿Texto que no se traduce? (estilos, scripts... o un elemento en línea
    oculto, como el número de página <span hidden>i</span>: se traducía «yo»)"""
    return any(p.name in SKIP_TAGS or hidden_inline(p) for p in node.parents if p.name)


def hidden_inline(tag: Tag) -> bool:
    """Elemento en línea oculto. Las listas ocultas de nav.xhtml no cuentan:
    no se ven en la página, pero el lector las muestra en su índice."""
    return tag.name in INLINE_TAGS and tag.has_attr("hidden")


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


def cased_fragment(text: str) -> bool:
    """¿Es un fragmento corto de un alfabeto con mayúsculas («th», «U-ewe»)?
    Si el modelo no logra traducirlo ni en el reintento, queda igual y sin
    marca de fallo (docstring, punto 18). En chino o japonés 8 caracteres son
    una frase: ahí un fallo es un fallo de verdad y se reintenta."""
    letters = [c for c in text if c.isalpha()]
    return (len(text) <= UNTRANSLATABLE_MAX_CHARS
            and all(c.lower() != c.upper() for c in letters))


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
    # Sin texto donde ponerla (no debería pasar): se pierde solo el estilo


def cased_letter(ch: str) -> bool:
    """¿Es una letra de un alfabeto con mayúsculas (latino, cirílico, griego...)?"""
    return ch.isalpha() and ch.lower() != ch.upper()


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


class PdfLayout(NamedTuple):
    heads: frozenset[str]     # cabeceras de página (clave de pdf_key)
    suffixes: frozenset[str]  # cabeceras que quedaron pegadas al final de un párrafo
    sections: frozenset[str] = frozenset()  # ids donde empieza una sección (índice NCX)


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


def starts_lower(text: str) -> bool:
    """¿Empieza con minúscula? (continúa el párrafo anterior)"""
    first = next((c for c in text if not c.isspace()), "")
    return cased_letter(first) and first.islower()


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
# agrega build_epub.py (PDF_LAYOUT_CSS)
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


# ─── Extracción EPUB ───────────────────────────────────────────────────────────

def extract_epub(epub_path: Path, src_dir: Path):
    """Descomprime el EPUB una sola vez. src/ nunca se modifica: es la fuente
    de verdad tanto para planificar la traducción como para armar el EPUB."""
    if (src_dir / "mimetype").exists():
        print(f"[extract] Ya existe en {src_dir}, skip.")
        return
    src_dir.mkdir(parents=True, exist_ok=True)
    print(f"[extract] {epub_path.name} → {src_dir}")
    with zipfile.ZipFile(epub_path) as zf:
        zf.extractall(src_dir)
    count = sum(1 for f in src_dir.rglob("*") if f.is_file())
    print(f"[extract] {count} archivos.")


# ─── Estructura del EPUB ───────────────────────────────────────────────────────

def book_dirs(input_epub: Path) -> tuple[Path, Path]:
    """(work_dir, src_dir) del libro."""
    work_dir = WORK_ROOT / input_epub.stem
    return work_dir, work_dir / "src"


def model_file(work_dir: Path) -> Path:
    return work_dir / "modelo.txt"


def remembered_model(input_epub: Path) -> str | None:
    """Modelo con el que se tradujo este libro la última vez (o None). Lo usan
    los tres scripts por defecto, para que build_epub.py busque en la caché las
    traducciones del mismo modelo que las hizo."""
    f = model_file(book_dirs(input_epub)[0])
    return f.read_text(encoding="utf-8").strip() if f.exists() else None


def resolve_model(input_epub: Path, requested: str | None) -> str:
    """--modelo si se indicó; si no, el recordado para el libro; si no, el default."""
    remembered = remembered_model(input_epub)
    repo = select_model(requested or remembered or DEFAULT_MODEL)
    if requested and remembered and repo != remembered:
        print(f"⚠ Este libro se tradujo antes con {remembered}; con {repo} se traduce "
              "de nuevo (las traducciones anteriores quedan en la caché).")
    return repo


def cache_path(work_dir: Path, src_lang: str, tgt_lang: str) -> Path:
    return work_dir / f"cache_{src_lang}-{tgt_lang}.jsonl"


def find_opf(src_dir: Path) -> Path:
    container = etree.parse(str(src_dir / "META-INF" / "container.xml"))
    full_path = container.find(".//{*}rootfile").get("full-path")
    return src_dir / unquote(full_path)


def resolve_href(base_file: Path, href: str) -> Path:
    """Ruta absoluta de un href relativo a `base_file` (sin #fragmento)."""
    return Path(posixpath.normpath(str(base_file.parent / unquote(href.split("#")[0]))))


def spine_files(src_dir: Path, include_rest: bool = True) -> list[Path]:
    """HTML en orden de lectura (spine); al final, los HTML fuera del spine.

    El orden importa (docstring, punto 7): traducir siguiendo el spine hace que
    los capítulos se completen de principio a fin, que es lo que necesita un
    EPUB parcial. El orden alfabético de archivos no sirve ("chapter10" va
    antes que "chapter2")."""
    opf = find_opf(src_dir)
    tree = etree.parse(str(opf))
    hrefs = {it.get("id"): it.get("href") for it in tree.iterfind(".//{*}manifest/{*}item")}
    ordered: list[Path] = []
    for ref in tree.iterfind(".//{*}spine/{*}itemref"):
        href = hrefs.get(ref.get("idref"))
        if href:
            path = resolve_href(opf, href)
            if path.suffix.lower() in HTML_EXTENSIONS and path.exists() and path not in ordered:
                ordered.append(path)
    if not include_rest:
        return ordered
    rest = sorted(f for f in src_dir.rglob("*")
                  if f.is_file() and f.suffix.lower() in HTML_EXTENSIONS and f not in ordered)
    return ordered + rest


def find_ncx(src_dir: Path) -> Path | None:
    opf = find_opf(src_dir)
    tree = etree.parse(str(opf))
    for it in tree.iterfind(".//{*}manifest/{*}item"):
        if it.get("media-type") == "application/x-dtbncx+xml":
            return resolve_href(opf, it.get("href"))
    return None


def ncx_label_nodes(ncx_tree) -> list:
    """Elementos <text> de títulos del índice NCX (docTitle y navLabel)."""
    return [t for t in ncx_tree.iterfind(".//{*}text")
            if t.text and has_letters(t.text)]


def opf_title_texts(src_dir: Path) -> list[str]:
    """Títulos del libro en el OPF (<dc:title>). Se piden aparte porque no
    están en ningún HTML: en un EPUB3 sin índice NCX nadie más los pediría y
    build_epub.py dejaría el título en el idioma original."""
    tree = etree.parse(str(find_opf(src_dir)))
    return [split_ws(t.text)[1] for t in tree.iterfind(".//{*}metadata/{*}title")
            if t.text and has_letters(t.text)]


def opf_descriptions(src_dir: Path) -> list[str]:
    """Descripciones del libro en el OPF (<dc:description>), como HTML: el
    lector las muestra en la ficha del libro (translate_fragment)."""
    tree = etree.parse(str(find_opf(src_dir)))
    return [t.text for t in tree.iterfind(".//{*}metadata/{*}description")
            if t.text and has_letters(t.text)]


# ─── Confirmación ──────────────────────────────────────────────────────────────

def is_interactive() -> bool:
    """¿Se puede preguntar al usuario? Requiere terminal en la entrada y en la
    salida (si la salida va a un log, la pregunta no se vería) y que el proceso
    esté en primer plano: un proceso lanzado con `&` que lee la terminal queda
    suspendido por el sistema en vez de fallar."""
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return False
    try:
        return os.getpgrp() == os.tcgetpgrp(sys.stdin.fileno())
    except OSError:
        return False


def describe_notes(input_epub: Path, src_lang: str, tgt_lang: str, notes: list[Note]) -> str:
    files = notes_files(input_epub, src_lang, tgt_lang)
    if not files:
        return f"ninguna (puedes crear {NOTES_DIR.name}/{src_lang}-{tgt_lang}.md)"
    return f"{len(notes)} de " + ", ".join(
        f.relative_to(SCRIPT_DIR).as_posix() if f.is_relative_to(SCRIPT_DIR) else f.name
        for f in files)


def confirm_plan(input_epub: Path, src_lang: str, tgt_lang: str, work_dir: Path,
                 n_files: int, units: int, units_pending: int, texts_pending: int,
                 notes_desc: str, texts_with_notes: int) -> bool:
    """Muestra qué se va a hacer y pregunta si empezar. Sin terminal, termina
    con un error que indica usar -q (nunca se queda esperando una respuesta)."""
    est_min = texts_pending * REF_SECONDS_PER_TEXT / 60
    print("Plan de traducción")
    print(f"  Libro:      {input_epub.name} ({n_files} archivos HTML)")
    print(f"  Idiomas:    {src_lang} → {tgt_lang}")
    print(f"  Modelo:     {MODEL_NAME} (batch {BATCH_SIZE})")
    print(f"  Trabajo:    {work_dir}")
    print(f"  Notas:      {notes_desc}")
    print(f"  Unidades:   {units} en total, {units - units_pending} ya traducidas, "
          f"{units_pending} pendientes")
    print(f"  A traducir: {texts_pending} textos, ~{max(est_min, 1):.0f} min estimados "
          f"(referencia: {REF_SECONDS_PER_TEXT} s/texto en M5 Pro, batch 32)")
    if texts_with_notes:
        print(f"              {texts_with_notes} de ellos llevan notas de traducción "
              "(incluye los que se rehacen por una nota nueva o cambiada)")
    print("  Se puede interrumpir con Ctrl+C y retomar después sin perder lo traducido.")
    if not is_interactive():
        print("\n❌ No hay una terminal para confirmar (¿en segundo plano o con la salida "
              "a un archivo?). Usa -q para empezar sin preguntar.")
        sys.exit(2)
    try:
        answer = input("\n¿Empezar la traducción? [s/N]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return False
    return answer in {"s", "si", "sí", "y", "yes"}


# ─── Revisión de concordancia (docstring, punto 15) ────────────────────────────

_MASC_DET = {"el", "un", "este", "ese", "aquel", "del", "al"}
_SUSPECT_PAIR = re.compile(r"\b(el|un|este|ese|aquel|del|al|la|una|esta|esa|aquella)"
                           r"\s+([a-záéíóúñü]+)\b", re.IGNORECASE)
_FEM_ENDING = re.compile(r"(ción|sión|dad|tad|tud|umbre|ie)$")
_MASC_EXCEPTIONS = {"pie", "tie"}  # masculinos con terminación femenina
_FEM_EXCEPTIONS = {"mano", "foto", "radio", "moto", "libido", "seo", "dinamo", "nao",
                   "polio", "modelo", "soprano", "testigo"}
# Palabras que la revisión puede agregar, quitar o cambiar libremente
_AGREEMENT_WORDS = {"el", "la", "los", "las", "lo", "un", "una", "unos", "unas", "del",
                    "al", "de", "a", "este", "esta", "estos", "estas", "ese", "esa",
                    "esos", "esas", "aquel", "aquella", "aquellos", "aquellas"}


def gender_suspect(text: str) -> bool:
    """¿Hay un artículo seguido de un sustantivo con terminación del otro género
    («el agitación», «la vestíbulo»)? Da falsos positivos («la tengo»): la
    revisión los deja como están."""
    for m in _SUSPECT_PAIR.finditer(text):
        article, noun = m.group(1).lower(), m.group(2).lower()
        if len(noun) < 4:
            continue
        if article in _MASC_DET:
            if _FEM_ENDING.search(noun) and noun not in _MASC_EXCEPTIONS:
                return True
        elif noun.endswith("o") and noun not in _FEM_EXCEPTIONS:
            return True
    return False


def agreement_only(old: str, new: str) -> bool:
    """¿`new` difiere de `old` solo en artículos y terminaciones? Cada cambio
    abarca como mucho 2 palabras, y las que no son artículos conservan sus
    primeras 3 letras («todo aquel» → «toda aquella»)."""
    a, b = old.split(), new.split()
    changes = [(a[i1:i2], b[j1:j2]) for op, i1, i2, j1, j2 in
               difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
               if op != "equal"]
    if len(changes) > 4:
        return False

    def words(ws):
        return [w for w in ws if w.strip(".,;:!?¡¿«»\"'()—-*").lower() not in _AGREEMENT_WORDS]

    for x, y in changes:
        if len(x) > 2 or len(y) > 2:
            return False
        wx, wy = words(x), words(y)
        if len(wx) != len(wy) or any(p[:3].lower() != q[:3].lower() for p, q in zip(wx, wy)):
            return False
    return True


def review_gender(tr: "Translator", cache: TranslationCache, html_files: list[Path],
                  extra_texts: list[str]):
    """Revisa la concordancia de las traducciones sospechosas del libro que aún
    no se revisaron y guarda cada una con la marca "g" (docstring, punto 15)."""
    # traducción -> textos originales que la tienen (normalmente uno)
    pending: dict[str, list[str]] = {}

    def collect(text: str) -> str | None:
        result = cache.get(text)
        if (result and not cache.is_failed(text) and not cache.is_checked(text)
                and gender_suspect(result)):
            pending.setdefault(result, []).append(text)
        return result

    for t in extra_texts:
        collect(t)
    for f in html_files:
        apply_translations(f, collect)
    if not pending:
        return
    print(f"[review] Revisando la concordancia de {len(pending)} textos sospechosos...",
          flush=True)
    fixed = rejected = 0

    def save(translation: str, result: str, problem: bool):
        nonlocal fixed, rejected
        changed = not problem and result != translation
        ok = changed and agreement_only(translation, result)
        fixed += ok
        rejected += changed and not ok
        for text in pending[translation]:
            cache.put(text, result if ok else translation, checked=True)

    tr.translate_many(list(pending), set(), system=REVIEW_SYSTEM_PROMPT, save=save)
    print(f"[review] {fixed} corregidos, {len(pending) - fixed - rejected} sin cambios"
          + (f", {rejected} descartados (cambiaban algo más que la concordancia)"
             if rejected else "") + ".", flush=True)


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


# ─── Pipeline ──────────────────────────────────────────────────────────────────

def apply_translations(html_file: Path, lookup: Lookup, quotes: str | None = None):
    """Parsea un HTML y aplica las traducciones disponibles.
    Devuelve (soup, texto_original, unidades, unidades_incompletas).

    Lo usan las dos fases: run() para planificar (con un lookup que anota lo que
    falta) y build_epub.py para armar el libro (con cache.get). Compartir el
    código garantiza que las claves pedidas y las buscadas coincidan.
    Con quotes="es" (al armar un libro en español) normaliza las comillas de
    cada unidad (spanish_quotes)."""
    text = html_file.read_text(encoding="utf-8")
    soup = normalize_html(text, book_style(book_root(html_file)))
    units = collect_units(soup)
    incomplete = translate_units(soup, units, lookup, quotes)
    # Los alt no cuentan como incompletos: un libro traducido antes de que se
    # tradujeran se sigue armando entero (con esos alt en el original).
    for tag in soup.find_all(alt=True):
        if not is_skipped(tag):
            translate_alt(tag, lookup)
    return soup, text, len(units), incomplete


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


def run(input_epub: Path, src_lang: str, tgt_lang: str, ask: bool = True) -> bool:
    """Extrae el EPUB y traduce a la caché todo lo que falte.
    Con `ask`, antes de cargar el modelo muestra el plan y pide confirmación.
    Devuelve False si el usuario decide no empezar."""
    work_dir, src_dir = book_dirs(input_epub)
    created_work_dir = not work_dir.exists()
    extract_epub(input_epub, src_dir)

    cache = TranslationCache(cache_path(work_dir, src_lang, tgt_lang), src_lang, tgt_lang,
                             notes=load_notes(input_epub, src_lang, tgt_lang))
    tr = Translator(src_lang, tgt_lang, cache)
    html_files = spine_files(src_dir)
    ncx = find_ncx(src_dir)
    ncx_texts = ([split_ws(t.text)[1] for t in ncx_label_nodes(etree.parse(str(ncx)))]
                 if ncx and ncx.exists() else [])
    title_texts = opf_title_texts(src_dir)
    descriptions = opf_descriptions(src_dir)
    # Glosario de nombres: se crea una vez por libro, antes de planificar, porque
    # cambia qué párrafos hay que traducir (punto 17). TranslateGemma no sigue
    # las instrucciones que hacen falta para crearlo.
    if MODEL_KIND == "chat" and not names_path(input_epub, src_lang, tgt_lang).exists():
        try:
            build_names_glossary(tr, input_epub, src_lang, tgt_lang, html_files,
                                 title_texts + ncx_texts)
        except KeyboardInterrupt:
            cache.close()
            print("\n⏸  Interrumpido. El glosario de nombres se crea al relanzar.")
            sys.exit(130)
        cache.notes = load_notes(input_epub, src_lang, tgt_lang)
    notes = cache.notes
    notes_desc = describe_notes(input_epub, src_lang, tgt_lang, notes)
    if not ask:
        print(f"[notes] {notes_desc}", flush=True)

    # Rondas: cada una recorre el libro con un lookup que anota lo que falta en la
    # caché (en orden de lectura, sin duplicados) y lo traduce. Normalmente basta
    # una; otra ronda solo hace falta si alguna traducción se rehízo y cambió lo
    # que se pide. Máximo 3 para no ciclar.
    start = time.time()
    failed: set[str] = set()
    try:
        for round_no in range(1, 4):
            missing: dict[str, None] = {}  # dict = conjunto que conserva el orden

            def lookup(text: str) -> str | None:
                result = cache.get(text)
                if result is not None and output_problem(text, result):
                    # Traducción mala de una ejecución anterior (antes de existir
                    # la validación): se vuelve a pedir y la nueva la reemplaza.
                    result = None
                # `failed` evita pedir en cada ronda un texto que ya falló en esta.
                # Los que fallaron en una ejecución anterior (guardados con el
                # original) sí se piden de nuevo, una vez por ejecución.
                if (result is None or cache.is_failed(text)) and text not in failed:
                    missing[text] = None
                return result

            # Título del libro y títulos del índice primero (cortos, útiles en un parcial)
            for t in title_texts + ncx_texts:
                lookup_core(t, lookup)
            for d in descriptions:
                translate_fragment(d, lookup)
            total = incomplete = 0
            for f in html_files:
                _, _, n, inc = apply_translations(f, lookup)
                total += n
                incomplete += inc
            if not missing:
                break
            # La confirmación va después de planificar (para mostrar cuánto falta)
            # y antes de cargar el modelo, que es lo costoso.
            if ask and round_no == 1 and not confirm_plan(
                    input_epub, src_lang, tgt_lang, work_dir, len(html_files),
                    total, incomplete, len(missing), notes_desc,
                    sum(1 for t in missing if cache.notes_block(t))):
                cache.close()
                if created_work_dir:
                    shutil.rmtree(work_dir)  # no dejar rastros de un libro que no se tradujo
                print("Cancelado. No se tradujo nada.")
                return False
            print(f"[translate] ronda {round_no}: {total} unidades, "
                  f"{len(missing)} textos pendientes.", flush=True)
            model_file(work_dir).write_text(MODEL_NAME + "\n", encoding="utf-8")
            tr.translate_many(list(missing), failed)
        translated_now = tr.generated
        if tgt_lang.split("-")[0].lower() == "es" and MODEL_KIND == "chat":
            review_gender(tr, cache, html_files, title_texts + ncx_texts)
    except KeyboardInterrupt:
        # Ctrl+C es seguro: todo lo terminado ya está en disco (flush por entrada).
        cache.close()
        print("\n⏸  Interrumpido. El progreso está guardado; relanza el mismo comando para seguir.")
        sys.exit(130)
    cache.close()

    elapsed = time.time() - start
    print(f"\n✅ Traducción terminada en {elapsed / 60:.1f} min "
          f"({translated_now} textos traducidos ahora, {len(failed)} con error)")
    if failed:
        print("   ⚠ Esos textos quedan en el idioma original en el EPUB; "
              "relanza para reintentarlos.")
    return True


def add_model_argument(parser: argparse.ArgumentParser):
    choices = "; ".join(f"{k}: {m.summary}" for k, m in MODELS.items())
    parser.add_argument("--modelo", metavar="MODELO",
                        help=f"alias o repositorio MLX. {choices}. Por defecto, el último usado "
                             f"con este libro, o {DEFAULT_MODEL}")


def main():
    parser = argparse.ArgumentParser(
        description="Extrae y traduce un EPUB con un modelo local (MLX). "
                    "El EPUB se arma con build_epub.py.")
    parser.add_argument("input", type=Path, help="EPUB de entrada")
    parser.add_argument("--src", required=True,
                        help="idioma origen, código ISO (ej. de, en, fr, pt-BR); obligatorio")
    parser.add_argument("--tgt", default=DEFAULT_TARGET_LANG, help="idioma destino (ej. es)")
    parser.add_argument("--batch", type=int, default=BATCH_SIZE,
                        help=f"párrafos en paralelo (default {BATCH_SIZE})")
    add_model_argument(parser)
    parser.add_argument("-q", "--quiet", action="store_true",
                        help="empezar sin mostrar el plan ni pedir confirmación "
                             "(necesario en segundo plano o con la salida a un log)")
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch debe ser >= 1")
    globals()["BATCH_SIZE"] = args.batch  # translate_many lee el valor global

    input_epub = args.input.resolve()
    if not input_epub.exists():
        print(f"❌ No existe: {input_epub}")
        sys.exit(1)

    resolve_model(input_epub, args.modelo)
    print(f"Input:  {input_epub}")
    print(f"Idioma: {args.src} → {args.tgt}")
    print(f"Model:  {MODEL_NAME} (MLX, batch {BATCH_SIZE})")
    print(f"Work:   {book_dirs(input_epub)[0]}\n")

    if not run(input_epub, args.src, args.tgt, ask=not args.quiet):
        return
    tgt = "" if args.tgt == DEFAULT_TARGET_LANG else f" --tgt {args.tgt}"
    print(f"   Para armar el EPUB: .venv/bin/python build_epub.py "
          f"{shlex.quote(str(args.input))} --src {args.src}{tgt}")


if __name__ == "__main__":
    main()
