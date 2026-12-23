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

Módulos (en orden de dependencia; ninguno importa a uno posterior):
    config     modelos, prompts, parámetros y rutas (constantes)
    text       utilidades de texto y HTML compartidas
    epub       estructura del EPUB: extracción, OPF, spine, índice, work/
    notes      notas de traducción (punto 12)
    cache      caché JSONL (punto 5)
    llm        modelo MLX y batching continuo (Translator)
    units      unidades de traducción y cómo vuelven al HTML
    pdf        reparación de libros hechos desde PDF (punto 21)
    normalize  normalización del HTML (punto 20)
    book       apply_translations: aplicar la caché a un capítulo
    review     revisión de concordancia (punto 15)
    names      glosario de nombres (punto 17)
    quality    revisión de calidad con el modelo (punto 24)
    pipeline   run(): plan, confirmación, rondas y pasadas extra
    build      armar el EPUB traducido desde la caché
    cli        argumentos y main() de los scripts de la raíz

Sin estado global: el modelo (ModelSpec) y el batch se pasan a run(),
Translator, TranslationCache y build(). translate_epub.py solo extrae y
traduce (a la caché); el EPUB lo arma build_epub.py.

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

2. Modelo cuantizado a 4 bits  (MODELS)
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
    build_epub.py reutiliza este paquete sin cargar el modelo ni la GPU.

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
    eso es el modelo por defecto. El modelo usado se recuerda por libro
    (work/<libro>/modelo.txt) para que build_epub.py busque en la caché las
    traducciones de ese mismo modelo.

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
      agregan clases (estilo en build.py): el texto no cambia.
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
      las pasaba a LaTeX, también en libros sin fórmulas («Chi-2» →
      «$\\chi^{2}$», 4 párrafos de un libro de estadística). El LaTeX simple
      se escribe en Unicode (unwrap_math): $f$ → f, $\\chi^{2}$ → χ²,
      $\\vec{u}$ → u⃗, $\\hat{\\omega}$ → ω̂. Si el original trae los índices
      como <sub>/<sup>, «x_{t}» vuelve a ser «x<sub>t</sub>» (así el párrafo
      no se parte en fragmentos); si no, se usan los índices Unicode (xₜ). Lo
      que no se puede escribir así («\\pmod», «\\frac») se reintenta y, si
      sigue, queda el original (output_problem).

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

24. Revisión de calidad  (quality.py, --sin-revision, --revision-completa)
    Los chequeos mecánicos (punto 9) no ven una traducción bien formada que
    dice otra cosa. Con un modelo "chat", al terminar de traducir y antes de
    la concordancia (así esta revisa también lo retraducido):
    - Por defecto solo van al juez los textos sospechosos (suspect): largo
      anómalo respecto de la mediana del libro, palabras del original que
      siguen en la traducción, números distintos; además, títulos e índice.
      Son 3-4% del libro (~1 min). Revisarlo todo (--revision-completa)
      cuesta algo más de la mitad que traducir: en una muestra de 300 textos,
      de los 35 que marcó el juez estas reglas solo tenían 4. Un error de
      sentido («own agenda» → «su propio ritmo») no deja huella mecánica.
    - Un juez (JUDGE_SYSTEM_PROMPT) recibe original y traducción y responde
      OK o «ERROR: <omission|addition|meaning|untranslated>: <explicación>».
      Con un prompt menos estricto marcaba 95 de 300 textos (sinónimos,
      matices); con el actual, 35.
    - Una confirmación (CONFIRM_SYSTEM_PROMPT, solo sobre lo marcado)
      descarta lo discutible: de esos 35 quedaron 13, la mayoría errores
      reales («Immature play» → «Obra de teatro inmadura»).
    - Lo confirmado se retraduce con el problema y la traducción anterior en
      las instrucciones (QUALITY_FIX, translate_many(feedback=...)) y la
      versión nueva pasa por juez y confirmación: si está bien, reemplaza a
      la anterior; si no, queda la anterior.
    - Lo aprobado se guarda con "q" en la caché apenas llega el veredicto
      (un corte no pierde lo revisado) y no se revisa de nuevo. Lo
      que no se logra corregir queda sin marca (se intenta otra vez al
      relanzar) y va a work/<libro>/revision_<src>-<tgt>.md, que se reescribe
      en cada revisión. El reporte es para el usuario: no hace falta leer
      el libro para saber qué quedó dudoso.

25. EPUB reemplazado por otra versión  (extract_epub, source_outdated)
    src/ se extrae una vez y es la fuente de verdad. Si el usuario reemplaza
    el EPUB por una versión nueva con el mismo nombre, el script seguía con
    la copia vieja sin avisar. Ahora work/<libro>/origen.sha1 guarda la
    huella del EPUB extraído: si cambió, src/ se extrae de nuevo y la caché
    (por texto) reutiliza todo lo que no cambió. En carpetas anteriores a la
    huella decide la fecha (EPUB más nuevo que src/). build_epub.py se niega
    a armar un libro cuyo original cambió sin traducirlo antes.

Uso:
    .venv/bin/python translate_epub.py <entrada.epub> --src <idioma> [--tgt es] [--batch 32] [-q]

Antes de empezar muestra el plan (cuánto falta, tiempo estimado) y pide
confirmación. -q empieza sin preguntar; es obligatorio en segundo plano.

Ejemplos:
    .venv/bin/python translate_epub.py input.epub --src de
    .venv/bin/python -u translate_epub.py input.epub --src de -q > translation.log 2>&1 &
"""
