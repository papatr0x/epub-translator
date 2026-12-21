"""Modelo MLX y traducción por lotes con batching continuo (docstring, puntos 1-4, 9, 14).

Los «puntos» remiten al docstring de epub_translate/__init__.py."""

import copy
import time

from .cache import TranslationCache
from .config import (
    ModelSpec,
    ADMIT_GROUP,
    BATCH_SIZE,
    CHAT_SYSTEM_PROMPT,
    END_MARKERS_RE,
    END_OF_TURN,
    MAX_TOKENS_FACTOR,
    MAX_TOKENS_MARGIN,
    PROGRESS_EVERY_S,
    RETRY_REPETITION_CONTEXT,
    RETRY_REPETITION_PENALTY,
    TARGET_QUOTES,
    THINKING_RE,
    WINDOW_BATCHES,
    lang_name,
)
from .notes import insert_notes
from .text import cased_fragment, output_problem, unwrap_math


def is_oom(e: Exception) -> bool:
    """¿El error es falta de memoria de la GPU (Metal)?"""
    msg = str(e).lower()
    return any(k in msg for k in ("insufficient memory", "out of memory", "unable to allocate"))


def clean_output(text: str) -> str:
    """Quita marcas de control de la salida del modelo."""
    return END_MARKERS_RE.split(THINKING_RE.sub("", text))[0].strip()


# ─── Modelo ────────────────────────────────────────────────────────────────────

class Translator:
    """Traduce listas de textos con batching continuo (BatchGenerator de mlx_lm):
    mantiene `batch` secuencias activas y, cuando una termina, la guarda en la
    caché y entra la siguiente (docstring, punto 3).

    El modelo se carga recién al primer uso: si todo ya está en la caché, el
    script termina sin tocar la GPU."""

    def __init__(self, src_lang: str, tgt_lang: str, cache: TranslationCache,
                 spec: ModelSpec, batch: int = BATCH_SIZE):
        self.spec = spec    # qué modelo y con qué plantilla (config.MODELS)
        self.batch = batch  # secuencias en paralelo (--batch)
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
        # Import diferido: build_epub.py importa este paquete y no debe cargar
        # mlx (ni inicializar la GPU) para armar un EPUB.
        from mlx_lm import load as mlx_load
        print(f"[model] Cargando {self.spec.repo}...", flush=True)
        t0 = time.time()
        self.model, self.tokenizer = mlx_load(self.spec.repo)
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

    def _prompt(self, text: str, system: str | None = None,
                extra: str | None = None) -> tuple[list[int], int]:
        """Devuelve (tokens del prompt, max_tokens para esta salida).

        TranslateGemma recibe los idiomas como campos del mensaje (no como una
        instrucción en texto libre); su plantilla de chat arma el prompt. Las
        notas de traducción que apliquen al texto se insertan en él. Un modelo
        general ("chat") recibe instrucciones de traductor como mensaje de
        sistema, con las notas al final, y el razonamiento desactivado.
        `system` reemplaza las instrucciones de traductor (revisión de
        concordancia); en ese caso no se agregan notas. `extra` se agrega al
        final de las instrucciones (la indicación para retraducir, punto 24)."""
        block = "" if system else self.cache.notes_block(text)
        n_in = len(self.tokenizer.encode(text))
        max_tokens = int(n_in * MAX_TOKENS_FACTOR) + MAX_TOKENS_MARGIN
        if self.spec.kind == "chat":
            system = (system or CHAT_SYSTEM_PROMPT).format(
                src=lang_name(self.src_lang), tgt=lang_name(self.tgt_lang),
                quotes=TARGET_QUOTES.get(self.tgt_lang.split("-")[0].lower(), ""))
            if block:
                system += "\n\n" + block
            if extra:
                system += "\n\n" + extra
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
                       system: str | None = None, save=None,
                       feedback: dict[str, str] | None = None):
        """Traduce `texts` y guarda cada resultado en la caché apenas termina.
        Si la salida es mala (bucle, cortada, demasiado larga) se reintenta una vez
        con penalización de repetición y el doble de max_tokens; si vuelve a
        fallar se guarda el texto original marcado como fallo (se reintenta en
        la próxima ejecución). Los textos con error se agregan a `failed`.

        Con `system` y `save(texto, resultado, fallo)` sirve para otras pasadas
        sobre el modelo (la revisión de concordancia): otro prompt y otra forma
        de guardar el resultado. `feedback` agrega a las instrucciones de un
        texto una indicación propia (retraducir lo que marcó la revisión de
        calidad, punto 24)."""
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
        window = self.batch * WINDOW_BATCHES
        texts = [t for i in range(0, len(texts), window)
                 for t in sorted(texts[i:i + window], key=len, reverse=True)]
        queue: list[tuple[str, int]] = [(t, 0) for t in reversed(texts)]  # (texto, intento)
        # uid de BatchGenerator -> (texto, intento, tokens generados hasta ahora)
        active: dict[int, tuple[str, int, list[int]]] = {}
        total, done, kept_original = len(texts), 0, 0
        start = last_report = time.time()
        batch = self.batch  # se reduce si la GPU se queda sin memoria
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
                    prompt, max_tokens = self._prompt(text, system, (feedback or {}).get(text))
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
