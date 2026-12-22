# Code style

## Language
- Code identifiers in English. Comments, docstrings and console output currently in Spanish (keep consistent within a file).

## Structure
- Code lives in the `epub_translate/` package; its docstring lists the modules in dependency order (a module never imports a later one). The scripts at the project root are thin entry points into `epub_translate/cli.py`: `translate_epub.py` (extract + translate into cache), `build_epub.py` (builds EPUB from cache), `translate_and_build.py` (both in one process; builds only if the translation finished). `detect_terms.py` is a separate tool that imports the package.
- No mutable module state: the model (`ModelSpec` from `select_model`/`resolve_model`) and the batch size are passed explicitly to `run()`, `Translator`, `TranslationCache(model=...)` and `build()`. Paths that tests patch (`config.WORK_ROOT`, `config.NOTES_DIR`) are read as `config.X`, not imported by name.
- Extra model passes reuse `Translator.translate_many` with another `system` prompt and a `save` callback (gender review, name glossary, quality review in `quality.py`); `feedback` adds a per-text instruction to the translator prompt. Cache flags per entry: `f` failed, `g` gender-checked, `q` quality-checked.
- `mlx_lm` is imported lazily inside `Translator`, so `build_epub.py` never loads the model.
- `epub_translator_colab.ipynb` is a standalone copy of the shared logic (HTML, cache, notes, build) with a transformers backend. When changing that logic in the scripts, apply the same change to the notebook.
- Models: registry `MODELS` in `epub_translate/config.py` (`--modelo` alias or MLX repo). Two prompt modes: `translategemma` (its own template) and `chat` (general model with `CHAT_SYSTEM_PROMPT`, thinking disabled). Default model: `gemma4`, batch 32. The model is part of the cache key; the last one used per book is stored in `work/<book>/modelo.txt` and is the default for all scripts. `work/<book>/origen.sha1` fingerprints the extracted EPUB: a replaced EPUB is extracted again (translations are reused through the cache).
- Translation notes: per-user `notas/<src>-<tgt>.md` (git-ignored, each user writes their own) plus optional per-book `<book>.notas.md` next to the EPUB, plus the generated name glossary `work/<book>/nombres_<src>-<tgt>.md`. Notes that apply to a text are part of its cache key.
- Sections separated by banner comments: `# ─── Name ───...`.
- Design rationale and optimizations are documented in the docstring of `epub_translate/__init__.py` (numbered points); inline comments reference them as "docstring, punto N". Keep both in sync when changing behavior.
- Config as module-level UPPER_CASE constants at the top.
- Paths via `pathlib.Path`, relative to `SCRIPT_DIR`.
- Small top-level functions with type hints on signatures; `main()` parses CLI args with `argparse`.

## Output
- Progress via `print()` with a `[stage]` prefix (`[extract]`, `[notes]`, `[translate]`, `[build]`, `[epub]`); `flush=True` for long-running steps.

## Environment / tools
- Python venv in `.venv/` (deps: beautifulsoup4, lxml, mlx_lm). Run with `.venv/bin/python`.
- Tests with stdlib `unittest` (no extra deps): `.venv/bin/python -m unittest discover tests`. `tests/cases/<problem>/` holds one excerpt per fixed problem (real structure and CSS, rewritten text, `case.json` with the fake model replies and expectations), run end to end by `tests/test_cases.py`; add a case with every fix. `tests/test_units.py` covers HTML fragments with a fake translator; `tests/test_books.py` compares the books in `work/` against snapshots in `tests/snapshots/` (git-ignored; refresh with `UPDATE_SNAPSHOTS=1` after an intended output change). No linter or build step; also verify by opening the EPUB in Apple Books.

## Run
```bash
.venv/bin/python translate_epub.py input.epub --src de                 # shows plan, asks to confirm
.venv/bin/python -u translate_epub.py input.epub --src de -q > translation.log 2>&1 &   # no prompt (required in background)
.venv/bin/python build_epub.py input.epub --src de   # partial or full EPUB from the cache
.venv/bin/python translate_and_build.py input.epub --src de   # translate, then build if finished
```
Working files live in `work/<epub name>/` (`src/` extracted original, `cache_*.jsonl` translation progress, `build/` last built EPUB contents).
