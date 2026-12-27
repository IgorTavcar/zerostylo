<!-- wiki-meta: repo=zerostylo | commit=b52777f | built=2026-12-27 | dialect=ASD-STE100-condensed -->
# Development and release checks

<workflow>

## Command matrix

Use an active Python environment for local development (`README.md`).
For wheel tests, use a fresh environment with one matching wheel in the output directory.

| Scope | Command | Source |
|---|---|---|
| Local dependencies | `pip install maturin numpy` | `README.md` |
| Rebuild after Rust edits | `maturin develop --release` | `README.md` |
| Native tests | `cargo test` | `.github/workflows/ci.yml` |
| Wheel environment | `python -m pip install --upgrade pip maturin numpy pytest` | `.github/workflows/ci.yml` |
| Build wheel | `maturin build --release --out dist` | `.github/workflows/ci.yml` |
| Install wheel | `python -m pip install --force-reinstall dist/zerostylo-*.whl` | `.github/workflows/ci.yml` |
| Test installed package | `pytest -v tests` | `.github/workflows/ci.yml` |

## Select checks

Run `pytest -v` with the matching test file after rebuilding.

| Change | Test file | Check |
|---|---|---|
| Native exports or dimensions | `tests/test_core.py` | Registry widths, aliases, docstrings, Unicode spans |
| Tokenizer or structured text | `tests/test_norm_and_homoglyphs.py` | Lookalikes, invisible characters, Markdown |
| Packaged word lists | `tests/test_vocabs.py` | Resource loading |
| Contributions or outliers | `tests/test_explain.py` | Explanation output |
| Scaling or persistence | `tests/test_index.py` | Round trip, register scaling, queries and reciprocal matches |
| End-to-end examples | `tests/test_examples.py` | Script output and optional plots |

## Automation

- `.github/workflows/ci.yml` runs on pull requests and pushes to `main` or `master`.
- Native tests precede Linux, macOS and Windows wheel jobs under Python 3.12.
- `.github/workflows/release.yml` accepts `v*` tags and manual dispatch.
- Both triggers can publish to PyPI after wheel and source builds. Only version tags trigger GitHub release updates.
- The release workflow has no test dependency. Check CI before triggering publication.

</workflow>

<meta-data>

## Contracts and drift checks

| Change | Coupled owners | Check |
|---|---|---|
| Version | `Cargo.toml`, `pyproject.toml`, `python/zerostylo/__init__.py` | Compare both versions and `__version__` |
| Native API | `src/lib.rs`, `python/zerostylo/_zerostylo.pyi`, `python/zerostylo/__init__.py` | Compare registration, signatures, aliases and `__all__` |
| Feature order | `src/prosody.rs`, `python/zerostylo/index.py` | Compare names and positions before loading old vectors |
| Windows build | `.github/workflows/ci.yml`, `.github/workflows/release.yml` | Both select Rust 1.88, disable LTO and use 16 codegen units |

## Known documentation differences

- `README.md` and `llms.txt` describe linear pool memory. `src/retrieval.rs::symz_topk` retains two pool-sized arrays per query.
- `python/zerostylo/_zerostylo.pyi` and `src/retrieval.rs` docstrings declare int64 indices. Both native kernels return int32.
- `python/zerostylo/index.py::_run_topk` converts indices to int64. Wrapper tests can miss the native mismatch.
- `llms.txt` describes uniform lookalike protection. `src/ai_distill.rs::extract_one` lowercases raw Track A words and folds Track B words.

</meta-data>
