<!-- wiki-meta: repo=zerostylo | commit=b52777f | built=2026-12-27 | dialect=ASD-STE100-condensed -->
# Module ownership and interfaces

<skeleton>

## Build and import paths

| Layer | Owner | Contract |
|---|---|---|
| Native library | `Cargo.toml` | Rust 2024, `_zerostylo`, `cdylib` and `rlib`, PyO3 `abi3-py310` |
| Packaging | `pyproject.toml` | maturin enables `extension-module` and installs `zerostylo._zerostylo` under Python 3.10+ |
| Registration | `src/lib.rs::_zerostylo` | Register functions with `wrap_pyfunction!` and tokenizer classes with `add_class` |
| Native types | `python/zerostylo/_zerostylo.pyi` | Check declarations against Rust return types |
| Public names | `python/zerostylo/__init__.py` | Imports, aliases, `__all__` and `__version__` |

## Dependency paths

- `python/zerostylo/__init__.py` → `python/zerostylo/index.py` → native extension, NumPy, `python/zerostylo/explain.py` and `python/zerostylo/vocabs.py`.
- `python/zerostylo/vocabs.py` → `importlib.resources` → `python/zerostylo/data/`.
- `src/lib.rs` → Rust modules → PyO3, NumPy bindings, Rayon and ahash (`Cargo.toml`).

## Native owners

| Task | Source | Interface |
|---|---|---|
| Normalize structured text | `src/text_norm.rs` | `normalize_structured_text` |
| Parse corpus or clean comments | `src/vert.rs`, `src/reddit.rs`, `src/reddit_en.rs` | `parse_vert_batch` and language-specific cleaners |
| Tokenize skeletons | `src/skeleton.rs`, `src/skeleton_en.rs` | `RustSkeletonTokenizer`, `RustEnglishSkeletonTokenizer` |
| Count terms and measure diversity | `src/ngrams.rs`, `src/cadence.rs` | `extract_fixed_vocab_counts`, `compute_mattr` |
| Generate feature blocks | `src/features_v2.rs`, `src/ai_distill.rs`, `src/demographics.rs` | Dense statistics, AI signals and Slovenian streams |
| Locate features within documents | `src/prosody.rs`, `src/spectrogram.rs` | Sentence frames and positional bins |
| Fit and transform | `src/tfidf.rs` | TF-IDF vocabulary and standardization |
| Compare vectors | `src/classical.rs`, `src/retrieval.rs` | Full matrices and top-k results |

## Input boundaries

| Input | Check | Owner |
|---|---|---|
| Vocabulary name | Resolve only names in `_VOCAB_FILES` or raise `KeyError` | `python/zerostylo/vocabs.py::load_vocab` |
| Document IDs | Convert to strings before checking uniqueness | `python/zerostylo/index.py::from_texts` |
| Sentence features | Match span count to rows and name count to columns | `python/zerostylo/explain.py::explain_outliers` |
| Saved arrays | Keep metadata and scaler order together | `python/zerostylo/index.py::load` |

See [Workflow](./WORKFLOW-META.md) before changing public names or return types.

</skeleton>
