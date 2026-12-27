<!-- wiki-meta: repo=zerostylo | commit=187a22d | built=2026-12-27 | dialect=ASD-STE100-condensed -->
# Module ownership and interfaces

<skeleton>

## System architecture

```mermaid
flowchart LR
    T["Raw text / Markdown / Vert / Reddit"] --> N["Cleaning: text_norm, vert, reddit, reddit_en"]
    N --> F["Features: prosody, ai_distill, spectrogram, ngrams, tfidf, features_v2, demographics"]
    N --> S["Tokenizers: skeleton, skeleton_en"]
    F --> R["Scoring & Retrieval: classical, retrieval"]
    F --> I["Python CorpusIndex & vocabs"]
    R --> I
    I --> E["Python explain: explain_pair, explain_outliers, conflict_score"]
```

## Build and import paths

| Layer | Owner | Contract |
|---|---|---|
| Native crate | `Cargo.toml` | Rust 2024, `_zerostylo`, `cdylib` and `rlib`, PyO3 `0.24` (`abi3-py310`), `rayon`, `ahash`, `numpy 0.24` |
| Python build | `pyproject.toml` | `maturin` enables `extension-module` and installs `zerostylo._zerostylo` for Python `>= 3.10` |
| PyO3 registry | `src/lib.rs::_zerostylo` | Registers 43 functions with `wrap_pyfunction!` and 2 tokenizer classes with `add_class` |
| Type stubs | `python/zerostylo/_zerostylo.pyi` | PEP 561 stubs (`py.typed`). Verify return types and defaults against Rust ([Workflow](./WORKFLOW-META.md)) |
| Public facade | `python/zerostylo/__init__.py` | Re-exports native symbols, clean aliases (without `_rs` or `Rust` prefix), `__all__` and `__version__` |

## Dependency paths

- `python/zerostylo/__init__.py` -> `zerostylo._zerostylo`, `python/zerostylo/index.py`, `python/zerostylo/explain.py`, `python/zerostylo/vocabs.py`.
- `python/zerostylo/index.py` -> `zerostylo._zerostylo`, NumPy, `explain.py`, `vocabs.py`.
- `python/zerostylo/explain.py` -> NumPy only (zero native imports).
- `python/zerostylo/vocabs.py` -> `importlib.resources` -> `python/zerostylo/data/*.txt`.
- `src/lib.rs` -> 16 Rust modules. Cross-module Rust imports: `cadence.rs` and `demographics.rs` import `skeleton::{is_sl_alpha, sl_to_lower}`. `skeleton.rs`, `skeleton_en.rs` and `ai_distill.rs` import `text_norm`.

## Native owners

| Area | Source | Key exports |
|---|---|---|
| Structured normalization | `src/text_norm.rs` | `normalize_structured_text`, `normalize_structured_text_batch`, internal `fold_confusable` / `is_zws` |
| Corpus and social cleaning | `src/vert.rs`, `src/reddit.rs`, `src/reddit_en.rs` | `parse_vert_*`, `clean_reddit_comment*`, `clean_reddit_en_comment*` |
| Skeleton tokenizers | `src/skeleton.rs`, `src/skeleton_en.rs` | `SkeletonTokenizer` (`RustSkeletonTokenizer`), `EnglishSkeletonTokenizer` (`RustEnglishSkeletonTokenizer`) |
| N-grams and cadence | `src/ngrams.rs`, `src/cadence.rs` | `extract_fixed_vocab_counts`, `compute_mattr`, `compute_cadence_stats` |
| Prosody and spans | `src/prosody.rs` | `extract_prosodic_features`, `extract_prosodic_batch`, `extract_sentence_frames`, `prosody_*_names` |
| AI-distill and shuffle | `src/ai_distill.rs` | `extract_ai_distill_batch`, `extract_shuffle_excess_batch`, `ai_distill_feature_names`, `shuffle_excess_feature_names` |
| Unified v2 and spectrograms | `src/features_v2.rs`, `src/spectrogram.rs` | `extract_features_v2_batch`, `dense_stat_names`, `extract_spectrogram_*_batch`, `spectrogram_structural_names` |
| TF-IDF and scalers | `src/tfidf.rs` | `fit_tfidf_vocab`, `transform_tfidf_batch`, `fit_standard_scaler`, `standardize_clip_l2` |
| Classical and retrieval | `src/classical.rs`, `src/retrieval.rs` | `zscore_by_corpus`, `rank_probit_transform`, `classical_similarity_matrix`, `general_impostors_matrix`, `symz_matrix`, `symz_topk`, `csls_topk` |
| Slovenian demographics | `src/demographics.rs` | `extract_gender_v2_*`, `extract_region_*`, `extract_age_*` |

## Built-in vocabularies (`python/zerostylo/data/`)

`python/zerostylo/vocabs.py` loads 6 bundled word lists (~95 KB total) via `list_vocabs()`, `load_vocab(name)` and `vocab_path(name)`.

| Name | Loaded entries | Non-alpha tokens | Intended use |
|---|---:|---:|---|
| `en_fw` | 313 | 0 | Short English texts (`< 300` words) and default `CorpusIndex` vocab |
| `en_skeleton_1k` | 1,618 | 12 | Recommended English default for essays, articles and books (`>= 500` words) |
| `en_skeleton_8k` | 7,982 | 12 | Entropy-gated English skeleton Transformer vocab and high-precision attribution |
| `sl_invariable` | 191 | 0 | Gender-invariant Slovenian closed-class words (file has 10 `#` comment lines) |
| `sl_tier1` | 1,164 | 81 | Slovenian Tier-1 closed-class and punctuation skeleton vocabulary |
| `sl_tier2` | 1,705 | 81 | Slovenian Tier-2 formal/academic high-DF vocabulary |

Warning: `load_vocab` drops any line starting with `#`, which also omits the literal `#` token from `sl_tier1` and `sl_tier2` ([Diamonds](./DIAMONDS.md)).

## Examples and fixtures

- `examples/01_*.py` through `examples/07_*.py` demonstrate all core workflows without external datasets.
- `examples/data/` contains 11 synthetic English and Slovenian fixtures (1,480 total words) shared by `examples/` and `tests/`.
- `assets/` holds 4 showcase PNGs generated by `examples/05_spectrogram_and_plots.py` and `examples/07_windowed_ai_annotation.py`.
- See [Examples](./EXAMPLES.md) for the complete script and fixture breakdown.

## Input boundaries

| Input | Validation or contract | Owner |
|---|---|---|
| Vocabulary name | Must exist in `_VOCAB_FILES` or raise `KeyError` | `python/zerostylo/vocabs.py::load_vocab` |
| Document IDs | Cast to `str` and require non-empty unique IDs matching `texts` length | `python/zerostylo/index.py::from_texts` |
| Scaler / retrieval matrices | Require C-contiguous `float32` 2D arrays with matching column width | `src/tfidf.rs`, `src/retrieval.rs` |
| Sentence outlier inputs | Require 2D `frames`, matching `spans` row count and matching `feature_names` width | `python/zerostylo/explain.py::explain_outliers` |
| Saved index directory | Keep `vectors.npy`, `scaler.npz` and `meta.json` together from one save | `python/zerostylo/index.py::load` |

</skeleton>
