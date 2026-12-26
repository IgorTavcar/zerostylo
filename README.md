# `stylo_rs`

Zero-NLP native Rust (`abi3-py310` Stable ABI, `rayon`-parallel) acceleration library for the `stylometry` research repository.

## Modules

| Module | Exports | Purpose |
| :--- | :--- | :--- |
| `src/skeleton.rs` | `RustSkeletonTokenizer` | Slovenian `<W>`-skeleton tokenizer & batch chunk packer |
| `src/skeleton_en.rs` | `RustEnglishSkeletonTokenizer` | English `<W>`-skeleton tokenizer & char-hash encoder |
| `src/vert.rs` | `parse_vert_to_text`, `parse_vert_batch` | `.vert` corpus parser |
| `src/cadence.rs` | `compute_mattr`, `compute_cadence_stats` | O(N) sliding-window `MATTR-100` & sentence cadence stats |
| `src/ngrams.rs` | `extract_fixed_vocab_counts` | Parallel fixed-vocabulary char/word n-gram counter |
| **`src/prosody.rs`** | **`extract_prosodic_features`, `extract_prosodic_batch`** | **Zero-parameter 32-channel per-sentence prosodic extractor (`P96` + `dyn96`)** |
| `src/features_v2.rs` | `extract_features_v2_batch` | Unified 9-stream + 27-dense-stat `features_v2` extractor |
| `src/spectrogram.rs` | `extract_spectrogram_soft_batch`, `extract_spectrogram_3scale_batch` | Single- and 3-scale positional spectrogram extractors |
| `src/tfidf.rs` | `fit_tfidf_vocab_rs`, `transform_tfidf_batch_rs`, `fit_standard_scaler_rs`, `standardize_clip_l2_rs` | Language-agnostic word/char TF-IDF & scaling |
| `src/demographics.rs` | `extract_gender_v2_*`, `extract_region_*`, `extract_age_*` | Level A demographic feature extractors |
| `src/classical.rs` | `zscore_by_corpus`, `rank_probit_transform`, `classical_similarity_matrix`, `general_impostors_matrix`, `symz_matrix` | Classical stylometric distance & `SymZ` kernels |
| `src/retrieval.rs` | `symz_topk`, `csls_topk` | Streaming `SymZ` / `CSLS` Top-K retrieval |
| `src/reddit.rs` / `src/reddit_en.rs` | `clean_reddit_comment*`, `clean_reddit_en_comment*` | Slovenian (`H63`) & English Reddit cleaners |

## Prosodic Extractor (`src/prosody.rs`)

Extracts 32 per-sentence Zero-NLP structural/prosodic channels (length/clause/word-len stats, punctuation rates, capitalization/digits/quotes/conjunction/negation starts, Slovenian clitic/FW/particle density & relative positions, and 6 morphological suffix ratios) for up to `max_sents=200` sentences with `>= 3` alphabetic words:

- **`P96` (`float32[96]`):** `[mean(32), std(32), MAD(32)]` — order-blind prosodic dispersion for authorship attribution (zero parameters, zero labels, zero content words).
- **`dyn96` (`float32[96]`):** `[lag1_autocorr(32), lag2_autocorr(32), norm_jump_mean(32)]` clipped to `[-5, 5]` — 1D sequential prosodic dynamics for AI / paraphrase detection.
- **`has_prosody` (`bool` / `uint8`):** `true`/`1` when `n_sents >= min_sents` (default `5`), otherwise both vectors are zeroed.

```python
import stylo_rs

p96, dyn96, has_p = stylo_rs.extract_prosodic_features(text, max_sents=200, min_sents=5)
P96, DYN96, HAS_P = stylo_rs.extract_prosodic_batch(texts, max_sents=200, min_sents=5)
```

## Build & Install

```bash
PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1 maturin build --release \
    --interpreter /home/virostatiq/PycharmProjects/stylometry/.venv/bin/python3

cd /home/virostatiq/PycharmProjects/stylometry
uv pip install --force-reinstall /home/virostatiq/RustroverProjects/stylo/target/wheels/stylo-*.whl
```
