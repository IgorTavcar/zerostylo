# `stylo-rs`

Fast, **model-free**, **zero-NLP** stylometry primitives implemented in Rust (`rayon`-parallel) with Python bindings (`abi3-py310` Stable ABI, NumPy-only runtime dependency).

- **Zero external NLP dependencies:** no POS taggers, lemmatizers, dependency parsers, or pretrained language models.
- **Model-free:** no bundled neural or trained classifier weights — deterministic features, classical metrics, retrieval kernels, and explainability utilities.
- **Language-agnostic + built-in vocabularies:** works on any language out of the box, with curated closed-class and entropy-gated English & Slovenian word lists included (~95 KB total).
- **Homoglyph & formatting robust:** strips zero-width characters, folds Cyrillic/Greek-to-Latin confusables, and normalizes Markdown/RST documents natively in Rust.
- **Dual licensed:** `MIT OR Apache-2.0`.

## Installation

From source (requires Rust `1.85+` and `maturin`):

```bash
pip install maturin numpy
maturin develop --release
```

Prebuilt `abi3` wheels (Python `>= 3.10`) can be built via:

```bash
maturin build --release
pip install target/wheels/stylo_rs-*.whl
```

## Quickstart

### 1. Built-in Vocabularies

```python
import stylo_rs

print(stylo_rs.list_vocabs())
# ['en_fw', 'en_skeleton_1k', 'en_skeleton_8k', 'sl_invariable', 'sl_tier1', 'sl_tier2']

en_fw = stylo_rs.load_vocab("en_fw")
sl_tier2 = stylo_rs.load_vocab("sl_tier2")
```

### 2. Zero-Training Authorship Attribution (`SymZ` / `CSLS` / Classical Delta)

```python
import numpy as np
import stylo_rs

# Extract zero-parameter language-agnostic prosody (P60 + dyn60)
p_docs, d_docs, has_p = stylo_rs.extract_prosodic_batch(docs, lang_agnostic=True)

# Corpus Z-score + classical similarity + symmetric Z normalization
z = stylo_rs.zscore_by_corpus(p_docs, clip=6.0)
sim = stylo_rs.classical_similarity_matrix(z, z, metric="wurzburg")
symz = stylo_rs.symz_matrix(sim)

# Streaming Top-K retrieval for large pools (O(N_pool) thread-local RAM)
top_idx, top_scores = stylo_rs.symz_topk(z[:10], z, k=20, exclude_self=True)
```

### 3. Model-Free Explainability (Pairwise Attribution & Sentence Outliers)

```python
import stylo_rs

# Exact additive feature attribution + Conflict Score C
p_names, _ = stylo_rs.prosody_feature_names(lang_agnostic=True)
report = stylo_rs.explain_pair(z[0], z[1], p_names, metric="cosine", top_k=10, labels=("Doc A", "Doc B"))
print(report.to_markdown())

# Pinpoint anomalous sentences directly in source text using Unicode char spans
frames, spans = stylo_rs.extract_sentence_frames(doc_text, lang_agnostic=True)
f_names = stylo_rs.prosody_frame_names(lang_agnostic=True)
outliers = stylo_rs.explain_outliers(doc_text, frames, spans, f_names, top_k=5)
print(outliers.to_markdown())
```

### 4. Zero-Parameter AI-Detection & Structural-Rhythm Features

```python
import stylo_rs

# Normalize Markdown/RST documents before feature extraction
clean = stylo_rs.normalize_structured_text(markdown_doc)

# track_a: 278d strictly language-agnostic (zero words)
# track_b_en: 173d static English closed-class + morph skeleton
track_a, track_b_en = stylo_rs.extract_ai_distill_batch([clean])
a_names, b_names = stylo_rs.ai_distill_feature_names()

# 30d seeded shuffle-null sequential excess features
shuf = stylo_rs.extract_shuffle_excess_batch([clean], max_sents=200, n_shuffles=5)
```

## Module Overview

| Area | Exports |
| :--- | :--- |
| Text normalization | `normalize_structured_text`, `normalize_structured_text_batch` |
| Skeleton tokenizers | `SkeletonTokenizer`, `EnglishSkeletonTokenizer` (`normalize_confusables=True`) |
| Prosody & spans | `extract_prosodic_features`, `extract_prosodic_batch`, `extract_sentence_frames`, `prosody_frame_names`, `prosody_feature_names` |
| AI-detection primitives | `extract_ai_distill_batch`, `extract_shuffle_excess_batch`, `ai_distill_feature_names`, `shuffle_excess_feature_names` |
| Features & spectrograms | `extract_features_v2_batch`, `dense_stat_names`, `extract_spectrogram_soft_batch`, `extract_spectrogram_3scale_batch` |
| TF-IDF & scaling | `fit_tfidf_vocab`, `transform_tfidf_batch`, `fit_standard_scaler`, `standardize_clip_l2` |
| Classical & retrieval | `zscore_by_corpus`, `rank_probit_transform`, `classical_similarity_matrix`, `general_impostors_matrix`, `symz_matrix`, `symz_topk`, `csls_topk` |
| Cadence & corpus | `parse_vert_to_text`, `parse_vert_batch`, `compute_mattr`, `compute_cadence_stats`, `extract_fixed_vocab_counts` |
| Social cleaners | `clean_reddit_comment`, `clean_reddit_comments_batch`, `clean_reddit_en_comment`, `clean_reddit_en_comments_batch` |
| Demographics (SL) | `extract_gender_v2_*`, `extract_region_*`, `extract_age_*` |
| Built-in vocabs | `list_vocabs`, `load_vocab`, `vocab_path` |
| Explainability | `compute_conflict_score`, `describe_feature`, `explain_pair`, `explain_outliers` |

Legacy `Rust*` and `*_rs` names remain exported at top level for backward compatibility.

## Verified Throughput Benchmarks

Measured with `rayon` release builds on commodity desktop CPU:

| Operation | Throughput | Speedup vs. Python |
| :--- | :---: | :---: |
| `SkeletonTokenizer.encode_batch_chunks` | `703 MB/s` | `71.6×` |
| `extract_prosodic_batch` | `16,270 docs/s` | `67.8×` |
| `extract_ai_distill_batch` | `41,014 docs/s` | `~93×` |
| `extract_shuffle_excess_batch` (`5×` shuffles) | `39,915 docs/s` | `~70×` |
| `clean_reddit_comments_batch` | `292,782 rows/s` | — |
| `extract_gender_v2_batch` | — | `76.9×` |
| `symz_topk` (`1,000 × 10,000 × 256d`) | `0.198 s` | Streaming `O(N_pool)` RAM |

## Development & Testing

```bash
cargo test
pytest -v tests
```

## License

Dual-licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.
