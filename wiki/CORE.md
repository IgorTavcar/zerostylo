<!-- wiki-meta: repo=zerostylo | commit=b52777f | built=2026-12-27 | dialect=ASD-STE100-condensed -->
# Feature construction and scoring

<core>

## Feature columns

`tests/test_core.py` checks these dimensions against the native name registries.

| Source | Registry | Width per document unless specified |
|---|---|---|
| `src/prosody.rs` | `prosody_feature_names` | Two blocks of 60 with `lang_agnostic=True`, otherwise 96 each |
| `src/ai_distill.rs` | `ai_distill_feature_names` | Track A 278, Track B 173 |
| `src/ai_distill.rs` | `shuffle_excess_feature_names` | 30 |
| `src/features_v2.rs` | `dense_stat_names` | 27 |
| `src/spectrogram.rs` | `spectrogram_structural_names` | 23 structural channels before vocabulary additions and bin expansion |

`src/spectrogram.rs::doc_soft_rate` distributes fine-bin counts through `p_soft` before applying `ln_1p` to scaled counts.

## Index vectors

`python/zerostylo/index.py::_extract_raw_features` builds contiguous float32 rows.

1. Map vocabulary words to column positions.
2. Count word unigrams with `src/ngrams.rs::extract_fixed_vocab_counts`.
3. Compute `log1p(1000 * counts / max(sum(counts), 1))` per row.
4. Prefix vocabulary names with `fw:`.
5. Append only the first prosody block and its matching names when enabled.

The denominator counts vocabulary matches. Unmatched words do not increase it.
Disabling both blocks raises `ValueError`.

`python/zerostylo/index.py::from_texts` fits scaling, then calls `src/tfidf.rs::standardize_clip_l2_rs` with default index clipping at 6.

## Separate TF-IDF path

`src/tfidf.rs::fit_tfidf_vocab_rs` ranks terms by total frequency and breaks ties lexically.
It truncates at `max_features`, then sorts retained terms lexically.
Keep the returned vocabulary and IDF vector together for `transform_tfidf_batch_rs`.

- `N` counts documents. `df` counts documents containing the term.
- `idf = 1 + ln((1 + N) / (1 + df))`.

## Retrieval

`src/retrieval.rs` checks matching widths and copies both input matrices.
Both kernels release the Python interpreter lock with `allow_threads` and parallelize work with Rayon.

| Kernel | Statistics over normalized row dot products | Score for similarity `s` |
|---|---|---|
| `symz_topk` | Row and column means and standard deviations | `0.5 * (z_row(s) + z_column(s))` |
| `csls_topk` | Mean of nearest similarities on each side | `2 * s - query_mean - pool_mean` |

- `exclude_self` compares row positions. Use it only when the query and pool rows align.
- Both kernels return int32 indices and float32 scores. `python/zerostylo/index.py::_run_topk` converts indices to int64.
- Query composition affects column statistics. Splitting a batch can change scores.
- See [Diamonds](./DIAMONDS.md) for the SymZ memory bound.

## Explanations

| Owner | Computation |
|---|---|
| `python/zerostylo/explain.py::explain_pair` | Sum normalized coordinate products for cosine or negative absolute differences for L1 |
| `python/zerostylo/explain.py::compute_conflict_score` | Divide absolute contribution mass by absolute net contribution plus epsilon. Zero mass gives 1 |
| `python/zerostylo/explain.py::explain_outliers` | Zero columns with standard deviation ≤ 1e-6 after centering. Rank by root mean square z-score and filter by maximum absolute z-score |

## Text boundaries

`src/text_norm.rs::normalize_confusables_str` removes selected invisible characters and folds selected lookalikes.
`tests/test_norm_and_homoglyphs.py` checks both tokenizer languages.
Check the specific extraction path before assuming equivalent treatment in `src/ai_distill.rs`.

</core>
