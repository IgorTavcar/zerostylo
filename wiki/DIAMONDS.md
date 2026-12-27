<!-- wiki-meta: repo=zerostylo | commit=b52777f | built=2026-12-27 | dialect=ASD-STE100-condensed -->
# Implementation details that affect results

<diamonds>

## [ARCH] Index scaling

- **D-ARCH-01 — Register fallback**
  - **Anchor** — `python/zerostylo/index.py::from_texts` and `python/zerostylo/index.py::_encode_one`
  - **Mechanism** — Only registers with at least two rows receive a scaler. Unknown and singleton registers use global statistics.
  - **Impact** — Supply the original register when comparing re-encoded text with its indexed vector.

- **D-ARCH-02 — Self exclusion depends on row alignment**
  - **Anchor** — `python/zerostylo/index.py::query_id`, `python/zerostylo/index.py::cross_check`, `src/retrieval.rs::symz_topk`
  - **Mechanism** — Native exclusion skips equal positions. A single query occupies position zero regardless of its original row.
  - **Impact** — Preserve post-ranking ID removal for single queries. Native exclusion could hide an unrelated first document.

## [ALGO] Retrieval and column order

- **D-ALGO-01 — SymZ retains per-query statistics**
  - **Anchor** — `src/retrieval.rs::symz_topk`, `row_stats`
  - **Mechanism** — Rayon collects two float64 arrays per query before reduction. Each array spans the entire pool.
  - **Impact** — Budget `16 * queries * pool_size` bytes for these arrays alone. Smaller `k` cannot remove this cost.

- **D-ALGO-02 — Frequency selects terms, lexical order selects columns**
  - **Anchor** — `src/tfidf.rs::fit_tfidf_vocab_rs`
  - **Mechanism** — The fit sorts by frequency, truncates, then sorts lexically before computing IDF.
  - **Impact** — Reordering the vocabulary by frequency breaks alignment with fitted weights.

## [CODE] Unicode handling

- **D-CODE-01 — Python slices use character offsets**
  - **Anchor** — `src/prosody.rs::extract_sentence_frames`, `python/zerostylo/explain.py::explain_outliers`
  - **Mechanism** — Rust trims byte ranges before `byte_to_char_offset` converts both endpoints. Python slices the original string.
  - **Impact** — Pass the same text to both calls. Intermediate normalization can displace snippets.

- **D-CODE-02 — Borrow unchanged text**
  - **Anchor** — `src/text_norm.rs::normalize_confusables_str`
  - **Mechanism** — The initial scan returns `Cow::Borrowed` when no character needs removal or folding.
  - **Impact** — Preserve borrowing to avoid an extra string allocation on unchanged input.

## [META] Test coverage

- **D-META-01 — Optional plot checks**
  - **Anchor** — `tests/test_examples.py`, `.github/workflows/ci.yml`
  - **Mechanism** — Examples 05 and 07 call `pytest.importorskip` for Matplotlib. CI omits Matplotlib from its install command.
  - **Impact** — Install Matplotlib before testing plot changes. Inspect the skip count.

</diamonds>
