<!-- wiki-meta: repo=zerostylo | commit=187a22d | built=2026-12-27 | dialect=ASD-STE100-condensed -->
# Implementation details that affect results

<diamonds>

## [ARCH] Scaling, retrieval and exclusion

- **D-ARCH-01 — Register fallback on singleton or unknown registers**
  - **Anchor** — `python/zerostylo/index.py::from_texts`, `python/zerostylo/index.py::_encode_one`
  - **Mechanism** — Only registers with at least 2 documents receive a register scaler. Singleton and unknown registers fall back to global `(mean, std)`.
  - **Impact** — Pass the original `register` on `query_text` and `explain`. Do not expect per-register scaling for a 1-document register.

- **D-ARCH-02 — Native self-exclusion compares row indices, not IDs**
  - **Anchor** — `python/zerostylo/index.py::query_id`, `python/zerostylo/index.py::cross_check`, `src/retrieval.rs::symz_topk`
  - **Mechanism** — `exclude_self=True` skips `i == j`. A single query sits at `i = 0` regardless of its pool row.
  - **Impact** — Keep `exclude_self=False` and post-filter by `row_idx` for single-row queries. Enabling native exclusion hides pool row 0.

- **D-ARCH-03 — Single-query SymZ and CSLS disable hubness suppression**
  - **Anchor** — `src/retrieval.rs::symz_topk` (lines 149–162), `src/retrieval.rs::csls_topk` (lines 261–294), `python/zerostylo/index.py::query_text`
  - **Mechanism** — With `N_q == 1`, SymZ column mean equals `s` so `z_col == 0` (`score = 0.5 * z_row`). CSLS pool mean `r_p[j]` equals `s` so `score = s - r_q`.
  - **Impact** — Single-document `query_text` and `query_id` rank identically to raw cosine. Batch multiple queries (`N_q >= 2`) or use `cross_check` to activate hubness suppression.

- **D-ARCH-04 — Reloaded `CorpusIndex` vectors skip L2 renormalization**
  - **Anchor** — `python/zerostylo/index.py::save`, `python/zerostylo/index.py::load`
  - **Mechanism** — `save` quantizes vectors to `float16`. `load` casts back to `float32` without re-normalizing unit length or checking `meta["version"]`.
  - **Impact** — `cross_check` computes `self.vectors[a] * self.vectors[b]` directly, so `float16` rounding slightly shifts norms and Conflict Score `C`.

## [ALGO] Retrieval memory, metrics and alignment

- **D-ALGO-01 — SymZ allocates `O(N_q * N_p)` memory before reduction**
  - **Anchor** — `src/retrieval.rs::symz_topk`, `row_stats`
  - **Mechanism** — Pass 1 collects two `Vec<f64>` pool-sized arrays per query into `row_stats` before summing columns.
  - **Impact** — Budget `16 * N_q * N_p` bytes for `row_stats` alone (for example, `500 x 100,000` needs `800 MB`). Smaller `k` does not lower peak RAM.

- **D-ALGO-02 — TF-IDF selects by frequency but orders columns lexically**
  - **Anchor** — `src/tfidf.rs::fit_tfidf_vocab_rs`
  - **Mechanism** — Fit sorts terms by descending total frequency, truncates at `max_features`, then sorts retained terms lexically before computing IDF.
  - **Impact** — Never re-sort a fitted vocabulary by frequency. Keep the returned `(vocab, idf)` pair together.

- **D-ALGO-03 — Classical `weights` silently ignored by two metrics**
  - **Anchor** — `src/classical.rs::sim_pair_subset`
  - **Mechanism** — `burrows_l1`, `wurzburg_cos` and `quadratic_l2` multiply by `weights`. `canberra` and `ruzicka` ignore `weights` without raising an error.
  - **Impact** — Do not pass feature weights expecting weighted Canberra or Ruzicka scores. Note also that distance metrics return negated values.

- **D-ALGO-04 — 3-scale spectrogram splits at index 20, not 23**
  - **Anchor** — `src/spectrogram.rs::extract_spectrogram_3scale_batch`, `N_PUNCT = 20`, `N_STRUCT = 23`
  - **Mechanism** — `punct_3scale` slices `0..20` (`PUNCT_*`, `TWEET_NL*`, `TOK_*`). `lex_morph_3scale` starts at index 20 (`WLEN_SHORT`, `WLEN_MED`, `WLEN_LONG`, then `words`, suffixes, prefixes).
  - **Impact** — Do not assume `punct_3scale` contains all 23 `spectrogram_structural_names()`.

- **D-ALGO-05 — Track B F4 and F5b feature names are misaligned in `ai_distill.rs`**
  - **Anchor** — `src/ai_distill.rs::extract_one` (lines 1103–1121, 1474), `src/ai_distill.rs::ai_distill_feature_names` (lines 1885–1889, 1935–1936)
  - **Mechanism** — `f4_mat` populates 17 channels (`conj_disc_open`, `neg_open`, `fw_rate`, ..., 6 suffix rates), while `f4_chans` lists 17 different names (`article`, `pron1`, ...). `f5b_en_bnd_open_prep` and `open_pron` are also swapped.
  - **Impact** — Feature values are deterministic for tree/linear training, but interpreting F4 (`0..102`) or F5b (`164..165`) columns via `ai_distill_feature_names()` yields wrong labels. Track B simplexes (`121..141`, e.g., `f4_en_dm_vs_hedge`) are aligned.

- **D-ALGO-06 — `explain_pair(..., metric="l1")` always gives Conflict Score `C ~ 1.0`**
  - **Anchor** — `python/zerostylo/explain.py::explain_pair`, `compute_conflict_score`
  - **Mechanism** — Under `l1`, every contribution is `-|u_i - v_i| <= 0`, so all non-zero signs agree.
  - **Impact** — Use `metric="cosine"` when interpreting Conflict Score `C` as feature-level agreement vs cancellation.

## [CODE] Tokenization, Unicode and cleaners

- **D-CODE-01 — Sentence spans are Python Unicode character offsets**
  - **Anchor** — `src/prosody.rs::extract_sentence_frames`, `python/zerostylo/explain.py::explain_outliers`
  - **Mechanism** — Rust trims whitespace byte ranges and converts endpoints via `byte_to_char_offset`. Python slices `text[cs:ce]`.
  - **Impact** — Pass the exact same string to both functions. Calling `normalize_structured_text` between them shifts character offsets.

- **D-CODE-02 — Whitespace word splitting keeps attached punctuation**
  - **Anchor** — `src/ngrams.rs::extract_fixed_vocab_counts`, `src/tfidf.rs::extract_doc_terms`
  - **Mechanism** — `extract_fixed_vocab_counts(mode="word")` calls `text.to_lowercase().split_whitespace()`. `tfidf.rs` calls `text.split_whitespace()` without lowercasing.
  - **Impact** — Punctuation-attached words (`"however,"`, `"it."`) miss exact word entries in `CorpusIndex` and word TF-IDF. Pre-tokenize with spaces around punctuation if you need punctuation tokens from `en_skeleton_1k`/`sl_tier1` to match.

- **D-CODE-03 — Script and language limits in prosody and skeleton modules**
  - **Anchor** — `src/prosody.rs::is_word_char`, `is_conj_start`, `is_neg_start`, `src/spectrogram.rs::is_sl_en_alpha`
  - **Mechanism** — Word scanning accepts only ASCII letters plus `ČŠŽčšžĆĐćđ`. In `prosody.rs`, channels 17–18 (`conj_start`, `neg_start`) stay active in `lang_agnostic=True` using Slovenian word lists.
  - **Impact** — Non-Latin scripts and accented Western European letters split words in `prosody.rs` and `spectrogram.rs`. Use `src/ai_distill.rs` (`track_a`, Unicode `is_alphabetic()`) for true script-agnostic analysis.

- **D-CODE-04 — Reserved special token IDs in skeleton tokenizers**
  - **Anchor** — `src/skeleton.rs` (lines 6–10), `src/skeleton_en.rs` (lines 6–18)
  - **Mechanism** — Both tokenizers hardcode special IDs (`0..5` in SL, `3, 5, 7..17` in EN). `pack_short_batch` returns `uint16` and drops inputs shorter than 12 tokens.
  - **Impact** — Start caller vocabulary IDs above reserved ranges (examples place `"."` at `2`, `","` at `18`, words at `19+`).

- **D-CODE-05 — Confusable fast path borrows unchanged strings**
  - **Anchor** — `src/text_norm.rs::normalize_confusables_str`
  - **Mechanism** — First scans for any ZWS or mapped lookalike and returns `Cow::Borrowed` when clean.
  - **Impact** — Keep this check to avoid copying clean documents during tokenization.

- **D-CODE-06 — `load_vocab` drops literal `#` tokens from Slovenian vocabularies**
  - **Anchor** — `python/zerostylo/vocabs.py::load_vocab`, `python/zerostylo/data/sl_tier1.txt`, `sl_tier2.txt`
  - **Mechanism** — `load_vocab` ignores any line starting with `#` as a comment, omitting the `#` symbol token in `sl_tier1` (1165->1164) and `sl_tier2` (1706->1705).
  - **Impact** — Read `vocab_path(...)` directly if a downstream Slovenian tokenizer expects `#` as a token.

- **D-CODE-07 — Reddit cleaner drop-code order differs by language**
  - **Anchor** — `src/reddit.rs::clean_single_comment`, `src/reddit_en.rs::clean_single_en`
  - **Mechanism** — `reddit.rs` checks language purity (`code=3`) before `min_words` (`code=4`). `reddit_en.rs` checks `min_words` (`code=4`) before English filtering (`code=3`) and also strips code blocks.
  - **Impact** — Do not compare `code=3` vs `code=4` drop counts directly between Slovenian and English pipelines.

- **D-CODE-08 — `gender_v2` duplicates `inv_density` into slots 3 and 4**
  - **Anchor** — `src/demographics.rs::extract_gender_v2_one` (lines 535–541), `src/features_v2.rs`
  - **Mechanism** — `dense_v2[3]` and `dense_v2[4]` both store `inv_density` because `gender_v2` omits a separate `allowed_words` set.
  - **Impact** — Slot 3 is not general `fw_density` in `extract_gender_v2_*`.

## [META] Test coverage

- **D-META-01 — Optional Matplotlib skips plot tests in CI**
  - **Anchor** — `tests/test_examples.py`, `.github/workflows/ci.yml`
  - **Mechanism** — `test_example_05_plots_quick` and the `--plot` branch of `test_example_07_windowed_ai_annotation` call `pytest.importorskip("matplotlib")`. CI does not install Matplotlib.
  - **Impact** — Install Matplotlib locally before editing examples 05 or 07 and check for skipped tests.

</diamonds>
