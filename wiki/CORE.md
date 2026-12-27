<!-- wiki-meta: repo=zerostylo | commit=187a22d | built=2026-12-27 | dialect=ASD-STE100-condensed -->
# Feature construction and scoring

<core>

## Feature blocks and dimensions

`tests/test_core.py` verifies registry lengths against native output arrays.

| Source | Registry | Output shape and dtype | Notes |
|---|---|---|---|
| `src/prosody.rs` | `prosody_feature_names` | `(P, DYN)` each `f32[N, 60]` (`lang_agnostic=True`) or `f32[N, 96]` | Requires `>= min_sents` (default 5) valid sentences (`>= 3` words), else zeros with `has_prosody=0` |
| `src/prosody.rs` | `prosody_frame_names` | `frames: f32[S, 20\|32]`, `spans: list[(int, int)]` | Per-sentence frames with exact Python Unicode char offsets |
| `src/ai_distill.rs` | `ai_distill_feature_names` | `track_a: f32[N, 278]`, `track_b_en: f32[N, 173]` | `track_a` is zero-word universal. `track_b_en` has a known name-alignment bug in F4 ([Diamonds](./DIAMONDS.md)) |
| `src/ai_distill.rs` | `shuffle_excess_feature_names` | `f32[N, 30]` | Seeded xorshift64 excess (diff and z clipped to `[-8, 8]`) over `n_shuffles` permutations |
| `src/features_v2.rs` | `dense_stat_names` | `streams: 9-tuple str`, `dense: f64[N, 27]` | Cast `dense` to `float32` before scalers or retrieval |
| `src/spectrogram.rs` | `spectrogram_structural_names` | `f32[N, n_feat * n_bins]` or 3-scale `(punct, lex_morph)` | 23 structural rows before `words`, `morph_suffixes`, `morph_prefixes`. 3-scale splits at index 20 |
| `src/demographics.rs` | None (fixed layouts) | Gender: 5 streams + `f64[18]` + `f64[27]`. Region: stream + `f32[20]`. Age: stream + `f32[22]` | Slovenian Level A extractors |

## Prosody (`src/prosody.rs`)

- Splits sentences on `[.!?…] + whitespace` or `\n+`. Keeps sentences with `>= 3` word tokens up to `max_sents=200`.
- `P96` / `P60` (order-blind dispersion): `[mean, std, MAD]` across sentences for authorship attribution.
- `dyn96` / `dyn60` (sequential dynamics): `[lag1_autocorr, lag2_autocorr, norm_jump_mean]` clipped to `[-5.0, 5.0]` for AI and splice detection.
- `lang_agnostic=True` keeps channels `0..20`. Channels 17 (`conj_start`) and 18 (`neg_start`) still test Slovenian word lists ([Diamonds](./DIAMONDS.md)).

## AI-distill and shuffle-excess (`src/ai_distill.rs`)

- `track_a` (278d, strictly zero-word, Unicode `is_alphabetic()`):
  - `F1` (`0..134`): 14 within-sentence positional events + 5 within-clause events + 6 symmetry scalars.
  - `F2` (`134..192`): `wlen_stream` (25d) and `shape_stream` (25d) Markov-1/2, per-sentence Markov-1 spread, inter-arrival gaps and LZ78 compressibility + word burstiness (8d).
  - `F3` (`192..240`): sentence self-similarity (8d), higher-order moments and lag-3/4 (24d), clause-length contour (9d), opener/closer entropy and spread (7d).
  - `F5a` (`240..278`): Unicode vowel-cluster syllable rhythm (23d), inter-punctuation PIAT Markov-1 and dispersion (11d), per-sentence lexical diversity (4d).
- `track_b_en` (173d, static English closed-class + confusable folding):
  - `F4` (`0..141`): 17x6 per-sentence prosody/dynamics (102d, zeroed if `< 5` sentences), FW Markov-1/2 (9d), FW/DM positional histograms (10d), 20 closed-class simplexes and anchors.
  - `F5b` (`141..173`): 11-class English morph-skeleton Markov/LZ78 (18d) + 14 punctuation-anchored syntactic boundary ratios.
- `shuffle_excess` (30d): compares observed `wlen`, `shape`, `syl` and sentence-adjacency/lag-1 stats against `n_shuffles` deterministic permutations.

## Skeleton tokenizers (`src/skeleton.rs`, `src/skeleton_en.rs`)

- Both default to `normalize_confusables=True` via `src/text_norm.rs::normalize_confusables_str`.
- Both map out-of-vocabulary content words to placeholder IDs plus length bins (`1..4`) and 4/3/2-char suffix IDs.
- Reserved token IDs must not collide with caller `tok_to_id`:
  - Slovenian `SkeletonTokenizer`: `PAD=0`, `CLS=1`, `W=3`, `W_NUM=4`, `NL=5`.
  - English `EnglishSkeletonTokenizer`: `W=3`, `NL=5`, `W_CAPS=7`, `W_LC_START=8`, `I_LOWER=9`, `NUM_1..NUM_BIG=10..14`, `ORD_DIG=15`, `ELLIPSIS=16`, `DASH_LONG=17`.
- `EnglishSkeletonTokenizer.encode_text_with_char_hash` appends a signed 4-slot FNV-1a char-trigram hash (`int16[T, 4]`, buckets `±1..(n_buckets-1)`) on OOV words only.

## Positional spectrograms (`src/spectrogram.rs`)

- `doc_soft_rate` maps event positions onto 16 fine bins, projects through linear interpolation matrix `p_soft` to `n_bins`, scales per 100 units and applies `ln_1p`.
- `unit` accepts `"sentence"`, `"clause"` or `"tweet"` (newline-delimited lines). `sentence` and `clause` also split on `'¤'`.
- `extract_spectrogram_3scale_batch` concatenates `[sentence, clause, tweet]` and splits at index `N_PUNCT = 20`. `WLEN_SHORT`, `WLEN_MED` and `WLEN_LONG` (`20..23`) belong to `lex_morph_3scale`.

## Index vectors and TF-IDF

`python/zerostylo/index.py::_extract_raw_features` builds contiguous `float32` rows:

1. Count word unigrams with `src/ngrams.rs::extract_fixed_vocab_counts(mode="word")`.
2. Compute `log1p(1000 * counts / max(sum(counts), 1))` per row. Denominator counts only vocabulary matches.
3. Prefix vocabulary columns with `fw:`.
4. Append only the first prosody block (`P60` or `P96`) when `include_prosody=True`.
5. Fit scaling and run `standardize_clip_l2_rs` with default `clip=6.0`.

Separate TF-IDF path (`src/tfidf.rs`):
- `fit_tfidf_vocab_rs` supports `"word"` and `"char_wb"`. It splits on whitespace without lowercasing.
- It ranks terms by total corpus frequency, breaks ties lexically, truncates at `max_features`, then sorts retained terms lexically.
- `idf = 1 + ln((1 + N) / (1 + df))`. `transform_tfidf_batch_rs` L2-normalizes each row.

## Classical metrics and retrieval

`src/classical.rs`:
- `zscore_by_corpus`: column z-score with `std.max(1e-6)` and optional symmetric clip (`clip > 0`).
- `rank_probit_transform`: mid-rank Gaussianization via Acklam inverse normal CDF.
- `classical_similarity_matrix`: `"burrows_l1"`, `"wurzburg_cos"`, `"canberra"`, `"ruzicka"`, `"quadratic_l2"`. Distance metrics return negated values so higher means more similar. `weights` applies only to `burrows_l1`, `wurzburg_cos` and `quadratic_l2`.
- `general_impostors_matrix`: deterministic `splitmix64` feature-subset and impostor sampling from `p`.
- `symz_matrix`: full-matrix symmetric-Z (`std.max(1e-6)`), does not exclude diagonal.

`src/retrieval.rs` (`allow_threads` + Rayon):

| Kernel | Formula for normalized dot product `s` | Single-query (`N_q == 1`) behavior |
|---|---|---|
| `symz_topk` | `0.5 * (z_row(s) + z_col(s))` with `std.max(1e-8)` | `z_col(s) == 0`, reduces to `0.5 * z_row(s)` (no hub suppression) |
| `csls_topk` | `2 * s - r_q - r_p` over top-`k_csls` neighbors | `r_p == s`, reduces to `s - r_q` (no hub suppression) |

- Both kernels return `int32` indices and `float32` scores. `CorpusIndex._run_topk` casts indices to `int64`.
- `exclude_self` compares row indices `i == j`. Use it only when `Q` and `P` rows align.

## Explanations (`python/zerostylo/explain.py`)

| Owner | Computation |
|---|---|
| `explain_pair` | `metric="cosine"`: L2-normalized coordinate products `u_hat * v_hat`. `metric="l1"`: `-abs(u - v)` |
| `compute_conflict_score` | `C = sum(|s_i|) / (|sum(s_i)| + eps)`. `consensus_ratio = |sum(s_i)| / (sum(|s_i|) + eps)`. Zero mass gives `1.0` |
| `explain_outliers` | Centers frames, zeros columns with `std <= 1e-6`, ranks by `rms_z` and keeps rows with `max_abs_z >= z_threshold` |
| `describe_feature` | Decodes 27 dense stats, 32 prosody channels (+6 suffixes), `shuf_*` and `f1_`..`f5b_*`. Other names fall back to generic template |

## Text normalization and social cleaners

- `src/text_norm.rs::normalize_confusables_str` strips 5 zero-width characters (`U+200B/200C/200D/FEFF/2060`) and folds 47 Cyrillic/Greek/IPA lookalikes to Latin. Returns `Cow::Borrowed` when clean.
- `src/text_norm.rs::normalize_structured_text` strips YAML frontmatter, fenced and 4-space code blocks, RST directives/field lists, tables, HTML, URLs (keeping Markdown link anchor text), inline code and emphasis. It appends `.` to unpunctuated headings, blockquotes and list items.
- `src/reddit.rs` and `src/reddit_en.rs` unescape HTML, drop blockquotes and URL-slug-matched headlines, strip Reddit mentions/formatting and return `(cleaned_text, drop_code)` with codes `0..4`. See [Diamonds](./DIAMONDS.md) for code-order differences.

</core>
