<!-- wiki-meta: repo=zerostylo | commit=187a22d | built=2026-12-27 | dialect=ASD-STE100-condensed -->
# Runnable examples and synthetic fixtures

<examples>

## Purpose

The `examples/` directory provides 7 self-contained scripts over 11 synthetic English and Slovenian fixtures in `examples/data/`.
Every script runs with zero external datasets and zero NLP dependencies.
`tests/test_examples.py` executes all 7 scripts as regression checks.

## Script catalog

| Script | CLI flags | Primitives exercised | Tested assertion (`tests/test_examples.py`) |
|---|---|---|---|
| `examples/01_authorship_attribution.py` | None | `load_vocab("en_fw")`, `extract_fixed_vocab_counts`, `extract_prosodic_batch(lang_agnostic=True)`, `zscore_by_corpus`, `classical_similarity_matrix("wurzburg_cos")`, `symz_matrix` | `Top-1 Accuracy: 6/6` |
| `examples/02_explainability_and_outliers.py` | None | `extract_prosodic_batch`, `explain_pair`, `extract_sentence_frames` (`lang_agnostic=True` and `False`), `explain_outliers` | Pair header, `Conflict C:`, English splice (`seriously?!` or `crazy mess`), Slovenian essay |
| `examples/03_ai_features_and_normalization.py` | None | `normalize_structured_text`, `extract_ai_distill_batch`, `extract_shuffle_excess_batch`, `EnglishSkeletonTokenizer` with/without `normalize_confusables` | Shapes `(3, 278)`, `(3, 173)`, `(3, 30)`, homoglyph `True` vs `False` |
| `examples/04_benchmark_throughput.py` | `--quick` | Warmup + timed CPU throughput across normalizer, tokenizer, prosody, AI-distill, shuffle-excess and `symz_topk` | Table contains `extract_ai_distill_batch` and `symz_topk` |
| `examples/05_spectrogram_and_plots.py` | `--out-dir`, `--quick` | `extract_spectrogram_soft_batch`, `explain_pair`, `extract_sentence_frames`, 6 throughput benchmarks (requires `matplotlib`) | Writes 3 PNGs `> 10 KB` each (`pytest.importorskip("matplotlib")`) |
| `examples/06_corpus_index_and_crosscheck.py` | None | `CorpusIndex.from_texts`, `save`, `load`, `query_text`, `explain`, `cross_check(mutual_only=True)` | `Workflow A`, `Workflow B`, `Mutual-#1 pairs found: 3` |
| `examples/07_windowed_ai_annotation.py` | `--input`, `--window-sents`, `--plot` | `extract_sentence_frames`, 5-sentence sliding windows, `extract_ai_distill_batch`, `extract_shuffle_excess_batch`, `fit_standard_scaler`, `standardize_clip_l2` | Contains `[FLAGGED` and `[NORMAL`. Optional `--plot` PNG `> 10 KB` |

## Synthetic fixtures (`examples/data/`)

All fixtures are synthetic and contain 1,480 words total.

| File | Words | Style or role | Used by |
|---|---:|---|---|
| `en_academic_a.txt` / `en_academic_b.txt` | 146 / 145 | Formal academic prose pair (long clauses, semicolons, discourse markers) | `01`, `02`, `03` (`a`), `04`, `05`, `06`, `test_index.py` |
| `en_conversational_a.txt` / `en_conversational_b.txt` | 103 / 99 | Informal conversational pair (contractions, hedges, `!`, `?`, `...`) | `01`, `02`, `03` (`a`), `04` (`a`), `05`, `06`, `test_index.py` |
| `en_journalist_a.txt` / `en_journalist_b.txt` | 72 / 75 | Terse wire-style journalism pair (short declarative sentences, dashes, colons) | `01`, `02`, `04` (`a`), `05`, `06`, `test_index.py` |
| `en_spliced_doc.txt` | 170 | Formal academic essay with a 2-sentence informal splice (`Honestly, wait — seriously?! What a crazy mess!!`) | `02`, `05` |
| `en_tech_markdown_a.md` | 94 | YAML frontmatter, Markdown headings, bullet list, fenced Python code block, link | `03`, `04`, `05` |
| `en_tech_markdown_b.md` | 77 | Numbered checklist, blockquote, Markdown link and bold emphasis (not currently referenced by scripts) | Fixture reserve |
| `en_windowed_ai_splice.txt` | 386 | 3-paragraph story: human clock-repair opener, formal LLM-like middle paragraph, human closer | `07` |
| `sl_essay.txt` | 113 | Slovenian essay with `č/š/ž`, em-dash and Unicode ellipsis (`…`) for 32-channel prosody and span tests | `02` |

## Windowed splice architecture (`examples/07_windowed_ai_annotation.py`)

```mermaid
flowchart LR
    T["Raw text"] --> S["extract_sentence_frames -> Unicode spans"]
    S --> W["Sliding windows (W=5 sentences)"]
    W --> F["481d features: track_a (278) + track_b_en (173) + shuffle_excess (30)"]
    F --> M["Medoid cosine distance (standardize_clip_l2)"]
    F --> C["4 within-doc regularity cues (dm_vs_hedge, contractions, slen_cv, syl_mean)"]
    M --> SC["Sigmoid(1.8 * weighted z) -> average per sentence -> contiguous spans"]
    C --> SC
```

- **External classifier hook**: `x_all` (`float32[N_win, 481]`) is ready to pass directly into an external `LightGBM` or `LogisticRegression` booster in place of the heuristic `scores`.
- **Span preservation**: Example 07 passes the raw text directly to `extract_sentence_frames` so `text[c0:c1]` aligns with the original input.
- **Tier thresholds**: `NORMAL` (`< 0.50`), `ELEVATED` (`0.50 <= score < 0.75`), `FLAGGED` (`>= 0.75`).
- **Known cue-label quirk**: `cues["low_excl_quest"]` reads `-(f4_en_p1_rate + f4_en_p2_rate)` (pronoun rates, not `!`/`?`). It is excluded from `raw_score` but enters `cue_means` in the plot header.

## Showcase plots (`assets/`)

| Asset | Generator | Command |
|---|---|---|
| `assets/positional_spectrogram.png` | `examples/05_spectrogram_and_plots.py` | `python examples/05_spectrogram_and_plots.py` |
| `assets/explainability_pair_and_outliers.png` | `examples/05_spectrogram_and_plots.py` | `python examples/05_spectrogram_and_plots.py` |
| `assets/throughput_benchmark.png` | `examples/05_spectrogram_and_plots.py` | `python examples/05_spectrogram_and_plots.py` |
| `assets/windowed_ai_annotation.png` | `examples/07_windowed_ai_annotation.py` | `python examples/07_windowed_ai_annotation.py --plot assets/windowed_ai_annotation.png` |

## Throughput benchmark sizing (`examples/04_benchmark_throughput.py`)

- Default mode replicates 4 base fixtures to `N_docs=2,000` and runs `symz_topk` on `500 x 5,000 x 256d` (`k=20`).
- `--quick` mode scales down to `N_docs=200` and `50 x 500 x 256d` for CI smoke testing.
- Both Example 03 and Example 04 build `EnglishSkeletonTokenizer` with `.` at ID `2`, `,` at ID `18` and `en_fw` words starting at ID `19` to avoid reserved special IDs (`3, 5, 7..17`).

</examples>
