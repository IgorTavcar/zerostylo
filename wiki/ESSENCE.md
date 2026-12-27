<!-- wiki-meta: repo=zerostylo | commit=187a22d | built=2026-12-27 | dialect=ASD-STE100-condensed -->
# What zerostylo measures

<essence>

## Thesis

`zerostylo` measures writing style without external NLP tools or pretrained language models (`README.md`, `Cargo.toml`).
Every primitive ignores open-class content semantics and operates on closed-class scaffolding, punctuation rhythm, character and affix statistics, positional structure and prosody.
Rust extracts numeric features and runs parallel retrieval. Python connects vectors to document IDs, feature explanations and source spans (`src/lib.rs`, `python/zerostylo/index.py`).

## Architectural role

`zerostylo` ships zero neural weights and zero trained classifiers.
It serves two roles:

1. Standalone model-free stylometry, pairwise attribution, sentence-outlier tracing and `CorpusIndex` triage on CPU.
2. Fast deterministic feature extraction, text cleaning and content-blind skeleton tokenization for external classifiers and neural encoders.

See [Research](./RESEARCH.md) for the downstream validation benchmarks and reverse-distillation origin of these primitives.

## Capabilities and limits

| Goal | Mechanism | Limit |
|---|---|---|
| Compare authors | `CorpusIndex` standardizes counts and prosody across a supplied corpus | Corpus composition and text length govern variance |
| Suppress hub documents | `symz_topk` and `csls_topk` normalize row and column similarities | Column suppression requires `N_q >= 2` or full-pool `cross_check` ([Diamonds](./DIAMONDS.md)) |
| Inspect a match | `explain_pair` ranks additive feature contributions and Conflict Score `C` | Cosine and L1 explain vector agreement, not authorship probability |
| Locate a style splice | `extract_sentence_frames` maps 20 or 32 channels to exact Unicode spans | `explain_outliers` requires at least 2 valid sentences |
| Study AI writing signals | `extract_ai_distill_batch` and `extract_shuffle_excess_batch` output 481 features | The package ships no trained AI classifier (`README.md`) |
| Handle noisy documents | `normalize_structured_text` and `clean_reddit_*` strip formatting and boilerplate | Aggressive rewriting or code-only input leaves minimal syntax |

## Where zerostylo excels vs struggles

| Regime | Expected behavior | Operational rule |
|---|---|---|
| Same-register prose (`>= 300–500` words) | Strong zero-training discrimination (`en_skeleton_1k` or `en_fw` + `P60`) | Concatenate short posts per author before indexing |
| Large multi-author pools (`1k–100k+`) | Fast triage with Mutual-#1 + low Conflict Score `C` (`~1.0`) | Check `gap_to_next` and corroborate with external evidence |
| Extreme cross-register blind search | Shortlist triage (`Top-200/300`), not reliable top-1 proof | Narrow pools with metadata and pass `registers=[...]` |
| Very short text (`< 100` words or `< 5` sentences) | Prosody returns zeros below `min_sents=5` | Lower `min_sents` or switch to `unit="tweet"` spectrograms and `char_wb` TF-IDF |
| Post-edited translation or heavy rewriting | Flattens individual closed-class and prosodic rhythm | Requires dedicated paired training controls |
| Standalone AI probability on short text | Uncalibrated without an external model | Train an external `LightGBM` or linear model on 481d features and calibrate FPR on target human prose |

## Cold start

1. Run `examples/01_authorship_attribution.py` to trace zero-training attribution.
2. Run `examples/06_corpus_index_and_crosscheck.py` to trace `CorpusIndex` persistence and Mutual-#1 cross-checking.
3. Run `examples/07_windowed_ai_annotation.py` to trace sliding-window 481d extraction and Unicode span annotation.
4. Read [Examples](./EXAMPLES.md) for the full script and fixture map.

## Trade-offs

- Runtime requires only NumPy (`pyproject.toml`). Local builds require Rust `1.85+` and `maturin` (`README.md`).
- `CorpusIndex.save` stores `vectors.npy` in `float16` to cut disk size. Reloading cannot recover lost precision.
- `lang_agnostic=True` drops Slovenian prosody channels 20..32, while default `vocab="en_fw"` still adds English words. Set `vocab=None` for prosody alone.
- `extract_ai_distill_batch` separates language-agnostic `track_a` (278d, zero words) from English `track_b_en` (173d). Use `track_a` alone on non-English corpora.

</essence>
