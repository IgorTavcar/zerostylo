<!-- wiki-meta: repo=zerostylo | commit=187a22d | built=2026-12-27 | dialect=ASD-STE100-condensed -->
# Research provenance and empirical guardrails

<research>

## Origin of zerostylo

`zerostylo` (originally developed as the companion Rust library `stylo_rs`) is the zero-parameter, deterministic primitive layer of a dual-language (Slovenian and English) Zero-NLP stylometry research stack.
Every module enforces one core constraint: zero external NLP tools (no POS taggers, no lemmatizers, no dependency parsers, no pretrained language models).
All signals come from closed-class scaffolding, punctuation rhythm, character and affix statistics, positional structure and prosodic dynamics.

```mermaid
flowchart LR
    N["External Zero-NLP neural probes (RoPE Skeleton Transformers, SAE, What<->Where JEPA)"] -->|"Reverse distillation"| R["zerostylo Rust primitives (prosody, ai_distill 451d, shuffle_excess 30d, spectrograms)"]
    R --> S["Standalone model-free triage (CorpusIndex, SymZ, Conflict C, explain_outliers)"]
    R --> G["External lightweight models (LightGBM, LinearSVC, Siamese encoders)"]
```

## Why each primitive exists

| Module | Research finding that motivated the primitive |
|---|---|
| `src/skeleton.rs`, `src/skeleton_en.rs` | Content-blind skeleton tokenization eliminates topic leakage. 4-slot signed char-hash placeholders (`encode_text_with_char_hash`) with an 8,000-token entropy-gated vocab (`en_skeleton_8k`) avoid content-word-obsessed attention heads and resist homoglyph attacks where BPE models collapse |
| `src/spectrogram.rs` | Captures *Where* punctuation, scaffolding and affixes occur across sentence, clause and post scales. Complements non-positional morphosyntax (*What*) and enabled zero-label cross-modal What↔Where JEPA (where LLMs show abnormally low, inverted prediction error) |
| `src/prosody.rs` | Separates order-blind dispersion (`P96`/`P60`: mean/std/MAD) for authorship attribution from 1D sequential dynamics (`dyn96`/`dyn60`: lag-1/lag-2 autocorrelation and normalized jump) for AI and splice detection |
| `src/ai_distill.rs` | Crystallized by neural-guided reverse distillation from skeleton-Transformer and sparse-autoencoder probes. Combines positional profiles, Markov-1/2, LZ78 compressibility, syllable/PIAT rhythm and seeded shuffle-excess to isolate genuine sequential rhythm from bag-of-words counts at ~40k docs/s CPU |
| `src/text_norm.rs` | Built after technical Markdown/RST audits showed that flattening bullet lists without terminal punctuation created artificial run-on sentences and caused severe domain shift between structured Markdown and human prose |
| `src/reddit.rs`, `src/reddit_en.rs` | Data-purity audits showed that removing non-target-language posts, blockquotes and URL-matched news headlines produced dramatic cross-register recall gains |
| `src/demographics.rs` | Supplies zero-NLP Level A streams for inflection-free Slovenian gender profiling (`sl_invariable`), three-pole regional dialect ratios and age/generation ratios |
| `python/zerostylo/explain.py` | Per-feature Conflict Score `C` separates true cross-register matches from impostors (`0.9006` ROC-AUC with zero training). Unicode sentence spans support intrinsic splice auditing |
| `python/zerostylo/index.py` | Per-register standardization (`registers=[...]`) mitigates register anisotropy while streaming `symz_topk` / `csls_topk` avoids `N x N` matrices |

## Downstream benchmark reference

`zerostylo` itself ships zero trained weights.
The table below summarizes published and logged downstream evaluations (`README.md` and local research walkthrough notes) that used `zerostylo` features with zero training or lightweight external linear/GBDT classifiers under strict author-disjoint or speaker-disjoint splits.

| Benchmark | Task | `zerostylo` features + external layer | Reported result | Key takeaway |
|---|---|---|---|---|
| Cross-register Conflict `C` | True vs impostor consensus (`328` pairs) | `compute_conflict_score` (zero training) | `0.9006` ROC-AUC | Low `C` (`~1.0`) flags coherent multi-feature matches |
| RAID (EN, 11 LLMs, 8 attacks) | AI detection (`LOMO` / `LORO` / `Paraphrase` / `Homoglyph`) | `track_a + track_b_en + shuffle_excess` (`481d`) + external `LightGBM` | `0.9902` / `0.8942` / `0.973` / `~1.000` | Zero-parameter Rust features match or beat neural ensembles on unseen LLMs and survive homoglyphs |
| EditLens (EN, 2025 LLMs) | Full AI / subtle AI-editing detection | `481d` features + external `LightGBM` | `0.9928` / `0.8976` AUC (`Llama` OOD `0.9304 / 0.8844`) | Captures editing regularity without neural weights |
| 2026 Technical Markdown audit | Post-shift Claude and Gemini Markdown vs pre-2022 human PEPs | `normalize_structured_text` + `481d` + refreshed `LightGBM` | `0.9958` (Claude) / `0.9997` (Gemini) AUC, `0.7%` PEP FPR `@50%` | Bullet-punctuation normalization fixes structured-doc blind spots |
| SloLitAA (SL literary, 20 authors) | Zero-literary-training authorship (`LOBO` chunk / work Macro-F1) | Function-word rates (`0M` neural) + `LinearSVC` | `0.9608` / `1.0000` (60/60 books) | Archaic closed-class words further lift temporal splits (`0.7012`) |
| siParl 4.0 (SL parliament, 1990–2022) | Speaker-disjoint Age, Ideology and Gender | Function-word rates + external linear probe | Age `r=0.644` (beats TF-IDF), Ideo `0.840` AUC, Gender `0.946` AUC (`0.784` inflection-free) | Random speech-level splitting inflates ideology accuracy by `+11.7` pp. Always split by speaker |

## Empirical guardrails for agents and practitioners

Apply these research-validated lessons when designing pipelines around `zerostylo`:

1. **Keep register scaling coarse, not topical**: Standardize per register (`registers=[...]`), never by narrow topic or academic faculty. Small subgroup statistics hurt generalization.
2. **Keep AI and human-splice tracks separate**: In intrinsic plagiarism workflows, run AI-regularity scoring as a parallel channel rather than blending it linearly into human style-shift scores.
3. **Never split validation by document when authors repeat**: Enforce strict author-disjoint and speaker-disjoint splits, and audit same-topic false-positive rates across different authors.
4. **Treat blind extreme cross-register retrieval as triage**: Matching a formal thesis blindly against `20,000` social accounts is a `Top-200/300` shortlist signal. Narrowing the candidate pool with metadata boosts MRR ~20x.
5. **Normalize Markdown and RST before AI features**: Always call `normalize_structured_text_batch` before `extract_ai_distill_batch` on technical docs, READMEs or structured notes, and calibrate FPR on human prose from the exact same markup format.
6. **Watch for known blind spots**: Heavily human-edited translations (translationese) evade monolingual zero-NLP AI detectors without dedicated bilingual controls. First-language transfer and posting-pattern classifiers are outside this package.
7. **Exploit zero-content-word topic safety**: Content-blind features cut same-topic false positives by `7.6x–9.0x` compared with dense semantic embeddings (BGE-M3 / E5-large) and remain invariant under homoglyph substitution attacks.

</research>
