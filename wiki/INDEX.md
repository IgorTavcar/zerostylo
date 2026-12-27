<!-- wiki-meta: repo=zerostylo | commit=187a22d | built=2026-12-27 | dialect=ASD-STE100-condensed -->
# zerostylo agent wiki

Start here. Follow the task row to the source file and its checks.

## System snapshot

- Rust extracts model-free, zero-NLP writing-style features and ranks vectors through PyO3 in `src/lib.rs`.
- Python exposes the public API, built-in vocabularies, explanations and `CorpusIndex` in `python/zerostylo/`.
- `zerostylo` is the deterministic Rust primitive layer distilled from a dual-language (Slovenian and English) Zero-NLP stylometry stack.
- Keep feature names in exact vector order. `python/zerostylo/explain.py::explain_pair` assigns names by position.
- Compare the header commit with `git rev-parse --short HEAD` before relying on dimensions or contracts.

## Page map

| Page | Tags | Read when |
|---|---|---|
| [Essence](./ESSENCE.md) | `<essence>` | Decide what a score can establish and where methods fail |
| [Research](./RESEARCH.md) | `<research>` | Understand why primitives exist, downstream benchmarks and empirical guardrails |
| [Skeleton](./SKELETON.md) | `<skeleton>` | Locate a module, binding, vocabulary or fixture |
| [Core](./CORE.md) | `<core>` | Change tokenizers, feature blocks, retrieval, cleaners or explanations |
| [Lifecycle](./LIFECYCLE.md) | `<lifecycle>` | Trace `CorpusIndex` build, queries, cross-check and recovery |
| [Examples](./EXAMPLES.md) | `<examples>` | Inspect runnable pipelines, synthetic fixtures, CLI flags and plots |
| [Workflow](./WORKFLOW-META.md) | `<workflow>`, `<meta-data>` | Select tests, audit code-to-doc drift or prepare releases |
| [Diamonds](./DIAMONDS.md) | `<diamonds>` | Investigate subtle math, memory, tokenization, naming or coverage traps |

## Task router

| Change or question | Read first | Check next | Start in |
|---|---|---|---|
| Add a native function | [Skeleton](./SKELETON.md) | [Workflow](./WORKFLOW-META.md) | `src/lib.rs` |
| Change a feature column or name | [Core](./CORE.md) | [Diamonds](./DIAMONDS.md) | `tests/test_core.py` |
| Debug a Unicode span or snippet | [Diamonds](./DIAMONDS.md) | [Core](./CORE.md) | `src/prosody.rs` |
| Change vocabulary lookup or files | [Skeleton](./SKELETON.md) | [Diamonds](./DIAMONDS.md) | `python/zerostylo/vocabs.py` |
| Tune or debug `CorpusIndex` queries | [Lifecycle](./LIFECYCLE.md) | [Diamonds](./DIAMONDS.md) | `python/zerostylo/index.py` |
| Estimate retrieval memory or hubness | [Diamonds](./DIAMONDS.md) | [Core](./CORE.md) | `src/retrieval.rs` |
| Build an AI or splice detector | [Examples](./EXAMPLES.md) | [Research](./RESEARCH.md) | `examples/07_windowed_ai_annotation.py` |
| Clean Markdown, RST or Reddit text | [Core](./CORE.md) | [Diamonds](./DIAMONDS.md) | `src/text_norm.rs` |
| Use skeleton tokenizers with IDs | [Core](./CORE.md) | [Diamonds](./DIAMONDS.md) | `src/skeleton_en.rs` |
| Check a published wheel or release | [Workflow](./WORKFLOW-META.md) | [Skeleton](./SKELETON.md) | `.github/workflows/release.yml` |
