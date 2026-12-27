<!-- wiki-meta: repo=zerostylo | commit=b52777f | built=2026-12-27 | dialect=ASD-STE100-condensed -->
# What zerostylo measures

<essence>

## Thesis

zerostylo measures writing style without a pretrained language model (`README.md`, `Cargo.toml`).
Rust extracts numeric features. Python connects those features to document IDs and source passages (`src/lib.rs`, `python/zerostylo/index.py`).

## Capabilities and limits

| Goal | Mechanism | Limit |
|---|---|---|
| Compare authors | `python/zerostylo/index.py::CorpusIndex` fits scaling on the supplied corpus | Corpus composition affects scores |
| Inspect a match | `python/zerostylo/explain.py::explain_pair` ranks feature contributions | Cosine and L1 explain vector comparisons, not authorship probabilities |
| Locate a style change | `src/prosody.rs::extract_sentence_frames` preserves character spans | `python/zerostylo/explain.py::explain_outliers` needs at least two frames |
| Study AI writing signals | `src/ai_distill.rs::extract_ai_distill_batch` returns two feature blocks | The package supplies no trained classifier (`README.md`) |

## Cold start

1. Choose vocabulary and prosody settings in `python/zerostylo/index.py::from_texts`.
2. Follow `_extract_raw_features` to word counts and prosody.
3. Follow `_run_topk` into `src/retrieval.rs` for ranking.
4. Use `examples/06_corpus_index_and_crosscheck.py` for the complete index example.

## Trade-offs

- `pyproject.toml` requires NumPy at runtime. Local extension builds require Rust and maturin (`README.md`).
- `python/zerostylo/index.py::save` reduces vector storage with float16. Reloading cannot recover discarded precision.
- Language-agnostic prosody still permits English vocabulary features. Set `vocab=None` for prosody alone (`python/zerostylo/index.py::from_texts`).

</essence>
