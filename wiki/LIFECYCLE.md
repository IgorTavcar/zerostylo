<!-- wiki-meta: repo=zerostylo | commit=b52777f | built=2026-12-27 | dialect=ASD-STE100-condensed -->
# CorpusIndex lifecycle

<lifecycle>

## Triggers and state

| Trigger | Owner | State |
|---|---|---|
| Import | `python/zerostylo/__init__.py` | Native functions and Python aliases in memory |
| Build | `python/zerostylo/index.py::from_texts` | Vectors, feature names, IDs, metadata and scalers |
| Rank | `python/zerostylo/index.py::_run_topk` | Temporary NumPy arrays |
| Persist | `python/zerostylo/index.py::save` | Three files in the caller's directory |
| Restore | `python/zerostylo/index.py::load` | New in-memory index |

## Build

`python/zerostylo/index.py::CorpusIndex.from_texts` runs synchronously.

1. Reject empty corpora, duplicate string IDs and mismatched input lengths.
2. Resolve a named vocabulary through `python/zerostylo/vocabs.py::load_vocab` or strip and lowercase custom entries.
3. Build [feature rows](./CORE.md) and fit the global scaler.
4. Fit separate scalers for registers with at least two rows.
5. Apply global scaling to singleton registers.
6. Build `_id_to_row` and store contiguous float32 vectors.

## Queries

`python/zerostylo/index.py` caps requests at the pool size.

| Method | Sequence |
|---|---|
| `query_text` | `_encode_one` uses saved settings and a known register scaler or global fallback. Request one extra hit for gaps |
| `query_id` | Resolve ID or raise `KeyError`. Request two extra hits. Remove the source row after scoring |
| `_hits_from_row` | Compute gaps before rounding to five decimals. Return `QueryHit` objects with one-based ranks |
| `explain` | Prefer a matching ID over raw query text. Require a known target ID. Call `explain_pair` |

## Cross-check

`python/zerostylo/index.py::cross_check` returns an empty list for fewer than two rows.

1. Score the full index against itself with diagonal exclusion.
2. Store directed matches and visit each unordered pair once.
3. Require reciprocal first place when `mutual_only=True`.
4. Average both directions when available. Otherwise retain the available score.
5. Apply `min_score` before rounding.
6. Compute conflict from coordinate products and sort `CrossCheckPair` results by descending score.

## Save and recover

`python/zerostylo/index.py::save` writes these outputs in order.

| File | Contents |
|---|---|
| `vectors.npy` (generated) | float16 vectors in ID order |
| `scaler.npz` (generated) | Global mean and standard deviation plus numbered register arrays |
| `meta.json` (generated) | Version 1, IDs, feature names, vocabulary, options, register order and metadata |

`python/zerostylo/index.py::load` restores vectors as float32 without renormalizing them.
It maps `register_names` positions to `reg_{i}_mean` and `reg_{i}_std`.
It does not check the metadata version.

The API exposes no background refresh, cancellation or automatic retry.
`save` writes files separately without atomic replacement.
After interruption, restore a complete snapshot or rebuild from the original texts.
The snapshot omits source texts unless callers include them in metadata.

</lifecycle>
