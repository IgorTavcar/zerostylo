<!-- wiki-meta: repo=zerostylo | commit=187a22d | built=2026-12-27 | dialect=ASD-STE100-condensed -->
# CorpusIndex lifecycle

<lifecycle>

## Lifecycle flow

```mermaid
flowchart TD
    A["from_texts(texts, ids, vocab, registers)"] --> B["_extract_raw_features (fw rates + P60/P96)"]
    B --> C["Fit global scaler + per-register scalers (n >= 2)"]
    C --> D["standardize_clip_l2_rs -> float32 vectors"]
    D --> E["save(): vectors.npy (f16) + scaler.npz + meta.json"]
    E --> F["load(): restore float32 vectors (no re-L2)"]
    D --> G["query_text / query_id (single-row, no col hub suppression)"]
    D --> H["cross_check (Q=P, exclude_self=True, Mutual-#1 + Conflict C)"]
    D --> I["explain(): explain_pair on stored L2 vectors"]
```

## Triggers and state

| Trigger | Owner | State |
|---|---|---|
| Import | `python/zerostylo/__init__.py` | Native functions, tokenizer classes and clean aliases in memory |
| Build | `python/zerostylo/index.py::from_texts` | `float32` vectors, feature names, IDs, metadata, global and register scalers |
| Rank | `python/zerostylo/index.py::_run_topk` | Temporary NumPy arrays with indices cast from `int32` to `int64` |
| Persist | `python/zerostylo/index.py::save` | Three files written sequentially into the caller directory |
| Restore | `python/zerostylo/index.py::load` | New in-memory `CorpusIndex` instance |

## Build

`python/zerostylo/index.py::CorpusIndex.from_texts` runs synchronously.

1. Reject empty corpora, duplicate string IDs and mismatched lengths across `texts`, `ids`, `registers` and `metadata`.
2. Resolve named vocabularies through `python/zerostylo/vocabs.py::load_vocab` or strip and lowercase custom entries.
3. Build raw [feature rows](./CORE.md) (`log1p` vocabulary rates + optional `P60`/`P96`) and fit the global scaler.
4. When `registers` is supplied, fit separate scalers for each sorted register name with at least 2 rows.
5. Apply global scaling to singleton registers (`count == 1`).
6. Store contiguous `float32` L2-normalized vectors and build `_id_to_row`.

## Queries

`python/zerostylo/index.py` caps `k` requests at the pool size.

| Method | Sequence |
|---|---|
| `query_text` | `_encode_one` applies the matching register scaler or global fallback. Requests `min(top_k + 1, N)` hits to compute `gap_to_next` |
| `query_id` | Resolves `doc_id` or raises `KeyError`. Requests `min(top_k + 2, N)` hits with `exclude_self=False`, then filters `idxs != row_idx` |
| `_hits_from_row` | Computes `gap_to_next` before rounding scores and gaps to 5 decimals. Returns `QueryHit` objects with 1-based ranks |
| `explain` | Checks `target_id` or raises `KeyError`. Treats `query_or_id` as an indexed ID when present, else encodes it as raw text. Calls `explain_pair` on L2-normalized vectors |

Caution: `query_text` and `query_id` pass a single-row matrix (`N_q == 1`) into `symz_topk` or `csls_topk`. Column-side hub suppression collapses when `N_q == 1` ([Diamonds](./DIAMONDS.md)).

## Cross-check

`python/zerostylo/index.py::cross_check` returns an empty list when `len(ids) < 2`.

1. Score `self.vectors` against itself with `exclude_self=True` and `k_eff = min(max(1, top_k), n - 1)`.
2. Store directed `(i, j) -> score` entries and record `top1 = idxs[:, 0]`.
3. Deduplicate into unordered pairs `(a, b)` with `a < b`.
4. Require `top1[a] == b` and `top1[b] == a` when `mutual_only=True`.
5. Average both directed scores when both exist. Otherwise keep the single directed score.
6. Filter by `score >= min_score` before rounding to 5 decimals.
7. Compute Conflict Score `C` from `self.vectors[a] * self.vectors[b]` and sort descending by `score`.

## Save and recover

`python/zerostylo/index.py::save` writes three files in order without atomic temp-file replacement.

| File | Format and contents |
|---|---|
| `vectors.npy` (generated) | `float16` vectors in ID order |
| `scaler.npz` (generated) | Compressed `mean`, `std`, plus `reg_{i}_mean` and `reg_{i}_std` |
| `meta.json` (generated) | `version: 1`, `ids`, `feature_names`, `vocab_words`, flags, `clip`, `registers`, `register_names`, `metadata` |

- `load` casts `vectors.npy` back to `float32` without renormalizing row norms and does not validate `meta["version"]`.
- `load` maps `register_names[i]` to `reg_{i}_mean` and `reg_{i}_std`. Reordering `register_names` breaks register scaling.
- `save` omits raw source texts unless callers store them inside `metadata`.
- After an interrupted write, restore a complete snapshot or rebuild from source texts.

</lifecycle>
