<!-- wiki-meta: repo=zerostylo | commit=b52777f | built=2026-12-27 | dialect=ASD-STE100-condensed -->
# zerostylo agent wiki

Start here. Follow the task row to the source and its checks.

## System snapshot

- Rust measures writing style and ranks vectors through PyO3 in `src/lib.rs`.
- Python exposes the public API in `python/zerostylo/__init__.py`.
- Keep feature names in vector order. `python/zerostylo/explain.py::explain_pair` assigns names by position.
- Compare the header commit with `git rev-parse --short HEAD` before relying on dimensions.

## Page map

| Page | Tags | Read when |
|---|---|---|
| [Essence](./ESSENCE.md) | `<essence>` | Decide what a score can establish |
| [Skeleton](./SKELETON.md) | `<skeleton>` | Locate a module, binding or resource |
| [Core](./CORE.md) | `<core>` | Change vector construction, scoring or explanation |
| [Lifecycle](./LIFECYCLE.md) | `<lifecycle>` | Trace index creation, queries or recovery |
| [Workflow](./WORKFLOW-META.md) | `<workflow>`, `<meta-data>` | Select tests, check documentation drift or prepare releases |
| [Diamonds](./DIAMONDS.md) | `<diamonds>` | Investigate memory, offsets, scaling or coverage gaps |

## Task router

| Change | Read first | Check next | Start in |
|---|---|---|---|
| Add a native function | Skeleton | Workflow | `src/lib.rs` |
| Change a feature column | Core | Skeleton | `tests/test_core.py` |
| Debug a Unicode snippet | Diamonds | Core | `src/prosody.rs` |
| Change vocabulary lookup | Skeleton | Lifecycle | `python/zerostylo/vocabs.py` |
| Compare indexed results | Lifecycle | Core | `python/zerostylo/index.py` |
| Estimate cross-check memory | Diamonds | Workflow | `src/retrieval.rs` |
| Check a published wheel | Workflow | Skeleton | `.github/workflows/release.yml` |
