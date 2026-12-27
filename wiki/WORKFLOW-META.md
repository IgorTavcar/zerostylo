<!-- wiki-meta: repo=zerostylo | commit=187a22d | built=2026-12-27 | dialect=ASD-STE100-condensed -->
# Development and release checks

<workflow>

## Command matrix

Use an active Python `>= 3.10` environment for local development (`README.md`).
For wheel verification, install one matching wheel into a clean environment.

| Scope | Command | Source |
|---|---|---|
| Local build tools | `pip install maturin numpy` | `README.md` |
| Rebuild after Rust edits | `maturin develop --release` | `README.md` |
| Native Rust unit tests | `cargo test` | `.github/workflows/ci.yml` |
| Wheel test dependencies | `python -m pip install --upgrade pip maturin numpy pytest` | `.github/workflows/ci.yml` |
| Build release wheel | `maturin build --release --out dist` | `.github/workflows/ci.yml` |
| Install built wheel | `python -m pip install --force-reinstall dist/zerostylo-*.whl` | `.github/workflows/ci.yml` |
| Run Python test suite | `pytest -v tests` | `.github/workflows/ci.yml` |
| Regenerate README plots | `python examples/05_spectrogram_and_plots.py` and `python examples/07_windowed_ai_annotation.py --plot assets/windowed_ai_annotation.png` | `README.md` |

## Select checks

Rebuild the native extension before running Python tests after Rust edits.

| Change | Test file | What it verifies |
|---|---|---|
| Native exports, dimensions or docstrings | `tests/test_core.py` | Registry widths (96/60/278/173/30/27/23), legacy aliases, 3-scale shapes, docstrings, Unicode spans |
| Normalization, homoglyphs or Markdown | `tests/test_norm_and_homoglyphs.py` | ZWS + Cyrillic/Greek folding in both tokenizers and `normalize_structured_text` |
| Bundled vocabularies | `tests/test_vocabs.py` | All 6 vocab names, entry loading, paths and `KeyError` on unknown name |
| Pairwise attribution or outliers | `tests/test_explain.py` | `compute_conflict_score`, `explain_pair` (cosine/L1) and `explain_outliers` |
| Index build, scaling or persistence | `tests/test_index.py` | `CorpusIndex` round-trip, `query_id`, `query_text`, `cross_check`, register scaling and `explain` |
| End-to-end scripts and plots | `tests/test_examples.py` | Subprocess output of examples 01–07. Examples 05 and 07 plot checks skip without `matplotlib` |
| Pure Rust unit tests | `cargo test` | 8 unit tests across `text_norm.rs`, `prosody.rs`, `spectrogram.rs` and `ai_distill.rs` |

## Automation

- `.github/workflows/ci.yml` runs on pull requests and pushes to `master` or `main`.
- `rust-test` runs `cargo test` on `ubuntu-latest` before the 3-OS Python 3.12 wheel matrix (`ubuntu-latest`, `macos-latest`, `windows-latest`).
- `.github/workflows/release.yml` runs on `v*` tags and `workflow_dispatch`.
- Release builds Linux (`x86_64`, `aarch64`), macOS (`arm64`, `x86_64`), Windows (`x64`) wheels and sdist, then publishes to PyPI via Trusted Publishing.
- Only `refs/tags/v*` triggers GitHub Release creation or asset upload.
- `release.yml` does not run `cargo test` or `pytest`. Confirm CI passes before tagging or dispatching a release.

</workflow>

<meta-data>

## Coupled contracts

| Change | Coupled owners | Check |
|---|---|---|
| Package version | `Cargo.toml`, `pyproject.toml`, `python/zerostylo/__init__.py` | Match all three version strings (`0.1.0`) |
| Native API surface | `src/lib.rs`, `python/zerostylo/_zerostylo.pyi`, `python/zerostylo/__init__.py` | Match registration, signatures, defaults, aliases and `__all__` |
| Feature column order | `src/prosody.rs`, `src/ai_distill.rs`, `src/features_v2.rs`, `python/zerostylo/explain.py`, `python/zerostylo/index.py` | Verify indices and registry names before loading persisted vectors |
| Windows MSVC ICE workaround | `.github/workflows/ci.yml`, `.github/workflows/release.yml` | Both pin Rust `1.88`, `CARGO_PROFILE_RELEASE_LTO=false` and `CODEGEN_UNITS=16` |
| Showcase assets | `examples/05_spectrogram_and_plots.py`, `examples/07_windowed_ai_annotation.py`, `assets/*.png`, `README.md` | Regenerate PNGs with `matplotlib` if plotting or feature logic changes |

## Verified code-to-documentation differences

Audit every item below before trusting docs, stubs or feature names at face value.

| Severity | Claimed by docs or stubs | Actual code behavior | Anchor |
|---|---|---|---|
| High | `ai_distill_feature_names()` names `track_b_en` F4 channels `0..17` as `article`, `pron1`, `pron2`... | `f4_mat` computes `[conj_disc_open, neg_open, fw_rate, pron_rate, prep_rate, aux_rate, ...]` plus 6 suffixes. 16 of 17 names are misaligned | `src/ai_distill.rs` lines 1103–1121 vs 1885–1889 |
| High | `ai_distill_feature_names()` puts `f5b_en_bnd_open_prep` before `open_pron` | `extract_one` emits `b_op` (pronoun) before `b_opr` (preposition) | `src/ai_distill.rs` lines 874–875, 1474 vs 1935–1936 |
| High | `symz_topk` and `csls_topk` suppress hubness on `query_text` | For `N_q == 1`, column stats degenerate (`z_col=0` in SymZ, `r_p=s` in CSLS). Hub suppression needs `N_q >= 2` | `src/retrieval.rs` lines 149–162, 261–294 |
| Medium | `README.md`, `llms.txt`, Rust docstrings claim `O(N_pool)` RAM for `symz_topk` | `row_stats` collects two `Vec<f64>` pool-sized arrays per query (`16 * N_q * N_p` bytes) | `src/retrieval.rs` lines 105–134 |
| Medium | `_zerostylo.pyi`, `llms.txt` and Rust docstrings declare `int64` indices for `symz_topk` and `csls_topk` | Both kernels return `PyArray2<i32>`. Only `CorpusIndex._run_topk` casts to `int64` | `src/retrieval.rs` lines 85, 220 |
| Medium | `prosody.rs` `lang_agnostic=True` claims zero Slovenian vocabulary assumptions | Channels 17 (`conj_start`) and 18 (`neg_start`) still match Slovenian word lists | `src/prosody.rs` lines 175–207, 460–461 |
| Low | `README.md`, `llms.txt`, `CHANGELOG.md` state "36 Cyrillic/Greek lookalikes" | `fold_confusable` maps 47 characters (28 Cyrillic/IPA + 19 Greek) | `src/text_norm.rs` lines 22–32 |
| Low | `_zerostylo.pyi` declares `RustSkeletonTokenizer.encode_chunks(..., min_tokens: int = 1)` | Rust signature defaults to `seq_len=512, max_chunks=16, min_tokens=64` | `src/skeleton.rs` line 341 vs `_zerostylo.pyi` line 35 |
| Low | `llms.txt` states uniform homoglyph invariance across `extract_ai_distill_batch` | ZWS strips globally, Track A lowercases raw Unicode, and only Track B folds confusables | `src/ai_distill.rs` lines 651, 788, 889 |
| Low | `examples/07_windowed_ai_annotation.py` names cue `low_excl_quest` | Computes `-(f4_en_p1_rate + f4_en_p2_rate)` (pronoun rates). Unused in `raw_score` but shown in plot header ranking | `examples/07_windowed_ai_annotation.py` lines 60–62, 200 |

</meta-data>
