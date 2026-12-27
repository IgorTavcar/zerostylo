"""Example 04: Reproducible local CPU throughput benchmark for zerostylo."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import zerostylo

DATA_DIR = Path(__file__).parent / "data"


def bench(name: str, n_items: int, fn) -> tuple[str, float, float]:
    # Warm up once
    fn()
    t0 = time.perf_counter()
    fn()
    dt = max(time.perf_counter() - t0, 1e-9)
    return name, dt, n_items / dt


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark zerostylo CPU throughput.")
    parser.add_argument("--quick", action="store_true", help="Run smaller sizes for CI smoke tests.")
    args = parser.parse_args()

    n_docs = 200 if args.quick else 2000
    n_q = 50 if args.quick else 500
    n_p = 500 if args.quick else 5000

    base_docs = [
        (DATA_DIR / fn).read_text(encoding="utf-8")
        for fn in (
            "en_academic_a.txt",
            "en_academic_b.txt",
            "en_journalist_a.txt",
            "en_conversational_a.txt",
        )
    ]
    docs = [base_docs[i % len(base_docs)] for i in range(n_docs)]
    md_doc = (DATA_DIR / "en_tech_markdown_a.md").read_text(encoding="utf-8")
    md_docs = [md_doc] * n_docs

    en_fw = zerostylo.load_vocab("en_fw")
    vocab = {".": 2, ",": 18, **{w: 19 + i for i, w in enumerate(en_fw)}}
    tok = zerostylo.EnglishSkeletonTokenizer(vocab, {}, {}, {}, 0)

    rng = np.random.default_rng(42)
    q = rng.standard_normal((n_q, 256), dtype=np.float32)
    p = rng.standard_normal((n_p, 256), dtype=np.float32)

    rows = [
        bench("normalize_structured_text_batch", n_docs, lambda: zerostylo.normalize_structured_text_batch(md_docs)),
        bench("EnglishSkeletonTokenizer.encode_batch", n_docs, lambda: tok.encode_batch(docs)),
        bench("extract_prosodic_batch (lang_agnostic)", n_docs, lambda: zerostylo.extract_prosodic_batch(docs, lang_agnostic=True)),
        bench("extract_ai_distill_batch", n_docs, lambda: zerostylo.extract_ai_distill_batch(docs)),
        bench("extract_shuffle_excess_batch (5x)", n_docs, lambda: zerostylo.extract_shuffle_excess_batch(docs, max_sents=200, n_shuffles=5)),
    ]

    t0 = time.perf_counter()
    zerostylo.symz_topk(q, p, k=20)
    dt_symz = max(time.perf_counter() - t0, 1e-9)

    print(f"zerostylo benchmark (CPUs={os.cpu_count()}, N_docs={n_docs}, retrieval={n_q}x{n_p}x256d)")
    print("| Operation | Docs | Time (s) | Throughput (docs/s) |")
    print("| :--- | ---: | ---: | ---: |")
    for name, dt, rate in rows:
        print(f"| `{name}` | {n_docs:,} | {dt:.4f} | {rate:,.0f} |")
    print(f"| `symz_topk ({n_q}x{n_p}x256d, k=20)` | {n_q:,} q | {dt_symz:.4f} | {n_q / dt_symz:,.0f} q/s |")


if __name__ == "__main__":
    main()
