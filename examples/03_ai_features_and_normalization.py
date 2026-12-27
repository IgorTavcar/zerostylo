"""Example 03: Structured-text normalization, AI-detection features & homoglyph defense."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import zerostylo

DATA_DIR = Path(__file__).parent / "data"


def main() -> None:
    # 1. Normalize Markdown document into clean punctuated prose
    raw_md = (DATA_DIR / "en_tech_markdown_a.md").read_text(encoding="utf-8")
    clean_md = zerostylo.normalize_structured_text(raw_md)
    print("Normalized Markdown preview:")
    print(" ", clean_md[:180], "..." if len(clean_md) > 180 else "")
    print()

    # 2. Extract zero-parameter AI-detection / structural-rhythm features
    docs = [
        clean_md,
        (DATA_DIR / "en_academic_a.txt").read_text(encoding="utf-8"),
        (DATA_DIR / "en_conversational_a.txt").read_text(encoding="utf-8"),
    ]
    labels = ["tech_markdown_a", "academic_a", "conversational_a"]
    track_a, track_b_en = zerostylo.extract_ai_distill_batch(docs)
    a_names, b_names = zerostylo.ai_distill_feature_names()
    shuf = zerostylo.extract_shuffle_excess_batch(docs, max_sents=200, n_shuffles=5)
    sh_names = zerostylo.shuffle_excess_feature_names()

    print(f"track_a shape: {track_a.shape} ({len(a_names)} named features)")
    print(f"track_b_en shape: {track_b_en.shape} ({len(b_names)} named features)")
    print(f"shuffle_excess shape: {shuf.shape} ({len(sh_names)} named features)")
    print()

    # Show a few interpretable named features side by side
    idx_lz = a_names.index("f2_shape_lz78_full")
    idx_div = a_names.index("f5a_sent_div_mean")
    idx_dm = b_names.index("f4_en_dm_vs_hedge")
    idx_sh = sh_names.index("shuf_wlen_m1_z")
    print(f"{'Document':<20} {'shape_lz78':>12} {'sent_div':>10} {'dm_vs_hedge':>12} {'wlen_m1_z':>10}")
    print("-" * 68)
    for i, lab in enumerate(labels):
        print(
            f"{lab:<20} {track_a[i, idx_lz]:>12.4f} {track_a[i, idx_div]:>10.4f} "
            f"{track_b_en[i, idx_dm]:>12.4f} {shuf[i, idx_sh]:>10.3f}"
        )
    print()

    # 3. Homoglyph & zero-width space invariance in EnglishSkeletonTokenizer
    en_fw = zerostylo.load_vocab("en_fw")
    vocab = {".": 2, ",": 18, **{w: 19 + i for i, w in enumerate(en_fw)}}
    clean = "The quick brown fox is in the quiet garden."
    attacked = "Th\u200bе qu\ufeffіck brоwn fоx іs іn thе quіet garden."

    tok_safe = zerostylo.EnglishSkeletonTokenizer(vocab, {}, {}, {}, 0, normalize_confusables=True)
    tok_raw = zerostylo.EnglishSkeletonTokenizer(vocab, {}, {}, {}, 0, normalize_confusables=False)

    t_clean, _, _ = tok_safe.encode_text(clean)
    t_safe, _, _ = tok_safe.encode_text(attacked)
    t_raw, _, _ = tok_raw.encode_text(attacked)
    print("Homoglyph + ZWS attack invariance:")
    print(f"  normalize_confusables=True  exact match: {bool(np.array_equal(t_clean, t_safe))}")
    print(f"  normalize_confusables=False exact match: {bool(np.array_equal(t_clean, t_raw))}")


if __name__ == "__main__":
    main()
