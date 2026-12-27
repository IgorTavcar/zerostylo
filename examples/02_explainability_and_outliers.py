"""Example 02: Model-free pairwise attribution & sentence-span outlier tracing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import zerostylo

DATA_DIR = Path(__file__).parent / "data"


def main() -> None:
    names = [
        "en_journalist_a.txt",
        "en_journalist_b.txt",
        "en_academic_a.txt",
        "en_academic_b.txt",
        "en_conversational_a.txt",
        "en_conversational_b.txt",
    ]
    texts = [(DATA_DIR / n).read_text(encoding="utf-8") for n in names]
    pros_p, _, _ = zerostylo.extract_prosodic_batch(texts, lang_agnostic=True)
    p_names, _ = zerostylo.prosody_feature_names(lang_agnostic=True)
    z = zerostylo.zscore_by_corpus(pros_p, clip=6.0)

    # 1. Same-author pair explanation
    same_exp = zerostylo.explain_pair(
        z[2], z[3], p_names, metric="cosine", top_k=5, labels=("academic_a", "academic_b")
    )
    print(same_exp.to_markdown())
    print()

    # 2. Cross-author pair explanation (expect lower similarity & higher Conflict C)
    diff_exp = zerostylo.explain_pair(
        z[2], z[4], p_names, metric="cosine", top_k=5, labels=("academic_a", "conversational_a")
    )
    print(diff_exp.to_markdown())
    print()

    # 3. Intrinsic outlier / splice trace on English doc
    spliced_text = (DATA_DIR / "en_spliced_doc.txt").read_text(encoding="utf-8")
    en_frames, en_spans = zerostylo.extract_sentence_frames(spliced_text, lang_agnostic=True)
    en_fnames = zerostylo.prosody_frame_names(lang_agnostic=True)
    en_outliers = zerostylo.explain_outliers(
        spliced_text, en_frames, en_spans, en_fnames, top_k=2, z_threshold=2.0
    )
    print("English spliced document:")
    print(en_outliers.to_markdown())
    print()

    # 4. Full 32-channel Slovenian prosody & exact Unicode character spans
    sl_text = (DATA_DIR / "sl_essay.txt").read_text(encoding="utf-8")
    sl_frames, sl_spans = zerostylo.extract_sentence_frames(sl_text, lang_agnostic=False)
    sl_fnames = zerostylo.prosody_frame_names(lang_agnostic=False)
    sl_outliers = zerostylo.explain_outliers(
        sl_text, sl_frames, sl_spans, sl_fnames, top_k=2, z_threshold=1.8
    )
    print(f"Slovenian essay ({len(sl_spans)} sentences, {sl_frames.shape[1]} channels):")
    print(sl_outliers.to_markdown())


if __name__ == "__main__":
    main()
