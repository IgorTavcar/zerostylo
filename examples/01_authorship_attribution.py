"""Example 01: Zero-training authorship attribution using stylo-rs.

Uses only built-in vocabularies, zero-parameter prosody, classical Würzburg
Cosine Delta similarity, and Symmetric-Z (SymZ) normalization.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import stylo_rs

DATA_DIR = Path(__file__).parent / "data"

DOC_SPECS = [
    ("journalist", "en_journalist_a.txt"),
    ("journalist", "en_journalist_b.txt"),
    ("academic", "en_academic_a.txt"),
    ("academic", "en_academic_b.txt"),
    ("conversational", "en_conversational_a.txt"),
    ("conversational", "en_conversational_b.txt"),
]


def main() -> None:
    authors = [author for author, _ in DOC_SPECS]
    labels = [fname.removesuffix(".txt") for _, fname in DOC_SPECS]
    texts = [(DATA_DIR / fname).read_text(encoding="utf-8") for _, fname in DOC_SPECS]

    # 1. Built-in closed-class English function words (zero training data)
    en_fw = stylo_rs.load_vocab("en_fw")
    fw_vocab = {w: i for i, w in enumerate(en_fw)}
    fw_counts = stylo_rs.extract_fixed_vocab_counts(
        texts, fw_vocab, ngram_min=1, ngram_max=1, mode="word"
    )
    row_sums = np.maximum(fw_counts.sum(axis=1, keepdims=True), 1.0)
    fw_rates = np.log1p(1000.0 * fw_counts / row_sums).astype(np.float32)

    # 2. Zero-parameter language-agnostic prosody (P60: mean/std/MAD over 20 channels)
    pros_p, _, has_p = stylo_rs.extract_prosodic_batch(texts, lang_agnostic=True)
    assert bool(np.all(has_p == 1)), "All example docs should have >= 5 sentences."

    # 3. Corpus Z-score -> Würzburg Cosine Delta -> SymZ normalization
    feats = np.hstack([fw_rates, pros_p]).astype(np.float32)
    z = stylo_rs.zscore_by_corpus(feats, clip=6.0)
    sim = stylo_rs.classical_similarity_matrix(z, z, metric="wurzburg_cos")
    symz = stylo_rs.symz_matrix(sim)

    # 4. Evaluate leave-one-out top-1 nearest neighbor
    np.fill_diagonal(symz, -np.inf)
    correct = 0
    print("Zero-training Authorship Attribution (Würzburg Cosine + SymZ)")
    print("-" * 72)
    print(f"{'Query':<24} {'Top-1 Match':<24} {'SymZ':>8}  {'Result'}")
    print("-" * 72)
    for i, label in enumerate(labels):
        j = int(np.argmax(symz[i]))
        ok = authors[i] == authors[j]
        correct += int(ok)
        status = "MATCH" if ok else "MISS"
        print(f"{label:<24} {labels[j]:<24} {symz[i, j]:>8.3f}  {status}")
    print("-" * 72)
    print(f"Top-1 Accuracy: {correct}/{len(labels)}")


if __name__ == "__main__":
    main()
