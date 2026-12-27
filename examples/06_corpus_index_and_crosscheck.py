"""Example 06: Multi-author CorpusIndex, persistence, one-to-many search & alias cross-check."""

from __future__ import annotations

import tempfile
from pathlib import Path

import zerostylo

DATA_DIR = Path(__file__).parent / "data"

DOCS = [
    ("journalist_a", "en_journalist_a.txt"),
    ("journalist_b", "en_journalist_b.txt"),
    ("academic_a", "en_academic_a.txt"),
    ("academic_b", "en_academic_b.txt"),
    ("conversational_a", "en_conversational_a.txt"),
    ("conversational_b", "en_conversational_b.txt"),
]

HELD_OUT_QUERY = (
    "Actually, I just realized I forgot to set an alarm again! "
    "You know how every Monday somehow feels twice as long? "
    "Honestly, I'm pretty sure I need two more cups of coffee before I can think straight... "
    "Wait — did you send that link yet? Anyway, I'll check it right after breakfast!"
)


def main() -> None:
    ids = [doc_id for doc_id, _ in DOCS]
    texts = [(DATA_DIR / fname).read_text(encoding="utf-8") for _, fname in DOCS]

    # 1. Build and persist compact float16 index (no pickle, no SQLite)
    index = zerostylo.CorpusIndex.from_texts(
        texts, ids, vocab="en_fw", include_prosody=True, lang_agnostic=True
    )
    with tempfile.TemporaryDirectory() as tmp:
        index.save(tmp)
        reloaded = zerostylo.CorpusIndex.load(tmp)

    # 2. Workflow A: One-to-many search ("Who in the pool wrote this?")
    print("Workflow A: One-to-Many Query (held-out conversational excerpt)")
    print("-" * 64)
    hits = reloaded.query_text(HELD_OUT_QUERY, top_k=3, method="symz")
    for h in hits:
        gap = f"{h.gap_to_next:+.3f}" if h.gap_to_next is not None else "   n/a"
        print(f"  #{h.rank} {h.id:<20} SymZ={h.score:+.3f}  gap_to_next={gap}")
    print()

    # Explain top match directly from the index
    exp = reloaded.explain(HELD_OUT_QUERY, hits[0].id, top_k=5)
    print(f"Top-match explanation ({exp.label_a} vs. {exp.label_b}): "
          f"cosine={exp.similarity:+.3f}, Conflict C={exp.conflict_score:.3f}, "
          f"consensus={exp.consensus_ratio:.3f}")
    print()

    # 3. Workflow B: Many-to-many alias / duplicate cross-check (Mutual-#1)
    print("Workflow B: Many-to-Many Alias Cross-Check (Mutual-#1 pairs)")
    print("-" * 64)
    pairs = reloaded.cross_check(top_k=5, min_score=0.0, mutual_only=True)
    for p in pairs:
        print(
            f"  {p.id_a:<18} <-> {p.id_b:<18} "
            f"SymZ={p.score:+.3f}  Conflict C={p.conflict_score:.3f}  mutual_top1={p.mutual_top1}"
        )
    print(f"Mutual-#1 pairs found: {len(pairs)}")


if __name__ == "__main__":
    main()
