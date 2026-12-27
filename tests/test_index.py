from pathlib import Path

import zerostylo

DATA_DIR = Path(__file__).resolve().parent.parent / "examples" / "data"

DOC_SPECS = [
    ("journalist_a", "en_journalist_a.txt", "news"),
    ("journalist_b", "en_journalist_b.txt", "news"),
    ("academic_a", "en_academic_a.txt", "academic"),
    ("academic_b", "en_academic_b.txt", "academic"),
    ("conversational_a", "en_conversational_a.txt", "social"),
    ("conversational_b", "en_conversational_b.txt", "social"),
]


def _load_sample():
    ids = [d[0] for d in DOC_SPECS]
    texts = [(DATA_DIR / d[1]).read_text(encoding="utf-8") for d in DOC_SPECS]
    regs = [d[2] for d in DOC_SPECS]
    return ids, texts, regs


def test_index_roundtrip_and_queries(tmp_path: Path):
    ids, texts, _ = _load_sample()
    idx = zerostylo.CorpusIndex.from_texts(texts, ids, vocab="en_fw", lang_agnostic=True)
    assert len(idx) == 6
    idx.save(tmp_path / "my_index")
    reloaded = zerostylo.CorpusIndex.load(tmp_path / "my_index")
    assert reloaded.ids == ids
    assert reloaded.feature_names == idx.feature_names

    # query_id excludes self
    hits = reloaded.query_id("academic_a", top_k=3, method="symz")
    assert all(h.id != "academic_a" for h in hits)
    assert hits[0].id == "academic_b"
    assert hits[0].gap_to_next is not None

    # query_text supports both symz and csls
    for method in ("symz", "csls"):
        q_hits = reloaded.query_text(texts[0], top_k=2, method=method)
        assert q_hits[0].id == "journalist_a"


def test_index_cross_check_mutual_and_all():
    ids, texts, _ = _load_sample()
    idx = zerostylo.CorpusIndex.from_texts(texts, ids, vocab="en_fw", lang_agnostic=True)
    mutual = idx.cross_check(top_k=5, min_score=0.0, mutual_only=True)
    assert len(mutual) == 3
    pair_sets = {frozenset((p.id_a, p.id_b)) for p in mutual}
    assert pair_sets == {
        frozenset(("journalist_a", "journalist_b")),
        frozenset(("academic_a", "academic_b")),
        frozenset(("conversational_a", "conversational_b")),
    }
    all_pairs = idx.cross_check(top_k=5, min_score=-10.0, mutual_only=False)
    assert len(all_pairs) > len(mutual)


def test_index_per_register_and_explain():
    ids, texts, regs = _load_sample()
    idx = zerostylo.CorpusIndex.from_texts(
        texts, ids, vocab="en_fw", lang_agnostic=True, registers=regs
    )
    assert set(idx.register_names) == {"news", "academic", "social"}
    exp_id = idx.explain("academic_a", "academic_b", top_k=5)
    assert exp_id.label_a == "academic_a" and exp_id.label_b == "academic_b"
    exp_txt = idx.explain(texts[2], "academic_b", top_k=5, register="academic")
    assert exp_txt.label_a == "Query"
