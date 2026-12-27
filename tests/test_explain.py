import numpy as np
import pytest

import zerostylo


def test_conflict_score_bounds():
    pure = zerostylo.compute_conflict_score([1.0, 2.0, 0.5])
    assert pure["conflict_score"] == pytest.approx(1.0, abs=1e-3)
    assert pure["consensus_ratio"] == pytest.approx(1.0, abs=1e-3)

    mixed = zerostylo.compute_conflict_score([1.0, -1.0], block_slices={"a": (0, 1), "b": (1, 2)})
    assert mixed["conflict_score"] > 100.0
    assert mixed["consensus_ratio"] < 0.01
    assert mixed["block_conflict"]["a"]["conflict_score"] == pytest.approx(1.0, abs=1e-3)


def test_explain_pair_cosine_and_l1():
    names = zerostylo.dense_stat_names()
    rng = np.random.default_rng(7)
    u = rng.normal(size=len(names))
    v = u + 0.1 * rng.normal(size=len(names))

    exp_cos = zerostylo.explain_pair(u, v, names, metric="cosine", top_k=5, labels=("A", "B"))
    assert exp_cos.similarity > 0.9
    assert len(exp_cos.supporting) > 0
    md = exp_cos.to_markdown()
    assert "### Pair Explanation: A vs. B" in md
    assert exp_cos.to_dict()["metric"] == "cosine"

    exp_l1 = zerostylo.explain_pair(u, v, names, metric="l1", top_k=5)
    assert exp_l1.similarity < 0.0
    assert len(exp_l1.supporting) == 5


def test_explain_outliers_finds_anomalous_sentence():
    text = (
        "This is a normal short sentence about work. "
        "Here is another simple sentence with clear pacing. "
        "A third plain sentence keeps the exact same tone. "
        "WAIT — OH NO!!! (12345; 67890; 99999) WHY?! "
        "And finally we return to a normal short sentence."
    )
    frames, spans = zerostylo.extract_sentence_frames(text, lang_agnostic=True)
    fnames = zerostylo.prosody_frame_names(lang_agnostic=True)
    report = zerostylo.explain_outliers(text, frames, spans, fnames, top_k=2, z_threshold=1.5)
    assert report.n_sentences == len(spans)
    assert len(report.outliers) >= 1
    assert "WAIT — OH NO!!!" in report.outliers[0].snippet
    assert "Sentence Outlier Trace" in report.to_markdown()
