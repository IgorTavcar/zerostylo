import numpy as np

import zerostylo


EN_SAMPLE = (
    "The morning started quietly, with pale light across the desk. "
    "I poured coffee, opened the notebook, and drafted three paragraphs before noon. "
    "Yet the middle sentence refused to settle; it dragged, paused, and wandered off. "
    "After lunch I trimmed half the adjectives and kept only the verbs. "
    "By evening the draft finally sounded calm, direct, and honest. "
    "That was enough for one day!"
)

SL_SAMPLE = (
    "Jutro se je začelo mirno, z bledo svetlobo na mizi. "
    "Natočil sem kavo, odprl zvezek in napisal tri odstavke pred poldnevom. "
    "Vendar se srednji stavek ni hotel umiriti; vlekel se je in taval. "
    "Po kosilu sem črtal polovico pridevnikov in obdržal le glagole. "
    "Do večera je besedilo končno zvenelo mirno, neposredno in iskreno. "
    "To je bilo dovolj za en dan!"
)


def test_feature_name_registries_match_dimensions():
    p96_n, d96_n = zerostylo.prosody_feature_names(False)
    p96, d96, has96 = zerostylo.extract_prosodic_features(SL_SAMPLE, lang_agnostic=False)
    assert has96 is True
    assert p96.shape == (96,) and len(p96_n) == 96
    assert d96.shape == (96,) and len(d96_n) == 96

    p60_n, d60_n = zerostylo.prosody_feature_names(True)
    p60, d60, has60 = zerostylo.extract_prosodic_features(EN_SAMPLE, lang_agnostic=True)
    assert has60 is True
    assert p60.shape == (60,) and len(p60_n) == 60
    assert d60.shape == (60,) and len(d60_n) == 60

    pb, db, hb = zerostylo.extract_prosodic_batch([EN_SAMPLE, SL_SAMPLE], lang_agnostic=True)
    assert pb.shape == (2, 60) and db.shape == (2, 60) and hb.shape == (2,)
    assert np.all(hb == 1)

    a_names, b_names = zerostylo.ai_distill_feature_names()
    ta, tb = zerostylo.extract_ai_distill_batch([EN_SAMPLE, SL_SAMPLE])
    assert ta.shape == (2, 278) and len(a_names) == 278
    assert tb.shape == (2, 173) and len(b_names) == 173
    assert np.all(np.isfinite(ta)) and np.all(np.isfinite(tb))

    sh_names = zerostylo.shuffle_excess_feature_names()
    sh = zerostylo.extract_shuffle_excess_batch([EN_SAMPLE], max_sents=50, n_shuffles=5)
    assert sh.shape == (1, 30) and len(sh_names) == 30
    assert np.all(np.isfinite(sh))

    ds_names = zerostylo.dense_stat_names()
    _, dense = zerostylo.extract_features_v2_batch(
        [SL_SAMPLE], zerostylo.load_vocab("sl_tier1"), zerostylo.load_vocab("sl_invariable")
    )
    assert dense.shape == (1, 27) and len(ds_names) == 27


def test_sentence_frames_unicode_spans():
    frames, spans = zerostylo.extract_sentence_frames(SL_SAMPLE, lang_agnostic=True)
    assert frames.shape == (len(spans), 20)
    assert len(spans) == 6
    for cs, ce in spans:
        piece = SL_SAMPLE[cs:ce]
        assert len(piece) > 0
        assert piece == piece.strip()
        assert "\n" not in piece
    assert SL_SAMPLE[spans[0][0] : spans[0][1]].startswith("Jutro se je začelo")
    assert SL_SAMPLE[spans[-1][0] : spans[-1][1]].endswith("en dan!")


def test_backward_compat_aliases():
    assert zerostylo.SkeletonTokenizer is zerostylo.RustSkeletonTokenizer
    assert zerostylo.EnglishSkeletonTokenizer is zerostylo.RustEnglishSkeletonTokenizer
    assert zerostylo.fit_tfidf_vocab is zerostylo.fit_tfidf_vocab_rs
    assert zerostylo.transform_tfidf_batch is zerostylo.transform_tfidf_batch_rs
    assert zerostylo.clean_reddit_comment is zerostylo.clean_reddit_comment_rs
    assert zerostylo.clean_reddit_en_comment is zerostylo.clean_reddit_en_comment_rs


def test_spectrogram_shapes_and_structural_names():
    snames = zerostylo.spectrogram_structural_names()
    assert len(snames) == 23
    assert snames[0] == "PUNCT_DOT" and snames[-1] == "WLEN_LONG"
    words = ["the", "and", "but"]
    sufs = ["ing", "tion"]
    pres = ["pre", "un"]
    n_feat = len(snames) + len(words) + len(sufs) + len(pres)
    soft = zerostylo.extract_spectrogram_soft_batch(
        [EN_SAMPLE], words, sufs, pres, unit="sentence", n_bins=8
    )
    assert soft.shape == (1, n_feat * 8)
    pu, lm = zerostylo.extract_spectrogram_3scale_batch(
        [EN_SAMPLE], words, sufs, pres, n_bins=8
    )
    assert pu.shape == (1, 3 * 20 * 8)
    assert lm.shape == (1, 3 * (n_feat - 20) * 8)


def test_core_functions_expose_docstrings():
    for name in (
        "fit_tfidf_vocab",
        "transform_tfidf_batch",
        "fit_standard_scaler",
        "standardize_clip_l2",
        "symz_topk",
        "csls_topk",
        "classical_similarity_matrix",
        "extract_spectrogram_soft_batch",
        "extract_prosodic_batch",
        "extract_ai_distill_batch",
        "extract_features_v2_batch",
    ):
        fn = getattr(zerostylo, name)
        assert fn.__doc__ and len(fn.__doc__.strip()) > 10, f"Missing docstring on {name}"
