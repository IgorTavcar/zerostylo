import numpy as np

import zerostylo


def _make_en_tok(normalize_confusables: bool = True):
    vocab = {".": 2, ",": 18, "the": 19, "and": 20, "is": 21, "in": 22, "quick": 23}
    return zerostylo.EnglishSkeletonTokenizer(vocab, {}, {}, {}, 0, normalize_confusables)


def _make_sl_tok(normalize_confusables: bool = True):
    vocab = {".": 2, ",": 18, "je": 19, "in": 20, "v": 21, "na": 22}
    return zerostylo.SkeletonTokenizer(vocab, {}, {}, {}, 0, normalize_confusables)


def test_english_homoglyph_and_zws_normalization():
    clean = "The quick fox is in the garden."
    # Mix Cyrillic 'е','і','о' and zero-width spaces
    attacked = "Th\u200bе qu\ufeffіck fоx іs іn thе garden."

    tok_norm = _make_en_tok(normalize_confusables=True)
    t_c, l_c, m_c = tok_norm.encode_text(clean)
    t_a, l_a, m_a = tok_norm.encode_text(attacked)
    assert np.array_equal(t_c, t_a)
    assert np.array_equal(l_c, l_a)
    assert np.array_equal(m_c, m_a)

    # Disabling normalization preserves raw behavior (attacks produce different IDs)
    tok_raw = _make_en_tok(normalize_confusables=False)
    t_r, _, _ = tok_raw.encode_text(attacked)
    assert not np.array_equal(t_c, t_r)


def test_slovenian_homoglyph_and_zws_normalization():
    clean = "Sončen dan je in ptica poje na veji."
    attacked = "Sončen dan j\u200bе іn ptica poje na veji."
    tok_norm = _make_sl_tok(normalize_confusables=True)
    t_c, l_c, m_c = tok_norm.encode_text(clean)
    t_a, l_a, m_a = tok_norm.encode_text(attacked)
    assert np.array_equal(t_c, t_a)
    assert np.array_equal(l_c, l_a)
    assert np.array_equal(m_c, m_a)


def test_normalize_structured_text_and_batch():
    md = "---\ntitle: Demo\n---\n# Title\n\n- Alpha item\n- Beta item?\n\n```py\na = 1\n```\n\nRead [more](https://example.org) and **enjoy**."
    expected = "Title. Alpha item. Beta item? Read more and enjoy."
    assert zerostylo.normalize_structured_text(md) == expected
    assert zerostylo.normalize_structured_text_batch([md, ""]) == [expected, ""]
