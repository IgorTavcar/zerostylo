import pytest

import stylo_rs


def test_list_and_load_all_vocabs():
    names = stylo_rs.list_vocabs()
    assert set(names) == {
        "en_fw",
        "en_skeleton_1k",
        "en_skeleton_8k",
        "sl_tier1",
        "sl_tier2",
        "sl_invariable",
    }
    for name in names:
        words = stylo_rs.load_vocab(name)
        assert len(words) > 50
        assert all(w and not w.startswith("#") for w in words)
        assert stylo_rs.vocab_path(name).exists()


def test_unknown_vocab_raises():
    with pytest.raises(KeyError):
        stylo_rs.load_vocab("nonexistent_lang")
