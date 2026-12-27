"""Built-in curated closed-class and entropy-gated vocabulary loaders."""

from __future__ import annotations

from importlib.resources import as_file, files
from pathlib import Path

_VOCAB_FILES: dict[str, str] = {
    "en_fw": "en_fw.txt",
    "en_skeleton_1k": "en_skeleton_1k.txt",
    "en_skeleton_8k": "en_skeleton_8k.txt",
    "sl_tier1": "sl_tier1.txt",
    "sl_tier2": "sl_tier2.txt",
    "sl_invariable": "sl_invariable.txt",
}


def list_vocabs() -> list[str]:
    """Return the sorted list of built-in vocabulary names."""
    return sorted(_VOCAB_FILES.keys())


def vocab_path(name: str) -> Path:
    """Return the filesystem path to a built-in vocabulary file."""
    if name not in _VOCAB_FILES:
        avail = ", ".join(list_vocabs())
        raise KeyError(f"Unknown vocabulary {name!r}. Available: {avail}")
    ref = files("zerostylo.data").joinpath(_VOCAB_FILES[name])
    with as_file(ref) as p:
        return Path(p)


def load_vocab(name: str) -> list[str]:
    """Load a built-in vocabulary as a list of stripped, non-empty entries.

    Blank lines and lines starting with ``#`` are ignored.
    """
    if name not in _VOCAB_FILES:
        avail = ", ".join(list_vocabs())
        raise KeyError(f"Unknown vocabulary {name!r}. Available: {avail}")
    text = files("zerostylo.data").joinpath(_VOCAB_FILES[name]).read_text(encoding="utf-8")
    return [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
