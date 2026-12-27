from typing import Any, Sequence

import numpy as np
from numpy.typing import NDArray

def normalize_structured_text(text: str) -> str: ...
def normalize_structured_text_batch(texts: Sequence[str]) -> list[str]: ...

class RustSkeletonTokenizer:
    def __init__(
        self,
        tok_to_id: dict[str, int],
        suf4: dict[str, int],
        suf3: dict[str, int],
        suf2: dict[str, int],
        morph_other: int,
        normalize_confusables: bool = True,
    ) -> None: ...
    def encode_text(
        self, text: str
    ) -> tuple[NDArray[np.int16], NDArray[np.uint8], NDArray[np.uint8]]: ...
    def encode_chunks(
        self,
        text: str,
        seq_len: int,
        stride: int | None = None,
        max_chunks: int = 16,
        min_tokens: int = 1,
    ) -> tuple[NDArray[np.int16], NDArray[np.uint8], NDArray[np.uint8]]: ...
    def encode_batch_chunks(
        self,
        texts: Sequence[str],
        seq_len: int,
        stride: int | None = None,
        max_chunks: int = 16,
        min_tokens: int = 1,
    ) -> list[tuple[NDArray[np.int16], NDArray[np.uint8], NDArray[np.uint8]]]: ...
    def pack_short_batch(self, texts: Sequence[str], seq_len: int) -> Any: ...

class RustEnglishSkeletonTokenizer:
    def __init__(
        self,
        tok_to_id: dict[str, int],
        suf4: dict[str, int],
        suf3: dict[str, int],
        suf2: dict[str, int],
        morph_other: int,
        normalize_confusables: bool = True,
    ) -> None: ...
    def encode_text(
        self, text: str
    ) -> tuple[NDArray[np.int16], NDArray[np.uint8], NDArray[np.uint8]]: ...
    def encode_batch(
        self, texts: Sequence[str]
    ) -> list[tuple[NDArray[np.int16], NDArray[np.uint8], NDArray[np.uint8]]]: ...
    def encode_text_with_char_hash(
        self, text: str, n_buckets: int = 2048
    ) -> tuple[
        NDArray[np.int16], NDArray[np.uint8], NDArray[np.uint8], NDArray[np.int16]
    ]: ...
    def encode_batch_with_char_hash(
        self, texts: Sequence[str], n_buckets: int = 2048
    ) -> list[
        tuple[NDArray[np.int16], NDArray[np.uint8], NDArray[np.uint8], NDArray[np.int16]]
    ]: ...

def parse_vert_to_text(raw: str) -> str: ...
def parse_vert_batch(raws: Sequence[str]) -> list[str]: ...

def compute_mattr(words: Sequence[str], window: int = 100) -> float: ...
def compute_cadence_stats(text: str) -> dict[str, float]: ...
def extract_fixed_vocab_counts(
    texts: Sequence[str],
    vocab: dict[str, int],
    ngram_min: int = 3,
    ngram_max: int = 5,
    mode: str = "char",
) -> NDArray[np.float32]: ...

def extract_ai_distill_batch(
    texts: Sequence[str], max_sents: int = 200
) -> tuple[NDArray[np.float32], NDArray[np.float32]]: ...
def extract_shuffle_excess_batch(
    texts: Sequence[str], max_sents: int = 200, n_shuffles: int = 5
) -> NDArray[np.float32]: ...
def ai_distill_feature_names() -> tuple[list[str], list[str]]: ...
def shuffle_excess_feature_names() -> list[str]: ...

def extract_prosodic_features(
    text: str,
    max_sents: int = 200,
    min_sents: int = 5,
    lang_agnostic: bool = False,
) -> tuple[NDArray[np.float32], NDArray[np.float32], bool]: ...
def extract_prosodic_batch(
    texts: Sequence[str],
    max_sents: int = 200,
    min_sents: int = 5,
    lang_agnostic: bool = False,
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.uint8]]: ...
def extract_sentence_frames(
    text: str, max_sents: int = 200, lang_agnostic: bool = False
) -> tuple[NDArray[np.float32], list[tuple[int, int]]]: ...
def prosody_frame_names(lang_agnostic: bool = False) -> list[str]: ...
def prosody_feature_names(
    lang_agnostic: bool = False,
) -> tuple[list[str], list[str]]: ...

def clean_reddit_comment_rs(
    text: str, sl_vocab: Sequence[str], min_words: int = 0
) -> tuple[str, int]: ...
def clean_reddit_comments_batch_rs(
    texts: Sequence[str], sl_vocab: Sequence[str], min_words: int = 0
) -> tuple[list[str], list[int]]: ...
def clean_reddit_en_comment_rs(
    text: str, fw_vocab: Sequence[str], min_words: int = 0
) -> tuple[str, int]: ...
def clean_reddit_en_comments_batch_rs(
    texts: Sequence[str], fw_vocab: Sequence[str], min_words: int = 0
) -> tuple[list[str], list[int]]: ...

def symz_topk(
    q: NDArray[np.float32], p: NDArray[np.float32], k: int = 200, exclude_self: bool = False
) -> tuple[NDArray[np.int64], NDArray[np.float32]]: ...
def csls_topk(
    q: NDArray[np.float32], p: NDArray[np.float32], k: int = 200, r_k: int = 10, exclude_self: bool = False
) -> tuple[NDArray[np.int64], NDArray[np.float32]]: ...

def zscore_by_corpus(
    x: NDArray[np.float32], clip: float = 6.0
) -> NDArray[np.float32]: ...
def rank_probit_transform(x: NDArray[np.float32]) -> NDArray[np.float32]: ...
def classical_similarity_matrix(
    q: NDArray[np.float32], p: NDArray[np.float32], metric: str
) -> NDArray[np.float32]: ...
def general_impostors_matrix(
    q: NDArray[np.float32],
    p: NDArray[np.float32],
    impostors: NDArray[np.float32],
    metric: str = "wurzburg_cos",
    n_iter: int = 100,
    sub_frac: float = 0.5,
    seed: int = 42,
) -> NDArray[np.float32]: ...
def symz_matrix(sim: NDArray[np.float32]) -> NDArray[np.float32]: ...

def extract_gender_v2_streams(
    text: str,
    inv_words: Sequence[str],
    allowed_words: Sequence[str],
) -> Any: ...
def extract_gender_v2_batch(
    texts: Sequence[str],
    inv_words: Sequence[str],
    allowed_words: Sequence[str],
) -> Any: ...
def extract_region_streams(text: str, dialect_vocab: Sequence[str]) -> Any: ...
def extract_region_batch(texts: Sequence[str], dialect_vocab: Sequence[str]) -> Any: ...
def extract_age_streams(text: str, allowed_words: Sequence[str]) -> Any: ...
def extract_age_batch(texts: Sequence[str], allowed_words: Sequence[str]) -> Any: ...

def extract_features_v2_batch(
    texts: Sequence[str],
    allowed_words: Sequence[str],
    invariable_words: Sequence[str],
) -> tuple[list[tuple[str, ...]], NDArray[np.float64]]: ...
def dense_stat_names() -> list[str]: ...

def extract_spectrogram_soft_batch(
    texts: Sequence[str],
    words: Sequence[str],
    morph_suffixes: Sequence[str],
    morph_prefixes: Sequence[str],
    unit: str = "sentence",
    min_tweet_chars: int = 12,
    n_bins: int = 8,
) -> NDArray[np.float32]: ...
def extract_spectrogram_3scale_batch(
    texts: Sequence[str],
    words: Sequence[str],
    morph_suffixes: Sequence[str],
    morph_prefixes: Sequence[str],
    min_tweet_chars: int = 12,
    n_bins: int = 8,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]: ...
def spectrogram_structural_names() -> list[str]: ...

def fit_tfidf_vocab_rs(*args: Any, **kwargs: Any) -> Any: ...
def transform_tfidf_batch_rs(*args: Any, **kwargs: Any) -> Any: ...
def fit_standard_scaler_rs(*args: Any, **kwargs: Any) -> Any: ...
def standardize_clip_l2_rs(*args: Any, **kwargs: Any) -> Any: ...
