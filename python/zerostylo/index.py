"""Lightweight, model-free ``CorpusIndex`` for multi-author retrieval & cross-checking.

Persists as ``vectors.npy`` (compact ``float16``), ``scaler.npz``, and ``meta.json``
(zero SQLite, zero pickle, zero dependencies beyond NumPy).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np

from zerostylo._zerostylo import (
    csls_topk,
    extract_fixed_vocab_counts,
    extract_prosodic_batch,
    fit_standard_scaler_rs,
    prosody_feature_names,
    standardize_clip_l2_rs,
    symz_topk,
)
from zerostylo.explain import PairExplanation, compute_conflict_score, explain_pair
from zerostylo.vocabs import load_vocab

__all__ = ["QueryHit", "CrossCheckPair", "CorpusIndex"]


@dataclass
class QueryHit:
    id: str
    score: float
    rank: int
    gap_to_next: float | None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CrossCheckPair:
    id_a: str
    id_b: str
    score: float
    mutual_top1: bool
    conflict_score: float
    consensus_ratio: float


def _resolve_vocab(vocab: str | Sequence[str] | None) -> list[str]:
    if vocab is None:
        return []
    if isinstance(vocab, str):
        return load_vocab(vocab)
    return [str(w).strip().lower() for w in vocab if str(w).strip()]


def _extract_raw_features(
    texts: Sequence[str],
    vocab_words: list[str],
    include_prosody: bool,
    lang_agnostic: bool,
) -> tuple[np.ndarray, list[str]]:
    blocks: list[np.ndarray] = []
    names: list[str] = []
    text_list = [str(t or "") for t in texts]

    if vocab_words:
        fw_map = {w: i for i, w in enumerate(vocab_words)}
        counts = extract_fixed_vocab_counts(
            text_list, fw_map, ngram_min=1, ngram_max=1, mode="word"
        )
        row_sums = np.maximum(counts.sum(axis=1, keepdims=True), 1.0)
        fw_rates = np.log1p(1000.0 * counts / row_sums).astype(np.float32)
        blocks.append(fw_rates)
        names.extend(f"fw:{w}" for w in vocab_words)

    if include_prosody:
        pros_p, _, _ = extract_prosodic_batch(text_list, lang_agnostic=lang_agnostic)
        p_names, _ = prosody_feature_names(lang_agnostic=lang_agnostic)
        blocks.append(np.asarray(pros_p, dtype=np.float32))
        names.extend(p_names)

    if not blocks:
        raise ValueError("At least one of vocab or include_prosody must be enabled.")
    mat = np.ascontiguousarray(np.hstack(blocks), dtype=np.float32)
    return mat, names


class CorpusIndex:
    """Zero-NLP, model-free multi-author index backed by Rust ``symz_topk`` / ``csls_topk``."""

    def __init__(
        self,
        *,
        vectors: np.ndarray,
        ids: list[str],
        feature_names: list[str],
        vocab_words: list[str],
        include_prosody: bool,
        lang_agnostic: bool,
        clip: float,
        mean: np.ndarray,
        std: np.ndarray,
        register_names: list[str],
        register_scalers: dict[str, tuple[np.ndarray, np.ndarray]],
        registers: list[str] | None = None,
        metadata: list[dict[str, Any]] | None = None,
    ) -> None:
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self.ids = list(ids)
        self._id_to_row = {doc_id: i for i, doc_id in enumerate(self.ids)}
        self.feature_names = list(feature_names)
        self.vocab_words = list(vocab_words)
        self.include_prosody = bool(include_prosody)
        self.lang_agnostic = bool(lang_agnostic)
        self.clip = float(clip)
        self.mean = np.ascontiguousarray(mean, dtype=np.float32)
        self.std = np.ascontiguousarray(std, dtype=np.float32)
        self.register_names = list(register_names)
        self.register_scalers = {
            k: (
                np.ascontiguousarray(mu, dtype=np.float32),
                np.ascontiguousarray(sd, dtype=np.float32),
            )
            for k, (mu, sd) in register_scalers.items()
        }
        self.registers = list(registers) if registers is not None else None
        self.metadata = (
            [dict(m) for m in metadata]
            if metadata is not None
            else [{} for _ in self.ids]
        )

    def __len__(self) -> int:
        return len(self.ids)

    @classmethod
    def from_texts(
        cls,
        texts: Sequence[str],
        ids: Sequence[str],
        *,
        vocab: str | Sequence[str] | None = "en_fw",
        include_prosody: bool = True,
        lang_agnostic: bool = True,
        clip: float = 6.0,
        registers: Sequence[str] | None = None,
        metadata: Sequence[dict[str, Any]] | None = None,
    ) -> "CorpusIndex":
        """Build a standardized, L2-normalized index directly from raw texts."""
        id_list = [str(x) for x in ids]
        if len(texts) != len(id_list):
            raise ValueError(
                f"texts ({len(texts)}) and ids ({len(id_list)}) must have the same length."
            )
        if len(id_list) == 0:
            raise ValueError("Cannot build a CorpusIndex from zero documents.")
        if len(set(id_list)) != len(id_list):
            raise ValueError("Document ids must be unique.")
        reg_list: list[str] | None = None
        if registers is not None:
            reg_list = [str(r) for r in registers]
            if len(reg_list) != len(id_list):
                raise ValueError(
                    f"registers ({len(reg_list)}) and ids ({len(id_list)}) must have the same length."
                )
        meta_list: list[dict[str, Any]] | None = None
        if metadata is not None:
            if len(metadata) != len(id_list):
                raise ValueError(
                    f"metadata ({len(metadata)}) and ids ({len(id_list)}) must have the same length."
                )
            meta_list = [dict(m) for m in metadata]

        vocab_words = _resolve_vocab(vocab)
        raw, feature_names = _extract_raw_features(
            texts, vocab_words, include_prosody, lang_agnostic
        )
        g_mu, g_sd = fit_standard_scaler_rs(raw)
        g_mu_arr = np.ascontiguousarray(g_mu, dtype=np.float32)
        g_sd_arr = np.ascontiguousarray(g_sd, dtype=np.float32)

        register_names: list[str] = []
        register_scalers: dict[str, tuple[np.ndarray, np.ndarray]] = {}

        if reg_list is None:
            vecs = np.asarray(
                standardize_clip_l2_rs(raw, g_mu_arr, g_sd_arr, clip_val=float(clip)),
                dtype=np.float32,
            )
        else:
            vecs = np.empty_like(raw, dtype=np.float32)
            reg_arr = np.array(reg_list, dtype=object)
            for rname in sorted(set(reg_list)):
                mask = reg_arr == rname
                idxs = np.nonzero(mask)[0]
                if idxs.size >= 2:
                    sub = np.ascontiguousarray(raw[idxs], dtype=np.float32)
                    r_mu, r_sd = fit_standard_scaler_rs(sub)
                    r_mu_arr = np.ascontiguousarray(r_mu, dtype=np.float32)
                    r_sd_arr = np.ascontiguousarray(r_sd, dtype=np.float32)
                    register_names.append(rname)
                    register_scalers[rname] = (r_mu_arr, r_sd_arr)
                    vecs[idxs] = np.asarray(
                        standardize_clip_l2_rs(sub, r_mu_arr, r_sd_arr, clip_val=float(clip)),
                        dtype=np.float32,
                    )
                else:
                    sub = np.ascontiguousarray(raw[idxs], dtype=np.float32)
                    vecs[idxs] = np.asarray(
                        standardize_clip_l2_rs(sub, g_mu_arr, g_sd_arr, clip_val=float(clip)),
                        dtype=np.float32,
                    )

        return cls(
            vectors=vecs,
            ids=id_list,
            feature_names=feature_names,
            vocab_words=vocab_words,
            include_prosody=include_prosody,
            lang_agnostic=lang_agnostic,
            clip=clip,
            mean=g_mu_arr,
            std=g_sd_arr,
            register_names=register_names,
            register_scalers=register_scalers,
            registers=reg_list,
            metadata=meta_list,
        )

    def _encode_one(self, text: str, register: str | None = None) -> np.ndarray:
        raw, _ = _extract_raw_features(
            [text], self.vocab_words, self.include_prosody, self.lang_agnostic
        )
        if register is not None and register in self.register_scalers:
            mu, sd = self.register_scalers[register]
        else:
            mu, sd = self.mean, self.std
        return np.ascontiguousarray(
            standardize_clip_l2_rs(raw, mu, sd, clip_val=self.clip),
            dtype=np.float32,
        )

    def save(self, dir_path: str | Path) -> Path:
        """Persist index to ``dir_path`` as ``vectors.npy`` (float16), ``scaler.npz``, and ``meta.json``."""
        out = Path(dir_path)
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "vectors.npy", self.vectors.astype(np.float16))

        scaler_payload: dict[str, np.ndarray] = {"mean": self.mean, "std": self.std}
        for i, rname in enumerate(self.register_names):
            r_mu, r_sd = self.register_scalers[rname]
            scaler_payload[f"reg_{i}_mean"] = r_mu
            scaler_payload[f"reg_{i}_std"] = r_sd
        np.savez_compressed(out / "scaler.npz", **scaler_payload)

        meta = {
            "version": 1,
            "ids": self.ids,
            "feature_names": self.feature_names,
            "vocab_words": self.vocab_words,
            "include_prosody": self.include_prosody,
            "lang_agnostic": self.lang_agnostic,
            "clip": self.clip,
            "registers": self.registers,
            "register_names": self.register_names,
            "metadata": self.metadata,
        }
        (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        return out

    @classmethod
    def load(cls, dir_path: str | Path) -> "CorpusIndex":
        """Load a persisted ``CorpusIndex`` from ``dir_path``."""
        src = Path(dir_path)
        meta = json.loads((src / "meta.json").read_text(encoding="utf-8"))
        vectors = np.load(src / "vectors.npy").astype(np.float32)
        scaler = np.load(src / "scaler.npz")
        register_names = list(meta.get("register_names", []))
        register_scalers = {
            rname: (
                scaler[f"reg_{i}_mean"].astype(np.float32),
                scaler[f"reg_{i}_std"].astype(np.float32),
            )
            for i, rname in enumerate(register_names)
        }
        return cls(
            vectors=vectors,
            ids=list(meta["ids"]),
            feature_names=list(meta["feature_names"]),
            vocab_words=list(meta["vocab_words"]),
            include_prosody=bool(meta["include_prosody"]),
            lang_agnostic=bool(meta["lang_agnostic"]),
            clip=float(meta["clip"]),
            mean=scaler["mean"].astype(np.float32),
            std=scaler["std"].astype(np.float32),
            register_names=register_names,
            register_scalers=register_scalers,
            registers=meta.get("registers"),
            metadata=meta.get("metadata"),
        )

    def _run_topk(
        self,
        q: np.ndarray,
        k: int,
        method: Literal["symz", "csls"],
        csls_k: int,
        exclude_self: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        if method == "symz":
            idx, sc = symz_topk(q, self.vectors, k=k, exclude_self=exclude_self)
        elif method == "csls":
            idx, sc = csls_topk(
                q, self.vectors, k_top=k, k_csls=csls_k, exclude_self=exclude_self
            )
        else:
            raise ValueError(f"Unknown method {method!r}; expected 'symz' or 'csls'.")
        return np.asarray(idx, dtype=np.int64), np.asarray(sc, dtype=np.float32)

    def _hits_from_row(
        self, idxs: np.ndarray, scores: np.ndarray, top_k: int
    ) -> list[QueryHit]:
        hits: list[QueryHit] = []
        limit = min(top_k, idxs.size)
        for rank in range(limit):
            j = int(idxs[rank])
            s = float(scores[rank])
            gap = float(s - float(scores[rank + 1])) if rank + 1 < idxs.size else None
            hits.append(
                QueryHit(
                    id=self.ids[j],
                    score=round(s, 5),
                    rank=rank + 1,
                    gap_to_next=round(gap, 5) if gap is not None else None,
                    metadata=dict(self.metadata[j]),
                )
            )
        return hits

    def query_text(
        self,
        text: str,
        *,
        top_k: int = 10,
        method: Literal["symz", "csls"] = "symz",
        csls_k: int = 10,
        register: str | None = None,
    ) -> list[QueryHit]:
        """Rank the indexed pool against an unseen query document."""
        q = self._encode_one(text, register=register)
        k_req = min(top_k + 1, len(self.ids))
        idxs, scores = self._run_topk(q, k_req, method, csls_k, exclude_self=False)
        return self._hits_from_row(idxs[0], scores[0], top_k)

    def query_id(
        self,
        doc_id: str,
        *,
        top_k: int = 10,
        method: Literal["symz", "csls"] = "symz",
        csls_k: int = 10,
    ) -> list[QueryHit]:
        """Rank the indexed pool against an already-indexed document (excluding itself)."""
        if doc_id not in self._id_to_row:
            raise KeyError(f"Unknown document id: {doc_id!r}")
        row_idx = self._id_to_row[doc_id]
        q = np.ascontiguousarray(self.vectors[row_idx : row_idx + 1], dtype=np.float32)
        k_req = min(top_k + 2, len(self.ids))
        idxs, scores = self._run_topk(q, k_req, method, csls_k, exclude_self=False)
        keep = idxs[0] != row_idx
        return self._hits_from_row(idxs[0][keep], scores[0][keep], top_k)

    def cross_check(
        self,
        *,
        top_k: int = 10,
        min_score: float = 2.0,
        mutual_only: bool = True,
        method: Literal["symz", "csls"] = "symz",
        csls_k: int = 10,
    ) -> list[CrossCheckPair]:
        """Streaming all-pairs cross-check (never materializes an ``N x N`` matrix)."""
        n = len(self.ids)
        if n < 2:
            return []
        k_eff = min(max(1, top_k), n - 1)
        idxs, scores = self._run_topk(
            self.vectors, k_eff, method, csls_k, exclude_self=True
        )

        # Map directed (i, j) -> score for undirected deduplication
        directed: dict[tuple[int, int], float] = {}
        for i in range(n):
            for pos in range(idxs.shape[1]):
                j = int(idxs[i, pos])
                if j != i:
                    directed[(i, j)] = float(scores[i, pos])

        top1 = idxs[:, 0]
        seen: set[tuple[int, int]] = set()
        out: list[CrossCheckPair] = []
        for (i, j), s_ij in directed.items():
            a, b = (i, j) if i < j else (j, i)
            if (a, b) in seen:
                continue
            seen.add((a, b))
            mutual_top1 = bool(int(top1[a]) == b and int(top1[b]) == a)
            if mutual_only and not mutual_top1:
                continue
            s_ji = directed.get((b, a))
            s_ab = directed.get((a, b))
            if s_ab is not None and s_ji is not None:
                score = 0.5 * (s_ab + s_ji)
            else:
                score = s_ab if s_ab is not None else s_ij
            if score < min_score:
                continue
            cstats = compute_conflict_score(self.vectors[a] * self.vectors[b])
            out.append(
                CrossCheckPair(
                    id_a=self.ids[a],
                    id_b=self.ids[b],
                    score=round(float(score), 5),
                    mutual_top1=mutual_top1,
                    conflict_score=float(cstats["conflict_score"]),
                    consensus_ratio=float(cstats["consensus_ratio"]),
                )
            )
        out.sort(key=lambda p: p.score, reverse=True)
        return out

    def explain(
        self,
        query_or_id: str,
        target_id: str,
        *,
        top_k: int = 10,
        metric: Literal["cosine", "l1"] = "cosine",
        register: str | None = None,
    ) -> PairExplanation:
        """Explain similarity between an indexed ID or raw text and ``target_id``."""
        if target_id not in self._id_to_row:
            raise KeyError(f"Unknown target_id: {target_id!r}")
        v = self.vectors[self._id_to_row[target_id]]
        if query_or_id in self._id_to_row:
            u = self.vectors[self._id_to_row[query_or_id]]
            label_a = query_or_id
        else:
            u = self._encode_one(query_or_id, register=register)[0]
            label_a = "Query"
        return explain_pair(
            u,
            v,
            self.feature_names,
            metric=metric,
            top_k=top_k,
            labels=(label_a, target_id),
        )
