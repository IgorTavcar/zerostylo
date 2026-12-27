"""Model-free, deterministic stylometric explainability utilities (NumPy-only).

Provides:
- ``compute_conflict_score``: Per-feature Conflict Score ``C = sum(|s_i|) / (|sum(s_i)| + eps)``
  and consensus ratio, optionally broken down per feature block.
- ``describe_feature``: Deterministic plain-language decoder for dense stats,
  prosody channels, structural/AI-detection features, and positional tokens.
- ``explain_pair``: Exact additive per-feature attribution for cosine or L1
  comparisons with supporting markers, diverging markers, and Conflict Score ``C``.
- ``explain_outliers``: Sentence-level anomaly tracing from ``extract_sentence_frames``
  pointing directly to ``text[start:end]`` character spans.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Mapping, Sequence

import numpy as np

_DENSE_LABELS: dict[str, tuple[str, str]] = {
    "mattr_100": ("Higher lexical diversity (MATTR-100)", "Lower lexical diversity (MATTR-100)"),
    "yules_k": ("Higher vocabulary repetition (Yule's K)", "Lower vocabulary repetition (Yule's K)"),
    "hapax_ratio": ("More once-used words (hapax ratio)", "Fewer once-used words (hapax ratio)"),
    "fw_density": ("Higher function-word density", "Lower function-word density"),
    "inv_density": ("Higher invariable/discourse-word density", "Lower invariable/discourse-word density"),
    "wlen_1": ("More 1-letter words", "Fewer 1-letter words"),
    "wlen_2": ("More 2-letter words", "Fewer 2-letter words"),
    "wlen_3": ("More 3-letter words", "Fewer 3-letter words"),
    "wlen_4": ("More 4-letter words", "Fewer 4-letter words"),
    "wlen_5": ("More 5-letter words", "Fewer 5-letter words"),
    "wlen_6": ("More 6-letter words", "Fewer 6-letter words"),
    "wlen_7": ("More 7-letter words", "Fewer 7-letter words"),
    "wlen_8plus": ("More long words (8+ letters)", "Fewer long words (8+ letters)"),
    "mean_wlen": ("Longer average word length", "Shorter average word length"),
    "std_wlen": ("Wider word-length spread", "Narrower word-length spread"),
    "clause_mean": ("Longer average clauses", "Shorter average clauses"),
    "clause_median": ("Longer median clauses", "Shorter median clauses"),
    "clause_iqr": ("More variable clause lengths", "More uniform clause lengths"),
    "rate_comma": ("Higher comma rate", "Lower comma rate"),
    "rate_period": ("Higher period rate", "Lower period rate"),
    "rate_excl": ("More exclamation marks (!)", "Fewer exclamation marks (!)"),
    "rate_quest": ("More question marks (?)", "Fewer question marks (?)"),
    "rate_ellipsis": ("More ellipses (...)", "Fewer ellipses (...)"),
    "diacritic_c": ("Higher preservation of 'č'", "Lower preservation of 'č'"),
    "diacritic_s": ("Higher preservation of 'š'", "Lower preservation of 'š'"),
    "diacritic_z": ("Higher preservation of 'ž'", "Lower preservation of 'ž'"),
    "colloquial_ratio": ("Higher colloquial register ratio", "More standard/formal register ratio"),
}

_PROSODY_LABELS: dict[str, str] = {
    "ln_n_words": "sentence length (log words)",
    "n_clauses": "clauses per sentence",
    "mean_wlen": "mean word length",
    "std_wlen": "word-length spread",
    "long_w_ratio": "long-word ratio (>=8 chars)",
    "short_w_ratio": "short-word ratio (<=3 chars)",
    "comma_rate": "comma rate",
    "semi_rate": "semicolon rate",
    "colon_rate": "colon rate",
    "dash_rate": "dash rate",
    "paren_rate": "parenthesis rate",
    "excl_end": "exclamation endings",
    "quest_end": "question endings",
    "ellip_flag": "ellipsis usage",
    "cap_ratio": "capitalization ratio",
    "digit_ratio": "digit ratio",
    "quote_rate": "quotation-mark rate",
    "conj_start": "conjunction sentence starts",
    "neg_start": "negation sentence starts",
    "short_sent_flag": "short sentences (<=6 words)",
    "sl_fw_rate": "Slovenian function-word rate",
    "sl_clitic_rate": "Slovenian clitic rate",
    "sl_clitic_rel_pos": "Slovenian clitic position",
    "sl_clitic_pos2_hit": "Slovenian Wackernagel pos-2 clitic",
    "sl_particle_rate": "Slovenian particle rate",
    "sl_fw_rel_pos": "Slovenian function-word position",
    "sl_suf_ti": "Slovenian -ti suffix rate",
    "sl_suf_nje": "Slovenian -nje suffix rate",
    "sl_suf_ost": "Slovenian -ost suffix rate",
    "sl_suf_stvo": "Slovenian -stvo suffix rate",
    "sl_suf_cija": "Slovenian -cija suffix rate",
    "sl_suf_ski": "Slovenian -ski suffix rate",
}

_PROSODY_SUFFIX_LABELS: dict[str, str] = {
    "_mean": "average",
    "_std": "variability (std)",
    "_mad": "dispersion (MAD)",
    "_lag1": "lag-1 sentence autocorrelation",
    "_lag2": "lag-2 sentence autocorrelation",
    "_jump": "sentence-to-sentence jump size",
}


def compute_conflict_score(
    contributions: np.ndarray | Sequence[float],
    *,
    block_slices: Mapping[str, tuple[int, int]] | None = None,
    eps: float = 1e-6,
) -> dict[str, Any]:
    """Compute Per-Feature Conflict Score ``C = sum(|s_i|) / (|sum(s_i)| + eps)``.

    - ``conflict_score == 1.0``: pure consensus (all non-zero features agree in sign).
    - ``conflict_score >> 1.0``: heavy cancellation between agreeing and opposing signals.
    - ``consensus_ratio``: ``|sum(s_i)| / (sum(|s_i|) + eps)`` in ``[0, 1]``.
    """
    arr = np.asarray(contributions, dtype=np.float64).ravel()
    if arr.size == 0:
        return {
            "conflict_score": 1.0,
            "consensus_ratio": 1.0,
            "net_sum": 0.0,
            "abs_sum": 0.0,
            "pos_sum": 0.0,
            "neg_sum": 0.0,
            "n_pos": 0,
            "n_neg": 0,
            "block_conflict": {},
        }

    abs_sum = float(np.sum(np.abs(arr)))
    net_sum = float(np.sum(arr))
    pos_sum = float(np.sum(arr[arr > 0]))
    neg_sum = float(np.sum(arr[arr < 0]))
    conflict = float(abs_sum / (abs(net_sum) + eps)) if abs_sum > 0 else 1.0
    consensus = float(abs(net_sum) / (abs_sum + eps)) if abs_sum > 0 else 1.0

    block_conflict: dict[str, dict[str, float]] = {}
    if block_slices:
        for bname, (s0, s1) in block_slices.items():
            sub = arr[s0:s1]
            b_abs = float(np.sum(np.abs(sub)))
            b_net = float(np.sum(sub))
            b_c = float(b_abs / (abs(b_net) + eps)) if b_abs > 0 else 1.0
            block_conflict[bname] = {
                "conflict_score": round(b_c, 4),
                "net_sum": round(b_net, 5),
                "abs_sum": round(b_abs, 5),
            }

    return {
        "conflict_score": round(conflict, 4),
        "consensus_ratio": round(consensus, 4),
        "net_sum": round(net_sum, 5),
        "abs_sum": round(abs_sum, 5),
        "pos_sum": round(pos_sum, 5),
        "neg_sum": round(neg_sum, 5),
        "n_pos": int(np.sum(arr > 0)),
        "n_neg": int(np.sum(arr < 0)),
        "block_conflict": block_conflict,
    }


def describe_feature(name: str, direction: str = "HIGH") -> str:
    """Deterministically decode a feature name into plain language."""
    if name in _DENSE_LABELS:
        hi, lo = _DENSE_LABELS[name]
        if direction == "HIGH":
            return hi
        if direction == "LOW":
            return lo
        return f"Diverges on {name}"

    if name in _PROSODY_LABELS:
        label = _PROSODY_LABELS[name]
        prefix = "Higher" if direction == "HIGH" else ("Lower" if direction == "LOW" else "Divergent")
        return f"{prefix} {label}"

    for sfx, sfx_label in _PROSODY_SUFFIX_LABELS.items():
        if name.endswith(sfx):
            base = name[: -len(sfx)]
            if base in _PROSODY_LABELS:
                prefix = "Higher" if direction == "HIGH" else ("Lower" if direction == "LOW" else "Divergent")
                return f"{prefix} {sfx_label} of {_PROSODY_LABELS[base]}"

    if name.startswith("shuf_"):
        pretty = name[5:].replace("_", " ")
        prefix = "Higher" if direction == "HIGH" else ("Lower" if direction == "LOW" else "Divergent")
        return f"{prefix} sequence-order excess ({pretty})"

    if name.startswith(("f1_", "f2_", "f3_", "f4_", "f5a_", "f5b_")):
        group, _, rest = name.partition("_")
        group_map = {
            "f1": "positional rhythm",
            "f2": "stream compressibility",
            "f3": "structural contour",
            "f4": "English closed-class syntax",
            "f5a": "syllable/punctuation rhythm",
            "f5b": "English morph/boundary",
        }
        prefix = "Higher" if direction == "HIGH" else ("Lower" if direction == "LOW" else "Divergent")
        return f"{prefix} {group_map.get(group, group)}: {rest.replace('_', ' ')}"

    verb = "Overuses" if direction == "HIGH" else ("Avoids" if direction == "LOW" else "Diverges on")
    return f"{verb} `{name}`"


@dataclass
class FeatureContribution:
    index: int
    name: str
    value_a: float
    value_b: float
    contribution: float
    tag: str
    description: str


@dataclass
class PairExplanation:
    metric: str
    label_a: str
    label_b: str
    similarity: float
    conflict_score: float
    consensus_ratio: float
    block_conflict: dict[str, dict[str, float]] = field(default_factory=dict)
    supporting: list[FeatureContribution] = field(default_factory=list)
    diverging: list[FeatureContribution] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_markdown(self) -> str:
        lines = [
            f"### Pair Explanation: {self.label_a} vs. {self.label_b}",
            f"- **Metric:** `{self.metric}` | **Score:** `{self.similarity:.4f}` | "
            f"**Conflict C:** `{self.conflict_score:.3f}` | **Consensus:** `{self.consensus_ratio:.3f}`",
        ]
        if self.block_conflict:
            lines.append("")
            lines.append("#### Per-Block Consensus")
            lines.append("| Block | Net | Abs | Conflict C |")
            lines.append("| :--- | ---: | ---: | ---: |")
            for b, stats in self.block_conflict.items():
                lines.append(
                    f"| `{b}` | `{stats['net_sum']:+.4f}` | `{stats['abs_sum']:.4f}` | `{stats['conflict_score']:.3f}` |"
                )
        if self.supporting:
            lines.append("")
            lines.append("#### Top Supporting Features")
            lines.append(f"| Feature | {self.label_a} | {self.label_b} | Contrib | Pattern | Summary |")
            lines.append("| :--- | ---: | ---: | ---: | :--- | :--- |")
            for item in self.supporting:
                lines.append(
                    f"| `{item.name}` | `{item.value_a:+.3f}` | `{item.value_b:+.3f}` | "
                    f"`{item.contribution:+.4f}` | `{item.tag}` | {item.description} |"
                )
        if self.diverging:
            lines.append("")
            lines.append("#### Top Diverging Features")
            lines.append(f"| Feature | {self.label_a} | {self.label_b} | Contrib | Summary |")
            lines.append("| :--- | ---: | ---: | ---: | :--- |")
            for item in self.diverging:
                lines.append(
                    f"| `{item.name}` | `{item.value_a:+.3f}` | `{item.value_b:+.3f}` | "
                    f"`{item.contribution:+.4f}` | {item.description} |"
                )
        return "\n".join(lines)


def explain_pair(
    u: np.ndarray | Sequence[float],
    v: np.ndarray | Sequence[float],
    feature_names: Sequence[str],
    *,
    metric: Literal["cosine", "l1"] = "cosine",
    top_k: int = 15,
    block_slices: Mapping[str, tuple[int, int]] | None = None,
    labels: tuple[str, str] = ("Doc A", "Doc B"),
    eps: float = 1e-8,
) -> PairExplanation:
    """Compute exact additive per-feature attribution for a document pair.

    Parameters
    ----------
    u, v:
        1D feature vectors of equal length (typically z-scored across a corpus).
    feature_names:
        Human-readable names corresponding to each dimension of ``u`` and ``v``.
    metric:
        ``"cosine"`` computes ``s_i = u_hat_i * v_hat_i`` on L2-normalized vectors.
        ``"l1"`` computes ``s_i = -|u_i - v_i|`` (negative Burrows Manhattan distance).
    top_k:
        Maximum number of supporting and diverging features to return.
    block_slices:
        Optional mapping ``block_name -> (start, end)`` for per-block Conflict Score.
    """
    ua = np.asarray(u, dtype=np.float64).ravel()
    va = np.asarray(v, dtype=np.float64).ravel()
    if ua.shape != va.shape:
        raise ValueError(f"Shape mismatch: u has shape {ua.shape}, v has shape {va.shape}")
    if len(feature_names) != ua.size:
        raise ValueError(
            f"feature_names length ({len(feature_names)}) must match vector dim ({ua.size})"
        )

    if metric == "cosine":
        un = ua / (float(np.linalg.norm(ua)) + eps)
        vn = va / (float(np.linalg.norm(va)) + eps)
        contrib = un * vn
        sim = float(np.sum(contrib))
        support_idx = np.argsort(-contrib)
        diverge_idx = np.argsort(contrib)
    elif metric == "l1":
        contrib = -np.abs(ua - va)
        sim = float(np.sum(contrib))
        # Closest agreement first (least negative), largest gap first (most negative)
        support_idx = np.argsort(-contrib)
        diverge_idx = np.argsort(contrib)
    else:
        raise ValueError(f"Unsupported metric {metric!r}; expected 'cosine' or 'l1'.")

    cstats = compute_conflict_score(contrib, block_slices=block_slices)

    supporting: list[FeatureContribution] = []
    for idx in support_idx[:top_k]:
        i = int(idx)
        cval = float(contrib[i])
        if metric == "cosine" and cval <= 0.0:
            break
        uval, vval = float(ua[i]), float(va[i])
        if metric == "cosine":
            tag = "BOTH_HIGH" if (uval >= 0 and vval >= 0) else "BOTH_LOW"
            direction = "HIGH" if tag == "BOTH_HIGH" else "LOW"
        else:
            tag = "ALIGNED"
            direction = "HIGH" if (0.5 * (uval + vval)) >= 0 else "LOW"
        supporting.append(
            FeatureContribution(
                index=i,
                name=feature_names[i],
                value_a=uval,
                value_b=vval,
                contribution=cval,
                tag=tag,
                description=describe_feature(feature_names[i], direction),
            )
        )

    diverging: list[FeatureContribution] = []
    for idx in diverge_idx[:top_k]:
        i = int(idx)
        cval = float(contrib[i])
        if cval >= 0.0:
            break
        uval, vval = float(ua[i]), float(va[i])
        diverging.append(
            FeatureContribution(
                index=i,
                name=feature_names[i],
                value_a=uval,
                value_b=vval,
                contribution=cval,
                tag="DIVERGE",
                description=describe_feature(feature_names[i], "DIFF"),
            )
        )

    return PairExplanation(
        metric=metric,
        label_a=labels[0],
        label_b=labels[1],
        similarity=round(sim, 5),
        conflict_score=cstats["conflict_score"],
        consensus_ratio=cstats["consensus_ratio"],
        block_conflict=cstats["block_conflict"],
        supporting=supporting,
        diverging=diverging,
    )


@dataclass
class SentenceOutlier:
    sentence_idx: int
    start_char: int
    end_char: int
    rms_z: float
    max_abs_z: float
    snippet: str
    top_drivers: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class OutlierReport:
    n_sentences: int
    z_threshold: float
    outliers: list[SentenceOutlier] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_markdown(self) -> str:
        lines = [
            f"### Sentence Outlier Trace ({len(self.outliers)} / {self.n_sentences} sentences, z >= {self.z_threshold:.1f})",
        ]
        for o in self.outliers:
            drivers = ", ".join(f"`{d['name']}` ({d['z']:+.2f})" for d in o.top_drivers)
            lines.append(
                f"- **#{o.sentence_idx} [{o.start_char}:{o.end_char}]** "
                f"(rms_z=`{o.rms_z:.2f}`, max|z|=`{o.max_abs_z:.2f}`): "
                f"{o.snippet!r} — drivers: {drivers}"
            )
        return "\n".join(lines)


def explain_outliers(
    text: str,
    frames: np.ndarray,
    spans: Sequence[tuple[int, int]],
    feature_names: Sequence[str],
    *,
    top_k: int = 5,
    z_threshold: float = 2.0,
    max_drivers: int = 4,
    max_snippet_chars: int = 160,
) -> OutlierReport:
    """Identify anomalous sentences using within-document channel z-scores."""
    mat = np.asarray(frames, dtype=np.float64)
    if mat.ndim != 2:
        raise ValueError(f"frames must be 2D [S, D], got shape {mat.shape}")
    n_sents, dim = mat.shape
    if len(spans) != n_sents:
        raise ValueError(f"spans length ({len(spans)}) must match frames rows ({n_sents})")
    if len(feature_names) != dim:
        raise ValueError(
            f"feature_names length ({len(feature_names)}) must match frames cols ({dim})"
        )
    if n_sents < 2:
        return OutlierReport(n_sentences=n_sents, z_threshold=z_threshold, outliers=[])

    mu = mat.mean(axis=0)
    sd = mat.std(axis=0)
    active = sd > 1e-6
    z = np.zeros_like(mat)
    z[:, active] = (mat[:, active] - mu[active]) / sd[active]

    rms_z = np.sqrt(np.mean(z * z, axis=1))
    max_abs_z = np.max(np.abs(z), axis=1)

    order = np.argsort(-rms_z)
    outliers: list[SentenceOutlier] = []
    for idx in order:
        i = int(idx)
        if float(max_abs_z[i]) < z_threshold and len(outliers) >= top_k:
            break
        if float(max_abs_z[i]) < z_threshold:
            continue
        cs, ce = spans[i]
        raw_snip = text[cs:ce].strip()
        if len(raw_snip) > max_snippet_chars:
            raw_snip = raw_snip[: max_snippet_chars - 1].rstrip() + "…"
        d_order = np.argsort(-np.abs(z[i]))[:max_drivers]
        drivers = [
            {
                "name": feature_names[int(j)],
                "z": round(float(z[i, int(j)]), 3),
                "value": round(float(mat[i, int(j)]), 4),
                "description": describe_feature(
                    feature_names[int(j)], "HIGH" if z[i, int(j)] >= 0 else "LOW"
                ),
            }
            for j in d_order
        ]
        outliers.append(
            SentenceOutlier(
                sentence_idx=i,
                start_char=int(cs),
                end_char=int(ce),
                rms_z=round(float(rms_z[i]), 4),
                max_abs_z=round(float(max_abs_z[i]), 4),
                snippet=raw_snip,
                top_drivers=drivers,
            )
        )
        if len(outliers) >= top_k:
            break

    return OutlierReport(n_sentences=n_sents, z_threshold=z_threshold, outliers=outliers)
