"""Example 07: Windowed AI-regularity & style-shift detection with final document annotation.

100% model-free out of the box (zero trained weights bundled). Uses exact Unicode
sentence spans from ``extract_sentence_frames``, overlapping sliding windows,
``extract_ai_distill_batch`` (451d), ``extract_shuffle_excess_batch`` (30d), and
medoid style-shift distance.

To plug in your own trained external classifier (e.g., LightGBM or LogisticRegression
fitted on ``track_a + track_b_en + shuffle_excess``), replace ``scores`` in
``score_windows()`` with ``probs = my_booster.predict(X_all)``.
"""

from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

import numpy as np
import zerostylo

DATA_DIR = Path(__file__).parent / "data"


def _zscore_1d(arr: np.ndarray) -> np.ndarray:
    mu = float(np.mean(arr))
    sd = float(np.std(arr))
    if sd < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - mu) / sd).astype(np.float32)


def score_windows(
    win_texts: list[str],
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, np.ndarray]]:
    """Compute transparent model-free regularity + medoid-shift scores per window."""
    track_a, track_b = zerostylo.extract_ai_distill_batch(win_texts, max_sents=200)
    shuf = zerostylo.extract_shuffle_excess_batch(win_texts, max_sents=200, n_shuffles=5)
    a_names, b_names = zerostylo.ai_distill_feature_names()
    sh_names = zerostylo.shuffle_excess_feature_names()

    # Concatenated 481d matrix (ready to pass directly to an external LightGBM/LogReg)
    x_all = np.ascontiguousarray(np.hstack([track_a, track_b, shuf]), dtype=np.float32)
    all_names = a_names + b_names + sh_names

    # 1. Style-shift distance from the document's medoid window
    mu, sd = zerostylo.fit_standard_scaler(x_all)
    z_all = zerostylo.standardize_clip_l2(x_all, mu, sd, clip_val=5.0)
    sim = z_all @ z_all.T
    medoid_idx = int(np.argmax(sim.mean(axis=1)))
    medoid_dist = 1.0 - sim[:, medoid_idx]

    # 2. Interpretable zero-training AI-regularity cues (positive = more uniform / formal / LLM-like)
    cues: dict[str, np.ndarray] = {
        "medoid_shift": _zscore_1d(medoid_dist),
        "dm_vs_hedge": _zscore_1d(track_b[:, b_names.index("f4_en_dm_vs_hedge")]),
        "low_contractions": _zscore_1d(-track_b[:, b_names.index("f4_en_contraction_rate")]),
        "low_slen_cv": _zscore_1d(-track_a[:, a_names.index("f3_slen_cv")]),
        "high_mean_wlen": _zscore_1d(track_a[:, a_names.index("f5a_syl_mean_mean")]),
        "low_excl_quest": _zscore_1d(
            -(track_b[:, b_names.index("f4_en_p1_rate")] + track_b[:, b_names.index("f4_en_p2_rate")])
        ),
    }

    raw_score = (
        0.30 * cues["medoid_shift"]
        + 0.25 * cues["dm_vs_hedge"]
        + 0.20 * cues["low_contractions"]
        + 0.15 * cues["low_slen_cv"]
        + 0.10 * cues["high_mean_wlen"]
    )
    # Map z-like score to [0, 1] display scale via logistic sigmoid
    scores = 1.0 / (1.0 + np.exp(-1.8 * raw_score))
    return scores.astype(np.float32), x_all, all_names, cues


def tier_for(score: float) -> str:
    if score >= 0.75:
        return "FLAGGED"
    if score >= 0.50:
        return "ELEVATED"
    return "NORMAL"


def group_contiguous_spans(
    spans: list[tuple[int, int]], sent_scores: np.ndarray
) -> list[tuple[str, int, int, int, int, float]]:
    """Group adjacent sentences with the same tier into contiguous annotation blocks."""
    blocks: list[tuple[str, int, int, int, int, float]] = []
    start_i = 0
    cur_tier = tier_for(float(sent_scores[0]))
    for i in range(1, len(spans)):
        t = tier_for(float(sent_scores[i]))
        if t != cur_tier:
            blocks.append(
                (
                    cur_tier,
                    start_i,
                    i - 1,
                    spans[start_i][0],
                    spans[i - 1][1],
                    float(np.mean(sent_scores[start_i:i])),
                )
            )
            start_i = i
            cur_tier = t
    blocks.append(
        (
            cur_tier,
            start_i,
            len(spans) - 1,
            spans[start_i][0],
            spans[-1][1],
            float(np.mean(sent_scores[start_i:])),
        )
    )
    return blocks


def save_annotation_plot(
    plot_path: Path,
    text: str,
    spans: list[tuple[int, int]],
    sent_scores: np.ndarray,
    blocks: list[tuple[str, int, int, int, int, float]],
    cues: dict[str, np.ndarray],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    n = len(spans)
    x = np.arange(n)

    fig = plt.figure(figsize=(12.2, 6.9), constrained_layout=True)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.05, 1.35])

    # Top panel: sentence-aggregated windowed score trajectory
    ax1 = fig.add_subplot(gs[0])
    ax1.axhspan(0.0, 0.50, color="#e9f5ee", alpha=0.65, zorder=0)
    ax1.axhspan(0.50, 0.75, color="#fff6e0", alpha=0.75, zorder=0)
    ax1.axhspan(0.75, 1.05, color="#fdeaea", alpha=0.80, zorder=0)
    ax1.axhline(0.75, color="#c0392b", linestyle="--", linewidth=1.1, label="Flagged threshold (0.75)")
    ax1.axhline(0.50, color="#c78a14", linestyle=":", linewidth=1.1, label="Elevated threshold (0.50)")
    ax1.plot(x, sent_scores, color="#1f4e79", linewidth=2.3, marker="o", markersize=5.2, zorder=3)

    for tier, s0, s1, _, _, mean_sc in blocks:
        if tier == "FLAGGED":
            ax1.axvspan(s0 - 0.35, s1 + 0.35, color="#d9534f", alpha=0.14, zorder=1)
            mid = 0.5 * (s0 + s1)
            ax1.annotate(
                f"Flagged splice\nsents #{s0}–#{s1} (mean {mean_sc:.2f})",
                xy=(mid, min(float(sent_scores[s0 : s1 + 1].max()), 0.98)),
                xytext=(mid, 0.22),
                ha="center",
                fontsize=8.8,
                fontweight="bold",
                color="#922b21",
                bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#c0392b", "alpha": 0.92},
                arrowprops={"arrowstyle": "->", "color": "#c0392b", "lw": 1.1},
            )

    ax1.set_ylim(0.0, 1.05)
    ax1.set_xlim(-0.5, n - 0.5)
    ax1.set_xticks(x[::2])
    ax1.set_ylabel("Windowed AI-regularity score", fontsize=9.8)
    ax1.set_xlabel("Sentence index", fontsize=9.8)
    ax1.set_title(
        "Windowed AI-Regularity & Style-Shift Trace (zerostylo, 481d model-free features)",
        fontsize=12.2,
        fontweight="bold",
        pad=8,
    )
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9, fontsize=8.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Bottom panel: clean color-coded final document annotation preview
    ax2 = fig.add_subplot(gs[1])
    ax2.axis("off")
    ax2.set_xlim(-0.015, 1.015)
    ax2.set_ylim(-0.02, 1.02)
    ax2.set_title(
        "Final Annotated Document Output (contiguous spans, exact Unicode char offsets)",
        fontsize=11.0,
        fontweight="bold",
        loc="left",
        pad=6,
    )

    palette = {
        "NORMAL": ("#edf7f0", "#2d7a47", "#1e5631"),
        "ELEVATED": ("#fff7e6", "#b7791f", "#7a4e0d"),
        "FLAGGED": ("#fdecec", "#c0392b", "#7f1d1d"),
    }

    # Build top cue summary string for flagged block
    cue_means = {k: float(np.mean(v[cues["dm_vs_hedge"] > 0.5])) if np.any(cues["dm_vs_hedge"] > 0.5) else 0.0 for k, v in cues.items()}
    top_cue_str = ", ".join(
        f"{k} ({val:+.2f}z)" for k, val in sorted(cue_means.items(), key=lambda kv: -kv[1])[:3]
    )

    y_top = 0.94
    n_blk = len(blocks)
    gap = 0.04
    box_h = min(0.24, (0.90 - gap * (n_blk - 1)) / max(n_blk, 1))
    for tier, s0, s1, c0, c1, mean_sc in blocks:
        fc, ec, tc = palette[tier]
        snippet = text[c0:c1].replace("\n", " ").strip()
        if len(snippet) > 195:
            snippet = snippet[:192].rsplit(" ", 1)[0] + "…"
        wrapped = textwrap.fill(snippet, width=108)
        header = f"[{tier}]  sents #{s0}–#{s1}  chars [{c0}:{c1}]  mean={mean_sc:.2f}"
        if tier == "FLAGGED":
            header += f"   |   top drivers: {top_cue_str}"
        rect = FancyBboxPatch(
            (0.01, y_top - box_h),
            0.98,
            box_h,
            boxstyle="round,pad=0.012,rounding_size=0.015",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.5,
        )
        ax2.add_patch(rect)
        ax2.text(
            0.025,
            y_top - 0.032,
            header,
            fontsize=8.6,
            fontweight="bold",
            color=tc,
            va="top",
        )
        ax2.text(
            0.025,
            y_top - 0.072,
            wrapped,
            fontsize=8.0,
            color="#222222",
            va="top",
            linespacing=1.28,
        )
        y_top -= box_h + gap

    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=180, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Windowed AI-regularity & document annotation example.")
    parser.add_argument(
        "--input",
        type=Path,
        default=DATA_DIR / "en_windowed_ai_splice.txt",
        help="Input plain-text or Markdown document.",
    )
    parser.add_argument("--window-sents", type=int, default=5)
    parser.add_argument("--plot", type=Path, default=None, help="Optional PNG output path (needs matplotlib).")
    args = parser.parse_args()

    text = args.input.read_text(encoding="utf-8")
    _, spans = zerostylo.extract_sentence_frames(text, lang_agnostic=True)
    n_sents = len(spans)
    w = min(args.window_sents, n_sents)
    win_texts = [text[spans[i][0] : spans[i + w - 1][1]] for i in range(n_sents - w + 1)]

    win_scores, x_all, _, cues = score_windows(win_texts)

    # Aggregate overlapping window scores onto individual sentences
    sent_sum = np.zeros(n_sents, dtype=np.float64)
    sent_cnt = np.zeros(n_sents, dtype=np.int32)
    for wi, sc in enumerate(win_scores):
        for si in range(wi, wi + w):
            sent_sum[si] += float(sc)
            sent_cnt[si] += 1
    sent_scores = (sent_sum / np.maximum(sent_cnt, 1)).astype(np.float32)

    blocks = group_contiguous_spans(spans, sent_scores)

    print(f"Document: {args.input.name} | {n_sents} sentences | {len(win_texts)} windows (W={w}) | features={x_all.shape}")
    print("-" * 78)
    print(f"{'Tier':<10} {'Sents':<10} {'Char Span':<14} {'Mean':>6}  Preview")
    print("-" * 78)
    for tier, s0, s1, c0, c1, mean_sc in blocks:
        prev = text[c0:c1].replace("\n", " ").strip()[:54]
        print(f"[{tier:<8}] #{s0:>2}-#{s1:<2}    [{c0:>4}:{c1:<4}]    {mean_sc:>5.2f}  {prev}...")

    if args.plot is not None:
        save_annotation_plot(args.plot, text, spans, sent_scores, blocks, cues)
        print(f"\nWrote plot -> {args.plot} ({args.plot.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
