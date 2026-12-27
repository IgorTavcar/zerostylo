"""Example 05: Generate README showcase plots (positional spectrograms, explainability, throughput).

Requires optional ``matplotlib`` (not a runtime dependency of ``zerostylo``).
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import zerostylo

DATA_DIR = Path(__file__).parent / "data"
DEFAULT_OUT_DIR = Path(__file__).parent.parent / "assets"


def make_spectrogram_plot(out_dir: Path) -> Path:
    struct_names = zerostylo.spectrogram_structural_names()
    focus_words = ["the", "and", "but", "however", "i"]
    soft = zerostylo.extract_spectrogram_soft_batch(
        [
            (DATA_DIR / "en_journalist_a.txt").read_text(encoding="utf-8")
            + " "
            + (DATA_DIR / "en_journalist_b.txt").read_text(encoding="utf-8"),
            (DATA_DIR / "en_academic_a.txt").read_text(encoding="utf-8")
            + " "
            + (DATA_DIR / "en_academic_b.txt").read_text(encoding="utf-8"),
            (DATA_DIR / "en_conversational_a.txt").read_text(encoding="utf-8")
            + " "
            + (DATA_DIR / "en_conversational_b.txt").read_text(encoding="utf-8"),
        ],
        words=focus_words,
        morph_suffixes=[],
        morph_prefixes=[],
        unit="sentence",
        n_bins=8,
    )
    all_names = struct_names + [f"w:{w}" for w in focus_words]
    selected = [
        "PUNCT_COMMA",
        "PUNCT_SEMICOLON",
        "PUNCT_DASH",
        "PUNCT_EXCL",
        "PUNCT_QUEST",
        "TOK_INITCAP",
        "WLEN_SHORT",
        "WLEN_LONG",
        "w:the",
        "w:and",
        "w:however",
        "w:i",
    ]
    pretty = {
        "PUNCT_COMMA": "Comma (,)",
        "PUNCT_SEMICOLON": "Semicolon (;)",
        "PUNCT_DASH": "Dash (—)",
        "PUNCT_EXCL": "Exclamation (!)",
        "PUNCT_QUEST": "Question (?)",
        "TOK_INITCAP": "InitCap word",
        "WLEN_SHORT": "Short word (<=3)",
        "WLEN_LONG": "Long word (>=8)",
        "w:the": "Word 'the'",
        "w:and": "Word 'and'",
        "w:however": "Word 'however'",
        "w:i": "Word 'I'",
    }
    row_idx = [all_names.index(k) for k in selected]
    n_bins = 8
    mats = [soft[i].reshape(len(all_names), n_bins)[row_idx] for i in range(3)]
    vmax = float(max(m.max() for m in mats)) or 1.0

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 5.2), sharey=True, constrained_layout=True)
    titles = ["Journalist", "Academic", "Conversational"]
    im = None
    for ax, mat, title in zip(axes, mats, titles):
        im = ax.imshow(mat, aspect="auto", cmap="magma", vmin=0.0, vmax=vmax)
        ax.set_title(title, fontsize=12, fontweight="bold", pad=8)
        ax.set_xticks([0, 3.5, 7])
        ax.set_xticklabels(["0%\n(start)", "50%\n(middle)", "100%\n(end)"], fontsize=9)
        ax.grid(False)
    axes[0].set_yticks(range(len(selected)))
    axes[0].set_yticklabels([pretty[k] for k in selected], fontsize=9.5)
    cbar = fig.colorbar(im, ax=axes, shrink=0.88, pad=0.02)
    cbar.set_label("log1p(soft event rate per 100 sentences)", fontsize=9.5)
    fig.suptitle(
        "Positional Stylometric Spectrograms Across Writing Styles (zerostylo, Zero-NLP)",
        fontsize=13.5,
        fontweight="bold",
    )
    out = out_dir / "positional_spectrogram.png"
    fig.savefig(out, dpi=180, facecolor="white")
    plt.close(fig)
    return out


def make_explainability_plot(out_dir: Path) -> Path:
    names = [
        "en_journalist_a.txt",
        "en_journalist_b.txt",
        "en_academic_a.txt",
        "en_academic_b.txt",
        "en_conversational_a.txt",
        "en_conversational_b.txt",
    ]
    texts = [(DATA_DIR / n).read_text(encoding="utf-8") for n in names]
    pros_p, _, _ = zerostylo.extract_prosodic_batch(texts, lang_agnostic=True)
    p_names, _ = zerostylo.prosody_feature_names(lang_agnostic=True)
    z = zerostylo.zscore_by_corpus(pros_p, clip=6.0)
    exp = zerostylo.explain_pair(
        z[2], z[3], p_names, metric="cosine", top_k=5, labels=("academic_a", "academic_b")
    )

    items = list(reversed(exp.diverging[:5])) + list(reversed(exp.supporting[:5]))
    labels = [it.name for it in items]
    vals = [it.contribution for it in items]
    colors = ["#c94040" if v < 0 else "#2a8c55" for v in vals]

    spliced_text = (DATA_DIR / "en_spliced_doc.txt").read_text(encoding="utf-8")
    frames, spans = zerostylo.extract_sentence_frames(spliced_text, lang_agnostic=True)
    f_names = zerostylo.prosody_frame_names(lang_agnostic=True)
    mu = frames.mean(axis=0)
    sd = frames.std(axis=0)
    active = sd > 1e-6
    zm = np.zeros_like(frames)
    zm[:, active] = (frames[:, active] - mu[active]) / sd[active]
    rms_z = np.sqrt(np.mean(zm * zm, axis=1))
    outliers = zerostylo.explain_outliers(
        spliced_text, frames, spans, f_names, top_k=2, z_threshold=2.0
    )
    out_idxs = {o.sentence_idx for o in outliers.outliers}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9), constrained_layout=True)

    y = np.arange(len(labels))
    ax1.barh(y, vals, color=colors, height=0.68, edgecolor="none")
    ax1.axvline(0.0, color="#333333", linewidth=0.9)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.8)
    ax1.set_xlabel("Additive cosine contribution", fontsize=9.5)
    ax1.set_title(
        f"Pairwise Attribution: academic_a vs. academic_b\n"
        f"Score = {exp.similarity:+.3f}  |  Conflict C = {exp.conflict_score:.2f}  |  Consensus = {exp.consensus_ratio:.2f}",
        fontsize=10.5,
        fontweight="bold",
        pad=8,
    )
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    sx = np.arange(len(rms_z))
    ax2.plot(sx, rms_z, color="#355c9a", linewidth=2.0, marker="o", markersize=6.5, zorder=3)
    for i in out_idxs:
        ax2.scatter([i], [rms_z[i]], color="#d13f3f", s=110, zorder=4)
    ax2.axhline(float(np.median(rms_z)), color="#777777", linestyle=":", linewidth=1.1, label="Median RMS z")
    for o in outliers.outliers:
        short = o.snippet if len(o.snippet) <= 28 else o.snippet[:27] + "…"
        if o.sentence_idx <= 4:
            xytext = (0.35, rms_z[o.sentence_idx] + 0.22)
        else:
            xytext = (5.55, rms_z[o.sentence_idx] - 0.08)
        ax2.annotate(
            f"#{o.sentence_idx}: {short}",
            xy=(o.sentence_idx, rms_z[o.sentence_idx]),
            xytext=xytext,
            fontsize=8.0,
            color="#a12222",
            fontweight="bold",
            arrowprops={"arrowstyle": "->", "color": "#a12222", "lw": 1.0},
        )
    ax2.set_xticks(sx)
    ax2.set_xlabel("Sentence index in document", fontsize=9.5)
    ax2.set_ylabel("Within-document RMS |z|", fontsize=9.5)
    ax2.set_title(
        "Sentence-Level Outlier Trace (en_spliced_doc.txt)\nExact Unicode spans highlighted",
        fontsize=10.5,
        fontweight="bold",
        pad=8,
    )
    ax2.set_ylim(0.0, float(rms_z.max()) + 0.45)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", frameon=False, fontsize=8.8)

    fig.suptitle(
        "Model-Free Explainability in zerostylo (Zero LLM, Zero Training)",
        fontsize=13.5,
        fontweight="bold",
    )
    out = out_dir / "explainability_pair_and_outliers.png"
    fig.savefig(out, dpi=180, facecolor="white")
    plt.close(fig)
    return out


def make_benchmark_plot(out_dir: Path, n_docs: int = 2000) -> Path:
    base_docs = [
        (DATA_DIR / fn).read_text(encoding="utf-8")
        for fn in (
            "en_academic_a.txt",
            "en_academic_b.txt",
            "en_journalist_a.txt",
            "en_conversational_a.txt",
        )
    ]
    docs = [base_docs[i % len(base_docs)] for i in range(n_docs)]
    md_doc = (DATA_DIR / "en_tech_markdown_a.md").read_text(encoding="utf-8")
    md_docs = [md_doc] * n_docs
    en_fw = zerostylo.load_vocab("en_fw")
    vocab = {".": 2, ",": 18, **{w: 19 + i for i, w in enumerate(en_fw)}}
    tok = zerostylo.EnglishSkeletonTokenizer(vocab, {}, {}, {}, 0)

    def run(fn) -> float:
        fn()
        t0 = time.perf_counter()
        fn()
        return n_docs / max(time.perf_counter() - t0, 1e-9)

    entries = sorted(
        [
            ("Shuffle excess (5× null, 30d)", run(lambda: zerostylo.extract_shuffle_excess_batch(docs, 200, 5))),
            ("AI-distill primitives (451d)", run(lambda: zerostylo.extract_ai_distill_batch(docs))),
            ("3-scale spectrogram (EN)", run(lambda: zerostylo.extract_spectrogram_3scale_batch(docs, en_fw[:40], [], []))),
            ("Prosody batch (lang-agnostic)", run(lambda: zerostylo.extract_prosodic_batch(docs, lang_agnostic=True))),
            ("EnglishSkeletonTokenizer", run(lambda: tok.encode_batch(docs))),
            ("Markdown/RST normalizer", run(lambda: zerostylo.normalize_structured_text_batch(md_docs))),
        ],
        key=lambda e: e[1],
    )
    labels = [e[0] for e in entries]
    rates = [e[1] for e in entries]

    fig, ax = plt.subplots(figsize=(9.2, 4.1), constrained_layout=True)
    y = np.arange(len(labels))
    bars = ax.barh(y, rates, color="#2b6cb0", height=0.62)
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.8)
    ax.set_xlabel("Throughput (docs/second, log scale)", fontsize=9.8)
    ax.set_title(
        f"zerostylo Local CPU Throughput (rayon release, {os.cpu_count()} threads, N={n_docs:,} docs)",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    max_r = max(rates)
    ax.set_xlim(right=max_r * 3.4)
    for bar, r in zip(bars, rates):
        ax.text(r * 1.12, bar.get_y() + bar.get_height() / 2.0, f"{r:,.0f} docs/s", va="center", fontsize=8.8, color="#1a365d", fontweight="bold")
    ax.grid(axis="x", which="both", linestyle="--", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    out = out_dir / "throughput_benchmark.png"
    fig.savefig(out, dpi=180, facecolor="white")
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate README showcase plots for zerostylo.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    p1 = make_spectrogram_plot(args.out_dir)
    p2 = make_explainability_plot(args.out_dir)
    p3 = make_benchmark_plot(args.out_dir, n_docs=200 if args.quick else 2000)
    for p in (p1, p2, p3):
        print(f"Wrote {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
