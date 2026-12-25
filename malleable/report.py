"""Compare runs: a markdown table of final metrics and training-curve plots."""

import os

from .tracking import read_metrics

TABLE_KEYS = [
    "immediate/recall", "immediate/paraphrase", "immediate/inference",
    "final/recall", "final/paraphrase", "final/inference",
    "retain_before/paraphrase", "retain_after/paraphrase", "lm_before", "lm_after",
]


def final_row(run_dir):
    rows = [r for r in read_metrics(os.path.join(run_dir, "metrics.jsonl")) if "final/recall" in r]
    return rows[-1] if rows else {}


def markdown_table(run_dirs):
    names = [os.path.basename(os.path.normpath(d)) for d in run_dirs]
    finals = [final_row(d) for d in run_dirs]
    lines = ["| metric | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for key in TABLE_KEYS:
        cells = [f"{f[key]:.3f}" if key in f else "-" for f in finals]
        lines.append(f"| {key} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def plot_curves(run_dirs, path, keys=("final/paraphrase", "final/inference", "retain_after/paraphrase")):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(keys), figsize=(4.5 * len(keys), 3.5))
    for d in run_dirs:
        rows = read_metrics(os.path.join(d, "metrics.jsonl"))
        for ax, key in zip(axes, keys):
            pts = [(r["step"], r[key]) for r in rows if key in r]
            if pts:
                ax.plot(*zip(*pts), marker="o", label=os.path.basename(os.path.normpath(d)))
    for ax, key in zip(axes, keys):
        ax.set_title(key)
        ax.set_xlabel("training step")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
