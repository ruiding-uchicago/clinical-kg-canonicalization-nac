"""Reviewer #2 §16.2 — Precision–coverage curves for embedder comparison.

Replaces the fixed τ=0.85 comparison ("BGE 26%, SapBERT 32%, MedCPT 49% wrong")
with a proper Pareto front: at every accepted-rewrite coverage rate, what is
the wrong-rate? This is the right shape of the comparison, since cosine
distributions differ across embedders and a single τ is not a fair operating
point.

Method: for each (embedder, threshold) pair already in embedding_swap.json,
plot (rewrite_rate, wrong_among_accepted). Add matched-coverage entries
showing wrong-rate at fixed coverage levels (e.g., 5%, 10%, 15%).
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np

mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 200, "savefig.bbox": "tight",
})

OUT = Path("/home/ruiding/Hackathon2026/nac_paper/figures")
OUT.mkdir(exist_ok=True)


def main():
    swap = json.load(open("/home/ruiding/Hackathon2026/nac_paper/results/bc5cdr/embedding_swap.json"))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    colors = {"BGE-M3": "#2563eb", "SapBERT": "#dc2626", "MedCPT": "#ea580c"}

    # Left: Pareto curve — wrong-rate vs rewrite-rate
    for emb_name, summary in swap["embedders"].items():
        if not isinstance(summary, list): continue
        rates = [s["rewrite_rate"] for s in summary]
        wrongs = [1.0 - s["rewrite_accuracy"] for s in summary]
        thrs = [s["threshold"] for s in summary]
        axes[0].plot(rates, wrongs, "o-", label=emb_name,
                     color=colors.get(emb_name, "gray"), markersize=6, lw=1.5)
        # Annotate the τ=0.85 point
        for r, w, thr in zip(rates, wrongs, thrs):
            if abs(thr - 0.85) < 0.01:
                axes[0].annotate(f"τ=0.85", (r, w), textcoords="offset points",
                                 xytext=(8, 5), fontsize=8.5,
                                 color=colors.get(emb_name, "gray"))
                break
    axes[0].set_xlabel("Rewrite rate (coverage)")
    axes[0].set_ylabel("Wrong-concept rate among accepted rewrites")
    axes[0].set_title("Embedder Pareto front (BC5CDR test)\n— curve, not single τ —", fontsize=10)
    axes[0].legend(frameon=False, loc="lower right")
    axes[0].grid(alpha=0.3, lw=0.5)
    axes[0].set_xlim(0, 0.85)
    axes[0].set_ylim(0, 0.85)

    # Right: matched-coverage comparison — at fixed rewrite_rate of 10%, 5%, 2%, what's the wrong rate?
    target_coverages = [0.05, 0.10, 0.15, 0.20]
    width = 0.25
    embedders = [e for e in swap["embedders"] if isinstance(swap["embedders"][e], list)]
    n_embedders = len(embedders)
    x_pos = np.arange(len(target_coverages))

    for i, emb_name in enumerate(embedders):
        summary = swap["embedders"][emb_name]
        rates = np.array([s["rewrite_rate"] for s in summary])
        wrongs = np.array([1.0 - s["rewrite_accuracy"] for s in summary])
        # Linear interpolation to match coverage
        # rates are decreasing in threshold; sort
        order = np.argsort(rates)
        rates_s = rates[order]; wrongs_s = wrongs[order]
        matched_wrongs = np.interp(target_coverages, rates_s, wrongs_s)

        axes[1].bar(x_pos + (i - 1) * width, matched_wrongs, width,
                    label=emb_name, color=colors.get(emb_name, "gray"), alpha=0.85)

    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels([f"{c*100:.0f}%" for c in target_coverages])
    axes[1].set_xlabel("Matched rewrite-rate (accepted-rewrite coverage)")
    axes[1].set_ylabel("Wrong-concept rate at matched coverage")
    axes[1].set_title("Matched-coverage ranking flips; no embedder Pareto-dominates\n(at 10–20% coverage, SapBERT/MedCPT beat BGE-M3)", fontsize=10)
    axes[1].legend(frameon=False)
    axes[1].grid(axis="y", alpha=0.3, lw=0.5)
    axes[1].set_ylim(0, 0.85)

    plt.savefig(OUT / "fig5b_embedder_pareto.pdf")
    plt.savefig(OUT / "fig5b_embedder_pareto.png")
    plt.close()
    print(f"Saved {OUT / 'fig5b_embedder_pareto.{pdf,png}'}")

    # Also dump the matched-coverage table as JSON
    table = {"target_coverages": target_coverages, "embedders": {}}
    for emb_name in embedders:
        summary = swap["embedders"][emb_name]
        rates = np.array([s["rewrite_rate"] for s in summary])
        wrongs = np.array([1.0 - s["rewrite_accuracy"] for s in summary])
        order = np.argsort(rates)
        rates_s = rates[order]; wrongs_s = wrongs[order]
        matched = np.interp(target_coverages, rates_s, wrongs_s)
        table["embedders"][emb_name] = [
            {"target_coverage": float(c), "wrong_rate_at_matched_coverage": float(w)}
            for c, w in zip(target_coverages, matched)
        ]
    Path("/home/ruiding/Hackathon2026/nac_paper/results/bc5cdr/embedder_pareto.json").write_text(
        json.dumps(table, indent=2))

    print()
    print("HEADLINE table — wrong-rate at matched accepted-rewrite coverage:")
    print(f"  {'embedder':<10}", end="")
    for c in target_coverages: print(f"{c*100:>7.0f}%", end="")
    print()
    for emb_name in embedders:
        print(f"  {emb_name:<10}", end="")
        for entry in table["embedders"][emb_name]:
            print(f"{entry['wrong_rate_at_matched_coverage']:>7.3f}", end="")
        print()


if __name__ == "__main__":
    main()
