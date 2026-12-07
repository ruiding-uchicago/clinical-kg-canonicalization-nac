"""Fig 4 — Causal-trace dose-response across 4 ΔB strata.

Data: results/spotcheck/causal_trace/causal_trace_results.json (n=80).

Story:
  - W (mention-concept mismatch) has clean monotone dose-response:
      large_drop 20%, moderate_drop 15%, neutral 0%, improved 0%
      Fisher's exact (large_drop vs neutral on W): one-sided p = 0.037
  - O (hypernym over-linking) is reversed:
      neutral 30%, improved 30%, moderate 15%, large_drop 3.3%
  - R (graphRAG retrieval noise unrelated to canon) is high baseline across all strata.

Layout: 100% stacked-percentage horizontal bars, one per stratum, ordered worst→best,
        W band emphasized in color + annotation arrow.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

FIG_DIR = Path("/home/ruiding/Hackathon2026/nac_paper/figures")
RES = Path("/home/ruiding/Hackathon2026/nac_paper/results/spotcheck/causal_trace/causal_trace_results.json")


def main():
    data = json.load(open(RES))
    n_per = data["per_stratum_n"]
    dist = data["per_stratum_distribution"]

    # Order: worst → best (ΔB direction)
    strata = ["large_drop", "moderate_drop", "neutral", "improved"]
    labels = [f"large_drop\n(ΔB ≲ −1.4, n=30)",
              f"moderate_drop\n(−1.0 ≤ ΔB ≤ −0.5, n=20)",
              f"neutral\n(|ΔB| < 0.3, n=20)",
              f"improved\n(ΔB > +0.5, n=10)"]

    # Mechanism order — W first (headline), then O (reversed), L, P, then R, X (noise/unattrib)
    cats = ["W", "O", "L", "P", "R", "X"]
    cat_labels = {
        "W": "W: mention-concept mismatch",
        "O": "O: hypernym over-linking",
        "L": "L: lay-clinical lexical variation",
        "P": "P: assertion/negation polarity flip",
        "R": "R: graphRAG retrieval noise (canon-unrelated)",
        "X": "X: unattributable",
    }
    # Colors: emphasize W (red), O (orange), L (purple), P (teal), R (gray-blue),
    # X (light gray)
    colors = {
        "W": "#dc2626",   # red — headline
        "O": "#f59e0b",   # amber — reversed pattern
        "L": "#7c3aed",   # purple
        "P": "#0891b2",   # teal
        "R": "#94a3b8",   # slate gray — noise
        "X": "#d4d4d8",   # very light gray — unattributable
    }

    # Build percentage matrix: rows=strata, cols=cats
    pct = np.zeros((len(strata), len(cats)))
    counts = np.zeros((len(strata), len(cats)), dtype=int)
    for i, s in enumerate(strata):
        n = n_per[s]
        for j, c in enumerate(cats):
            ct = dist[s].get(c, 0)
            counts[i, j] = ct
            pct[i, j] = 100 * ct / n

    fig, ax = plt.subplots(figsize=(9.8, 4.3))

    y = np.arange(len(strata))
    left = np.zeros(len(strata))
    bar_h = 0.62
    for j, c in enumerate(cats):
        widths = pct[:, j]
        edge = "black" if c == "W" else "white"
        lw = 1.4 if c == "W" else 0.6
        bars = ax.barh(y, widths, left=left, height=bar_h,
                       color=colors[c], edgecolor=edge, linewidth=lw,
                       label=cat_labels[c])
        # In-band text: percentage and count if cell is wide enough
        for i, w in enumerate(widths):
            if w >= 7.0:
                txt = f"{w:.0f}%"
                tcolor = "white" if c in ("W", "L", "P", "R") else "black"
                ax.text(left[i] + w / 2, y[i], txt,
                        ha="center", va="center",
                        fontsize=9, color=tcolor,
                        weight="bold" if c == "W" else "normal")
        left += widths

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.2)
    ax.invert_yaxis()  # worst stratum on top
    ax.set_xlim(0, 122)  # extra room on right for Fisher annotation box
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xticklabels(["0%", "20%", "40%", "60%", "80%", "100%"])
    # Draw a thin frame at 100% to mark the visual end of stacked bars.
    ax.axvline(100, color="black", lw=0.6, alpha=0.4)
    ax.set_xlabel("Share of cases within stratum (n=80 total)")
    ax.set_title(
        "Mechanism share by ΔB stratum (case-control, n=80)\n"
        "W (mention-concept mismatch) shows a clean dose-response: 20% → 15% → 0% → 0%",
        fontsize=10.5,
    )

    # Inset annotation box: Fisher's exact statistics for the W dose-response.
    # Placed inside the axes, anchored near the right edge of the neutral row
    # so it points to the 0% W band.
    fisher_txt = ("Fisher's exact, W in\n"
                  "large_drop vs neutral:\n"
                  r"odds $=\infty$,  one-sided $p=0.037$")
    # Inset annotation box in the extended right margin.
    ax.text(121, 1.5, fisher_txt,
            fontsize=8.4, ha="right", va="center",
            bbox=dict(boxstyle="round,pad=0.4",
                      facecolor="#fff5f5", edgecolor="#dc2626", lw=1.0))

    # Place legend below plot
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.20),
              ncol=2, frameon=False, fontsize=8.8,
              handlelength=1.6, columnspacing=1.4)

    ax.grid(axis="x", alpha=0.3, linewidth=0.4)
    ax.set_axisbelow(True)

    plt.savefig(FIG_DIR / "fig4_causal_trace_dose_response.pdf")
    plt.savefig(FIG_DIR / "fig4_causal_trace_dose_response.png", dpi=300)
    plt.close()
    print(f"Saved {FIG_DIR / 'fig4_causal_trace_dose_response.pdf'}")
    print(f"Saved {FIG_DIR / 'fig4_causal_trace_dose_response.png'}")

    # Also dump a small text summary for the record
    print("\nPercentage matrix (rows=strata, cols=cats):")
    print(f"  {'':<16}" + "".join(f"{c:>8}" for c in cats))
    for i, s in enumerate(strata):
        print(f"  {s:<16}" + "".join(f"{pct[i,j]:>7.1f}%" for j in range(len(cats))))


if __name__ == "__main__":
    main()
