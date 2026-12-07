"""Fig 5 — Per-qtype ΔB forest plot with Bonferroni-corrected CIs.

Data: results/qtype_with_ci.json (point estimate + 95% bootstrap CI + Bonferroni
      flag, α / 7 = 0.00714).

Three conditions per qtype:
  canon@0.70 vs orig          (aggressive canon → regression)
  canon@0.85 vs orig          (standard canon → 0/7 survive Bonferroni)
  NAC@0.70+pol vs orig        (NAC at aggressive τ)

qtypes ordered by mean ΔB under canon@0.70 (worst → best).
Bonferroni-survivors: filled marker; non-survivors: open marker.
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
RES = Path("/home/ruiding/Hackathon2026/nac_paper/results/qtype_with_ci.json")


def main():
    data = json.load(open(RES))

    cond_keys = [
        ("canon@0.70 vs orig", "canon@0.70 vs orig",         "#dc2626"),
        ("canon@0.85 vs orig", "canon@0.85 vs orig",         "#f59e0b"),
        ("NAC@0.70+pol vs orig", "NAC@0.70+pol vs orig",     "#16a34a"),
    ]

    # Order qtypes by mean ΔB under canon@0.70 (worst → best, top→bottom on plot)
    canon70 = {r["qtype"]: r for r in data["canon@0.70 vs orig"]}
    qtypes_sorted = sorted(canon70.keys(), key=lambda q: canon70[q]["mean"])
    # qtypes_sorted: smallest (most negative) first -> we'll invert y so worst at top.

    n_q = len(qtypes_sorted)

    fig, ax = plt.subplots(figsize=(8.6, 5.4))

    # Layout: each qtype occupies a row; three conditions are vertically offset
    # within that row.
    row_h = 1.0
    offset_per_cond = 0.24
    offsets = [-offset_per_cond, 0.0, +offset_per_cond]
    y_centers = np.arange(n_q) * row_h

    # Draw zero reference
    ax.axvline(0.0, color="black", lw=0.8, alpha=0.7)

    # Track for legend
    legend_handles = []

    for ci, (key, lab, color) in enumerate(cond_keys):
        rows = {r["qtype"]: r for r in data[key]}
        for qi, q in enumerate(qtypes_sorted):
            r = rows[q]
            mean = r["mean"]
            lo, hi = r["ci_low"], r["ci_high"]
            y = y_centers[qi] + offsets[ci]
            survives = r.get("sig_after_bonferroni", False)

            # Error bar
            ax.errorbar([mean], [y],
                        xerr=[[mean - lo], [hi - mean]],
                        fmt="none", ecolor=color, elinewidth=1.4,
                        capsize=2.5, capthick=1.0, alpha=0.95)
            # Marker — filled if survives Bonferroni, open otherwise
            if survives:
                mh = ax.plot([mean], [y], "o", color=color, markersize=7,
                             markeredgecolor="black", markeredgewidth=0.7)[0]
            else:
                mh = ax.plot([mean], [y], "o", color="white", markersize=7,
                             markeredgecolor=color, markeredgewidth=1.6)[0]

            # Annotate the mean value next to the marker
            ax.text(hi + 0.012, y, f"{mean:+.2f}",
                    va="center", ha="left", fontsize=7.7, color=color, alpha=0.95)

        # One legend handle per condition (use a filled square proxy)
        h = ax.plot([], [], "o", color=color, markersize=7,
                    markeredgecolor="black", markeredgewidth=0.7,
                    label=lab)[0]
        legend_handles.append(h)

    # Bonferroni marker legend entries
    survives_proxy = ax.plot([], [], "o", color="#444", markersize=7,
                             markeredgecolor="black", markeredgewidth=0.7,
                             label=r"Survives Bonferroni ($\alpha/7 = 0.00714$)")[0]
    not_survives_proxy = ax.plot([], [], "o", color="white", markersize=7,
                                 markeredgecolor="#444", markeredgewidth=1.6,
                                 label="Does not survive Bonferroni")[0]

    # Y axis = qtypes (pretty labels)
    pretty = {
        "temporal_progression": "temporal_progression",
        "risk_factors":         "risk_factors",
        "symptom_recall":       "symptom_recall",
        "diagnostic_reasoning": "diagnostic_reasoning",
        "ruled_out":            "ruled_out",
        "treatment_inventory":  "treatment_inventory",
        "clinical_plan":        "clinical_plan",
    }
    ax.set_yticks(y_centers)
    ax.set_yticklabels([pretty[q] for q in qtypes_sorted], fontsize=9.5)
    ax.invert_yaxis()  # worst at top

    ax.set_xlabel(r"$\Delta$B (paired difference, condition − orig)")
    ax.set_xlim(-0.5, 0.25)
    ax.set_title(
        "Per-qtype $\\Delta$B with 95% bootstrap CI — at $\\tau=0.85$, 0/7 qtypes survive Bonferroni\n"
        "At $\\tau=0.70$ canon, detail-recall qtypes (top 4) regress -0.22 to -0.27; summary qtypes (bottom 3) are ~null",
        fontsize=9.8,
    )

    ax.grid(axis="x", alpha=0.3, linewidth=0.4)
    ax.set_axisbelow(True)

    # Combined legend — placed below axes so it does not overlap data
    h_cond = legend_handles + [survives_proxy, not_survives_proxy]
    ax.legend(handles=h_cond, loc="upper center",
              bbox_to_anchor=(0.5, -0.10),
              fontsize=8.7, frameon=False, ncol=3,
              handlelength=1.6, columnspacing=1.4)

    # Add small annotation: count Bonferroni survivors per condition
    canon70_n = sum(1 for r in data["canon@0.70 vs orig"] if r.get("sig_after_bonferroni"))
    canon85_n = sum(1 for r in data["canon@0.85 vs orig"] if r.get("sig_after_bonferroni"))
    nac_n     = sum(1 for r in data["NAC@0.70+pol vs orig"] if r.get("sig_after_bonferroni"))
    annot = (f"Bonferroni survivors:  canon@0.70 = {canon70_n}/7  |  "
             f"canon@0.85 = {canon85_n}/7  |  NAC@0.70+pol = {nac_n}/7")
    ax.text(0.5, 1.10, annot, transform=ax.transAxes,
            ha="center", va="bottom", fontsize=8.7, color="#444",
            style="italic")

    plt.savefig(FIG_DIR / "fig5_qtype_forest.pdf")
    plt.savefig(FIG_DIR / "fig5_qtype_forest.png", dpi=300)
    plt.close()
    print(f"Saved {FIG_DIR / 'fig5_qtype_forest.pdf'}")
    print(f"Saved {FIG_DIR / 'fig5_qtype_forest.png'}")
    print(annot)


if __name__ == "__main__":
    main()
