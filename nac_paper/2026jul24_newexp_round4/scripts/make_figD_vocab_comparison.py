"""Figure D — wrong-concept rate vs threshold across target vocabularies.
REVISED after independent review: the SNOMED curve now uses the defensible
semantic criterion (C3: scoreable + normalized concept identity, LLM-validated
at 91.4% precision), with the strict-identifier criterion (C1) shown faded so
readers can see how much of the original 47% was cross-namespace bridge
lossiness rather than concept-selection error.

Curves (all BGE-M3, identical sweep rule, BC5CDR test):
  - curator/train-derived KB (paper baseline; recomputed, reproduces exactly)
  - MeSH 2026 name-only (15.9k concepts)
  - MeSH 2026 synonym-expanded (153.5k surface forms) — native gold namespace
  - SNOMED CT US, semantic criterion (176k concepts) — the defensible number
  - SNOMED CT US, strict cross-namespace identifier match — shown for transparency

Message: real industry ontologies reduce the wrong-concept rate modestly but do
not remove it; ~1 in 5 accepted rewrites is still wrong at the standard
operating point, and ontology size is not what drives the rate.
"""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

R4 = Path("/home/ruiding/Hackathon2026/nac_paper/2026jul24_newexp_round4")
FIG = R4 / "figures"
FIG.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9,
    "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "savefig.dpi": 400,
    # NeurIPS 2026 textwidth is 5.5in; author at that width and save WITHOUT a
    # tight bbox so includegraphics[width=linewidth] scales by exactly 1.0 and
    # every font renders at the size set here.
    "savefig.bbox": None,
})

# Paper train-KB baseline, recomputed under this exact sweep rule from
# results/bc5cdr/abstention_topk_rows.json (reproduces published 25.7/64.2).
TRAIN_KB = {0.50: 78.0, 0.60: 75.2, 0.70: 64.2, 0.75: 53.0, 0.80: 40.6,
            0.85: 25.7, 0.90: 12.6, 0.95: 9.1}
# n_rewrites at each threshold, to mark low-n points honestly
TRAIN_N = {0.50: 1765, 0.60: 1555, 0.70: 1013, 0.75: 698, 0.80: 446,
           0.85: 261, 0.90: 119, 0.95: 33}
MIN_N = 30      # below this, mark the point as unreliable


def wr(path, key="sweep_raw_all_mentions"):
    d = json.load(open(path))
    return ({s["threshold"]: s["wrong_rate"] * 100 for s in d[key]},
            {s["threshold"]: s["n_rewrites"] for s in d[key]})


mesh_name, mesh_name_n = wr(R4 / "results/D1_mesh_bc5cdr_nameonly.json")
mesh_syn, mesh_syn_n = wr(R4 / "results/D1_mesh_bc5cdr.json")
d2b = json.load(open(R4 / "results/D2b_snomed_rescore.json"))
sn_c3 = {s["threshold"]: s["wrong_rate"] * 100 for s in d2b["C3_scoreable_plus_normalized_string"]}
sn_c3_n = {s["threshold"]: s["n_rewrites"] for s in d2b["C3_scoreable_plus_normalized_string"]}
sn_c1 = {s["threshold"]: s["wrong_rate"] * 100 for s in d2b["C1_exact_bridge_ORIGINAL"]}
sn_c1_n = {s["threshold"]: s["n_rewrites"] for s in d2b["C1_exact_bridge_ORIGINAL"]}

series = [
    ("curator / train-KB (paper baseline)", TRAIN_KB, TRAIN_N, "#444444", "o", "-", 1.0),
    ("MeSH 2026 name-only (15.9k)", mesh_name, mesh_name_n, "#2c7fb8", "s", "--", 0.9),
    ("MeSH 2026 synonym-expanded (154k forms)", mesh_syn, mesh_syn_n, "#41b6c4", "^", "-", 0.9),
    ("SNOMED CT US — semantic criterion (176k)", sn_c3, sn_c3_n, "#d95f0e", "D", "-", 1.0),
    ("SNOMED CT US — strict cross-namespace ID", sn_c1, sn_c1_n, "#d95f0e", "x", ":", 0.35),
]

fig, ax = plt.subplots(figsize=(5.5, 3.5), layout="constrained")
for label, d, ns, color, mk, ls, alpha in series:
    xs = sorted(d)
    ys = [d[t] for t in xs]
    ax.plot(xs, ys, ls, marker=mk, color=color, label=label, lw=1.8, ms=5, alpha=alpha)
    # hollow out points computed on very few rewrites
    lowx = [t for t in xs if ns.get(t, 0) < MIN_N]
    if lowx:
        ax.scatter(lowx, [d[t] for t in lowx], s=90, facecolors="white",
                   edgecolors=color, zorder=5, linewidths=1.2, alpha=alpha)

ax.axvline(0.85, color="0.6", ls=":", lw=1.0)
ax.text(0.845, 2, "τ=0.85 (standard)", fontsize=6.5, color="0.4", va="bottom", ha="right")
ax.set_xlabel("cosine acceptance threshold τ")
ax.set_ylabel("wrong-concept rate among accepted rewrites (%)")
ax.set_title("Real ontologies reduce — but do not remove — wrong links\n"
             "BC5CDR, BGE-M3, identical sweep · hollow markers: n<30 rewrites",
             loc="left", fontsize=8.5)
ax.set_ylim(0, 85)
ax.set_xlim(0.48, 0.985)
ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.02))
ax.grid(axis="y", alpha=0.25)

# stagger the τ=0.85 labels so the tightly-clustered MeSH/SNOMED values don't collide
OFFSETS = {"curator / train-KB (paper baseline)": (8, 5),
           "SNOMED CT US — semantic criterion (176k)": (8, 1),
           "MeSH 2026 synonym-expanded (154k forms)": (8, -6),
           "MeSH 2026 name-only (15.9k)": (8, -14)}
for label, d, ns, color, *_rest in series[:4]:
    if 0.85 in d:
        ax.annotate(f"{d[0.85]:.0f}%", (0.85, d[0.85]), textcoords="offset points",
                    xytext=OFFSETS.get(label, (8, 0)), fontsize=7, color=color,
                    fontweight="bold", va="center")

for ext in ("pdf", "png"):
    fig.savefig(FIG / f"figD_vocab_comparison.{ext}")
print(f"Saved figD to {FIG}")
print("τ=0.85 wrong-rate: train-KB %.1f | MeSH-name %.1f | MeSH-syn %.1f | SNOMED(semantic) %.1f | SNOMED(strict-ID) %.1f"
      % (TRAIN_KB[0.85], mesh_name[0.85], mesh_syn[0.85], sn_c3[0.85], sn_c1[0.85]))
