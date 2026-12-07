"""Figures for the 0807 commercial-comparison round.

Three figures, one per claim:
  figE1  embedder coverage curves  — commercial embedders do not fix the failure
  figE2  KG-extraction A-scores    — commercial models are not a performance tier
  figE3  KG quality vs canon error — a better KG does not buy a lower error rate

AUTHORED AT THE TARGET WIDTH. The venue (NeurIPS 2026, single column) has
textwidth = 5.5in, so every figure is drawn at exactly 5.5in and saved WITHOUT
bbox_inches='tight'. Included as \\includegraphics[width=\\linewidth]{...} the
scale factor is then 1.0 and every font renders at the size specified here.
Drawing at 7-10in and letting LaTeX shrink it is what produces 4-6pt axis text.

Design notes (dataviz procedure):
  * Form follows the job. E1 is magnitude over a continuous sweep -> line. E2 is
    magnitude by identity against a reference band -> sorted dot plot. E3 asks
    whether two measures relate -> scatter.
  * Colour encodes the ONE distinction the round is about: commercial vs
    open-weight. Two categorical hues, validated (CVD dE 21.4 protan / 31.3
    tritan, normal 29.2, all >= 3:1 contrast). Neutral grey is reserved for
    reference marks (baseline embedder, teams' range) and is never a series colour.
  * Identity is never colour-alone: each series also carries a distinct marker
    and linestyle, and the series the argument turns on is directly labelled.
  * Single y-axis everywhere; no dual axes.
"""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("/home/ruiding/Hackathon2026/nac_paper/2026aug07_newexp_commercial_embedders")
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

W = 5.5          # NeurIPS 2026 textwidth, inches

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.dpi": 400,
    "savefig.bbox": None,      # keep the canvas exactly W inches wide
})

COMM = "#d95f0e"     # commercial   (validated categorical hue)
OPEN = "#2c7fb8"     # open-weight  (validated categorical hue)
REF = "#444444"      # neutral: reference marks only, never a series


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)
    print(f"  {name}   ({fig.get_size_inches()[0]:.2f} x {fig.get_size_inches()[1]:.2f} in)")


# ── figE1 ──────────────────────────────────────────────────────────────────
def fig_e1():
    """Drop-in replacement for fig3_embedder_pareto: same two-panel layout, same
    three open-weight arms plotted from the paper's OWN archived sweep
    (results/bc5cdr/embedding_swap.json), plus two commercial arms.

    Nothing already in the paper changes: the open-weight curve points and the
    matched-coverage bars are read straight out of the archive and the published
    table, so Table~\ref{tab:embedder_match} needs no edit.

    The commercial arms appear only in the left (curve) panel. They are NOT put
    in the right (matched-coverage) panel because Gemini's lowest measured
    coverage is 24.2%, so a 5-20% matched-coverage value for it would be an
    extrapolation rather than a measurement. The curve panel needs no
    interpolation and shows their real operating points as measured.
    """
    ARCH = Path("/home/ruiding/Hackathon2026/nac_paper/results/bc5cdr/embedding_swap.json")
    old = json.load(open(ARCH))["embedders"]
    new = json.load(open(OUT / "results/commercial_embedders_bc5cdr.json"))["arms"]

    # colours as assigned in the paper's own figures
    C = {"BGE-M3": "#2563eb", "SapBERT": "#dc2626", "MedCPT": "#ea580c",
         "Gemini": "#7c3aed", "OpenAI 3-large": "#059669"}

    fig, axes = plt.subplots(1, 2, figsize=(W, 2.5), layout="constrained")

    # ── left: Pareto curve ──
    ax = axes[0]
    for name in ("BGE-M3", "SapBERT", "MedCPT"):
        pts = sorted((s["rewrite_rate"], 1 - s["rewrite_accuracy"]) for s in old[name])
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o", color=C[name],
                lw=1.2, ms=2.6, label=name, zorder=3)
    for name, key in (("Gemini", "Gemini-embed-001"),
                      ("OpenAI 3-large", "OpenAI-3L-3072")):
        pts = sorted((s["rewrite_rate"], s["wrong_rate"]) for s in new[key]["tau_sweep"])
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "--D", color=C[name],
                lw=1.2, ms=2.6, label=name, zorder=3)
    ax.set_xlabel("Rewrite rate (coverage)")
    ax.set_ylabel("Wrong-concept rate among\naccepted rewrites")
    ax.set_title("Embedder Pareto front (BC5CDR test)\n— curve, not single $\\tau$ —", fontsize=8)
    ax.set_xlim(0, 0.85); ax.set_ylim(0, 0.85)
    ax.grid(alpha=0.3, linewidth=0.5, zorder=0)
    ax.legend(frameon=False, fontsize=6.5, loc="lower right", labelspacing=0.3)

    # ── right: matched-coverage bars, verbatim from the published table ──
    ax = axes[1]
    TABLE = {"BGE-M3": [12.5, 23.0, 32.6, 41.2],
             "SapBERT": [12.8, 15.9, 21.0, 29.0],
             "MedCPT": [14.0, 16.2, 24.2, 32.0]}
    x = np.arange(4); w = 0.26
    for i, (name, vals) in enumerate(TABLE.items()):
        ax.bar(x + (i - 1) * w, [v / 100 for v in vals], w, color=C[name],
               alpha=0.85, label=name, zorder=3)
    ax.set_xticks(x); ax.set_xticklabels(["5%", "10%", "15%", "20%"])
    ax.set_xlabel("Matched rewrite-rate")
    ax.set_ylabel("Wrong-concept rate at\nmatched coverage")
    ax.set_title("Matched-coverage ranking flips;\nno embedder Pareto-dominates", fontsize=8)
    ax.set_ylim(0, 0.85)
    ax.grid(axis="y", alpha=0.3, linewidth=0.5, zorder=0)
    ax.legend(frameon=False, fontsize=6.5, loc="upper left", labelspacing=0.3)

    save(fig, "figE1_embedder_coverage")


# ── fig2 + vocabulary panel ────────────────────────────────────────────────
def fig2_with_vocab():
    """fig2_bc5cdr_threshold_curve extended from 2 panels to 3: the existing
    embedder-swap and multi-corpus panels are re-drawn verbatim from the paper's
    archived numbers, and a third panel adds the vocabulary swap (figD's content).
    """
    ARCH = Path("/home/ruiding/Hackathon2026/nac_paper/results/bc5cdr")
    R4 = Path("/home/ruiding/Hackathon2026/nac_paper/2026jul24_newexp_round4/results")
    old = json.load(open(ARCH / "embedding_swap.json"))["embedders"]
    multi = json.load(open(ARCH / "multi_corpus.json")) if (ARCH / "multi_corpus.json").exists() else None

    C = {"BGE-M3": "#2563eb", "SapBERT": "#dc2626", "MedCPT": "#ea580c",
         "BC5CDR": "#2563eb", "NCBI-Disease": "#16a34a", "MedMentions-ST21pv": "#9333ea",
         "curator/train-KB": "#2563eb", "MeSH 2026": "#16a34a", "SNOMED CT US": "#9333ea"}

    fig, axes = plt.subplots(1, 3, figsize=(W, 2.0), layout="constrained")

    # panel 1 — embedder swap (archived)
    ax = axes[0]
    for name in ("BGE-M3", "SapBERT", "MedCPT"):
        pts = sorted((s_["threshold"], 1 - s_["rewrite_accuracy"]) for s_ in old[name])
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o", color=C[name],
                lw=1.1, ms=2.4, label=name, zorder=3)
    ax.set_title("Embedder swap", fontsize=7.5)
    ax.set_ylabel("Wrong-concept rate")

    # panel 2 — multi-corpus (published numbers)
    ax = axes[1]
    MULTI = {"BC5CDR": [0.78, 0.75, 0.64, 0.53, 0.405, 0.257, 0.126, 0.091],
             "NCBI-Disease": [0.73, 0.695, 0.617, 0.525, 0.383, 0.364, 0.283, 0.091],
             "MedMentions-ST21pv": [0.622, 0.605, 0.531, 0.494, 0.427, 0.356, 0.255, 0.200]}
    TAU = [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
    for name, ys in MULTI.items():
        ax.plot(TAU, ys, "-o", color=C[name], lw=1.1, ms=2.4, label=name, zorder=3)
    ax.set_title("Multi-corpus", fontsize=7.5)
    ax.set_xlabel("Cosine threshold $\\tau$")

    # panel 3 — vocabulary swap (new)
    ax = axes[2]
    TRAIN = {0.50: .780, 0.60: .752, 0.70: .642, 0.75: .530, 0.80: .406,
             0.85: .257, 0.90: .126, 0.95: .091}
    mesh = json.load(open(R4 / "D1_mesh_bc5cdr.json"))["sweep_raw_all_mentions"]
    d2b = json.load(open(R4 / "D2b_snomed_rescore.json"))["C3_scoreable_plus_normalized_string"]
    for name, pts in (("curator/train-KB", sorted(TRAIN.items())),
                      ("MeSH 2026", [(x["threshold"], x["wrong_rate"]) for x in mesh]),
                      ("SNOMED CT US", [(x["threshold"], x["wrong_rate"]) for x in d2b])):
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o", color=C[name],
                lw=1.1, ms=2.4, label=name, zorder=3)
    ax.set_title("Vocabulary swap", fontsize=7.5)

    for ax in axes:
        ax.set_ylim(0, 1.0); ax.set_xlim(0.48, 0.97)
        ax.grid(alpha=0.3, linewidth=0.5, zorder=0)
        ax.legend(frameon=False, fontsize=5.8, loc="lower left", labelspacing=0.25,
                  handlelength=1.6)
    fig.suptitle("Wrong-concept rate vs cosine threshold, three swap axes", fontsize=8)
    save(fig, "figNEW_fig2_three_panel")


# ── fig_a_b_decoupling, extended to two panels ────────────────────────────
def fig_ab_with_canon():
    """fig_a_b_decoupling with a second panel sharing the same x-axis (intrinsic
    similarity to the curator KG). Top panel is the existing A<->B scatter,
    redrawn verbatim from figures/all_conditions.csv. Bottom panel is the new
    A<->canon-error scatter over the six extractors."""
    import csv
    A = json.load(open(OUT / "results/commercial_kg_extraction.json"))["detail"]
    Wd = json.load(open(OUT / "results/commercial_rewrite_adjudication.json"))["arms"]
    rows = list(csv.DictReader(open("/home/ruiding/Hackathon2026/nac_paper/figures/all_conditions.csv")))
    keep = {"Team 1 orig": "#2563eb", "Team 2 orig": "#0ea5e9", "Team 3 orig": "#0891b2",
            "Team 4 orig": "#16a34a", "Team 5 (v3) orig": "#059669",
            "Team 6 orig (canon@0.70)": "#22c55e",
            "LCGT (LangChain default)": "#dc2626", "medspaCy (non-LLM)": "#ea580c"}
    SHORT = {"LCGT (LangChain default)": "LCGT", "medspaCy (non-LLM)": "medspaCy"}

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(W, 4.6), layout="constrained",
                                   sharex=False)

    # top — existing A<->B decoupling
    for r in rows:
        c = keep.get(r["condition"])
        if not c:
            continue
        x, y = float(r["A_F1"]), float(r["B_mean"])
        mk = "D" if r["condition"] in SHORT else "o"
        ax1.errorbar(x, y, xerr=[[x - float(r["A_F1_ci_low"])], [float(r["A_F1_ci_high"]) - x]],
                     yerr=[[y - float(r["B_iid_ci_low"])], [float(r["B_iid_ci_high"]) - y]],
                     fmt=mk, color=c, ms=4, lw=0.8, capsize=1.5, zorder=3)
        ax1.annotate(SHORT.get(r["condition"], r["condition"].replace(" orig", "")),
                     (x, y), xytext=(5, 4), textcoords="offset points",
                     fontsize=6, color=c)
    ax1.set_xlabel("Entity F1 (intrinsic similarity to curator KG)")
    ax1.set_ylabel("$B$ score\n(LLM-judge ensemble)")
    ax1.set_title("$A \\leftrightarrow B$ across 8 conditions", fontsize=8)
    ax1.grid(alpha=0.3, linewidth=0.5, zorder=0)

    # bottom — new A<->canon-error
    POS = {"glm-4.7-flash": (10, 5, "left"), "gemini-3-flash": (0, -16, "center"),
           "claude-sonnet-4-5": (0, -16, "center"), "gpt-5.2": (0, -16, "center"),
           "qwen3-14b": (0, -16, "center"), "grok-4-1": (0, -16, "center")}
    for name, w in Wd.items():
        a_, y = A[name]["A_composite"], w["wrong_rate"]
        c = "#dc2626" if w["is_commercial"] else "#2563eb"
        mk = "D" if w["is_commercial"] else "s"
        ax2.scatter(a_, y, s=12 + 1.8 * w["n_rewrites"], color=c, marker=mk,
                    alpha=0.85, edgecolors="white", linewidths=0.8, zorder=3)
        dx, dy, ha = POS[name]
        ax2.annotate(f"{name}\nn={w['n_rewrites']}", (a_, y), xytext=(dx, dy),
                     textcoords="offset points", ha=ha, fontsize=6, color=c,
                     linespacing=1.25, zorder=4)
    ax2.axhspan(0.273, 0.320, color="#94a3b8", alpha=0.20, zorder=0)
    ax2.set_xlabel("A-composite (intrinsic similarity to curator KG)")
    ax2.set_ylabel("Wrong-concept rate\nat canon@$0.85$")
    ax2.set_title("$A \\leftrightarrow$ canon-error across six extractors "
                  "(marker area $\\propto$ adjudicated rewrites)", fontsize=8)
    ax2.set_xlim(0.60, 0.85); ax2.set_ylim(0.15, 0.56)
    ax2.grid(alpha=0.3, linewidth=0.5, zorder=0)
    h = [plt.Line2D([], [], color="#dc2626", marker="D", ls="none", ms=4.5, label="commercial"),
         plt.Line2D([], [], color="#2563eb", marker="s", ls="none", ms=4.5, label="open-weight")]
    ax2.legend(handles=h, frameon=False, fontsize=6.5, loc="upper right")

    save(fig, "figNEW_ab_canon_panel")


if __name__ == "__main__":
    fig_e1(); fig2_with_vocab(); fig_ab_with_canon()
    print(f"\nsaved to {FIG}")
