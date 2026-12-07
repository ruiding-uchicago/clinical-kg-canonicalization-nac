"""Generate publication-quality figures from existing JSON archives.

Produces 6 main figures + 2 supplementary tables for the paper:

  fig1_canon_harmful_xteam.pdf    — Cross-team canon@0.70 vs orig (Finding 1)
  fig2_bc5cdr_threshold_curve.pdf — BC5CDR wrong-concept rate vs threshold (Finding 2)
  fig3_a_b_decoupling.pdf         — A↔B scatter for 8 conditions (Finding 4)
  fig4_judge_agreement.pdf        — Inter-judge ICC + human-vs-ensemble (§7j, §7p)
  fig5_embedding_swap.pdf         — BGE-M3 vs SapBERT vs MedCPT on BC5CDR (§7n)
  fig6_polarity_safety.pdf        — 6 polarity flips blocked (§7l + hackathon)

  table1_main_comparison.tex      — A, A_CI, B, B_CI for all 13 conditions
  table2_failure_examples.tex     — 8 BC5CDR concrete failure examples

Outputs to nac_paper/figures/.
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
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})

FIG_DIR = Path("/home/ruiding/Hackathon2026/nac_paper/figures")
FIG_DIR.mkdir(exist_ok=True)


def fig1_canon_harmful_xteam():
    """5 teams 4-way bar: orig | canon@0.85 | canon@0.70 | NAC@0.70+pol — threshold-dependent harm."""
    cis = json.load(open("/home/ruiding/Hackathon2026/nac_paper/results/bootstrap_cis.json"))
    def find(cond, team):
        for r in cis["conditions"]:
            if r["condition"] == cond and r["team"] == team: return r

    teams = ["team1","team2","team3","team4","team5"]
    orig, c85, c70, nac = [], [], [], []
    for t in teams:
        teamname = "team5_v3" if t == "team5" else t
        o = find("orig", teamname)
        c85_r = find("canon085_xteam", t)
        c70_r = find("canon070_xteam", t)
        n = find("nac070pol_xteam", t)
        orig.append((o["mean"], o["ci_low"], o["ci_high"]))
        c85.append((c85_r["mean"], c85_r["ci_low"], c85_r["ci_high"]))
        c70.append((c70_r["mean"], c70_r["ci_low"], c70_r["ci_high"]))
        nac.append((n["mean"], n["ci_low"], n["ci_high"]))

    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    x = np.arange(len(teams))
    w = 0.21

    def bar(offset, data, label, color):
        means = [v[0] for v in data]
        err = [[v[0]-v[1] for v in data], [v[2]-v[0] for v in data]]
        ax.bar(x + offset, means, w, yerr=err, label=label, color=color,
               alpha=0.9, capsize=2)
        return means

    o_m = bar(-1.5*w, orig, "Original KG (no canon)", "#2563eb")
    c85_m = bar(-0.5*w, c85, "canon@0.85 (standard threshold)", "#f59e0b")
    c70_m = bar(0.5*w, c70, "canon@0.70 (aggressive, no polarity)", "#dc2626")
    n_m = bar(1.5*w, nac, "NAC@0.70 + polarity check", "#16a34a")

    ax.set_xticks(x)
    ax.set_xticklabels([t.replace("team", "Team ") for t in teams])
    ax.set_ylabel("B score (LLM-judge ensemble)")
    ax.set_title(
        "Cross-team canonicalization B effect is threshold-dependent\n"
        "@ τ=0.85: mean ΔB=+0.01, p=0.68 (no detectable aggregate effect)   |   "
        "@ τ=0.70: mean ΔB=−0.17, paired t p=0.013 (exploratory, n=5)   |   "
        "NAC@0.70+pol recovers +0.045, p=0.041",
        fontsize=9.5)
    ax.legend(loc="lower right", fontsize=8.5, frameon=False, ncol=2)
    ax.set_ylim(2.0, 4.0)
    ax.grid(axis="y", alpha=0.3, linewidth=0.5)
    plt.savefig(FIG_DIR / "fig1_canon_harmful_xteam.pdf")
    plt.savefig(FIG_DIR / "fig1_canon_harmful_xteam.png")
    plt.close()
    print(f"  fig1_canon_harmful_xteam.pdf  (4-way: orig | canon@0.85 | canon@0.70 | NAC+pol)")


def fig2_bc5cdr_threshold_curve():
    """BC5CDR wrong-concept rate vs threshold across 3 corpora and 3 embedders."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))

    # Left: BC5CDR alone, 3 embedders
    swap = json.load(open("/home/ruiding/Hackathon2026/nac_paper/results/bc5cdr/embedding_swap.json"))
    thresholds = [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
    embedders = list(swap["embedders"].keys())
    colors = {"BGE-M3": "#2563eb", "SapBERT": "#dc2626", "MedCPT": "#ea580c", "OpenAI-3L": "#7c3aed"}
    for emb_name, summary in swap["embedders"].items():
        if isinstance(summary, dict) and "error" in summary: continue
        if isinstance(summary, dict): continue   # OpenAI returned skip dict
        wrong_rates = []
        thr_present = []
        for s in summary:
            if s["threshold"] in thresholds:
                wrong_rates.append(1 - s["rewrite_accuracy"])
                thr_present.append(s["threshold"])
        axes[0].plot(thr_present, wrong_rates, "o-", label=emb_name,
                     color=colors.get(emb_name, "gray"), markersize=5)
    axes[0].set_xlabel("Cosine threshold τ")
    axes[0].set_ylabel("Wrong-concept rate")
    axes[0].set_title("BC5CDR — embedder swap (n=2318)")
    axes[0].axhline(0.10, ls=":", color="gray", lw=0.8)
    axes[0].axhline(0.50, ls=":", color="gray", lw=0.8)
    axes[0].legend(loc="upper right", fontsize=9, frameon=False)
    axes[0].grid(alpha=0.3, linewidth=0.5)
    axes[0].set_ylim(0, 1)

    # Right: 3 corpora with BGE-M3
    multi = json.load(open("/home/ruiding/Hackathon2026/nac_paper/results/multi_corpus/threshold_curves.json"))
    corp_colors = {"BC5CDR": "#2563eb", "NCBI-Disease": "#059669", "MedMentions-ST21pv": "#9333ea"}
    for cname, info in multi["corpora"].items():
        wrong = [s["wrong_concept_rate"] for s in info["summary"]]
        thr = [s["threshold"] for s in info["summary"]]
        axes[1].plot(thr, wrong, "o-", label=f"{cname} (n={info['n_mentions']})",
                     color=corp_colors.get(cname, "gray"), markersize=5)
    axes[1].set_xlabel("Cosine threshold τ")
    axes[1].set_ylabel("Wrong-concept rate")
    axes[1].set_title("Multi-corpus — BGE-M3, monotone curve replicates")
    axes[1].axhline(0.10, ls=":", color="gray", lw=0.8)
    axes[1].axhline(0.50, ls=":", color="gray", lw=0.8)
    axes[1].legend(loc="upper right", fontsize=8.5, frameon=False)
    axes[1].grid(alpha=0.3, linewidth=0.5)
    axes[1].set_ylim(0, 1)

    plt.suptitle("Cosine canonicalization wrong-concept rate is high and "
                 "robust across embedders + corpora",
                 fontsize=10.5, y=1.03)
    plt.savefig(FIG_DIR / "fig2_bc5cdr_threshold_curve.pdf")
    plt.savefig(FIG_DIR / "fig2_bc5cdr_threshold_curve.png")
    plt.close()
    print(f"  fig2_bc5cdr_threshold_curve.pdf")


def fig3_a_b_decoupling():
    """A vs B scatter for 8 main conditions, with bootstrap CIs."""
    a_boot = json.load(open("/home/ruiding/Hackathon2026/nac_paper/results/bootstrap_a_scores.json"))
    cis = json.load(open("/home/ruiding/Hackathon2026/nac_paper/results/bootstrap_cis_clustered.json"))

    # Build map: name -> (a_f1, a_ci, b_mean, b_ci)
    def find_b(cond, team):
        for r in cis["conditions"]:
            if r["condition"] == cond and r["team"] == team: return r

    points = []
    a_lookup = {r["condition"]: r for r in a_boot["conditions"]}
    name_map = [
        ("team1 orig", "orig", "team1"),
        ("team2 orig", "orig", "team2"),
        ("team3 orig", "orig", "team3"),
        ("team4 orig", "orig", "team4"),
        ("team5_v3 orig", "orig", "team5_v3"),
        ("team6 orig", "orig", "team6"),
        ("LCGT", "baseline_LCGT", "lcgt"),
        ("medspaCy", "baseline_medspacy", "medspacy"),
    ]
    for label, b_cond, b_team in name_map:
        a = a_lookup.get(label)
        b = find_b(b_cond, b_team)
        if not a or not b: continue
        points.append({
            "label": label,
            "a_f1": a["f1"], "a_ci": (a["f1_ci_low"], a["f1_ci_high"]),
            "b": b["mean"], "b_ci": (b["clustered_ci"][0], b["clustered_ci"][1]),
        })

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    colors = {"team1 orig": "#2563eb", "team2 orig": "#0ea5e9", "team3 orig": "#0891b2",
              "team4 orig": "#0d9488", "team5_v3 orig": "#059669", "team6 orig": "#16a34a",
              "LCGT": "#dc2626", "medspaCy": "#ea580c"}
    markers = {"LCGT": "s", "medspaCy": "D"}
    for p in points:
        c = colors[p["label"]]
        m = markers.get(p["label"], "o")
        ax.errorbar(p["a_f1"], p["b"],
                    xerr=[[p["a_f1"]-p["a_ci"][0]], [p["a_ci"][1]-p["a_f1"]]],
                    yerr=[[p["b"]-p["b_ci"][0]], [p["b_ci"][1]-p["b"]]],
                    fmt=m, color=c, markersize=8, capsize=2, linewidth=1)
        # offset label
        offset = (0.01, 0.04) if "team" in p["label"] else (0.015, 0.05)
        ax.annotate(p["label"], (p["a_f1"]+offset[0], p["b"]+offset[1]),
                    fontsize=8.5)
    # Highlight medspaCy → LCGT non-overlap
    msp = next(p for p in points if p["label"] == "medspaCy")
    lcgt = next(p for p in points if p["label"] == "LCGT")
    ax.annotate("",
                xy=(lcgt["a_f1"], lcgt["b"]), xytext=(msp["a_f1"], msp["b"]),
                arrowprops=dict(arrowstyle="<->", color="black", lw=1, alpha=0.5))
    ax.text(0.295, 2.92, "B-non-overlap\n(decoupling)", fontsize=8.5, color="black", style="italic")

    ax.set_xlabel("Entity F1 (intrinsic similarity to curator KG)")
    ax.set_ylabel("B score (downstream LLM-judge ensemble)")
    ax.set_title("A↔B decoupling: medspaCy has lowest entity F1\nyet beats LCGT on downstream B (CIs do not overlap)",
                 fontsize=10)
    ax.grid(alpha=0.3, linewidth=0.5)
    plt.savefig(FIG_DIR / "fig3_a_b_decoupling.pdf")
    plt.savefig(FIG_DIR / "fig3_a_b_decoupling.png")
    plt.close()
    print(f"  fig3_a_b_decoupling.pdf")


def fig4_judge_agreement():
    """Inter-judge ICC + human-vs-ensemble + per-dim breakdown."""
    iagree = json.load(open("/home/ruiding/Hackathon2026/nac_paper/results/judge_agreement.json"))
    human = json.load(open("/home/ruiding/Hackathon2026/nac_paper/results/spotcheck/agreement.json"))

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))

    # Left: pair-wise Spearman matrix LLM-LLM + human
    judges = ["gpt", "claude", "gemini", "grok"]
    n = len(judges) + 1
    M = np.eye(n)
    for k, v in iagree["per_avg_pair_spearman"].items():
        a, b = k.split("-")
        i, j = judges.index(a), judges.index(b)
        M[i, j] = v; M[j, i] = v
    # Human row/col
    for j_name, js in human["per_judge"].items():
        if j_name in judges:
            i = judges.index(j_name)
            M[i, n-1] = js["spearman"]
            M[n-1, i] = js["spearman"]
    M[n-1, n-1] = 1.0

    im = axes[0].imshow(M, cmap="RdYlGn", vmin=0.5, vmax=1.0, aspect="auto")
    labels = ["GPT-5.2", "Claude-4.5", "Gemini-3", "Grok-4.1", "Human"]
    axes[0].set_xticks(range(n)); axes[0].set_yticks(range(n))
    axes[0].set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    axes[0].set_yticklabels(labels, fontsize=9)
    for i in range(n):
        for j in range(n):
            axes[0].text(j, i, f"{M[i,j]:.2f}", ha="center", va="center",
                         color="black" if 0.7 <= M[i,j] <= 0.95 else "white",
                         fontsize=9)
    axes[0].set_title("Pair-wise Spearman ρ\n(LLM-LLM ICC=0.886; human↔ensemble ICC=0.804)",
                      fontsize=10)
    plt.colorbar(im, ax=axes[0], shrink=0.7)

    # Right: per-dim
    dims = ["correctness", "completeness", "faithfulness", "relevance"]
    llm_llm = [iagree["per_dim_mean_spearman"][d] for d in dims]
    h_ens = [human["per_dim"][d]["spearman"] for d in dims]
    x = np.arange(len(dims)); w = 0.36
    axes[1].bar(x-w/2, llm_llm, w, label="LLM ↔ LLM (mean pair)", color="#2563eb", alpha=0.85)
    axes[1].bar(x+w/2, h_ens, w, label="Human ↔ ensemble", color="#dc2626", alpha=0.85)
    axes[1].set_xticks(x); axes[1].set_xticklabels(dims, fontsize=9)
    axes[1].set_ylabel("Spearman ρ")
    axes[1].set_title("Per-dimension agreement\n(relevance + completeness lowest in both)",
                      fontsize=10)
    axes[1].legend(loc="lower right", fontsize=9, frameon=False)
    axes[1].axhline(0.5, ls=":", color="gray", lw=0.8)
    axes[1].grid(axis="y", alpha=0.3, linewidth=0.5)
    axes[1].set_ylim(0, 1)
    plt.savefig(FIG_DIR / "fig4_judge_agreement.pdf")
    plt.savefig(FIG_DIR / "fig4_judge_agreement.png")
    plt.close()
    print(f"  fig4_judge_agreement.pdf")


def fig5_embedding_swap():
    """Embedding swap on BC5CDR — focus figure."""
    swap = json.load(open("/home/ruiding/Hackathon2026/nac_paper/results/bc5cdr/embedding_swap.json"))
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    colors = {"BGE-M3": "#2563eb", "SapBERT": "#dc2626", "MedCPT": "#ea580c"}
    for emb_name, summary in swap["embedders"].items():
        if isinstance(summary, dict) and "error" in summary: continue
        if isinstance(summary, list):
            wrong = [1 - s["rewrite_accuracy"] for s in summary]
            thr = [s["threshold"] for s in summary]
            ax.plot(thr, wrong, "o-", label=f"{emb_name}", color=colors.get(emb_name, "gray"),
                    markersize=5, linewidth=1.5)
    ax.axvline(0.85, ls="--", color="black", lw=0.8, alpha=0.6)
    ax.text(0.86, 0.9, "NAC default τ=0.85", fontsize=8, alpha=0.8)
    ax.set_xlabel("Cosine threshold τ")
    ax.set_ylabel("Wrong-concept rate (1 − accuracy)")
    ax.set_title("Domain-tuned embedders are WORSE than BGE-M3\n"
                 "Wrong-concept failure is intrinsic to cosine canonicalize",
                 fontsize=10)
    ax.legend(loc="upper right", frameon=False)
    ax.grid(alpha=0.3, linewidth=0.5)
    ax.set_ylim(0, 1)
    plt.savefig(FIG_DIR / "fig5_embedding_swap.pdf")
    plt.savefig(FIG_DIR / "fig5_embedding_swap.png")
    plt.close()
    print(f"  fig5_embedding_swap.pdf")


def fig6_polarity_safety():
    """The 6 polarity flips blocked by NAC — text annotation figure."""
    examples = [
        ("team1", "absent runny nose", "runny nose", 0.856),
        ("team2", "absent runny nose", "runny nose", 0.856),
        ("team2", "absent sense of smell", "loss of smell", 0.873),
        ("team3", "absent runny nose", "runny nose", 0.856),
        ("team6", "absent runny nose", "runny nose", 0.856),
        ("medspaCy", "absent sense of taste", "loss of taste", 0.863),
    ]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.axis("off")
    y_start = 0.92
    ax.text(0.5, y_start + 0.04, "NAC's polarity check — 6 medically-dangerous rewrites blocked across 7 KGs",
            fontsize=11, ha="center", weight="bold", transform=ax.transAxes)
    ax.text(0.5, y_start, "All have cosine ≥ 0.85 (would pass plain canonicalize)",
            fontsize=9.5, ha="center", style="italic", transform=ax.transAxes,
            color="#666")
    for i, (team, src, tgt, cos) in enumerate(examples):
        y = y_start - 0.10 - i*0.13
        ax.text(0.02, y, f"[{team}]", fontsize=9.5, transform=ax.transAxes,
                color="#666", weight="bold")
        ax.text(0.13, y, f"{src!r}", fontsize=10, transform=ax.transAxes,
                color="#dc2626", family="monospace")
        ax.text(0.46, y, "→", fontsize=11, transform=ax.transAxes, color="#dc2626")
        ax.text(0.50, y, f"{tgt!r}", fontsize=10, transform=ax.transAxes,
                color="#2563eb", family="monospace")
        ax.text(0.84, y, f"cos={cos:.2f}", fontsize=9, transform=ax.transAxes, color="#666")
        ax.text(0.96, y, "✗", fontsize=14, transform=ax.transAxes, color="#16a34a",
                weight="bold", ha="center")
    ax.text(0.5, 0.06, "False-positive rate empirically 0.3% (1/289 hits across 8 KGs, §7k)",
            fontsize=9, ha="center", transform=ax.transAxes, style="italic", color="#666")
    plt.savefig(FIG_DIR / "fig6_polarity_safety.pdf")
    plt.savefig(FIG_DIR / "fig6_polarity_safety.png")
    plt.close()
    print(f"  fig6_polarity_safety.pdf")


def table1_main_comparison():
    """LaTeX-ready table of all conditions: A composite, A F1+CI, B mean+CI."""
    a_boot = json.load(open("/home/ruiding/Hackathon2026/nac_paper/results/bootstrap_a_scores.json"))
    cis = json.load(open("/home/ruiding/Hackathon2026/nac_paper/results/bootstrap_cis_clustered.json"))
    a_lookup = {r["condition"]: r for r in a_boot["conditions"]}

    def find_b(cond, team):
        for r in cis["conditions"]:
            if r["condition"] == cond and r["team"] == team: return r

    rows = [
        ("Team 1 (original)", "team1 orig", "orig", "team1"),
        ("Team 2 (original)", "team2 orig", "orig", "team2"),
        ("Team 3 (original)", "team3 orig", "orig", "team3"),
        ("Team 4 (original)", "team4 orig", "orig", "team4"),
        ("Team 5 (original)", "team5_v3 orig", "orig", "team5_v3"),
        ("Team 6 (original, canon@0.70)", "team6 orig", "orig", "team6"),
        ("LCGT (LangChain default LLM)", "LCGT", "baseline_LCGT", "lcgt"),
        ("medspaCy (non-LLM baseline)", "medspaCy", "baseline_medspacy", "medspacy"),
    ]
    lines = [
        r"\begin{table}[h]",
        r"\centering\small",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Condition & A composite & Entity F1 (95\% CI) & B (95\% CI, clustered) \\",
        r"\midrule",
    ]
    for label, akey, bcond, bteam in rows:
        a = a_lookup.get(akey)
        b = find_b(bcond, bteam)
        if not a or not b: continue
        a_str = f"{a['composite']:.3f}"
        f1_str = f"{a['f1']:.3f} [{a['f1_ci_low']:.3f}, {a['f1_ci_high']:.3f}]"
        b_str = f"{b['mean']:.3f} [{b['clustered_ci'][0]:.3f}, {b['clustered_ci'][1]:.3f}]"
        lines.append(f"{label} & {a_str} & {f1_str} & {b_str} \\\\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Main comparison across 8 hackathon and baseline conditions.}",
        r"\label{tab:main}",
        r"\end{table}",
    ])
    (FIG_DIR / "table1_main_comparison.tex").write_text("\n".join(lines))
    print(f"  table1_main_comparison.tex")


def table2_failure_examples():
    """8 BC5CDR concrete failure examples for paper appendix."""
    rows = json.load(open("/home/ruiding/Hackathon2026/nac_paper/results/bc5cdr/boundary_rows.json"))
    # Pick high-cos wrong rewrites that are medically interesting
    wrong = [r for r in rows if r["best_score"] >= 0.70 and not r["is_correct"]
             and r.get("best_kb_label") and r["best_kb_label"] != r["mention"].lower()]
    # Score "interestingness" by whether the change is an organ/disease/specificity drift
    keywords = ["hepatic", "hippocampal", "cardiac", "pulmonary", "renal", "edema",
                "sclerosis", "lupus", "bipolar", "psychotic", "depression"]
    interesting = [r for r in wrong if any(k in r["mention"].lower() or k in r["best_kb_label"].lower()
                                            for k in keywords)]
    interesting = sorted(interesting, key=lambda x: -x["best_score"])[:10]

    lines = [
        r"\begin{table}[h]",
        r"\centering\small",
        r"\begin{tabular}{lll@{\hskip 4pt}c}",
        r"\toprule",
        r"Mention & Chosen KB label & Δ MeSH & cos \\",
        r"\midrule",
    ]
    for r in interesting[:10]:
        m = r["mention"].replace("&", r"\&")
        kb = r["best_kb_label"].replace("&", r"\&")
        gold = r["mesh_id"]
        chosen = r["best_kb_mesh"]
        lines.append(f"\\textit{{{m}}} & \\textit{{{kb}}} & {gold} → {chosen} & {r['best_score']:.2f} \\\\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Concrete cosine canonicalization failures from BC5CDR test set "
        r"(threshold $\geq$ 0.70, wrong MeSH ID).}",
        r"\label{tab:failures}",
        r"\end{table}",
    ])
    (FIG_DIR / "table2_failure_examples.tex").write_text("\n".join(lines))
    print(f"  table2_failure_examples.tex")


def main():
    print("Generating paper figures + tables …")
    print("Output directory:", FIG_DIR)
    print()
    print("Figures:")
    fig1_canon_harmful_xteam()
    fig2_bc5cdr_threshold_curve()
    fig3_a_b_decoupling()
    fig4_judge_agreement()
    fig5_embedding_swap()
    fig6_polarity_safety()
    print()
    print("Tables (LaTeX):")
    table1_main_comparison()
    table2_failure_examples()


if __name__ == "__main__":
    main()
