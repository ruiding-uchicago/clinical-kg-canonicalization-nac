"""Final hackathon figures — montage layout with stacked-bar composite on top.

Two figures:
  1. kg_similarity_montage.png   — top: stacked bar (4 components × 25%) summing to composite;
                                   bottom: 4 small bar charts (one per component, color-coded).
  2. graphrag_qa_montage.png     — top: stacked bar (4 dimensions × 25%) summing to overall;
                                   bottom: 4 small bar charts (one per dimension, color-coded).
"""

import json
import glob
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

# Final per-team selection (matches organizer policy)
SIM_FILES = {
    "team1": "/tmp/phase1_scores/team1.json",
    "team2": "/tmp/phase1_scores/team2.json",
    "team3": "/tmp/phase1_scores/team3.json",
    "team4": "/tmp/phase1_scores/team4.json",
    "team5": "/tmp/phase1_scores/team5_v3_complete.json",
    "team6": "/tmp/phase1_scores/team6_canon.json",
}
QA_DIRS = {
    "team1": "team1", "team2": "team2", "team3": "team3",
    "team4": "team4", "team5": "team5_v3", "team6": "team6",
}

OUT = Path("/home/ruiding/Hackathon2026/participant_submissions/figures_final")
OUT.mkdir(exist_ok=True)

TEAMS = ["team1", "team2", "team3", "team4", "team5", "team6"]

SIM_COMPONENTS = [
    ("Entity F1",                "entity_f1",                "#4C72B0"),
    ("Population Completeness",  "population_completeness",  "#55A868"),
    ("Relation Completeness",    "relation_completeness",    "#C44E52"),
    ("Schema Completeness",      "schema_completeness",      "#8172B2"),
]
QA_DIMENSIONS = [
    ("Correctness",   "correctness",   "#4C72B0"),
    ("Completeness",  "completeness",  "#55A868"),
    ("Faithfulness",  "faithfulness",  "#C44E52"),
    ("Relevance",     "relevance",     "#8172B2"),
]

def load_sim(team):
    d = json.load(open(SIM_FILES[team]))
    cs = d["component_scores"]
    return cs, d["composite_score"]

def load_qa(team):
    files = glob.glob(f"/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/eval_runs/{QA_DIRS[team]}/judge_scores/*_ensemble_*.json")
    dims = {k: [] for k in ["correctness", "completeness", "faithfulness", "relevance", "average"]}
    for f in files:
        e = json.load(open(f))["ensemble"]
        for k in dims:
            dims[k].append(float(e[k]))
    means = {k: statistics.mean(v) for k, v in dims.items()}
    return means, means["average"], len(files)

sim_data = {t: load_sim(t) for t in TEAMS}
qa_data  = {t: load_qa(t)  for t in TEAMS}
n_qa = qa_data["team1"][2]

def montage(top_total_dict, sub_data, sub_specs, title, total_label,
            total_ymax, sub_ymax, weight_factor,
            baseline_y=None, baseline_label=None,
            total_value_fmt=".3f", sub_value_fmt=".2f", out_path=None,
            sub_errs=None, top_err=None):
    """
    top_total_dict[team]   = composite/overall score (used for ordering + bar-top label)
    sub_data[team][key]    = sub-score value (raw, 0–1 or 0–5)
    sub_specs              = list of (label, key, color)
    weight_factor          = 0.25 (each sub-score contributes 25% to composite)
    """
    order = sorted(TEAMS, key=lambda t: -top_total_dict[t])
    x = np.arange(len(order))

    fig = plt.figure(figsize=(13, 9))
    gs = gridspec.GridSpec(2, 4, height_ratios=[2.4, 1.6], hspace=0.42, wspace=0.3)

    # ── Top: stacked bar (4 colors × 25%) summing to composite/overall ──
    ax_top = fig.add_subplot(gs[0, :])
    bottom = np.zeros(len(order))
    for label, key, color in sub_specs:
        vals = np.array([sub_data[t][key] * weight_factor for t in order])
        ax_top.bar(x, vals, width=0.7, bottom=bottom, color=color,
                   edgecolor="white", linewidth=0.5, label=f"{label} (25%)")
        # In-segment label: show the raw sub-score (not the weighted height)
        for i, v in enumerate(vals):
            if v > total_ymax * 0.04:
                ax_top.text(i, bottom[i] + v/2, f"{sub_data[order[i]][key]:{sub_value_fmt}}",
                            ha="center", va="center", fontsize=10, color="white", fontweight="bold")
        bottom += vals

    # Optional error bar on the total (top of stacked bar)
    if top_err is not None:
        errs = [top_err[t] for t in order]
        ax_top.errorbar(x, bottom, yerr=errs, fmt="none", ecolor="black", capsize=4, capthick=1.2, elinewidth=1.2)

    # Total label on top of stacked bar (above error bar if any)
    for i, t in enumerate(order):
        total = top_total_dict[t]
        eshift = (top_err[t] if top_err is not None else 0)
        ax_top.text(i, bottom[i] + eshift + total_ymax*0.018, f"{total:{total_value_fmt}}",
                    ha="center", fontsize=13, fontweight="bold", color="black")

    if baseline_y is not None:
        ax_top.axhline(baseline_y, color="gray", linestyle="--", alpha=0.7, linewidth=1.2)
        ax_top.text(len(order) - 0.5, baseline_y + total_ymax*0.012, baseline_label,
                    ha="right", fontsize=10, color="gray", fontstyle="italic")

    ax_top.set_xticks(x)
    ax_top.set_xticklabels(order, fontsize=12)
    ax_top.set_ylim(0, total_ymax)
    ax_top.set_ylabel(total_label, fontsize=12)
    ax_top.set_title(title, fontsize=14, fontweight="bold", pad=10)
    ax_top.legend(loc="lower right", fontsize=10, framealpha=0.95)
    ax_top.grid(axis="y", alpha=0.25)

    # ── Bottom: 4 small subplots, one per sub-score, color-coded ──
    for col, (label, key, color) in enumerate(sub_specs):
        ax = fig.add_subplot(gs[1, col])
        sub_vals = [sub_data[t][key] for t in order]
        errs = [sub_errs[t][key] for t in order] if sub_errs else None
        ax.bar(x, sub_vals, width=0.7, color=color, edgecolor="black", linewidth=0.4,
               yerr=errs, ecolor="black", capsize=3, error_kw=dict(elinewidth=1.0))
        for i, v in enumerate(sub_vals):
            eshift = errs[i] if errs is not None else 0
            ax.text(i, v + eshift + sub_ymax*0.030, f"{v:{sub_value_fmt}}", ha="center", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(order, fontsize=8, rotation=30, ha="right")
        ax.set_ylim(0, sub_ymax)
        ax.set_title(label, fontsize=11, fontweight="bold", color=color)
        ax.grid(axis="y", alpha=0.25)
        ax.set_ylabel("score" if col == 0 else "")
        ax.tick_params(axis="y", labelsize=8)

    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

# ─── KG Similarity montage ───
montage(
    top_total_dict={t: sim_data[t][1] for t in TEAMS},
    sub_data={t: sim_data[t][0] for t in TEAMS},
    sub_specs=SIM_COMPONENTS,
    title="KG Similarity Score — composite (top, stacked) and 4 components (bottom)",
    total_label="Composite (0–1, weighted avg of 4 components)",
    total_ymax=1.05,
    sub_ymax=1.05,
    weight_factor=0.25,
    baseline_y=0.562,
    baseline_label="naive baseline (0.562)",
    total_value_fmt=".3f",
    sub_value_fmt=".2f",
    out_path=OUT / "kg_similarity_montage.png",
)

# ─── GraphRAG QA montage (no error bars; honest reporting) ───
montage(
    top_total_dict={t: qa_data[t][1] for t in TEAMS},
    sub_data={t: qa_data[t][0] for t in TEAMS},
    sub_specs=QA_DIMENSIONS,
    title=(f"GraphRAG QA Score — overall (top, stacked) and 4 dimensions (bottom)\n"
           f"LLM-as-Judge ensemble of 4 commercial models, evaluated 2026-04-27, n={n_qa} questions/team\n"
           f"OpenAI gpt-5.2  ·  Anthropic claude-sonnet-4-5-20250929  ·  Google gemini-3-flash-preview  ·  xAI grok-4-1-fast-reasoning"),
    total_label="Overall (0–5, average of 4 dimensions)",
    total_ymax=5.2,
    sub_ymax=5.2,
    weight_factor=0.25,
    baseline_y=None,
    total_value_fmt=".2f",
    sub_value_fmt=".2f",
    out_path=OUT / "graphrag_qa_montage.png",
)

# Summary JSON
summary = {
    "kg_similarity": {t: {"components": sim_data[t][0], "composite": sim_data[t][1]} for t in TEAMS},
    "graphrag_qa":   {t: {"dimensions": qa_data[t][0],  "overall": qa_data[t][1]} for t in TEAMS},
    "n_qa_questions_per_team": n_qa,
}
with open(OUT / "scores_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print(f"Wrote 2 montages + summary.json to {OUT}")
for f in sorted(OUT.glob("*.png")):
    print(f"  {f.name}")
