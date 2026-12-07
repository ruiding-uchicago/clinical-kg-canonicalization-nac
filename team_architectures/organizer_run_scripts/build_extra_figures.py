"""Additional supporting figures for the hackathon scoring report.

Generates 5 charts:
  3. per_judge_consistency.png   — 4 small subplots, one per LLM judge, showing team rankings
  5. kg_structure_stats.png      — node count, edge count, type counts per team
  6. question_type_heatmap.png   — team × question_type matrix of GraphRAG QA scores
  7. qa_generation_tokens.png    — GraphRAG QA generation token usage per team
  8. per_patient_boxplot.png     — distribution of B-score per team across 20 patients
"""

import json
import glob
import statistics
import re
from pathlib import Path
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

OUT = Path("/home/ruiding/Hackathon2026/participant_submissions/figures_final")
OUT.mkdir(exist_ok=True)

TEAMS = ["team1", "team2", "team3", "team4", "team5", "team6"]
QA_DIRS = {
    "team1": "team1", "team2": "team2", "team3": "team3",
    "team4": "team4", "team5": "team5_v3", "team6": "team6",
}
TEAM_COLORS = {
    "team1": "#1f77b4", "team2": "#ff7f0e", "team3": "#2ca02c",
    "team4": "#d62728", "team5": "#9467bd", "team6": "#8c564b",
}
JUDGE_ORDER = [
    ("gpt",    "OpenAI gpt-5.2",                      "#10A37F"),
    ("claude", "Anthropic claude-sonnet-4-5",          "#D97757"),
    ("gemini", "Google gemini-3-flash-preview",        "#4285F4"),
    ("grok",   "xAI grok-4-1-fast-reasoning",          "#000000"),
]

FINAL_KGS = {
    "team1": "/home/ruiding/Hackathon2026/participant_submissions/team1_extracted/LLM_team1/Clinical_KG_OS_LLM/team1_unified/unified_graph_team1_kg.json",
    "team2": "/home/ruiding/Hackathon2026/participant_submissions/team2_extracted/LLM_team2/Clinical_KG_OS_LLM/unified_graph_zeyujin.json",
    "team3": "/home/ruiding/Hackathon2026/participant_submissions/team3_extracted/LLM_team3/Data-Geeks-main/Clinical_KG_OS_LLM/data/submission/unified_graph_Data_Geeks.json",
    "team4": "/home/ruiding/Hackathon2026/participant_submissions/team4_extracted/LLM_team4/Complete repo (including all our files)/unified_graph.json",
    "team5": "/home/ruiding/Hackathon2026/participant_submissions/team5/my_kg_team5_v3_complete/unified_graph_my_kg_team5_v3.json",
    "team6": "/home/ruiding/Hackathon2026/participant_submissions/team6_extracted/LLM_team6/Clinical_KG_OS_LLM/EIR_260426/eir_results/v10_for_organizer/260427_082723/unified_graph_v10_260427_082723_canonicalized.json",
}

# ─────────────────────────────────────────────────────────────────
# Chart 3 — per-judge consistency (4 subplots in a row)
# ─────────────────────────────────────────────────────────────────
def build_per_judge():
    fig, axes = plt.subplots(1, 4, figsize=(15, 5), sharey=True)
    overall = {}
    for t in TEAMS:
        files = glob.glob(f'/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/eval_runs/{QA_DIRS[t]}/judge_scores/*_ensemble_*.json')
        per_judge = {jk: [] for jk, _, _ in JUDGE_ORDER}
        for f in files:
            d = json.load(open(f))
            for jk, _, _ in JUDGE_ORDER:
                pm = d.get("per_model", {}).get(jk, {})
                if isinstance(pm, dict) and "average" in pm:
                    per_judge[jk].append(float(pm["average"]))
        overall[t] = {jk: statistics.mean(v) if v else 0 for jk, v in per_judge.items()}

    for ax, (jk, jname, jcol) in zip(axes, JUDGE_ORDER):
        order = sorted(TEAMS, key=lambda t: -overall[t][jk])
        x = np.arange(len(order))
        vals = [overall[t][jk] for t in order]
        bars = ax.bar(x, vals, color=[TEAM_COLORS[t] for t in order], edgecolor="black", linewidth=0.4, width=0.7)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.08, f"{v:.2f}", ha="center", fontsize=8, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(order, fontsize=9, rotation=30, ha="right")
        ax.set_ylim(0, 5)
        ax.set_title(jname, fontsize=11, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Average score per question (0–5)", fontsize=11)
    fig.suptitle("Per-judge agreement — 4 LLM judges scoring 6 teams (the rankings agree across judges)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "3_per_judge_consistency.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

# ─────────────────────────────────────────────────────────────────
# Chart 5 — KG structural stats per team (team-colored, like chart 3)
# ─────────────────────────────────────────────────────────────────
def build_kg_stats():
    stats = {}
    for t in TEAMS:
        kg = json.load(open(FINAL_KGS[t]))
        types = defaultdict(int)
        for n in kg["nodes"]:
            types[n.get("type", "UNKNOWN")] += 1
        stats[t] = {
            "nodes": len(kg["nodes"]),
            "edges": len(kg["edges"]),
            "node_types": len(types),
        }

    fig = plt.figure(figsize=(13, 5))
    gs = gridspec.GridSpec(1, 3, wspace=0.3)
    x_global_order = sorted(TEAMS, key=lambda t: -stats[t]["nodes"])

    for col, (key, label) in enumerate([
        ("nodes",      "Number of nodes"),
        ("edges",      "Number of edges"),
        ("node_types", "Distinct node types"),
    ]):
        ax = fig.add_subplot(gs[0, col])
        # Sort each subplot by its own metric for clearer ranking
        order = sorted(TEAMS, key=lambda t: -stats[t][key])
        x = np.arange(len(order))
        vals = [stats[t][key] for t in order]
        colors = [TEAM_COLORS[t] for t in order]
        ax.bar(x, vals, color=colors, edgecolor="black", linewidth=0.4, width=0.7)
        for i, v in enumerate(vals):
            ax.text(i, v * 1.02, f"{v}", ha="center", fontsize=10, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(order, fontsize=10, rotation=30, ha="right")
        ax.set_title(label, fontsize=12, fontweight="bold")
        ax.set_ylim(0, max(vals) * 1.15)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("KG structural statistics per team (final unified graph)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "5_kg_structure_stats.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

# ─────────────────────────────────────────────────────────────────
# Chart 6 — question_type heatmap
# ─────────────────────────────────────────────────────────────────
def build_qtype_heatmap():
    # Map (team, qtype) -> list of avg ensemble scores
    data = defaultdict(lambda: defaultdict(list))
    qtypes_seen = set()
    for t in TEAMS:
        files = glob.glob(f'/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/eval_runs/{QA_DIRS[t]}/judge_scores/*_ensemble_*.json')
        for f in files:
            d = json.load(open(f))
            qt = d.get("question_type", "unknown")
            qtypes_seen.add(qt)
            data[t][qt].append(float(d["ensemble"]["average"]))
    qtypes = sorted(qtypes_seen)
    matrix = np.zeros((len(TEAMS), len(qtypes)))
    for i, t in enumerate(TEAMS):
        for j, qt in enumerate(qtypes):
            vals = data[t][qt]
            matrix[i, j] = statistics.mean(vals) if vals else 0

    fig, ax = plt.subplots(figsize=(11, 5))
    im = ax.imshow(matrix, cmap="RdYlGn", vmin=1.5, vmax=4.5, aspect="auto")
    for i in range(len(TEAMS)):
        for j in range(len(qtypes)):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center",
                    color="black", fontsize=10, fontweight="bold")
    ax.set_xticks(range(len(qtypes)))
    ax.set_xticklabels(qtypes, rotation=20, ha="right", fontsize=10)
    ax.set_yticks(range(len(TEAMS)))
    ax.set_yticklabels(TEAMS, fontsize=11)
    ax.set_title("Per-question-type GraphRAG QA score (0–5) — where each team is strong / weak", fontsize=12, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("GraphRAG QA score", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "6_question_type_heatmap.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

# ─────────────────────────────────────────────────────────────────
# Chart 7 — QA generation token usage (Phase 2.1, what we paid)
# ─────────────────────────────────────────────────────────────────
def build_qa_tokens():
    """Estimate prompt+completion tokens per team via char count / 4."""
    usage = {}
    for t in TEAMS:
        files = glob.glob(f'/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/eval_runs/{QA_DIRS[t]}/qa_results/RES*/RES*_answers.json')
        pin = pout = 0
        for f in files:
            for q in json.load(open(f)):
                pin += len(q.get("prompt", "")) / 4
                pout += len(q.get("answer", "")) / 4
        usage[t] = (pin / 1000, pout / 1000)  # in k-tokens

    fig, ax = plt.subplots(figsize=(10, 5.5))
    order = sorted(TEAMS, key=lambda t: -(usage[t][0] + usage[t][1]))
    x = np.arange(len(order))
    w = 0.4
    pin_vals  = [usage[t][0] for t in order]
    pout_vals = [usage[t][1] for t in order]
    ax.bar(x - w/2, pin_vals,  w, label="Prompt tokens",     color="#4C72B0", edgecolor="black", linewidth=0.4)
    ax.bar(x + w/2, pout_vals, w, label="Completion tokens", color="#C44E52", edgecolor="black", linewidth=0.4)
    for i, t in enumerate(order):
        ax.text(i - w/2, pin_vals[i]  + 2, f"{pin_vals[i]:.0f}k",  ha="center", fontsize=9)
        ax.text(i + w/2, pout_vals[i] + 2, f"{pout_vals[i]:.0f}k", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(order, fontsize=11)
    ax.set_ylabel("k tokens (estimated, char/4)", fontsize=11)
    ax.set_title("GraphRAG QA generation token usage per team\nestimated from prompt + answer character counts", fontsize=12, fontweight="bold")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "7_qa_generation_tokens.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

# ─────────────────────────────────────────────────────────────────
# Chart 8 — Per-transcript performance (similarity + GraphRAG QA, 20×6 each)
# ─────────────────────────────────────────────────────────────────
def build_per_transcript():
    SIM_FILES = {
        "team1": "/tmp/phase1_scores/team1.json",
        "team2": "/tmp/phase1_scores/team2.json",
        "team3": "/tmp/phase1_scores/team3.json",
        "team4": "/tmp/phase1_scores/team4.json",
        "team5": "/tmp/phase1_scores/team5_v3_complete.json",
        "team6": "/tmp/phase1_scores/team6_canon.json",
    }
    res_ids = [f"RES{i:04d}" for i in range(198, 218)]

    # similarity per transcript = recall from per_patient_coverage
    sim_matrix = np.zeros((len(TEAMS), len(res_ids)))
    for i, t in enumerate(TEAMS):
        d = json.load(open(SIM_FILES[t]))
        per = d.get("per_patient_coverage", {}).get("per_patient", {})
        for j, rid in enumerate(res_ids):
            sim_matrix[i, j] = float(per.get(rid, {}).get("recall", 0.0))

    # graphrag QA per transcript = avg of 7 question ensembles for that res_id
    qa_matrix = np.zeros((len(TEAMS), len(res_ids)))
    for i, t in enumerate(TEAMS):
        files = glob.glob(f'/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/eval_runs/{QA_DIRS[t]}/judge_scores/*_ensemble_*.json')
        per = defaultdict(list)
        for f in files:
            d = json.load(open(f))
            per[d["res_id"]].append(float(d["ensemble"]["average"]))
        for j, rid in enumerate(res_ids):
            qa_matrix[i, j] = statistics.mean(per[rid]) if per[rid] else 0.0

    fig = plt.figure(figsize=(14, 7))
    gs = gridspec.GridSpec(2, 1, hspace=0.55)

    # ── Top: similarity heatmap ──
    ax1 = fig.add_subplot(gs[0, 0])
    im1 = ax1.imshow(sim_matrix, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    for i in range(len(TEAMS)):
        for j in range(len(res_ids)):
            ax1.text(j, i, f"{sim_matrix[i, j]:.2f}", ha="center", va="center", fontsize=7, color="black")
    ax1.set_xticks(range(len(res_ids)))
    ax1.set_xticklabels(res_ids, rotation=45, ha="right", fontsize=8)
    ax1.set_yticks(range(len(TEAMS)))
    ax1.set_yticklabels(TEAMS, fontsize=10)
    ax1.set_title("Per-transcript KG Similarity (recall vs curated, 0–1)", fontsize=12, fontweight="bold")
    cbar1 = fig.colorbar(im1, ax=ax1, fraction=0.018, pad=0.01)
    cbar1.set_label("recall", fontsize=9)

    # ── Bottom: GraphRAG QA heatmap ──
    ax2 = fig.add_subplot(gs[1, 0])
    im2 = ax2.imshow(qa_matrix, cmap="RdYlGn", vmin=1.5, vmax=4.5, aspect="auto")
    for i in range(len(TEAMS)):
        for j in range(len(res_ids)):
            ax2.text(j, i, f"{qa_matrix[i, j]:.2f}", ha="center", va="center", fontsize=7, color="black")
    ax2.set_xticks(range(len(res_ids)))
    ax2.set_xticklabels(res_ids, rotation=45, ha="right", fontsize=8)
    ax2.set_yticks(range(len(TEAMS)))
    ax2.set_yticklabels(TEAMS, fontsize=10)
    ax2.set_title("Per-transcript GraphRAG QA score (avg of 7 questions, 0–5)", fontsize=12, fontweight="bold")
    cbar2 = fig.colorbar(im2, ax=ax2, fraction=0.018, pad=0.01)
    cbar2.set_label("score", fontsize=9)

    fig.suptitle("Performance per transcript (20 RES patients × 6 teams)", fontsize=13, fontweight="bold")
    fig.savefig(OUT / "8_per_transcript_performance.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

# Run all
build_per_judge()
build_kg_stats()
build_qtype_heatmap()
build_qa_tokens()
build_per_transcript()

print("Wrote 5 extra figures:")
for f in sorted(OUT.glob("[3-8]_*.png")):
    print(f"  {f.name}")
