"""Reviewer #2 §16 — three remaining quick analyses bundled.

(D) `non-*` compositional sub-audit — find the actual `non-*` cases in the
    289 trigger hits across 8 KGs, decide which are compositional (non-Hodgkin,
    nonalcoholic, etc.) and which are pure negation.

(E) Two-sided sign test re-report for cross-team paired tests, separate from
    the one-sided default.

(F) Mixed-effects sensitivity for cross-team B drop. Without statsmodels we
    fall back to question-level paired bootstrap with team and patient as
    explicit clustering levels (a poor-man's mixed-effects).
"""
import glob
import json
import re
import statistics
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

import numpy as np

INTERNAL = "/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal"
RESULTS = "/home/ruiding/Hackathon2026/nac_paper/results"

archive = {}

# ============================================================
# (D) non-* compositional sub-audit
# ============================================================
print("=" * 70)
print("(D) non-* compositional sub-audit")
print("=" * 70)

# Pull all 289 trigger hits from the FP audit + classify those starting with non
fp = json.load(open(f"{RESULTS}/negation_fp_audit.json"))
all_examples = fp.get("tp_examples_sample", []) + sum(fp.get("fp_examples_unique", {}).values(), [])
# Need the full list; reconstruct from the per_kg sample. Easier: scan all KGs again.

import sys
sys.path.insert(0, "/home/ruiding/Hackathon2026/nac_paper/code")
from nac import has_negation

KG_PATHS = [
    ("team1", "/home/ruiding/Hackathon2026/participant_submissions/team1_extracted/LLM_team1/Clinical_KG_OS_LLM/unified_graph.json"),
    ("team2", "/home/ruiding/Hackathon2026/participant_submissions/team2_extracted/LLM_team2/Clinical_KG_OS_LLM/unified_graph.json"),
    ("team3", "/home/ruiding/Hackathon2026/participant_submissions/team3_extracted/LLM_team3/Clinical_KG_OS_LLM/unified_graph.json"),
    ("team4", "/home/ruiding/Hackathon2026/participant_submissions/team4_extracted/LLM_team4/Complete repo (including all our files)/unified_graph.json"),
    ("team5_v3", "/home/ruiding/Hackathon2026/participant_submissions/team5/my_kg_FINAL/unified_graph.json"),
    ("team6_raw", "/home/ruiding/Hackathon2026/participant_submissions/team6_extracted/LLM_team6/Clinical_KG_OS_LLM/EIR_260426/eir_results/v10_for_organizer/260427_082723/unified_graph_v10_260427_082723.json"),
    ("medspacy", f"{RESULTS}/baselines/medspacy/unified_graph_per_patient_kgs.json"),
    ("lcgt", f"{RESULTS}/baselines/lcgt/unified_graph_per_patient_kgs.json"),
]

non_hits = []
for name, path in KG_PATHS:
    if not Path(path).exists(): continue
    kg = json.loads(Path(path).read_text())
    for n in kg.get("nodes", []):
        t = (n.get("text") or "").strip()
        if not t: continue
        # Match non- or non space prefix (and avoid "none*" / "nonspecific*"-handling fuzzy)
        if re.match(r"^non[-\s]\w", t.lower()):
            non_hits.append({"kg": name, "text": t, "id": n.get("id", "")})

# Classify
COMPOSITIONAL_PATTERNS = [
    "non-hodgkin", "non hodgkin",
    "non-small cell", "non small cell",
    "nonalcoholic", "non-alcoholic",
    "nonspecific", "non-specific",
    "nonischemic", "non-ischemic",
    "nonrebreather", "non-rebreather",
    "noninvasive", "non-invasive",
]

print(f"Found {len(non_hits)} `non-*` or `non *` entity texts across all KGs")
compositional_count = 0
true_negation_count = 0
ambig_count = 0
for h in non_hits:
    txt = h["text"].lower()
    is_comp = any(p in txt for p in COMPOSITIONAL_PATTERNS)
    if is_comp:
        compositional_count += 1
        h["class"] = "compositional"
    elif txt.startswith("non-smoker") or txt.startswith("non smoker") or "non smoker" in txt:
        h["class"] = "negation_pseudo_compositional"  # "non-smoker" = negation
        true_negation_count += 1
    else:
        h["class"] = "ambiguous"
        ambig_count += 1

print(f"  Compositional (e.g., non-Hodgkin, nonalcoholic): {compositional_count}")
print(f"  Pseudo-compositional negation (non-smoker etc):  {true_negation_count}")
print(f"  Ambiguous / uncategorized:                       {ambig_count}")
print()
print("Sample (first 15):")
for h in non_hits[:15]:
    print(f"  [{h['kg']:<10}] {h['text'][:50]:<50}  → {h['class']}")

archive["non_audit"] = {
    "n_total_non_hits": len(non_hits),
    "compositional": compositional_count,
    "negation_pseudo_compositional": true_negation_count,
    "ambiguous": ambig_count,
    "examples": non_hits,
}

# ============================================================
# (E) Two-sided sign test for cross-team
# ============================================================
print()
print("=" * 70)
print("(E) Two-sided sign test re-report for cross-team")
print("=" * 70)

cis = json.load(open(f"{RESULTS}/bootstrap_cis.json"))
def find(c, t):
    for r in cis["conditions"]:
        if r["condition"]==c and r["team"]==t: return r

teams = ["team1","team2","team3","team4","team5"]
def get_deltas(treat_cond, control_cond):
    deltas = []
    for t in teams:
        teamname = "team5_v3" if t=="team5" else t
        ctrl = find(control_cond, teamname if control_cond=="orig" else t)
        treat = find(treat_cond, t)
        deltas.append(treat["mean"] - ctrl["mean"])
    return deltas

def two_sided_sign_test(deltas):
    n = len(deltas)
    n_pos = sum(1 for x in deltas if x > 0)
    n_neg = sum(1 for x in deltas if x < 0)
    extreme = max(n_pos, n_neg)
    # Two-sided: P(observed extreme or more extreme on EITHER side)
    p_one_side = sum(comb(n, k) * 0.5**n for k in range(extreme, n+1))
    p_two_side = 2 * p_one_side
    return n_neg, n_pos, p_one_side, p_two_side

# Three comparisons
for label, t_cond, c_cond in [
    ("canon@0.70 vs orig", "canon070_xteam", "orig"),
    ("canon@0.85 vs orig", "canon085_xteam", "orig"),
    ("NAC@0.70+pol vs canon@0.70 (recovery)", "nac070pol_xteam", "canon070_xteam"),
]:
    deltas = get_deltas(t_cond, c_cond)
    n_neg, n_pos, p1, p2 = two_sided_sign_test(deltas)
    print(f"\n  {label}:")
    print(f"    deltas: {[round(x,3) for x in deltas]}")
    print(f"    {n_neg}/{len(deltas)} negative, {n_pos}/{len(deltas)} positive")
    print(f"    Sign test ONE-sided p:  {p1:.4f}")
    print(f"    Sign test TWO-sided p:  {p2:.4f}")
    archive.setdefault("sign_tests", {})[label] = {
        "deltas": deltas, "n_neg": n_neg, "n_pos": n_pos,
        "one_sided_p": p1, "two_sided_p": p2,
    }

# ============================================================
# (F) Mixed-effects-light sensitivity: question-level paired with cluster bootstrap
# ============================================================
print()
print("=" * 70)
print("(F) Mixed-effects-light: question-level paired ΔB with cluster bootstrap")
print("=" * 70)

def load_per_question(d):
    out = {}
    for f in glob.glob(f"{d}/*_ensemble_*.json"):
        x = json.load(open(f))
        rid = x.get("res_id") or re.search(r"(RES\d+)", Path(f).name).group(1)
        qid = x.get("qid") or re.search(r"_(Q\d+)_", Path(f).name).group(1)
        out[(rid, qid)] = x["ensemble"]["average"]
    return out

# canon@0.70 vs orig — get all 700 question-level paired deltas, with team & patient labels
deltas_data = []  # list of {team, patient, qid, delta}
for t in teams:
    teamname = "team5_v3" if t=="team5" else t
    treat = load_per_question(f"{RESULTS}/cross_team_canon/{t}/judge_scores")
    ctrl = load_per_question(f"{INTERNAL}/eval_runs/{teamname}/judge_scores")
    for k, v in treat.items():
        if k in ctrl:
            deltas_data.append({"team": t, "patient": k[0], "qid": k[1],
                                "delta": v - ctrl[k]})

print(f"Total paired (team × patient × question) observations: {len(deltas_data)}")

def cluster_bootstrap_ci(data, cluster_key, B=10000, alpha=0.05):
    """Resample clusters with replacement; within each cluster keep all observations."""
    np.random.seed(42)
    by_cluster = defaultdict(list)
    for d in data:
        by_cluster[d[cluster_key]].append(d["delta"])
    clusters = list(by_cluster.keys())
    means = []
    for _ in range(B):
        sampled_clusters = np.random.choice(clusters, size=len(clusters), replace=True)
        scores = []
        for c in sampled_clusters:
            scores.extend(by_cluster[c])
        means.append(np.mean(scores))
    means.sort()
    flat = [d["delta"] for d in data]
    return float(np.mean(flat)), means[int(B*alpha/2)], means[int(B*(1-alpha/2))]

# Three nested cluster levels: questions iid (naive), clustered by patient, clustered by team
flat = [d["delta"] for d in deltas_data]
naive_mean = np.mean(flat)
naive_se = np.std(flat, ddof=1) / np.sqrt(len(flat))
print(f"\nNaive question-level (n=700, treat as iid):")
print(f"  mean ΔB = {naive_mean:+.4f}")
print(f"  naive 95% CI ≈ [{naive_mean - 1.96*naive_se:+.4f}, {naive_mean + 1.96*naive_se:+.4f}]")

print(f"\nCluster-bootstrap by PATIENT (cluster-level resample):")
m, lo, hi = cluster_bootstrap_ci(deltas_data, "patient")
print(f"  mean = {m:+.4f}, 95% CI = [{lo:+.4f}, {hi:+.4f}]  width = {hi-lo:.3f}")

print(f"\nCluster-bootstrap by TEAM (5-cluster resample — most conservative):")
m, lo, hi = cluster_bootstrap_ci(deltas_data, "team")
print(f"  mean = {m:+.4f}, 95% CI = [{lo:+.4f}, {hi:+.4f}]  width = {hi-lo:.3f}")

# Also the previous 5-team paired-mean bootstrap
print(f"\nFor reference — 5-team paired-mean bootstrap (the §4 reported test):")
team_means = []
for t in teams:
    teamname = "team5_v3" if t=="team5" else t
    treat = find("canon070_xteam", t); ctrl = find("orig", teamname)
    team_means.append(treat["mean"] - ctrl["mean"])
team_means = np.array(team_means)
np.random.seed(42)
boot = sorted([np.mean(np.random.choice(team_means, size=5, replace=True)) for _ in range(10000)])
print(f"  mean = {team_means.mean():+.4f}, 95% CI = [{boot[250]:+.4f}, {boot[9750]:+.4f}]  width = {boot[9750]-boot[250]:.3f}")

archive["mixed_effects_light"] = {
    "n_obs": len(deltas_data),
    "naive_iid_mean": float(naive_mean),
    "naive_iid_ci": [float(naive_mean - 1.96*naive_se), float(naive_mean + 1.96*naive_se)],
    "cluster_by_patient": {"mean": m, "ci": [lo, hi]},
}

Path(f"{RESULTS}/reviewer2_remaining.json").write_text(json.dumps(archive, indent=2, default=str))
print(f"\nSaved {RESULTS}/reviewer2_remaining.json")
