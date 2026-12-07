"""Patient-clustered bootstrap CIs.

The original bootstrap (`bootstrap_cis.py`) resamples 140 question-level
ensemble averages i.i.d. The 140 questions are 7 questions × 20 patients;
within-patient questions share dialogue context, retrieval pool, and gold
answers, so they are NOT independent. ML4H reviewer (sub-agent, 2026-05-02)
flagged this as a load-bearing stat issue.

This script does a patient-clustered bootstrap: at each iteration, resample
20 patients with replacement, then take all 7 questions per resampled patient
(140 question scores per iteration). This widens CIs to reflect the true
clustered structure of the data.

Output:
  nac_paper/results/bootstrap_cis_clustered.json
  side-by-side comparison vs i.i.d. CIs printed to stdout.
"""
import glob
import json
import random
import re
import statistics
from collections import defaultdict
from pathlib import Path

random.seed(42)
N_BOOT = 1000


def load_question_scores_by_patient(judge_dir: str):
    """Returns {res_id: [ensemble_avg, ...]} for the 7 questions per patient."""
    files = glob.glob(f"{judge_dir}/*_ensemble_*.json")
    by_pt = defaultdict(list)
    for f in files:
        d = json.load(open(f))
        pid = d.get("res_id") or re.search(r"(RES\d+)", Path(f).name).group(1)
        by_pt[pid].append(d["ensemble"]["average"])
    return dict(by_pt)


def clustered_bootstrap(by_pt: dict[str, list[float]], n_boot=N_BOOT, alpha=0.05):
    """Resample patients with replacement; flatten to 140-ish scores per iter."""
    pts = list(by_pt.keys())
    means = []
    for _ in range(n_boot):
        sampled = random.choices(pts, k=len(pts))
        scores = []
        for p in sampled:
            scores.extend(by_pt[p])
        means.append(statistics.mean(scores))
    means.sort()
    flat = [s for vs in by_pt.values() for s in vs]
    return (
        statistics.mean(flat),
        means[int(n_boot * alpha / 2)],
        means[int(n_boot * (1 - alpha / 2))],
    )


def iid_bootstrap(by_pt: dict[str, list[float]], n_boot=N_BOOT, alpha=0.05):
    """Original i.i.d. bootstrap on flattened question scores."""
    flat = [s for vs in by_pt.values() for s in vs]
    means = []
    for _ in range(n_boot):
        means.append(statistics.mean(random.choices(flat, k=len(flat))))
    means.sort()
    return (
        statistics.mean(flat),
        means[int(n_boot * alpha / 2)],
        means[int(n_boot * (1 - alpha / 2))],
    )


# ─── Conditions to bootstrap (mirror bootstrap_cis.py) ────────────────────
CONDITIONS = []
CONDITIONS += [
    ("orig", "team1",      "/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/eval_runs/team1/judge_scores"),
    ("orig", "team2",      "/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/eval_runs/team2/judge_scores"),
    ("orig", "team3",      "/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/eval_runs/team3/judge_scores"),
    ("orig", "team4",      "/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/eval_runs/team4/judge_scores"),
    ("orig", "team5_v3",   "/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/eval_runs/team5_v3/judge_scores"),
    ("orig", "team6",      "/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/eval_runs/team6/judge_scores"),
]
for t in ["team1","team2","team3","team4","team5","team6"]:
    CONDITIONS.append(("NAC_+pol", t, f"/home/ruiding/Hackathon2026/nac_paper/results/nac_eval/{t}/judge_scores"))
for t in ["team1","team2","team3","team4","team5","team6"]:
    CONDITIONS.append(("NAC_-pol", t, f"/home/ruiding/Hackathon2026/nac_paper/results/nac_ablation/{t}/judge_scores"))
for thr in ["0.70","0.80","0.85","0.90","0.95"]:
    CONDITIONS.append((f"sweep_t{thr}", "team6_raw", f"/home/ruiding/Hackathon2026/nac_paper/results/threshold_sweep/team6_t{thr}/judge_scores"))
CONDITIONS.append(("baseline_LCGT", "lcgt", "/home/ruiding/Hackathon2026/nac_paper/results/baselines/lcgt/eval/judge_scores"))
CONDITIONS.append(("baseline_medspacy", "medspacy", "/home/ruiding/Hackathon2026/nac_paper/results/baselines/medspacy/eval/judge_scores"))


print(f"Patient-clustered bootstrap, N_BOOT={N_BOOT}, seed=42\n")
print(f"{'condition':<18} {'team':<10} {'mean':>6}   {'iid CI':<22} {'clustered CI':<22}  Δwidth")
print("-" * 100)

results = []
for cond, team, jdir in CONDITIONS:
    by_pt = load_question_scores_by_patient(jdir)
    if not by_pt:
        print(f"{cond:<18} {team:<10}   NO DATA")
        continue
    random.seed(42)
    m_iid, lo_iid, hi_iid = iid_bootstrap(by_pt)
    random.seed(42)
    m_cl, lo_cl, hi_cl = clustered_bootstrap(by_pt)
    iid_w = hi_iid - lo_iid
    cl_w = hi_cl - lo_cl
    delta_w = cl_w - iid_w
    print(f"{cond:<18} {team:<10} {m_iid:>6.3f}   "
          f"[{lo_iid:.3f}, {hi_iid:.3f}]      "
          f"[{lo_cl:.3f}, {hi_cl:.3f}]      "
          f"{delta_w:+.3f}")
    results.append({
        "condition": cond, "team": team, "n_patients": len(by_pt),
        "n_questions": sum(len(v) for v in by_pt.values()),
        "mean": m_iid,
        "iid_ci": [lo_iid, hi_iid], "iid_width": iid_w,
        "clustered_ci": [lo_cl, hi_cl], "clustered_width": cl_w,
    })

out = Path("/home/ruiding/Hackathon2026/nac_paper/results/bootstrap_cis_clustered.json")
out.write_text(json.dumps({"n_boot": N_BOOT, "seed": 42, "conditions": results}, indent=2))
print(f"\nSaved {out}")


# ─── Key paper-relevant comparisons under clustered bootstrap ────────────
def find(cond, team):
    for r in results:
        if r["condition"] == cond and r["team"] == team:
            return r
    return None

print("\n" + "═" * 95)
print("KEY COMPARISONS — survive patient-clustered bootstrap?")
print("═" * 95)


def overlap(a, b):
    return a[0] <= b[1] and b[0] <= a[1]


print("\n[Q1] Threshold sweep on team 6 (clustered):")
for thr in ["0.70","0.80","0.85","0.90","0.95"]:
    r = find(f"sweep_t{thr}", "team6_raw")
    print(f'  t={thr}  mean={r["mean"]:.3f}  iid CI=[{r["iid_ci"][0]:.3f}, {r["iid_ci"][1]:.3f}]  clustered CI=[{r["clustered_ci"][0]:.3f}, {r["clustered_ci"][1]:.3f}]')

print("\n[Q2] medspaCy vs LCGT vs team4 (clustered):")
m = find("baseline_medspacy", "medspacy")
l = find("baseline_LCGT", "lcgt")
t4 = find("orig", "team4")
print(f'  medspaCy   iid=[{m["iid_ci"][0]:.3f},{m["iid_ci"][1]:.3f}]  clustered=[{m["clustered_ci"][0]:.3f},{m["clustered_ci"][1]:.3f}]')
print(f'  LCGT       iid=[{l["iid_ci"][0]:.3f},{l["iid_ci"][1]:.3f}]  clustered=[{l["clustered_ci"][0]:.3f},{l["clustered_ci"][1]:.3f}]')
print(f'  team4      iid=[{t4["iid_ci"][0]:.3f},{t4["iid_ci"][1]:.3f}]  clustered=[{t4["clustered_ci"][0]:.3f},{t4["clustered_ci"][1]:.3f}]')
print(f'  medspaCy vs LCGT  — iid overlap: {overlap(m["iid_ci"], l["iid_ci"])}  clustered overlap: {overlap(m["clustered_ci"], l["clustered_ci"])}')
print(f'  medspaCy vs team4 — iid overlap: {overlap(m["iid_ci"], t4["iid_ci"])}  clustered overlap: {overlap(m["clustered_ci"], t4["clustered_ci"])}')

print("\n[Q3] NAC polarity (clustered, per team):")
for t in ["team1","team2","team3","team4","team5","team6"]:
    rp = find("NAC_+pol", t)
    rn = find("NAC_-pol", t)
    iid_o = overlap(rp["iid_ci"], rn["iid_ci"])
    cl_o = overlap(rp["clustered_ci"], rn["clustered_ci"])
    print(f'  {t}: +pol mean={rp["mean"]:.3f} -pol mean={rn["mean"]:.3f}  iid overlap: {iid_o}  clustered overlap: {cl_o}')

print("\nDONE.")
