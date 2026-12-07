"""Bootstrap 95% confidence intervals on B (LLM judge ensemble) scores.

For each condition (team × NAC variant × threshold), resample the 140 question-level
ensemble averages with replacement 1000 times, compute the mean each time, take
2.5th and 97.5th percentiles for the 95% CI.

Outputs a comprehensive table to stdout and a JSON archive to
nac_paper/results/bootstrap_cis.json
"""
import json
import glob
import random
import statistics
from pathlib import Path

random.seed(42)
N_BOOT = 1000

def load_question_scores(judge_dir: str) -> list[float]:
    """Load 140 ensemble averages from a judge_scores directory."""
    files = glob.glob(f"{judge_dir}/*_ensemble_*.json")
    return [json.load(open(f))["ensemble"]["average"] for f in files]

def bootstrap_ci(samples: list[float], n_boot: int = N_BOOT, alpha: float = 0.05) -> tuple[float, float, float]:
    """Returns (mean, ci_low, ci_high). Standard percentile bootstrap."""
    if not samples:
        return (0.0, 0.0, 0.0)
    n = len(samples)
    means = []
    for _ in range(n_boot):
        resamp = random.choices(samples, k=n)
        means.append(statistics.mean(resamp))
    means.sort()
    low_idx = int(n_boot * alpha / 2)
    high_idx = int(n_boot * (1 - alpha / 2))
    return (statistics.mean(samples), means[low_idx], means[high_idx])

# ─── Conditions to bootstrap ───────────────────────────────────────────────
CONDITIONS = []

# Original 6 teams (final eval, before NAC)
CONDITIONS += [
    ("orig", "team1",      "/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/eval_runs/team1/judge_scores"),
    ("orig", "team2",      "/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/eval_runs/team2/judge_scores"),
    ("orig", "team3",      "/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/eval_runs/team3/judge_scores"),
    ("orig", "team4",      "/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/eval_runs/team4/judge_scores"),
    ("orig", "team5_v3",   "/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/eval_runs/team5_v3/judge_scores"),
    ("orig", "team6",      "/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/eval_runs/team6/judge_scores"),
]

# NAC@0.85 with polarity check
for t in ["team1","team2","team3","team4","team5","team6"]:
    CONDITIONS.append(("NAC_+pol", t, f"/home/ruiding/Hackathon2026/nac_paper/results/nac_eval/{t}/judge_scores"))

# NAC@0.85 without polarity (canonicalize-only ablation)
for t in ["team1","team2","team3","team4","team5","team6"]:
    CONDITIONS.append(("NAC_-pol", t, f"/home/ruiding/Hackathon2026/nac_paper/results/nac_ablation/{t}/judge_scores"))

# Threshold sweep on team 6
for thr in ["0.70","0.80","0.85","0.90","0.95"]:
    CONDITIONS.append((f"sweep_t{thr}", "team6_raw", f"/home/ruiding/Hackathon2026/nac_paper/results/threshold_sweep/team6_t{thr}/judge_scores"))

# LCGT baseline
CONDITIONS.append(("baseline_LCGT", "lcgt", "/home/ruiding/Hackathon2026/nac_paper/results/baselines/lcgt/eval/judge_scores"))

# medspaCy + ScispaCy non-LLM baseline
CONDITIONS.append(("baseline_medspacy", "medspacy", "/home/ruiding/Hackathon2026/nac_paper/results/baselines/medspacy/eval/judge_scores"))

# Cross-team canon@0.70 (B.4) — apply team6's canon logic to other 5 teams
for t in ["team1","team2","team3","team4","team5"]:
    CONDITIONS.append(("canon070_xteam", t, f"/home/ruiding/Hackathon2026/nac_paper/results/cross_team_canon/{t}/judge_scores"))

# Cross-team NAC@0.70 +polarity (B.4-followup) — adds polarity safety net at the same threshold
for t in ["team1","team2","team3","team4","team5"]:
    CONDITIONS.append(("nac070pol_xteam", t, f"/home/ruiding/Hackathon2026/nac_paper/results/cross_team_nac070pol/{t}/judge_scores"))

# Cross-team canon@0.85 (reviewer #4 τ-seam closer) — same canon, higher threshold
for t in ["team1","team2","team3","team4","team5"]:
    CONDITIONS.append(("canon085_xteam", t, f"/home/ruiding/Hackathon2026/nac_paper/results/cross_team_canon085/{t}/judge_scores"))

# medspaCy + NAC@0.85 +polarity (reviewer #5 cross-extractor closer)
CONDITIONS.append(("baseline_medspacy_nac", "medspacy_nac", "/home/ruiding/Hackathon2026/nac_paper/results/baselines/medspacy_nac/eval/judge_scores"))

# ─── Run bootstrap ─────────────────────────────────────────────────────────
print(f"Bootstrapping {N_BOOT} resamples per condition (seed=42)…\n")
print(f'{"condition":<18} {"team":<10} {"n":>4}    {"mean":>6} {"95% CI low":>11} {"95% CI high":>12} {"CI width":>9}')
print('-'*85)

results = []
for cond, team, jdir in CONDITIONS:
    scores = load_question_scores(jdir)
    if not scores:
        print(f"{cond:<18} {team:<10} {0:>4}    NO DATA")
        continue
    mean, lo, hi = bootstrap_ci(scores)
    results.append({
        "condition": cond,
        "team": team,
        "n_questions": len(scores),
        "mean": mean,
        "ci_low": lo,
        "ci_high": hi,
        "ci_width": hi - lo,
    })
    print(f"{cond:<18} {team:<10} {len(scores):>4}    {mean:>6.3f} {lo:>11.3f} {hi:>12.3f} {hi-lo:>9.3f}")

# Save archive
out = Path("/home/ruiding/Hackathon2026/nac_paper/results/bootstrap_cis.json")
out.write_text(json.dumps({"n_boot": N_BOOT, "seed": 42, "conditions": results}, indent=2))
print(f"\nSaved to {out}")

# ─── Key paper-relevant comparisons ────────────────────────────────────────
print("\n" + "═" * 95)
print("KEY COMPARISONS — does the CI overlap rule out the effect?")
print("═" * 95)

def find(cond, team):
    for r in results:
        if r["condition"] == cond and r["team"] == team:
            return r
    return None

print("\n[Q1] Threshold sweep on team 6: does B drop ~0.5 across thresholds 0.70-0.90?")
print(f'  raw (NAC@0.95, 0 rewrites)      mean B = {find("sweep_t0.95","team6_raw")["mean"]:.3f}  CI [{find("sweep_t0.95","team6_raw")["ci_low"]:.3f}, {find("sweep_t0.95","team6_raw")["ci_high"]:.3f}]')
for thr in ["0.70","0.80","0.85","0.90"]:
    r = find(f"sweep_t{thr}", "team6_raw")
    print(f'  NAC@{thr} ({thr})                  mean B = {r["mean"]:.3f}  CI [{r["ci_low"]:.3f}, {r["ci_high"]:.3f}]')
raw_ci = find("sweep_t0.95","team6_raw")
overlaps = []
for thr in ["0.70","0.80","0.85","0.90"]:
    o = find(f"sweep_t{thr}", "team6_raw")
    overlap = (raw_ci["ci_low"] <= o["ci_high"]) and (o["ci_low"] <= raw_ci["ci_high"])
    overlaps.append(overlap)
if all(overlaps):
    print(f'  → raw CI ({raw_ci["ci_low"]:.3f}, {raw_ci["ci_high"]:.3f}) OVERLAPS every canonicalize threshold CI → no significant difference')
else:
    print(f'  → raw CI ({raw_ci["ci_low"]:.3f}, {raw_ci["ci_high"]:.3f}) — overlap pattern: {overlaps} (T/F per t=0.70/0.80/0.85/0.90)')

print("\n[Q2] NAC polarity check effect on B: does it move the needle?")
for t in ["team1","team2","team3","team4","team5","team6"]:
    r_pol  = find("NAC_+pol", t)
    r_nopol= find("NAC_-pol", t)
    delta = r_pol["mean"] - r_nopol["mean"]
    overlap = (r_pol["ci_low"] <= r_nopol["ci_high"]) and (r_nopol["ci_low"] <= r_pol["ci_high"])
    print(f'  {t}: +pol={r_pol["mean"]:.3f}±{(r_pol["ci_high"]-r_pol["ci_low"])/2:.3f}  -pol={r_nopol["mean"]:.3f}±{(r_nopol["ci_high"]-r_nopol["ci_low"])/2:.3f}  Δ={delta:+.3f}  CI {"overlaps" if overlap else "DOES NOT overlap"}')

print("\n[Q3] LCGT baseline vs. team 4 (closest hackathon):")
lcgt = find("baseline_LCGT","lcgt")
team4 = find("orig","team4")
print(f'  LCGT  mean B = {lcgt["mean"]:.3f}  CI [{lcgt["ci_low"]:.3f}, {lcgt["ci_high"]:.3f}]')
print(f'  team4 mean B = {team4["mean"]:.3f}  CI [{team4["ci_low"]:.3f}, {team4["ci_high"]:.3f}]')
overlap = (lcgt["ci_low"] <= team4["ci_high"]) and (team4["ci_low"] <= lcgt["ci_high"])
print(f'  Δ = {team4["mean"] - lcgt["mean"]:+.3f}  CI {"overlaps" if overlap else "DOES NOT overlap"}')

print("\nDONE.")
