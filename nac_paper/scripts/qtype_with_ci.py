"""Reviewer #2 §16.3 — per-qtype ΔB with bootstrap CIs + Bonferroni.

Defends abstract against multiple-comparison attack on qtype claims.
Reports each qtype's mean ΔB with bootstrap 95% CI and a Bonferroni-adjusted
significance flag (alpha = 0.05 / 7 = 0.00714 per qtype).
"""
import glob
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

INTERNAL = "/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal"
RESULTS = "/home/ruiding/Hackathon2026/nac_paper/results"

np.random.seed(42)
N_BOOT = 10000
ALPHA = 0.05
N_QTYPES = 7
ALPHA_BONF = ALPHA / N_QTYPES


def load_qtype_map():
    out = {}
    bundle = Path(f"{INTERNAL}/src/Clinical_KG_OS_LLM/transcripts")
    for pdir in sorted(bundle.iterdir()):
        if not pdir.is_dir(): continue
        sa = pdir / f"{pdir.name}_standard_answer.json"
        if sa.exists():
            for q in json.load(open(sa)):
                out[(pdir.name, q["id"])] = q.get("type", "")
    return out
QTYPE = load_qtype_map()


def load_ensemble_avg(judge_dir):
    out = {}
    for f in glob.glob(f"{judge_dir}/*_ensemble_*.json"):
        d = json.load(open(f))
        rid = d.get("res_id") or re.search(r"(RES\d+)", Path(f).name).group(1)
        qid = d.get("qid") or re.search(r"_(Q\d+)_", Path(f).name).group(1)
        out[(rid, qid)] = d["ensemble"]["average"]
    return out


def per_qtype_delta(treatment_dir, control_dir):
    t = load_ensemble_avg(treatment_dir)
    c = load_ensemble_avg(control_dir)
    by_qtype = defaultdict(list)
    for k, tv in t.items():
        if k not in c: continue
        qt = QTYPE.get(k, "?")
        by_qtype[qt].append(tv - c[k])
    return by_qtype


def bootstrap_ci(deltas, n_boot=N_BOOT, alpha=ALPHA):
    arr = np.array(deltas)
    means = [arr[np.random.randint(0, len(arr), len(arr))].mean() for _ in range(n_boot)]
    means.sort()
    return float(arr.mean()), means[int(n_boot*alpha/2)], means[int(n_boot*(1-alpha/2))]


def bootstrap_p_zero(deltas, n_boot=N_BOOT):
    """Bootstrap p-value: fraction of resamples with mean ≥ 0 (when observed mean<0)."""
    arr = np.array(deltas)
    obs = arr.mean()
    means = np.array([arr[np.random.randint(0, len(arr), len(arr))].mean() for _ in range(n_boot)])
    if obs < 0: return float((means >= 0).mean()) * 2  # two-sided approx
    else: return float((means <= 0).mean()) * 2


teams = ["team1","team2","team3","team4","team5"]
team_orig = {t: f"{INTERNAL}/eval_runs/{'team5_v3' if t=='team5' else t}/judge_scores" for t in teams}

archive = {}

for cond_label, treat_pattern, control_pattern in [
    ("canon@0.70 vs orig", "cross_team_canon/{t}/judge_scores", None),
    ("canon@0.85 vs orig", "cross_team_canon085/{t}/judge_scores", None),
    ("NAC@0.70+pol vs orig", "cross_team_nac070pol/{t}/judge_scores", None),
    ("NAC@0.70+pol vs canon@0.70 (recovery)",
     "cross_team_nac070pol/{t}/judge_scores", "cross_team_canon/{t}/judge_scores"),
]:
    pooled = defaultdict(list)
    for t in teams:
        treat_dir = f"{RESULTS}/{treat_pattern.format(t=t)}"
        control_dir = (f"{RESULTS}/{control_pattern.format(t=t)}" if control_pattern
                       else team_orig[t])
        by_qtype = per_qtype_delta(treat_dir, control_dir)
        for qt, dd in by_qtype.items():
            pooled[qt].extend(dd)

    print(f"\n=== {cond_label} ===")
    print(f"{'qtype':<26} {'n':>4} {'mean':>9} {'95% CI':<22} "
          f"{'p(boot)':>9} {'sig α=0.05':>11} {'sig Bonf':>9}")
    print('-' * 100)
    rows = []
    for qt in sorted(pooled):
        deltas = pooled[qt]
        mean, lo, hi = bootstrap_ci(deltas)
        p = bootstrap_p_zero(deltas)
        crosses_zero = (lo <= 0 <= hi)
        sig_05 = "" if crosses_zero else "★"
        sig_bonf = "★" if p < ALPHA_BONF else ""
        print(f"{qt:<26} {len(deltas):>4} {mean:>+9.4f} [{lo:>+6.3f}, {hi:>+6.3f}] "
              f"{p:>9.4f} {sig_05:>11} {sig_bonf:>9}")
        rows.append({"qtype": qt, "n": len(deltas), "mean": mean,
                     "ci_low": lo, "ci_high": hi, "p_bootstrap": p,
                     "sig_at_alpha_05": not crosses_zero,
                     "sig_after_bonferroni": p < ALPHA_BONF})
    archive[cond_label] = rows

(Path(RESULTS) / "qtype_with_ci.json").write_text(json.dumps(archive, indent=2))
print(f"\nSaved {RESULTS}/qtype_with_ci.json")
print(f"\n[Bonferroni: alpha = {ALPHA}/{N_QTYPES} = {ALPHA_BONF:.5f}]")
