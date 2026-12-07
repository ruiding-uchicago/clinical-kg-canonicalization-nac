"""B-by-qtype breakdown across cross-team experiments.

Slices existing ensemble JSONs by question type to answer:
"Does the canon@0.70 cross-team B harm concentrate in particular qtypes?"

Conditions analyzed (each is 5 teams × 140 questions, paired with team's orig):
  - canon@0.70 (cross-team, no polarity) vs orig — §7t baseline
  - canon@0.85 (cross-team, no polarity) vs orig — §7w
  - NAC@0.70 +polarity (cross-team) vs orig — §7u
  - NAC@0.70 +polarity vs canon@0.70 (recovery isolation) — §7u

For each (condition, qtype): mean ΔB across 5 teams, sign distribution.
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

# qtype lookup (same for all teams; from any standard_answer.json)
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
    """Returns {(res_id, qid): ensemble_avg}."""
    out = {}
    for f in glob.glob(f"{judge_dir}/*_ensemble_*.json"):
        d = json.load(open(f))
        rid = d.get("res_id") or re.search(r"(RES\d+)", Path(f).name).group(1)
        qid = d.get("qid") or re.search(r"_(Q\d+)_", Path(f).name).group(1)
        out[(rid, qid)] = d["ensemble"]["average"]
    return out


def per_qtype_delta(treatment_dir, control_dir, label):
    """For each (res_id, qid), compute treatment − control; group by qtype."""
    t = load_ensemble_avg(treatment_dir)
    c = load_ensemble_avg(control_dir)
    by_qtype = defaultdict(list)
    for (rid, qid), tv in t.items():
        if (rid, qid) not in c: continue
        qt = QTYPE.get((rid, qid), "?")
        by_qtype[qt].append(tv - c[(rid, qid)])
    return by_qtype


def summarize(by_qtype, label):
    print(f"\n=== {label} ===")
    print(f"  {'qtype':<24} {'n':>4} {'mean Δ':>9} {'sd':>7} {'#neg':>5} {'#pos':>5}")
    rows = []
    for qt in sorted(by_qtype):
        deltas = by_qtype[qt]
        m = statistics.mean(deltas)
        sd = statistics.stdev(deltas) if len(deltas) > 1 else 0.0
        nneg = sum(1 for d in deltas if d < 0)
        npos = sum(1 for d in deltas if d > 0)
        print(f"  {qt:<24} {len(deltas):>4} {m:>+9.4f} {sd:>7.3f} {nneg:>5} {npos:>5}")
        rows.append({"qtype": qt, "n": len(deltas), "mean": m, "sd": sd,
                     "n_neg": nneg, "n_pos": npos})
    overall = [d for vs in by_qtype.values() for d in vs]
    print(f"  {'OVERALL':<24} {len(overall):>4} {statistics.mean(overall):>+9.4f}")
    return rows


teams = ["team1", "team2", "team3", "team4", "team5"]
team_orig = {
    "team1": f"{INTERNAL}/eval_runs/team1/judge_scores",
    "team2": f"{INTERNAL}/eval_runs/team2/judge_scores",
    "team3": f"{INTERNAL}/eval_runs/team3/judge_scores",
    "team4": f"{INTERNAL}/eval_runs/team4/judge_scores",
    "team5": f"{INTERNAL}/eval_runs/team5_v3/judge_scores",
}

archive = {}

# ── canon@0.70 vs orig (per-team aggregated by qtype) ──
combined_canon70 = defaultdict(list)
for t in teams:
    by_qtype = per_qtype_delta(f"{RESULTS}/cross_team_canon/{t}/judge_scores",
                               team_orig[t], f"canon@0.70 - orig {t}")
    for qt, deltas in by_qtype.items():
        combined_canon70[qt].extend(deltas)
archive["canon070_xteam_minus_orig"] = summarize(combined_canon70, "canon@0.70 (xteam) − orig — pooled across 5 teams")

# ── canon@0.85 vs orig ──
combined_canon85 = defaultdict(list)
for t in teams:
    by_qtype = per_qtype_delta(f"{RESULTS}/cross_team_canon085/{t}/judge_scores",
                               team_orig[t], f"canon@0.85 - orig {t}")
    for qt, deltas in by_qtype.items():
        combined_canon85[qt].extend(deltas)
archive["canon085_xteam_minus_orig"] = summarize(combined_canon85, "canon@0.85 (xteam) − orig — pooled across 5 teams")

# ── NAC@0.70 +pol vs orig ──
combined_nac70 = defaultdict(list)
for t in teams:
    by_qtype = per_qtype_delta(f"{RESULTS}/cross_team_nac070pol/{t}/judge_scores",
                               team_orig[t], f"NAC@0.70+pol - orig {t}")
    for qt, deltas in by_qtype.items():
        combined_nac70[qt].extend(deltas)
archive["nac070pol_xteam_minus_orig"] = summarize(combined_nac70, "NAC@0.70 +pol (xteam) − orig — pooled across 5 teams")

# ── NAC@0.70 +pol vs canon@0.70 (polarity recovery isolation) ──
combined_recovery = defaultdict(list)
for t in teams:
    by_qtype = per_qtype_delta(f"{RESULTS}/cross_team_nac070pol/{t}/judge_scores",
                               f"{RESULTS}/cross_team_canon/{t}/judge_scores",
                               f"NAC@0.70+pol - canon@0.70 {t}")
    for qt, deltas in by_qtype.items():
        combined_recovery[qt].extend(deltas)
archive["nac070_minus_canon070"] = summarize(combined_recovery, "NAC@0.70+pol − canon@0.70 (polarity recovery) — pooled across 5 teams")

Path(f"{RESULTS}/b_by_qtype.json").write_text(json.dumps(archive, indent=2))
print(f"\nSaved {RESULTS}/b_by_qtype.json")

# Print headline summary table
print("\n" + "═" * 90)
print("HEADLINE: per-qtype mean ΔB (canon@0.70 − orig) — does harm concentrate?")
print("═" * 90)
print(f"  {'qtype':<24} {'mean Δ':>10} {'n_neg/n':>10}")
print(f"  {'-'*22:<24} {'-'*8:>10} {'-'*8:>10}")
for r in sorted(archive["canon070_xteam_minus_orig"], key=lambda x: x["mean"]):
    flag = "★" if r["mean"] < -0.20 else (" " if r["mean"] < -0.10 else "·")
    print(f"  {flag} {r['qtype']:<22} {r['mean']:>+10.4f} {r['n_neg']:>5}/{r['n']:<3}")
