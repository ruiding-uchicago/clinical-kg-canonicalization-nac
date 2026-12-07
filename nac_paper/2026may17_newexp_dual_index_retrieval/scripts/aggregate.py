"""
Aggregate single-index baseline vs dual-index B scores, compute paired delta-B
+ team-clustered bootstrap 95% CI + per-qtype breakdown.

Outputs:
  results/dual_index_B_per_question.json
  results/delta_b_summary.json
"""

import json
import math
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path("/home/ruiding/Hackathon2026/nac_paper/2026may17_newexp_dual_index_retrieval")
BASELINE_DIR = Path("/home/ruiding/Hackathon2026/nac_paper/results/cross_team_canon085")
DUAL_JUDGE_DIR = ROOT / "data" / "dual_index_judge_scores"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

TEAMS = ["team1", "team2", "team3", "team4", "team5"]
SEED = 42
N_BOOTSTRAP = 10000


def load_ensemble_dir(d: Path):
    """Return dict[res_id][qid] = (b_score, qtype, full_dict)."""
    out = defaultdict(dict)
    if not d.exists():
        return out
    for f in d.glob("*_ensemble_result.json"):
        try:
            j = json.load(open(f))
        except Exception:
            continue
        rid = j.get("res_id")
        qid = j.get("qid")
        b = j.get("ensemble", {}).get("average")
        if rid and qid and b is not None:
            out[rid][qid] = (b, j.get("question_type", ""), j)
    return out


def main():
    per_team = {}
    pairs = []  # (team, res, qid, qtype, b_single, b_dual)

    for team in TEAMS:
        single_dir = BASELINE_DIR / team / "judge_scores"
        dual_dir = DUAL_JUDGE_DIR / team
        single = load_ensemble_dir(single_dir)
        dual = load_ensemble_dir(dual_dir)

        team_pairs = []
        per_team_dual = defaultdict(dict)
        for rid, qs in dual.items():
            for qid, (b_d, qtype, full) in qs.items():
                if rid in single and qid in single[rid]:
                    b_s, _, _ = single[rid][qid]
                    team_pairs.append({
                        "res_id": rid, "qid": qid, "qtype": qtype,
                        "b_single": b_s, "b_dual": b_d, "delta": b_d - b_s,
                    })
                    pairs.append((team, rid, qid, qtype, b_s, b_d))
                per_team_dual[rid][qid] = {"b": b_d, "qtype": qtype,
                                            "per_model": full.get("per_model", {})}
        per_team[team] = {
            "n_pairs": len(team_pairs),
            "mean_single": (sum(p["b_single"] for p in team_pairs) / len(team_pairs)) if team_pairs else None,
            "mean_dual": (sum(p["b_dual"] for p in team_pairs) / len(team_pairs)) if team_pairs else None,
            "mean_delta": (sum(p["delta"] for p in team_pairs) / len(team_pairs)) if team_pairs else None,
            "pairs": team_pairs,
            "dual_per_question": dict(per_team_dual),
        }
        print(f"[{team}] n={len(team_pairs)} mean_single={per_team[team]['mean_single']} "
              f"mean_dual={per_team[team]['mean_dual']} ΔB={per_team[team]['mean_delta']}")

    # Save per-question dual B
    out_b = {team: {"per_question": per_team[team]["dual_per_question"]} for team in TEAMS}
    with open(RESULTS_DIR / "dual_index_B_per_question.json", "w") as f:
        json.dump(out_b, f, indent=2)

    # Headline mean across 5 teams of paired ΔB
    team_means = [per_team[t]["mean_delta"] for t in TEAMS if per_team[t]["mean_delta"] is not None]
    headline_mean = sum(team_means) / len(team_means) if team_means else None

    # Team-clustered bootstrap (resample teams with replacement, then within team resample pairs)
    rng = random.Random(SEED)
    boot_means = []
    by_team_pairs = {t: per_team[t]["pairs"] for t in TEAMS if per_team[t]["pairs"]}
    valid_teams = list(by_team_pairs.keys())
    for _ in range(N_BOOTSTRAP):
        sampled_teams = [rng.choice(valid_teams) for _ in valid_teams]
        team_deltas = []
        for t in sampled_teams:
            ps = by_team_pairs[t]
            resample = [rng.choice(ps)["delta"] for _ in ps]
            team_deltas.append(sum(resample) / len(resample))
        boot_means.append(sum(team_deltas) / len(team_deltas))
    boot_means.sort()
    ci_lo = boot_means[int(0.025 * N_BOOTSTRAP)]
    ci_hi = boot_means[int(0.975 * N_BOOTSTRAP)]

    # Paired t-test (per-question, all teams pooled)
    all_deltas = [p[5] - p[4] for p in pairs]
    n = len(all_deltas)
    mean_d = sum(all_deltas) / n if n else 0
    if n > 1:
        var = sum((d - mean_d) ** 2 for d in all_deltas) / (n - 1)
        se = math.sqrt(var / n)
        t_stat = mean_d / se if se > 0 else float("inf")
    else:
        t_stat = None

    # Sign test
    n_pos = sum(1 for d in all_deltas if d > 0)
    n_neg = sum(1 for d in all_deltas if d < 0)
    n_zero = sum(1 for d in all_deltas if d == 0)
    # two-sided binomial p-value using normal approx (n>20)
    n_eff = n_pos + n_neg
    if n_eff > 0:
        mu = n_eff / 2.0
        sig = math.sqrt(n_eff / 4.0)
        z = (n_pos - mu) / sig if sig > 0 else 0
        from math import erf
        p_sign = 2 * (1 - 0.5 * (1 + erf(abs(z) / math.sqrt(2))))
    else:
        p_sign = None

    # Per-qtype
    by_qtype = defaultdict(list)
    for team, rid, qid, qtype, b_s, b_d in pairs:
        by_qtype[qtype].append({"team": team, "res": rid, "qid": qid, "b_single": b_s, "b_dual": b_d, "delta": b_d - b_s})

    qtype_summary = {}
    for qt, items in by_qtype.items():
        deltas = [it["delta"] for it in items]
        m = sum(deltas) / len(deltas) if deltas else 0
        n_pos_q = sum(1 for d in deltas if d > 0)
        n_neg_q = sum(1 for d in deltas if d < 0)
        # bootstrap CI on this qtype
        rng2 = random.Random(SEED)
        boots = []
        for _ in range(2000):
            resample = [rng2.choice(deltas) for _ in deltas]
            boots.append(sum(resample) / len(resample))
        boots.sort()
        qtype_summary[qt] = {
            "n": len(items),
            "mean_delta_b": m,
            "ci95": [boots[int(0.025 * 2000)], boots[int(0.975 * 2000)]],
            "n_dual_better": n_pos_q,
            "n_single_better": n_neg_q,
            "n_tied": len(deltas) - n_pos_q - n_neg_q,
        }

    # Top / bottom example questions
    sorted_pairs = sorted(pairs, key=lambda p: p[5] - p[4], reverse=True)
    top3 = [{"team": p[0], "res_id": p[1], "qid": p[2], "qtype": p[3],
             "b_single": p[4], "b_dual": p[5], "delta": p[5] - p[4]} for p in sorted_pairs[:5]]
    bot3 = [{"team": p[0], "res_id": p[1], "qid": p[2], "qtype": p[3],
             "b_single": p[4], "b_dual": p[5], "delta": p[5] - p[4]} for p in sorted_pairs[-5:]]

    summary = {
        "n_teams": len(valid_teams),
        "n_pairs_total": n,
        "per_team": {t: {k: v for k, v in per_team[t].items() if k != "pairs" and k != "dual_per_question"}
                     for t in TEAMS},
        "headline": {
            "mean_team_delta_b": headline_mean,
            "ci95_team_clustered_bootstrap": [ci_lo, ci_hi],
            "n_bootstrap": N_BOOTSTRAP,
            "seed": SEED,
        },
        "paired_t": {
            "n": n,
            "mean_delta_b": mean_d,
            "t_stat": t_stat,
        },
        "sign_test": {
            "n_dual_better": n_pos,
            "n_single_better": n_neg,
            "n_tied": n_zero,
            "p_two_sided_normal_approx": p_sign,
        },
        "per_qtype": qtype_summary,
        "top_5_dual_helps": top3,
        "bottom_5_dual_hurts": bot3,
    }

    with open(RESULTS_DIR / "delta_b_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nWrote {RESULTS_DIR / 'delta_b_summary.json'}")
    print(f"Headline mean ΔB (5 teams): {headline_mean}  95% CI {ci_lo:.4f} .. {ci_hi:.4f}")
    print(f"Paired n={n} mean ΔB={mean_d:.4f} t={t_stat}")
    print(f"Sign test: dual_better={n_pos} single_better={n_neg} tied={n_zero} p={p_sign}")


if __name__ == "__main__":
    main()
