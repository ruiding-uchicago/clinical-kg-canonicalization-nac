"""Inter-judge agreement on the 4-LLM ensemble.

Reviewer concern: the entire B score is computed from 4 LLM judges (gpt-5.2,
claude-sonnet-4-5, gemini-3-flash-preview, grok-4-1-fast-reasoning) on
questions also written by the authors. Without a human anchor, the next-best
evidence is whether the 4 judges agree with each other. High agreement → the
ensemble mean is a reliable signal. Low agreement → individual judges are noisy
and the ensemble is averaging out disagreement, which doesn't make B more
correct, just smoother.

Method (per scoring run / condition):
- For each (res_id, qid), pull each judge's per-dim scores from
  RES*_qX_<judge>_trial1_result.json.
- Pair-wise per-dim Spearman ρ between judges across all questions.
- Pair-wise Cohen's quadratic-weighted κ between judges (treating 1-5 as
  ordinal categories, quadratic disagreement weight).
- ICC (intraclass correlation coefficient, two-way mixed, average) for the
  4-judge agreement on the per-question average score.

We run this on the full hackathon final eval (6 teams × 140 questions =
840 question-judge-trials per judge) — the original B numbers reported in
the paper.
"""
import glob
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

JUDGES = ["gpt", "claude", "gemini", "grok"]
DIMS = ["correctness", "completeness", "faithfulness", "relevance"]

# Use the original-team final eval — these are the numbers cited in the abstract
EVAL_DIRS = [
    "/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/eval_runs/team1/judge_scores",
    "/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/eval_runs/team2/judge_scores",
    "/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/eval_runs/team3/judge_scores",
    "/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/eval_runs/team4/judge_scores",
    "/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/eval_runs/team5_v3/judge_scores",
    "/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/eval_runs/team6/judge_scores",
]


def load_per_judge_scores(judge_dirs):
    """Returns dict: judge -> dim -> list[float]; aligned across judges by (team_idx, res_id, qid)."""
    # Collect raw per (team, qid, judge): scores
    aligned_keys = []   # list of (team_idx, res_id, qid)
    by_judge_dim = {j: {d: [] for d in DIMS} for j in JUDGES}
    by_judge_avg = {j: [] for j in JUDGES}

    for team_idx, jdir in enumerate(judge_dirs):
        # Find all ensemble files (= one row per (res_id, qid))
        ens_files = sorted(glob.glob(f"{jdir}/*_ensemble_*.json"))
        for ef in ens_files:
            d = json.load(open(ef))
            res_id = d.get("res_id") or re.search(r"(RES\d+)", Path(ef).name).group(1)
            qid = d.get("qid") or Path(ef).name.split("_")[1]
            # For this question, all 4 judges' trial1 results must exist
            judge_records = {}
            ok = True
            for j in JUDGES:
                # Trial files use the qid case as written in filename (we've seen Q1/q1 mix)
                # Try both cases via glob.
                cand = glob.glob(f"{jdir}/{res_id}_{qid}_{j}_trial1_result.json") \
                     + glob.glob(f"{jdir}/{res_id}_{qid.lower()}_{j}_trial1_result.json") \
                     + glob.glob(f"{jdir}/{res_id}_{qid.upper()}_{j}_trial1_result.json")
                if not cand:
                    ok = False
                    break
                jd = json.load(open(cand[0]))
                if not jd.get("scores"):
                    ok = False
                    break
                judge_records[j] = jd
            if not ok:
                continue
            aligned_keys.append((team_idx, res_id, qid))
            for j in JUDGES:
                jd = judge_records[j]
                for dim in DIMS:
                    by_judge_dim[j][dim].append(float(jd["scores"][dim]))
                by_judge_avg[j].append(float(jd["average_score"]))

    return aligned_keys, by_judge_dim, by_judge_avg


def spearman(x, y):
    """Spearman rank correlation."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    rx = np.argsort(np.argsort(x))
    ry = np.argsort(np.argsort(y))
    n = len(x)
    if n < 3:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def quadratic_kappa(x, y, levels=(1, 2, 3, 4, 5)):
    """Cohen's quadratic-weighted kappa, robust to scale (treat values as integers)."""
    x = np.round(np.asarray(x, dtype=float)).astype(int)
    y = np.round(np.asarray(y, dtype=float)).astype(int)
    n_levels = len(levels)
    O = np.zeros((n_levels, n_levels), dtype=int)
    lvl_to_i = {v: i for i, v in enumerate(levels)}
    for a, b in zip(x, y):
        if a not in lvl_to_i or b not in lvl_to_i:
            continue
        O[lvl_to_i[a], lvl_to_i[b]] += 1
    if O.sum() == 0:
        return float("nan")
    # Marginals
    rx = O.sum(axis=1) / O.sum()
    ry = O.sum(axis=0) / O.sum()
    E = np.outer(rx, ry) * O.sum()
    # Quadratic weights: w[i,j] = (i-j)^2 / (n_levels-1)^2
    W = np.zeros((n_levels, n_levels))
    for i in range(n_levels):
        for j in range(n_levels):
            W[i, j] = ((i - j) ** 2) / ((n_levels - 1) ** 2)
    num = (W * O).sum()
    den = (W * E).sum()
    if den == 0:
        return float("nan")
    return float(1 - num / den)


def icc_two_way_mixed_average(matrix):
    """ICC(3,k) — two-way mixed effects, average measures, absolute agreement.
    matrix shape: (n_subjects, k_raters). Returns float ∈ (-1, 1)."""
    matrix = np.asarray(matrix, dtype=float)
    n, k = matrix.shape
    grand = matrix.mean()
    MS_rows = k * np.var(matrix.mean(axis=1), ddof=1)
    MS_cols = n * np.var(matrix.mean(axis=0), ddof=1)
    MS_err = np.sum((matrix - matrix.mean(axis=1, keepdims=True) - matrix.mean(axis=0, keepdims=True) + grand) ** 2) / ((n - 1) * (k - 1))
    if MS_rows + (k - 1) * MS_err == 0:
        return float("nan")
    return float((MS_rows - MS_err) / (MS_rows + (k - 1) * MS_err / k * (k - 1) + (k * (MS_cols - MS_err) / n)))


def main():
    print("Loading judge scores …")
    keys, by_dim, by_avg = load_per_judge_scores(EVAL_DIRS)
    n = len(keys)
    print(f"Aligned questions across all 4 judges: {n}\n")

    # Pair-wise Spearman + κ on per-dim and on average
    print("Pair-wise agreement (4 judges, n =", n, "questions):")
    print(f"  per-question average score:")
    print(f"  {'pair':<18} {'Spearman ρ':>10}  {'qw-κ':>8}")
    for i, j1 in enumerate(JUDGES):
        for j2 in JUDGES[i + 1 :]:
            rho = spearman(by_avg[j1], by_avg[j2])
            qk = quadratic_kappa(by_avg[j1], by_avg[j2])
            print(f"  {j1+'-'+j2:<18} {rho:>10.3f}  {qk:>8.3f}")

    print()
    print("  per-dimension Spearman ρ (averaged across pairs, then per-dim):")
    print(f"  {'dim':<14} {'mean ρ':>8}  {'mean κ':>8}")
    for dim in DIMS:
        rhos = []
        kappas = []
        for i, j1 in enumerate(JUDGES):
            for j2 in JUDGES[i + 1 :]:
                rhos.append(spearman(by_dim[j1][dim], by_dim[j2][dim]))
                kappas.append(quadratic_kappa(by_dim[j1][dim], by_dim[j2][dim]))
        print(f"  {dim:<14} {sum(rhos)/len(rhos):>8.3f}  {sum(kappas)/len(kappas):>8.3f}")

    # ICC(3,k) on per-question average
    matrix = np.array([by_avg[j] for j in JUDGES]).T   # (n, k=4)
    icc = icc_two_way_mixed_average(matrix)
    print()
    print(f"ICC(3,k=4) on per-question average:        {icc:.3f}")

    # Distribution of variance across judges for the same question
    per_q_std = matrix.std(axis=1, ddof=1)
    print()
    print("Per-question std across the 4 judges (avg score):")
    print(f"  mean: {per_q_std.mean():.3f}   median: {statistics.median(per_q_std):.3f}   max: {per_q_std.max():.3f}   p95: {np.quantile(per_q_std, 0.95):.3f}")

    # How often do all 4 judges agree on the rounded ordinal score?
    rounded = np.round(matrix).astype(int)
    all_agree = sum(len(set(row)) == 1 for row in rounded)
    three_agree = sum(len(set(row)) <= 2 for row in rounded)
    print()
    print(f"All 4 judges round to same integer score: {all_agree}/{n}  ({all_agree/n*100:.1f}%)")
    print(f"At least 3 of 4 round to same integer:    {three_agree}/{n}  ({three_agree/n*100:.1f}%)")

    out = {
        "n_questions_aligned": n,
        "per_avg_pair_spearman": {f"{j1}-{j2}": spearman(by_avg[j1], by_avg[j2])
                                   for i, j1 in enumerate(JUDGES) for j2 in JUDGES[i+1:]},
        "per_avg_pair_qkappa": {f"{j1}-{j2}": quadratic_kappa(by_avg[j1], by_avg[j2])
                                 for i, j1 in enumerate(JUDGES) for j2 in JUDGES[i+1:]},
        "per_dim_mean_spearman": {dim: float(np.mean([
            spearman(by_dim[j1][dim], by_dim[j2][dim])
            for i, j1 in enumerate(JUDGES) for j2 in JUDGES[i+1:]
        ])) for dim in DIMS},
        "per_dim_mean_qkappa": {dim: float(np.mean([
            quadratic_kappa(by_dim[j1][dim], by_dim[j2][dim])
            for i, j1 in enumerate(JUDGES) for j2 in JUDGES[i+1:]
        ])) for dim in DIMS},
        "icc_3k": icc,
        "per_question_std": {
            "mean": float(per_q_std.mean()),
            "median": float(statistics.median(per_q_std)),
            "max": float(per_q_std.max()),
            "p95": float(np.quantile(per_q_std, 0.95)),
        },
        "frac_all4_agree_rounded": all_agree / n,
        "frac_3of4_agree_rounded": three_agree / n,
    }
    Path("/home/ruiding/Hackathon2026/nac_paper/results/judge_agreement.json").write_text(
        json.dumps(out, indent=2)
    )
    print("\nSaved /home/ruiding/Hackathon2026/nac_paper/results/judge_agreement.json")


if __name__ == "__main__":
    main()
