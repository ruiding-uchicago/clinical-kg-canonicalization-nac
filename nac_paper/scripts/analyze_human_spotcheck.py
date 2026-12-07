"""Analyze human spot-check grades vs LLM-judge ensemble.

Run AFTER the human grader exports human_grades.json from grade.html.

Inputs:
  --grades  path to human_grades.json (from the HTML "Export grades" button)
  --sample  path to sample.json (built by build_human_spotcheck.py)

Outputs to console + nac_paper/results/spotcheck/agreement.json:
  - Pair-wise Spearman ρ between human and each of {gpt, claude, gemini, grok, ensemble}
  - Pair-wise quadratic-weighted κ between human and each judge
  - ICC(3,k=2) human vs ensemble (human + 4-judge mean = 2 raters)
  - Per-dimension agreement
  - Per-condition agreement (does human-vs-LLM agreement vary by KG type?)
  - "Hard disagreements": items where |human_avg - llm_ensemble_avg| > 1.0
"""
import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

DIMS = ["correctness", "completeness", "faithfulness", "relevance"]
JUDGES = ["gpt", "claude", "gemini", "grok"]


def spearman(x, y):
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y))
    if len(x) < 3: return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def quadratic_kappa(x, y, levels=(1,2,3,4,5)):
    x = np.round(np.asarray(x, dtype=float)).astype(int)
    y = np.round(np.asarray(y, dtype=float)).astype(int)
    n = len(levels)
    O = np.zeros((n, n), dtype=int)
    idx = {v:i for i,v in enumerate(levels)}
    for a,b in zip(x,y):
        if a in idx and b in idx:
            O[idx[a], idx[b]] += 1
    if O.sum() == 0: return float("nan")
    rx = O.sum(1) / O.sum(); ry = O.sum(0) / O.sum()
    E = np.outer(rx, ry) * O.sum()
    W = np.zeros((n, n))
    for i in range(n):
        for j in range(n): W[i,j] = ((i-j)**2)/((n-1)**2)
    num = (W*O).sum(); den = (W*E).sum()
    return float(1 - num/den) if den else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grades", required=True, help="Path to human_grades.json")
    ap.add_argument("--sample", default="/home/ruiding/Hackathon2026/nac_paper/results/spotcheck/sample.json")
    args = ap.parse_args()

    grades = json.load(open(args.grades))
    sample = json.load(open(args.sample))

    # Index by seq
    grade_by_seq = {g["seq"]: g for g in grades}
    sample_by_seq = {s["seq"]: s for s in sample}

    # Build aligned vectors
    rows = []
    for seq in sorted(sample_by_seq):
        s = sample_by_seq[seq]
        g = grade_by_seq.get(seq)
        if not g or not all(g["scores"].get(d) for d in DIMS):
            print(f"  WARN: missing/incomplete grade for seq {seq}; skipping")
            continue
        h_dims = {d: float(g["scores"][d]) for d in DIMS}
        h_avg = sum(h_dims.values()) / 4.0
        llm = s["llm_ensemble"]
        per = s.get("llm_per_model", {})
        rows.append({
            "seq": seq,
            "condition": s["condition"],
            "res_id": s.get("res_id", ""),
            "qid": s.get("qid", ""),
            "qtype": s["qtype"],
            "h": h_dims, "h_avg": h_avg,
            "llm_ensemble": llm,
            "per_model": per,
        })
    n = len(rows)
    print(f"Aligned {n} graded questions\n")
    if n == 0:
        return

    # ── Per-question average: human vs LLM ensemble ──
    h_vec = [r["h_avg"] for r in rows]
    e_vec = [r["llm_ensemble"]["average"] for r in rows]
    rho = spearman(h_vec, e_vec)
    qk = quadratic_kappa(h_vec, e_vec)
    print(f"Human vs LLM-ensemble (per-question avg, n={n}):")
    print(f"  Spearman ρ:           {rho:.3f}")
    print(f"  Quadratic-weighted κ: {qk:.3f}")
    print(f"  Mean human:           {statistics.mean(h_vec):.3f}")
    print(f"  Mean ensemble:        {statistics.mean(e_vec):.3f}")
    print(f"  Mean abs diff:        {statistics.mean(abs(h-e) for h,e in zip(h_vec, e_vec)):.3f}")

    # ICC(3,k=2): human + ensemble
    matrix = np.array([[r["h_avg"], r["llm_ensemble"]["average"]] for r in rows])
    n_subj, k = matrix.shape
    grand = matrix.mean()
    MS_rows = k * np.var(matrix.mean(1), ddof=1)
    MS_err = np.sum((matrix - matrix.mean(1, keepdims=True) - matrix.mean(0, keepdims=True) + grand)**2) / ((n_subj-1)*(k-1))
    icc = (MS_rows - MS_err) / (MS_rows + (k-1) * MS_err / k * (k-1)) if MS_rows + (k-1) * MS_err else float("nan")
    print(f"  ICC(3,k=2):           {icc:.3f}")

    # ── Per-judge agreement ──
    print(f"\nHuman vs each individual LLM judge (per-question avg):")
    print(f"  {'judge':<10} {'Spearman':>10} {'κ':>8}  {'mean(LLM)':>10}")
    per_judge = {}
    for j in JUDGES:
        j_vec = [r["per_model"].get(j, {}).get("average") for r in rows]
        pairs = [(h,jv) for h,jv in zip(h_vec, j_vec) if jv is not None]
        if not pairs: continue
        h_, j_ = zip(*pairs)
        per_judge[j] = {
            "spearman": spearman(list(h_), list(j_)),
            "qkappa": quadratic_kappa(list(h_), list(j_)),
            "n": len(pairs),
            "mean_llm": statistics.mean(j_),
        }
        print(f"  {j:<10} {per_judge[j]['spearman']:>10.3f} {per_judge[j]['qkappa']:>8.3f} {per_judge[j]['mean_llm']:>10.3f}  (n={per_judge[j]['n']})")

    # ── Per-dimension agreement ──
    print(f"\nPer-dimension human vs ensemble Spearman ρ:")
    per_dim = {}
    for d in DIMS:
        h_d = [r["h"][d] for r in rows]
        e_d = [r["llm_ensemble"][d] for r in rows]
        per_dim[d] = {"spearman": spearman(h_d, e_d), "qkappa": quadratic_kappa(h_d, e_d)}
        print(f"  {d:<14} ρ={per_dim[d]['spearman']:>6.3f}  κ={per_dim[d]['qkappa']:>6.3f}")

    # ── Per-condition agreement (does human agree more on some conditions?) ──
    print(f"\nPer-condition human vs ensemble (avg score):")
    per_cond = {}
    by_cond = defaultdict(list)
    for r in rows: by_cond[r["condition"]].append(r)
    for cond, rs in by_cond.items():
        h_ = [x["h_avg"] for x in rs]
        e_ = [x["llm_ensemble"]["average"] for x in rs]
        per_cond[cond] = {
            "n": len(rs), "spearman": spearman(h_, e_),
            "mean_h": statistics.mean(h_), "mean_e": statistics.mean(e_),
        }
        print(f"  {cond:<16} n={len(rs):>3}  ρ={per_cond[cond]['spearman']:>6.3f}  "
              f"mean_h={per_cond[cond]['mean_h']:.2f}  mean_LLM={per_cond[cond]['mean_e']:.2f}  "
              f"Δ={per_cond[cond]['mean_h']-per_cond[cond]['mean_e']:+.2f}")

    # ── Hard disagreements ──
    print(f"\nHard disagreements (|human_avg - LLM_avg| > 1.0):")
    hard = [r for r in rows if abs(r["h_avg"] - r["llm_ensemble"]["average"]) > 1.0]
    print(f"  count: {len(hard)} / {n}  ({len(hard)/n*100:.1f}%)")
    for r in hard[:10]:
        print(f"  seq {r['seq']} ({r['condition']} {r['res_id']} {r['qid']}): "
              f"human {r['h_avg']:.2f} vs LLM {r['llm_ensemble']['average']:.2f}  "
              f"Δ={r['h_avg']-r['llm_ensemble']['average']:+.2f}")

    # Persist
    archive = {
        "n_graded": n,
        "human_vs_ensemble": {
            "spearman": rho, "qkappa": qk, "icc_3k2": icc,
            "mean_human": statistics.mean(h_vec),
            "mean_ensemble": statistics.mean(e_vec),
            "mean_abs_diff": statistics.mean(abs(h-e) for h,e in zip(h_vec, e_vec)),
        },
        "per_judge": per_judge,
        "per_dim": per_dim,
        "per_condition": per_cond,
        "hard_disagreements": [{"seq": r["seq"], "condition": r["condition"],
                                "res_id": r["res_id"], "qid": r["qid"],
                                "h_avg": r["h_avg"], "llm_avg": r["llm_ensemble"]["average"]}
                               for r in hard],
    }
    out = Path("/home/ruiding/Hackathon2026/nac_paper/results/spotcheck/agreement.json")
    out.write_text(json.dumps(archive, indent=2))
    print(f"\nSaved {out}")
    print("\n→ Headline numbers for the paper:")
    print(f"   Human vs 4-LLM ensemble (n={n}): Spearman ρ = {rho:.3f}, ICC(3,k=2) = {icc:.3f}")


if __name__ == "__main__":
    main()
