#!/usr/bin/env python3
"""
Paired analysis of per-question B (= mean of 4-judge ensemble average_score)
across 3 conditions: original, canon085, nac085pol.

Compute:
  - Per-question paired ΔB = B_target - B_baseline for contrasts:
      canon085 - original
      nac085pol - original
      nac085pol - canon085
  - Aggregate (mean ΔB, paired-bootstrap 95% CI, paired t-test p)
  - Per-qtype breakdown

Output:
  results/step6_paired/per_question_B.json
  results/step6_paired/aggregate.json
  results/step6_paired/per_qtype.json
"""
from __future__ import annotations
import json
import math
import random
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent.parent
TRANSCRIPT_DIR = ROOT / "data" / "aci_transcripts"
JUDGE_DIR = ROOT / "results" / "judge_scores"
OUT_DIR = ROOT / "results" / "step6_paired"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CONDITIONS = ["original", "canon085", "nac085pol"]
JUDGES = ["gpt", "claude", "gemini", "grok"]


def get_avg_score_for_question(cond: str, aci_id: str, qid: str) -> float:
    """Mean of the 4 judges' average_score values, on the 1-5 scale."""
    scores = []
    for j in JUDGES:
        fp = JUDGE_DIR / cond / aci_id / f"{aci_id}_{qid}_{j}.json"
        if not fp.exists():
            continue
        d = json.loads(fp.read_text())
        if "average_score" in d:
            scores.append(float(d["average_score"]))
        elif "scores" in d:
            sc = d["scores"]
            scores.append(sum(sc[k] for k in ["correctness","completeness","faithfulness","relevance"]) / 4)
    return sum(scores) / len(scores) if scores else float("nan")


def main():
    # Build per-question B for each condition
    rows = []  # (aci_id, qid, qtype, B_orig, B_canon, B_nac)
    for tdir in sorted(TRANSCRIPT_DIR.iterdir()):
        if not tdir.is_dir() or not tdir.name.startswith("ACI"):
            continue
        aci_id = tdir.name
        gp = tdir / f"{aci_id}_answers.json"
        if not gp.exists():
            continue
        gold = json.loads(gp.read_text())
        for q in gold:
            qid = q["id"]
            B = {c: get_avg_score_for_question(c, aci_id, qid) for c in CONDITIONS}
            if any(math.isnan(v) for v in B.values()):
                continue
            rows.append({
                "aci_id": aci_id, "qid": qid, "type": q["type"],
                "B_orig": B["original"], "B_canon": B["canon085"], "B_nac": B["nac085pol"],
                "delta_canon_minus_orig": B["canon085"] - B["original"],
                "delta_nac_minus_orig": B["nac085pol"] - B["original"],
                "delta_nac_minus_canon": B["nac085pol"] - B["canon085"],
            })

    (OUT_DIR / "per_question_B.json").write_text(json.dumps(rows, indent=2))
    print(f"Wrote {len(rows)} per-question rows.")

    # Aggregate
    def boot_ci(values, n=10000, alpha=0.05, seed=42):
        if not values: return (float("nan"), float("nan"))
        rng = random.Random(seed)
        means = []
        for _ in range(n):
            sample = [rng.choice(values) for _ in values]
            means.append(sum(sample) / len(sample))
        means.sort()
        lo = means[int((alpha/2) * n)]
        hi = means[int((1 - alpha/2) * n) - 1]
        return (lo, hi)

    def paired_t_p(values):
        # one-sample t-test against 0
        n = len(values)
        if n < 2: return float("nan")
        m = sum(values) / n
        s = (sum((v - m) ** 2 for v in values) / (n - 1)) ** 0.5
        if s == 0: return 1.0
        t = m / (s / (n ** 0.5))
        # rough two-sided p via normal approx (n is large enough here)
        from math import erf, sqrt
        # cdf of |Z|
        z = abs(t)
        p = 2 * (1 - 0.5 * (1 + erf(z / sqrt(2))))
        return p

    agg = {}
    for contrast, key in [
        ("canon085_minus_original", "delta_canon_minus_orig"),
        ("nac085pol_minus_original", "delta_nac_minus_orig"),
        ("nac085pol_minus_canon085", "delta_nac_minus_canon"),
    ]:
        vals = [r[key] for r in rows]
        mean = sum(vals) / len(vals)
        median = sorted(vals)[len(vals) // 2]
        lo, hi = boot_ci(vals)
        p = paired_t_p(vals)
        agg[contrast] = {
            "n": len(vals),
            "mean": round(mean, 4),
            "median": round(median, 4),
            "boot95_lo": round(lo, 4),
            "boot95_hi": round(hi, 4),
            "p_two_sided_t": round(p, 4),
            "n_positive": sum(1 for v in vals if v > 0),
            "n_negative": sum(1 for v in vals if v < 0),
            "n_zero": sum(1 for v in vals if v == 0),
        }
    agg["B_means_per_condition"] = {
        c: round(sum(r[k] for r in rows) / len(rows), 4)
        for c, k in zip(CONDITIONS, ["B_orig", "B_canon", "B_nac"])
    }
    (OUT_DIR / "aggregate.json").write_text(json.dumps(agg, indent=2))
    print("\n=== Aggregate (B scale 1-5) ===")
    for k, v in agg.items():
        print(f"  {k}: {v}")

    # Per-qtype
    by_type = defaultdict(list)
    for r in rows:
        by_type[r["type"]].append(r)
    per_qtype = {}
    for t, rs in by_type.items():
        per_qtype[t] = {
            "n": len(rs),
            "mean_B_orig": round(sum(r["B_orig"] for r in rs) / len(rs), 4),
            "mean_B_canon": round(sum(r["B_canon"] for r in rs) / len(rs), 4),
            "mean_B_nac": round(sum(r["B_nac"] for r in rs) / len(rs), 4),
            "mean_delta_canon_minus_orig": round(sum(r["delta_canon_minus_orig"] for r in rs) / len(rs), 4),
            "mean_delta_nac_minus_orig": round(sum(r["delta_nac_minus_orig"] for r in rs) / len(rs), 4),
            "mean_delta_nac_minus_canon": round(sum(r["delta_nac_minus_canon"] for r in rs) / len(rs), 4),
        }
    (OUT_DIR / "per_qtype.json").write_text(json.dumps(per_qtype, indent=2))
    print("\n=== Per-qtype mean B ===")
    for t, v in per_qtype.items():
        print(f"  {t:25} n={v['n']:3}  orig={v['mean_B_orig']:.3f}  canon={v['mean_B_canon']:.3f}  nac={v['mean_B_nac']:.3f}  Δcanon={v['mean_delta_canon_minus_orig']:+.4f}  Δnac={v['mean_delta_nac_minus_orig']:+.4f}")


if __name__ == "__main__":
    main()
