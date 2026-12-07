"""B.3 — Per-question-type human↔ensemble agreement.

Where does the LLM-judge ensemble agree most/least with humans? This breaks
down §7p by qtype to identify which question types most need human anchoring.
"""
import json
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

DIMS = ["correctness", "completeness", "faithfulness", "relevance"]


def spearman(x, y):
    if len(x) < 3: return float("nan")
    rx = np.argsort(np.argsort(np.asarray(x, float)))
    ry = np.argsort(np.argsort(np.asarray(y, float)))
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    grades = json.load(open("/home/ruiding/Hackathon2026/nac_paper/results/spotcheck/human_grades.json"))
    sample = json.load(open("/home/ruiding/Hackathon2026/nac_paper/results/spotcheck/sample.json"))
    sample_by_seq = {s["seq"]: s for s in sample}

    # Build per-qtype list of (h_avg, llm_ens_avg)
    by_qtype = defaultdict(list)
    for g in grades:
        seq = g["seq"]; s = sample_by_seq[seq]
        h = g["scores"]
        h_avg = (h["correctness"] + h["completeness"] + h["faithfulness"] + h["relevance"]) / 4.0
        llm = s["llm_ensemble"]["average"]
        by_qtype[s["qtype"]].append((h_avg, llm, s["condition"]))

    print(f"{'qtype':<26} {'n':>3} {'mean_h':>7} {'mean_LLM':>9} {'Δ':>6} {'ρ':>6} {'|Δ|>1':>7}")
    print("-" * 70)
    out = {}
    for qtype, entries in sorted(by_qtype.items()):
        n = len(entries)
        h_v, l_v, _ = zip(*entries)
        mean_h = statistics.mean(h_v)
        mean_l = statistics.mean(l_v)
        rho = spearman(list(h_v), list(l_v))
        hard = sum(1 for h, l, _ in entries if abs(h - l) > 1.0)
        print(f"{qtype:<26} {n:>3} {mean_h:>7.3f} {mean_l:>9.3f} {mean_h - mean_l:>+6.2f} {rho:>6.3f} {hard:>5}/{n}")
        out[qtype] = {
            "n": n, "mean_human": mean_h, "mean_llm": mean_l,
            "delta": mean_h - mean_l, "spearman": rho, "hard_disagreements": hard,
        }

    Path("/home/ruiding/Hackathon2026/nac_paper/results/spotcheck/qtype_agreement.json").write_text(
        json.dumps(out, indent=2)
    )
    print("\nSaved nac_paper/results/spotcheck/qtype_agreement.json")


if __name__ == "__main__":
    main()
