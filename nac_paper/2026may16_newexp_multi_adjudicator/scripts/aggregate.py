"""Aggregate human + 3 LLM labels into a 4x16 matrix, compute pairwise Cohen's
kappa, Fleiss' kappa over 4 raters, and a per-case disagreement breakdown.

Writes results/kappa_results.json and prints a readable summary.
"""

from __future__ import annotations

import json
from collections import Counter
from itertools import combinations
from pathlib import Path

from sklearn.metrics import cohen_kappa_score
from statsmodels.stats.inter_rater import fleiss_kappa, aggregate_raters

ROOT = Path("/home/ruiding/Hackathon2026/nac_paper/2026may16_newexp_multi_adjudicator")
DATA = ROOT / "data"
RES = ROOT / "results"

RATER_ORDER = ["human", "gpt5", "claude", "gemini"]
LABEL_DOMAIN = ["A", "B", "C", "D"]


def load_matrix():
    cases_doc = json.loads((DATA / "cases.json").read_text())
    cases = cases_doc["cases"]
    case_ids = [c["case_id"] for c in cases]

    human = {c["case_id"]: c["human_label"] for c in cases}
    gpt5 = {
        r["case_id"]: r["label"]
        for r in json.loads((RES / "gpt5_labels.json").read_text())
    }
    claude = {
        r["case_id"]: r["label"]
        for r in json.loads((RES / "claude_labels.json").read_text())
    }
    gemini = {
        r["case_id"]: r["label"]
        for r in json.loads((RES / "gemini_labels.json").read_text())
    }

    matrix = []
    for cid in case_ids:
        row = {
            "case_id": cid,
            "human": human[cid],
            "gpt5": gpt5[cid],
            "claude": claude[cid],
            "gemini": gemini[cid],
        }
        matrix.append(row)
    return cases, matrix


def disagreement_pattern(labels: list[str]) -> str:
    cnt = Counter(labels)
    counts = sorted(cnt.values(), reverse=True)
    if counts == [4]:
        return "unanimous"
    if counts == [3, 1]:
        return "3-1"
    if counts == [2, 2]:
        return "2-2"
    if counts == [2, 1, 1]:
        return "2-1-1"
    if counts == [1, 1, 1, 1]:
        return "all-different"
    return "other"


def main() -> None:
    cases, matrix = load_matrix()

    # Pairwise Cohen's κ on the 4-class label domain.
    pairwise = {}
    for a, b in combinations(RATER_ORDER, 2):
        ya = [row[a] for row in matrix]
        yb = [row[b] for row in matrix]
        k = cohen_kappa_score(ya, yb, labels=LABEL_DOMAIN)
        pairwise[f"{a}__{b}"] = round(float(k), 4)

    # Fleiss' κ across 4 raters.
    # Build n_subjects x n_categories table (raters per subject in each category).
    table = []
    for row in matrix:
        counts = Counter([row[r] for r in RATER_ORDER])
        table.append([counts.get(lbl, 0) for lbl in LABEL_DOMAIN])
    fleiss = float(fleiss_kappa(table, method="fleiss"))

    # Per-case disagreement breakdown.
    per_case = []
    pattern_counts = Counter()
    for row in matrix:
        labels = [row[r] for r in RATER_ORDER]
        pattern = disagreement_pattern(labels)
        pattern_counts[pattern] += 1
        per_case.append(
            {
                "case_id": row["case_id"],
                "labels": {r: row[r] for r in RATER_ORDER},
                "pattern": pattern,
            }
        )

    # Stratified κ: Group A (tau_0.85_full) vs Group B (tau_0.70_sample).
    case_group = {c["case_id"]: c["group"] for c in cases}
    strat = {}
    for grp in ("tau_0.85_full", "tau_0.70_sample"):
        rows = [row for row in matrix if case_group[row["case_id"]] == grp]
        if not rows:
            continue
        s_pair = {}
        for a, b in combinations(RATER_ORDER, 2):
            ya = [r[a] for r in rows]
            yb = [r[b] for r in rows]
            try:
                k = cohen_kappa_score(ya, yb, labels=LABEL_DOMAIN)
            except Exception:
                k = float("nan")
            s_pair[f"{a}__{b}"] = round(float(k), 4)
        s_table = []
        for r in rows:
            cnt = Counter([r[x] for x in RATER_ORDER])
            s_table.append([cnt.get(lbl, 0) for lbl in LABEL_DOMAIN])
        try:
            s_fleiss = float(fleiss_kappa(s_table, method="fleiss"))
        except Exception:
            s_fleiss = float("nan")
        strat[grp] = {
            "n": len(rows),
            "pairwise_cohen_kappa": s_pair,
            "fleiss_kappa": round(s_fleiss, 4),
        }

    # Per-rater label distribution.
    rater_dist = {}
    for r in RATER_ORDER:
        rater_dist[r] = dict(Counter(row[r] for row in matrix))

    # Per-rater agreement with human (simple accuracy).
    agree_w_human = {}
    for r in RATER_ORDER:
        if r == "human":
            continue
        n_agree = sum(1 for row in matrix if row[r] == row["human"])
        agree_w_human[r] = {"n_agree": n_agree, "n_total": len(matrix), "rate": round(n_agree / len(matrix), 4)}

    out = {
        "n_cases": len(matrix),
        "raters": RATER_ORDER,
        "label_domain": LABEL_DOMAIN,
        "label_matrix": matrix,
        "rater_label_distribution": rater_dist,
        "pairwise_cohen_kappa": pairwise,
        "fleiss_kappa_4_raters": round(fleiss, 4),
        "agreement_with_human": agree_w_human,
        "per_case_disagreement": per_case,
        "pattern_counts": dict(pattern_counts),
        "stratified_by_group": strat,
    }
    (RES / "kappa_results.json").write_text(json.dumps(out, indent=2))

    # --- printable summary ---
    print("=" * 72)
    print("Multi-adjudicator NAC polarity-flip validation: kappa results")
    print("=" * 72)
    print(f"N cases: {len(matrix)}   raters: {RATER_ORDER}")
    print()
    print("Rater label distribution:")
    for r in RATER_ORDER:
        print(f"  {r:<8}: {rater_dist[r]}")
    print()
    print("Pairwise Cohen's kappa (4-class A/B/C/D):")
    for k, v in pairwise.items():
        print(f"  {k:<25}: {v:+.4f}")
    print()
    print(f"Fleiss' kappa (4 raters):   {round(fleiss, 4):+.4f}")
    print()
    print("Per-rater agreement with human (simple accuracy):")
    for r, info in agree_w_human.items():
        print(f"  {r:<8}: {info['n_agree']}/{info['n_total']} = {info['rate']:.3f}")
    print()
    print("Disagreement pattern counts:")
    for p, c in pattern_counts.most_common():
        print(f"  {p:<14}: {c}")
    print()
    print("Per-case detail:")
    for entry in per_case:
        lbls = entry["labels"]
        print(
            f"  {entry['case_id']:>4}  "
            f"human={lbls['human']}  gpt5={lbls['gpt5']}  "
            f"claude={lbls['claude']}  gemini={lbls['gemini']}  [{entry['pattern']}]"
        )
    print()
    print("Stratified kappa by group:")
    for grp, info in strat.items():
        print(f"  group={grp}  n={info['n']}  fleiss={info['fleiss_kappa']:+.4f}")
        for k, v in info["pairwise_cohen_kappa"].items():
            print(f"    {k:<25}: {v:+.4f}")


if __name__ == "__main__":
    main()
