"""Patient-stratified leave-4-out CV — robustness check on A↔B decoupling.

Reviewer concern: with n=20 patients, "medspaCy beats LCGT on B with non-overlapping CIs"
is one observation. Could be a single-fold artifact. Show that A↔B decoupling holds
across patient subsets.

Method: 5 folds, each leaves out 4 patients (16 train / 4 test... but here we just need
folds for resampling B, not for training anything). For each fold, compute per-condition
mean B from the 16 retained patients × 7 questions = 112 scores. Then compute Kendall's
τ between A-ranking and B-ranking across the 8 conditions. Report mean ± SD of τ across
the 5 folds. A consistently low / negative τ → decoupling is robust, not a one-off.

Output:
  nac_paper/results/stratified_cv_decoupling.json
  Console: per-fold table + summary statistics
"""
import glob
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

# 8 conditions for which we have A and B
# A from existing score_A.json files; B from existing judge_scores ensembles
CONDITIONS = [
    # (label, A_path, B_judge_dir)
    ("team1",     "/tmp/phase1_scores/team1.json",
                  "/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/eval_runs/team1/judge_scores"),
    ("team2",     "/tmp/phase1_scores/team2.json",
                  "/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/eval_runs/team2/judge_scores"),
    ("team3",     "/tmp/phase1_scores/team3.json",
                  "/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/eval_runs/team3/judge_scores"),
    ("team4",     "/tmp/phase1_scores/team4.json",
                  "/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/eval_runs/team4/judge_scores"),
    ("team5",     "/tmp/phase1_scores/team5_v3_complete.json",
                  "/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/eval_runs/team5_v3/judge_scores"),
    ("team6",     "/tmp/phase1_scores/team6_canon.json",
                  "/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/eval_runs/team6/judge_scores"),
    ("LCGT",      "/home/ruiding/Hackathon2026/nac_paper/results/baselines/lcgt/score_A.json",
                  "/home/ruiding/Hackathon2026/nac_paper/results/baselines/lcgt/eval/judge_scores"),
    ("medspaCy",  "/home/ruiding/Hackathon2026/nac_paper/results/baselines/medspacy/score_A.json",
                  "/home/ruiding/Hackathon2026/nac_paper/results/baselines/medspacy/eval/judge_scores"),
]


def load_a_score(path: str) -> tuple[float, float]:
    """Returns (composite, entity_f1)."""
    d = json.load(open(path))
    return d["composite_score"], d.get("node_overlap", {}).get("f1", 0.0)


def load_b_by_patient(judge_dir: str) -> dict[str, list[float]]:
    """Returns {res_id: [7 ensemble averages]}."""
    files = glob.glob(f"{judge_dir}/*_ensemble_*.json")
    by_pt = defaultdict(list)
    for f in files:
        d = json.load(open(f))
        pid = d.get("res_id") or re.search(r"(RES\d+)", Path(f).name).group(1)
        by_pt[pid].append(d["ensemble"]["average"])
    return dict(by_pt)


def kendalls_tau(x: list[float], y: list[float]) -> float:
    """Kendall's τ-b (handles ties). Returns float in [-1, 1]."""
    n = len(x)
    if n < 2:
        return 0.0
    concordant = discordant = ties_x = ties_y = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            if dx == 0 and dy == 0:
                ties_x += 1
                ties_y += 1
            elif dx == 0:
                ties_x += 1
            elif dy == 0:
                ties_y += 1
            elif (dx > 0) == (dy > 0):
                concordant += 1
            else:
                discordant += 1
    n_pairs = n * (n - 1) // 2
    denom = ((n_pairs - ties_x) * (n_pairs - ties_y)) ** 0.5
    if denom == 0:
        return 0.0
    return (concordant - discordant) / denom


def main():
    # Step 1: load all A and per-patient B
    a_comp = {}
    a_f1 = {}
    b_by_pt = {}
    for label, a_path, b_dir in CONDITIONS:
        c, f = load_a_score(a_path)
        a_comp[label] = c
        a_f1[label] = f
        b_by_pt[label] = load_b_by_patient(b_dir)

    # Determine common patient set across all conditions
    common_pts = sorted(set.intersection(*(set(d.keys()) for d in b_by_pt.values())))
    print(f"Common patients across all 8 conditions: {len(common_pts)}")
    if len(common_pts) < 20:
        print(f"  (some conditions have fewer; common = {common_pts[:5]} …)")

    # Step 2: define 5 folds (each holds out 4 patients)
    pts = common_pts[:20]   # use first 20 in canonical order
    fold_size = 4
    folds = [pts[i:i + fold_size] for i in range(0, len(pts), fold_size)]
    assert len(folds) == 5, f"got {len(folds)} folds"
    print(f"Folds: {[(i, f) for i, f in enumerate(folds)]}\n")

    # Step 3: for each fold, mean B over the held-IN 16 patients
    labels = [c[0] for c in CONDITIONS]
    print(f"Per-condition mean B per fold (held-in 16 patients):")
    print(f"{'condition':<12}", end=""); [print(f"{f'fold{i}':>7}", end="") for i in range(5)]
    print(f"{'A_comp':>8}{'A_f1':>8}")

    fold_b = {label: [] for label in labels}
    for label in labels:
        for fold_idx, holdout in enumerate(folds):
            held_in = [p for p in pts if p not in holdout]
            scores = []
            for p in held_in:
                scores.extend(b_by_pt[label].get(p, []))
            fold_b[label].append(statistics.mean(scores) if scores else float("nan"))
        print(f"{label:<12}", end="")
        for v in fold_b[label]:
            print(f"{v:>7.3f}", end="")
        print(f"{a_comp[label]:>8.3f}{a_f1[label]:>8.3f}")

    # Step 4: Kendall's τ per fold between A-ranking and B-ranking
    print("\nKendall's τ between A-ranking and B-ranking per fold:")
    print(f"  fold   τ(A_comp, B)   τ(A_f1, B)")
    taus_comp, taus_f1 = [], []
    for fold_idx in range(5):
        b_vec = [fold_b[label][fold_idx] for label in labels]
        a_comp_vec = [a_comp[label] for label in labels]
        a_f1_vec = [a_f1[label] for label in labels]
        t_c = kendalls_tau(a_comp_vec, b_vec)
        t_f = kendalls_tau(a_f1_vec, b_vec)
        taus_comp.append(t_c)
        taus_f1.append(t_f)
        print(f"  {fold_idx}      {t_c:>7.3f}        {t_f:>7.3f}")
    print(f"  mean   {statistics.mean(taus_comp):>7.3f}        {statistics.mean(taus_f1):>7.3f}")
    print(f"  std    {statistics.stdev(taus_comp):>7.3f}        {statistics.stdev(taus_f1):>7.3f}")

    # Step 5: pairwise CI overlap stability — does medspaCy > LCGT hold per fold?
    print("\nPer-fold sanity: does medspaCy mean B exceed LCGT mean B?")
    for fold_idx in range(5):
        m = fold_b["medspaCy"][fold_idx]
        l = fold_b["LCGT"][fold_idx]
        print(f"  fold {fold_idx}: medspaCy={m:.3f}  LCGT={l:.3f}  Δ={m - l:+.3f}  medspaCy>LCGT: {m > l}")

    print("\nPer-fold: does medspaCy beat each hackathon team on B?")
    print(f"  {'fold':<6}", end="")
    for t in ["team1","team2","team3","team4","team5","team6"]:
        print(f"{f'vs {t}':>8}", end="")
    print()
    for fold_idx in range(5):
        m = fold_b["medspaCy"][fold_idx]
        print(f"  {fold_idx:<6}", end="")
        for t in ["team1","team2","team3","team4","team5","team6"]:
            d = m - fold_b[t][fold_idx]
            print(f"{d:>+8.3f}", end="")
        print()

    # Persist
    archive = {
        "n_folds": 5, "fold_size": 4, "patients": pts,
        "folds": folds,
        "a_comp": a_comp, "a_f1": a_f1,
        "fold_b_means": fold_b,
        "kendalls_tau_per_fold_comp": taus_comp,
        "kendalls_tau_per_fold_f1": taus_f1,
        "tau_comp_mean": statistics.mean(taus_comp),
        "tau_comp_std": statistics.stdev(taus_comp),
        "tau_f1_mean": statistics.mean(taus_f1),
        "tau_f1_std": statistics.stdev(taus_f1),
    }
    out = Path("/home/ruiding/Hackathon2026/nac_paper/results/stratified_cv_decoupling.json")
    out.write_text(json.dumps(archive, indent=2))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
