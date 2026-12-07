"""B.1 analyzer — compute h1↔h2, h1↔ensemble, h2↔ensemble agreement on
the 50-question second-grader subset.
"""
import json
import re
import sys
import statistics
from pathlib import Path

import numpy as np

SPOT = Path("/home/ruiding/Hackathon2026/nac_paper/results/spotcheck")
SECOND = SPOT / "second_grader"
DIMS = ["correctness", "completeness", "faithfulness", "relevance"]


def spearman(x, y):
    if len(x) < 3: return float("nan")
    rx = np.argsort(np.argsort(np.asarray(x, float)))
    ry = np.argsort(np.argsort(np.asarray(y, float)))
    return float(np.corrcoef(rx, ry)[0, 1])


def quadratic_kappa(x, y, levels=(1,2,3,4,5)):
    x = np.round(np.asarray(x, dtype=float)).astype(int)
    y = np.round(np.asarray(y, dtype=float)).astype(int)
    n = len(levels)
    O = np.zeros((n, n), int)
    idx = {v:i for i,v in enumerate(levels)}
    for a,b in zip(x,y):
        if a in idx and b in idx: O[idx[a], idx[b]] += 1
    if O.sum() == 0: return float("nan")
    rx = O.sum(1) / O.sum(); ry = O.sum(0) / O.sum()
    E = np.outer(rx, ry) * O.sum()
    W = np.zeros((n, n))
    for i in range(n):
        for j in range(n): W[i, j] = ((i - j) ** 2) / ((n - 1) ** 2)
    num = (W * O).sum(); den = (W * E).sum()
    return float(1 - num / den) if den else float("nan")


def icc_3k2(matrix):
    m = np.asarray(matrix, float)
    n, k = m.shape
    grand = m.mean()
    MS_rows = k * np.var(m.mean(1), ddof=1)
    MS_err = np.sum((m - m.mean(1, keepdims=True) - m.mean(0, keepdims=True) + grand) ** 2) / ((n - 1) * (k - 1))
    return float((MS_rows - MS_err) / (MS_rows + (k - 1) * MS_err / k * (k - 1))) if MS_rows + (k - 1) * MS_err else float("nan")


def parse_answer(path):
    """Tolerant JSON parse from second-grader file."""
    if not path.exists(): return None
    text = path.read_text(encoding="utf-8")
    # Strip code fences
    t = re.sub(r"^```(?:json)?\s*\n", "", text.strip()).rstrip("`").strip()
    t = re.sub(r"\n```\s*$", "", t)
    # Auto-escape inner quotes (same trick as consolidator)
    pat = re.compile(r'^(\s*"[\w_]+"\s*:\s*)(".*")(\s*[,}]?\s*)$')
    fixed = []
    for line in t.splitlines():
        m = pat.match(line)
        if m:
            inner = m.group(2)[1:-1]
            if '"' in inner:
                inner = re.sub(r'(?<!\\)"', r'\\"', inner)
                line = m.group(1) + '"' + inner + '"' + m.group(3)
        fixed.append(line)
    t = "\n".join(fixed)
    # Drop trailing commas
    t = re.sub(r",(\s*[}\]])", r"\1", t)
    try: return json.loads(t)
    except Exception as e:
        print(f"  WARN: parse error in {path.name}: {e}")
        return None


def main():
    mapping = json.load(open(SECOND / "mapping.json"))
    h1_grades = json.load(open(SPOT / "human_grades.json"))
    h1_by_seq = {g["seq"]: g for g in h1_grades}
    sample_by_seq = {s["seq"]: s for s in json.load(open(SPOT / "sample.json"))}

    h1_avgs, h2_avgs, llm_avgs = [], [], []
    h1_dims = {d: [] for d in DIMS}
    h2_dims = {d: [] for d in DIMS}
    llm_dims = {d: [] for d in DIMS}
    n_loaded = 0
    n_missing_h2 = 0

    for m in mapping:
        new_seq = m["new_seq"]; orig_seq = m["orig_seq"]
        h2_path = SECOND / f"b{new_seq:03d}.txt"
        h2 = parse_answer(h2_path)
        if h2 is None:
            n_missing_h2 += 1
            continue
        h2_scores = h2.get("scores")
        if not h2_scores or not all(isinstance(h2_scores.get(d), int) and 1 <= h2_scores[d] <= 5 for d in DIMS):
            print(f"  WARN: b{new_seq:03d}.txt schema issue")
            n_missing_h2 += 1
            continue
        h1 = h1_by_seq.get(orig_seq)
        if h1 is None: continue
        h1_scores = h1["scores"]
        s = sample_by_seq[orig_seq]
        llm = s["llm_ensemble"]

        h1_avg = sum(h1_scores[d] for d in DIMS) / 4
        h2_avg = sum(h2_scores[d] for d in DIMS) / 4
        l_avg = llm["average"]
        h1_avgs.append(h1_avg); h2_avgs.append(h2_avg); llm_avgs.append(l_avg)
        for d in DIMS:
            h1_dims[d].append(h1_scores[d])
            h2_dims[d].append(h2_scores[d])
            llm_dims[d].append(llm[d])
        n_loaded += 1

    print(f"Loaded {n_loaded}/50 second-grader answers (missing: {n_missing_h2})")
    if n_loaded < 5:
        print("Not enough data; pending second grader to fill more b*.txt files.")
        sys.exit(0)

    print(f"\nPair-wise agreement (n={n_loaded}, per-question average):")
    print(f"  h1 ↔ h2:   ρ={spearman(h1_avgs, h2_avgs):.3f}  qw-κ={quadratic_kappa(h1_avgs, h2_avgs):.3f}")
    print(f"  h1 ↔ LLM:  ρ={spearman(h1_avgs, llm_avgs):.3f}  qw-κ={quadratic_kappa(h1_avgs, llm_avgs):.3f}")
    print(f"  h2 ↔ LLM:  ρ={spearman(h2_avgs, llm_avgs):.3f}  qw-κ={quadratic_kappa(h2_avgs, llm_avgs):.3f}")

    # ICC(3,k=3) on h1, h2, LLM (3 raters)
    matrix = np.array(list(zip(h1_avgs, h2_avgs, llm_avgs)))
    icc = icc_3k2(matrix)
    print(f"\nICC(3,k=3) on (h1, h2, ensemble): {icc:.3f}")

    print(f"\nMean scores:")
    print(f"  h1:        {statistics.mean(h1_avgs):.3f}")
    print(f"  h2:        {statistics.mean(h2_avgs):.3f}")
    print(f"  LLM ens:   {statistics.mean(llm_avgs):.3f}")

    print(f"\nPer-dimension agreement (Spearman ρ):")
    print(f"  {'dim':<14} {'h1↔h2':>8} {'h1↔LLM':>8} {'h2↔LLM':>8}")
    for d in DIMS:
        print(f"  {d:<14} {spearman(h1_dims[d], h2_dims[d]):>8.3f} "
              f"{spearman(h1_dims[d], llm_dims[d]):>8.3f} "
              f"{spearman(h2_dims[d], llm_dims[d]):>8.3f}")

    out = {
        "n_loaded": n_loaded, "n_missing": n_missing_h2,
        "h1_h2_spearman": spearman(h1_avgs, h2_avgs),
        "h1_h2_qkappa": quadratic_kappa(h1_avgs, h2_avgs),
        "h1_llm_spearman": spearman(h1_avgs, llm_avgs),
        "h2_llm_spearman": spearman(h2_avgs, llm_avgs),
        "icc_3k3": icc,
        "mean_h1": statistics.mean(h1_avgs),
        "mean_h2": statistics.mean(h2_avgs),
        "mean_llm": statistics.mean(llm_avgs),
    }
    Path(SPOT / "second_grader_agreement.json").write_text(json.dumps(out, indent=2))
    print(f"\nSaved {SPOT / 'second_grader_agreement.json'}")


if __name__ == "__main__":
    main()
