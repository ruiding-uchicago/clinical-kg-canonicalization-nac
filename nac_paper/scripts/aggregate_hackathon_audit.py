"""Aggregate hackathon-rewrite adjudication results.

Reads r{NNN}.txt from results/spotcheck/hackathon_rewrite_audit/, computes:
  - distribution over 6 categories (S / H / W / P / D / U)
  - hackathon-domain wrong-concept rate = (W + D + P) / total accepted rewrites
  - dangerous fraction = D / total
  - per-team breakdown
  - direct comparison with BC5CDR §3.1 numbers (25.7% wrong-among-accepted)
"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path("/home/ruiding/Hackathon2026/nac_paper/results/spotcheck/hackathon_rewrite_audit")
VALID = {"S", "H", "W", "P", "D", "U"}

DESC = {
    "S": "correct synonym",
    "H": "acceptable hypernym",
    "W": "wrong concept",
    "P": "polarity / assertion flip",
    "D": "clinically dangerous mismatch",
    "U": "unclear",
}


def parse_one(path):
    if not path.exists():
        return None, "missing"
    txt = path.read_text(encoding="utf-8").strip()
    if not txt:
        return None, "empty"
    txt = re.sub(r"^```(?:json)?\s*", "", txt)
    txt = re.sub(r"\s*```$", "", txt)
    try:
        d = json.loads(txt)
        cat = d.get("category", "").strip().upper()
        if cat not in VALID:
            return None, f"invalid category {cat!r}"
        return {"category": cat, "note": d.get("note", "").strip()}, "ok"
    except Exception as e:
        return None, f"parse: {e}"


def main():
    manifest = json.load(open(OUT / "manifest.json"))
    classified = []
    missing = []
    for entry in manifest:
        idx = entry["case_idx"]
        rp = OUT / f"r{idx:03d}.txt"
        obj, status = parse_one(rp)
        if obj is None:
            missing.append((idx, status))
            continue
        classified.append({**entry, **obj})

    n = len(classified)
    print(f"{n}/{len(manifest)} cases classified")
    if missing:
        print(f"  missing/invalid: {len(missing)} (first 10: {missing[:10]})")
    if not classified:
        return

    counts = Counter(c["category"] for c in classified)
    print(f"\nOverall distribution (n={n}):")
    for cat in sorted(counts):
        c = counts[cat]
        print(f"  {cat} ({DESC[cat]:<32}) {c:>4}   ({c/n*100:>5.1f}%)")

    wrong_set = {"W", "P", "D"}
    wrong = sum(counts[k] for k in wrong_set if k in counts)
    dangerous = counts.get("D", 0)
    polarity = counts.get("P", 0)
    synonym = counts.get("S", 0)
    hypernym = counts.get("H", 0)
    unclear = counts.get("U", 0)
    print(f"\n=== Hackathon-domain wrong-concept rate ===")
    print(f"  wrong-among-accepted (W+P+D) / n  =  {wrong}/{n}  =  {wrong/n*100:.1f}%")
    print(f"  clinically dangerous (D) / n       =  {dangerous}/{n}  =  {dangerous/n*100:.1f}%")
    print(f"  polarity-flip (P) / n              =  {polarity}/{n}  =  {polarity/n*100:.1f}%")
    print(f"  correct synonym (S) / n            =  {synonym}/{n}   =  {synonym/n*100:.1f}%")
    print(f"  acceptable hypernym (H) / n        =  {hypernym}/{n}   =  {hypernym/n*100:.1f}%")
    print(f"  unclear (U) / n                    =  {unclear}/{n}   =  {unclear/n*100:.1f}%")

    print(f"\n=== Comparison with BC5CDR §3.1 ===")
    print(f"  BC5CDR @ τ=0.85, wrong-among-accepted = 25.7% (n=261)")
    print(f"  Hackathon @ τ=0.85, wrong-among-accepted (W+P+D excl. U) = "
          f"{wrong / max(1, n - unclear) * 100:.1f}% (n={n - unclear} non-U)")

    by_team = defaultdict(Counter)
    by_team_n = Counter()
    for c in classified:
        by_team[c["team"]][c["category"]] += 1
        by_team_n[c["team"]] += 1

    print(f"\n=== Per-team breakdown ===")
    cats = ["S", "H", "W", "P", "D", "U"]
    header = "team        n    " + "  ".join(f"{x:>3}" for x in cats) + "    wrong%"
    print(header)
    for t in sorted(by_team_n):
        row = f"{t:<8}  {by_team_n[t]:>3}    "
        row += "  ".join(f"{by_team[t][c]:>3}" for c in cats)
        team_wrong = sum(by_team[t].get(k, 0) for k in wrong_set)
        team_n_no_u = by_team_n[t] - by_team[t].get("U", 0)
        wr = team_wrong / max(1, team_n_no_u) * 100
        row += f"   {wr:>5.1f}%"
        print(row)

    summary = {
        "n_classified": n,
        "distribution": dict(counts),
        "wrong_among_accepted_pct": round(wrong / n * 100, 2),
        "wrong_among_accepted_excl_U_pct": round(wrong / max(1, n - unclear) * 100, 2),
        "dangerous_pct": round(dangerous / n * 100, 2),
        "polarity_pct": round(polarity / n * 100, 2),
        "per_team_distribution": {t: dict(c) for t, c in by_team.items()},
        "per_team_n": dict(by_team_n),
        "comparison_bc5cdr_85_pct": 25.7,
        "cases": classified,
    }
    out = OUT / "hackathon_audit_results.json"
    out.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
