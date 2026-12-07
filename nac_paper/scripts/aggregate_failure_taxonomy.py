"""Aggregate filled-in failure-case markdowns → taxonomy distribution.

Reads OUT/case_NNN.md, finds the `category:` line, classifies into A-G.
Tallies and emits paper-table-ready summary.
"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path("/home/ruiding/Hackathon2026/nac_paper/results/spotcheck/failure_cases")


def main():
    manifest = json.load(open(OUT / "manifest.json"))
    results = []
    for entry in manifest:
        case_idx = entry["case_idx"]
        path = OUT / f"case_{case_idx:03d}.md"
        text = path.read_text(encoding="utf-8")
        # Find `category: X` line in the trailing classification block
        m = re.search(r"^\s*category:\s*([A-Za-z])(?:\s|:|$)", text, re.MULTILINE)
        cat = m.group(1).upper() if m else None
        m2 = re.search(r"^\s*notes:\s*(.+)$", text, re.MULTILINE)
        notes = m2.group(1).strip() if m2 else ""
        results.append({**entry, "category": cat, "notes": notes})

    classified = [r for r in results if r["category"]]
    unclassified = [r for r in results if not r["category"]]
    print(f"Classified:   {len(classified)}/{len(results)}")
    print(f"Unclassified: {len(unclassified)}")
    if unclassified:
        print(f"  Cases still needing classification: {[u['case_idx'] for u in unclassified[:20]]}")

    if not classified:
        print("\nNothing to aggregate yet.")
        return

    counts = Counter(r["category"] for r in classified)
    print(f"\nTaxonomy distribution:")
    for cat, n in counts.most_common():
        pct = n / len(classified) * 100
        print(f"  {cat}: {n:>3}  ({pct:>4.1f}%)")

    # Per-category split: hard vs mid
    by_cat = defaultdict(list)
    for r in classified: by_cat[r["category"]].append(r)
    print(f"\nHard vs mid disagreement breakdown:")
    print(f"  {'cat':>3} {'hard':>6} {'mid':>6}")
    for cat in sorted(by_cat):
        hard = sum(1 for r in by_cat[cat] if r["kind"] == "hard")
        mid = sum(1 for r in by_cat[cat] if r["kind"] == "mid")
        print(f"  {cat:>3} {hard:>6} {mid:>6}")

    Path(OUT / "taxonomy_results.json").write_text(json.dumps({
        "n_classified": len(classified), "n_total": len(results),
        "distribution": dict(counts),
        "cases": classified,
    }, indent=2))
    print(f"\nSaved {OUT / 'taxonomy_results.json'}")


if __name__ == "__main__":
    main()
