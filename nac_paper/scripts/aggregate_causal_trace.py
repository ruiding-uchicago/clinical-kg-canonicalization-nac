"""Aggregate r{NNN}.txt causal-trace classifications into a distribution table."""
import json
import re
from collections import Counter
from pathlib import Path

OUT = Path("/home/ruiding/Hackathon2026/nac_paper/results/spotcheck/causal_trace")
VALID = {"W", "O", "L", "P", "R", "X"}

DESC = {
    "W": "wrong-concept rewrite (e.g., hepatic→hippocampal)",
    "O": "over-generalization (e.g., bipolar→mood disorder)",
    "L": "lay-clinical lexical mismatch (correct rewrite, bad retrieval)",
    "P": "polarity flip (absent X → X)",
    "R": "retrieval failure unrelated to canon",
    "X": "cannot attribute to any specific rewrite",
}


def parse_one(path):
    if not path.exists(): return None, "missing"
    text = path.read_text(encoding="utf-8").strip()
    if not text: return None, "empty"
    # tolerate fences
    text = re.sub(r"^```(?:json)?\s*", "", text); text = re.sub(r"\s*```$", "", text)
    try:
        d = json.loads(text)
        cat = d.get("category", "").strip().upper()
        if cat not in VALID: return None, f"invalid category {cat!r}"
        return {"category": cat, "note": d.get("note", "").strip()}, "ok"
    except Exception as e:
        return None, f"parse: {e}"


def main():
    manifest = json.load(open(OUT / "manifest.json"))
    classified = []
    missing = []
    for entry in manifest:
        rp = OUT / f"r{entry['case_idx']:03d}.txt"
        obj, status = parse_one(rp)
        if obj is None:
            missing.append((entry["case_idx"], status))
            continue
        classified.append({**entry, **obj})

    print(f"{len(classified)}/{len(manifest)} cases classified")
    if missing:
        print(f"  missing/invalid: {len(missing)} → first 10: {missing[:10]}")

    if not classified:
        print("Nothing to aggregate.")
        return

    # Overall distribution
    counts = Counter(c["category"] for c in classified)
    print(f"\nOverall distribution (n={len(classified)}):")
    for cat in sorted(counts):
        n = counts[cat]; pct = n/len(classified)*100
        print(f"  {cat} ({DESC[cat]:<55}) {n:>3}  ({pct:>4.1f}%)")

    # Per-stratum distribution (case-control design)
    from collections import defaultdict
    by_stratum = defaultdict(Counter)
    by_stratum_n = Counter()
    for c in classified:
        s = c.get("stratum", "unknown")
        by_stratum[s][c["category"]] += 1
        by_stratum_n[s] += 1

    if len(by_stratum) > 1:
        print(f"\nPer-stratum distribution (case-control design):")
        strata_order = ["large_drop", "moderate_drop", "neutral", "improved", "unknown"]
        cats_present = sorted({c for s in by_stratum.values() for c in s})
        header_str = "  " + " " * 18 + "n  " + "  ".join(f"{c:>4}" for c in cats_present)
        print(header_str)
        for s in strata_order:
            if s not in by_stratum: continue
            row = f"  {s:<18} {by_stratum_n[s]:>3}  "
            row += "  ".join(f"{by_stratum[s][c]:>4}" for c in cats_present)
            print(row)
        # Percentages
        print()
        print(f"Per-stratum percent of W (wrong-concept):")
        for s in strata_order:
            if s not in by_stratum: continue
            w = by_stratum[s].get("W", 0)
            n = by_stratum_n[s]
            print(f"  {s:<18}: {w}/{n} = {w/n*100:.1f}%")

        # Fisher's exact test on W: worst vs benign (the strongest case-control contrast)
        try:
            from scipy.stats import fisher_exact
            if "large_drop" in by_stratum and "neutral" in by_stratum:
                w_large = by_stratum["large_drop"].get("W", 0)
                n_large = by_stratum_n["large_drop"]
                w_neutral = by_stratum["neutral"].get("W", 0)
                n_neutral = by_stratum_n["neutral"]
                table = [[w_large, n_large - w_large],
                         [w_neutral, n_neutral - w_neutral]]
                odds, p = fisher_exact(table, alternative="greater")
                print(f"\nFisher's exact (W in large_drop vs neutral): odds={odds:.2f}, one-sided p={p:.5f}")
        except ImportError:
            pass

    # Tie to NAC polarity claim
    p_count = counts.get("P", 0)
    print(f"\nNAC's polarity check addresses {p_count}/{len(classified)} = {p_count/len(classified)*100:.1f}% of all classified cases.")
    print(f"Cosine-disambiguation/concept-shift mechanisms (W+O+L) account for {sum(counts.get(c,0) for c in 'WOL')}/{len(classified)}.")

    Path(OUT / "causal_trace_results.json").write_text(json.dumps({
        "n_classified": len(classified),
        "distribution": dict(counts),
        "per_stratum_n": dict(by_stratum_n),
        "per_stratum_distribution": {s: dict(c) for s, c in by_stratum.items()},
        "cases": classified,
    }, indent=2))
    print(f"\nSaved {OUT / 'causal_trace_results.json'}")


if __name__ == "__main__":
    main()
