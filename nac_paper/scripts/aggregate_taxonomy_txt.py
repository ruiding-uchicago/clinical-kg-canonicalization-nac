"""B.2 (txt-format) — Aggregate r{NNN}.txt into taxonomy distribution.

Reads taxonomy/r001.txt … r043.txt, parses each as JSON
({"category": "A", "notes": "..."}), tallies, emits paper-ready summary.

Tolerates the same JSON quirks as consolidate_expert_answers.py:
  - leading/trailing ``` or ```json fences
  - unescaped quotes inside notes
  - trailing commas
"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path("/home/ruiding/Hackathon2026/nac_paper/results/spotcheck/taxonomy")
VALID = {"A", "B", "C", "D", "E", "F", "G"}


def strip_fences(text: str) -> str:
    t = text.strip()
    m = re.match(r"^```(?:json)?\s*\n(.*?)\n```\s*$", t, re.DOTALL)
    return m.group(1).strip() if m else t


def auto_escape_inner_quotes(text: str) -> str:
    out = []
    pat = re.compile(r'^(\s*"[\w_]+"\s*:\s*)(".*")(\s*[,}]?\s*)$')
    for line in text.splitlines():
        m = pat.match(line)
        if not m:
            out.append(line); continue
        prefix, value, suffix = m.group(1), m.group(2), m.group(3)
        inner = value[1:-1]
        if '"' in inner:
            inner = re.sub(r'(?<!\\)"', r'\\"', inner)
            value = '"' + inner + '"'
        out.append(prefix + value + suffix)
    return "\n".join(out)


def try_parse(text: str):
    candidates = [
        text,
        strip_fences(text),
        re.sub(r",(\s*[}\]])", r"\1", strip_fences(text)),
        auto_escape_inner_quotes(strip_fences(text)),
        re.sub(r",(\s*[}\]])", r"\1", auto_escape_inner_quotes(strip_fences(text))),
    ]
    err = None
    for c in candidates:
        try: return json.loads(c), None
        except Exception as e: err = str(e)
    return None, err


def main():
    manifest = json.load(open(OUT / "manifest.json"))
    results = []
    classified = []
    bad = []
    missing = []
    for entry in manifest:
        idx = entry["case_idx"]
        path = OUT / f"r{idx:03d}.txt"
        if not path.exists():
            missing.append(idx); continue
        text = path.read_text(encoding="utf-8")
        if not text.strip():
            missing.append(idx); continue
        obj, err = try_parse(text)
        if obj is None:
            bad.append((idx, f"parse: {err}")); continue
        cat = (obj.get("category") or "").strip().upper()
        if cat not in VALID:
            bad.append((idx, f"invalid category {cat!r}")); continue
        notes = (obj.get("notes") or "").strip()
        rec = {**entry, "category": cat, "notes": notes}
        results.append(rec)
        classified.append(rec)

    n_total = len(manifest)
    print(f"Cases: {n_total}")
    print(f"  Classified:   {len(classified)}/{n_total}")
    print(f"  Missing r:    {len(missing)}")
    print(f"  Invalid:      {len(bad)}")
    if missing[:20]:
        print(f"  Missing case-ids: {missing[:20]}{' …' if len(missing) > 20 else ''}")
    if bad:
        print(f"\nInvalid responses:")
        for idx, msg in bad[:10]:
            print(f"  r{idx:03d}.txt: {msg}")

    if not classified:
        print("\nNothing to aggregate yet.")
        return

    counts = Counter(r["category"] for r in classified)
    print(f"\nDistribution (n={len(classified)}):")
    desc = {"A": "LLM over-credits structure",
            "B": "LLM under-credits unconventional form",
            "C": "LLM hallucinates faithfulness",
            "D": "Human misses transcript detail",
            "E": "Question genuinely ambiguous",
            "F": "Gold answer wrong/incomplete",
            "G": "Other"}
    for cat in sorted(counts):
        n = counts[cat]; pct = n / len(classified) * 100
        print(f"  {cat} ({desc[cat]:<42}) {n:>3}  ({pct:>4.1f}%)")

    # Hard vs mid breakdown
    print(f"\nHard (|Δ|>1.0) vs mid (0.5-1.0) breakdown:")
    by_cat = defaultdict(lambda: {"hard": 0, "mid": 0})
    for r in classified: by_cat[r["category"]][r["kind"]] += 1
    print(f"  {'cat':>3} {'hard':>6} {'mid':>6}")
    for cat in sorted(by_cat):
        print(f"  {cat:>3} {by_cat[cat]['hard']:>6} {by_cat[cat]['mid']:>6}")

    # Per-condition
    print(f"\nPer-condition breakdown:")
    by_cond = defaultdict(Counter)
    for r in classified: by_cond[r["condition"]][r["category"]] += 1
    for cond in sorted(by_cond):
        cats = by_cond[cond]
        s = ", ".join(f"{k}:{v}" for k, v in sorted(cats.items()))
        print(f"  {cond:<18} ({sum(cats.values())} cases) → {s}")

    # Example per category for paper appendix
    print(f"\nExample per category (highest |Δ| in each):")
    for cat in sorted(counts):
        cands = [r for r in classified if r["category"] == cat]
        ex = sorted(cands, key=lambda r: -r["abs_delta"])[0]
        print(f"  {cat}: c{ex['case_idx']:03d}  "
              f"({ex['condition']} {ex['res_id']} {ex['qid']}, |Δ|={ex['abs_delta']:.2f})")
        if ex["notes"]:
            print(f"     ↪ note: {ex['notes'][:120]}")

    archive = {
        "n_classified": len(classified), "n_total": n_total,
        "distribution": dict(counts),
        "per_kind": {c: dict(v) for c, v in by_cat.items()},
        "per_condition": {c: dict(v) for c, v in by_cond.items()},
        "cases": classified,
    }
    (OUT / "taxonomy_results.json").write_text(json.dumps(archive, indent=2))
    print(f"\nSaved {OUT / 'taxonomy_results.json'}")


if __name__ == "__main__":
    main()
