"""B.2 — Build failure-mode taxonomy worksheet for human classification.

Pulls (a) all 13 hard disagreements from the spot-check and (b) 30 additional
mid-disagreement items (|Δ| 0.5–1.0) for breadth. Produces one
markdown file per case with side-by-side context, a categorical schema,
and a fillable line for the classifier.

Categorical schema (proposed; expert may add):
  A. LLM over-credits structure (answer is well-formatted but factually wrong)
  B. LLM under-credits unconventional form (answer is correct but in non-standard form)
  C. LLM hallucinates faithfulness (cites turn-id that doesn't support claim)
  D. Human misses transcript detail
  E. Question is genuinely ambiguous (rubric breaks down)
  F. Gold answer is incomplete / contains errors
  G. Other (free text)

Output: nac_paper/results/spotcheck/failure_cases/case_NNN.md

Expert reads each, writes the category letter (or "G: <description>") at the
fillable line. Then a tiny merge script aggregates.
"""
import json
import statistics
from pathlib import Path

SPOT = Path("/home/ruiding/Hackathon2026/nac_paper/results/spotcheck")
OUT = SPOT / "failure_cases"
OUT.mkdir(parents=True, exist_ok=True)


SCHEMA_TEXT = """\
## Failure-mode categories (pick one or write "G: <free description>"):

| Code | Meaning |
|---|---|
| A | LLM over-credits answer structure (well-formatted but factually wrong) |
| B | LLM under-credits unconventional form (correct but non-standard form) |
| C | LLM hallucinates faithfulness (cites turn-id that doesn't support claim) |
| D | Human misses transcript detail |
| E | Question is genuinely ambiguous / rubric breaks down |
| F | Gold answer is incomplete or contains errors |
| G | Other — write a short description after the colon |
"""


def main():
    grades = json.load(open(SPOT / "human_grades.json"))
    sample = json.load(open(SPOT / "sample.json"))
    sample_by_seq = {s["seq"]: s for s in sample}

    # Build delta list
    items = []
    for g in grades:
        seq = g["seq"]
        s = sample_by_seq[seq]
        h_scores = g["scores"]
        h_avg = sum(h_scores[d] for d in ["correctness","completeness","faithfulness","relevance"]) / 4
        l_avg = s["llm_ensemble"]["average"]
        items.append({
            "seq": seq, "delta": h_avg - l_avg, "abs_delta": abs(h_avg - l_avg),
            "h_avg": h_avg, "l_avg": l_avg,
            "h": h_scores, "llm": s["llm_ensemble"],
            "per_model": s["llm_per_model"],
            "condition": s["condition"], "res_id": s["res_id"], "qid": s["qid"],
            "qtype": s["qtype"],
            "question": s["question"], "transcript": s["transcript"],
            "gold": s["gold_answer"], "generated": s["generated"],
            "h_summary": g.get("note", ""),
        })

    # Pick all hard (|Δ|>1) + top 30 mid-disagreements (|Δ| 0.5-1)
    hard = [it for it in items if it["abs_delta"] > 1.0]
    mid = sorted([it for it in items if 0.5 <= it["abs_delta"] <= 1.0],
                 key=lambda x: -x["abs_delta"])[:30]
    selected = hard + mid

    print(f"Hard disagreements (|Δ|>1.0): {len(hard)}")
    print(f"Mid disagreements (0.5≤|Δ|≤1.0), top 30: {len(mid)}")
    print(f"Total cases for taxonomy: {len(selected)}")

    # Sort by abs_delta desc for the output
    selected.sort(key=lambda x: -x["abs_delta"])

    for i, case in enumerate(selected, 1):
        md = f"""# Failure case {i:03d} / {len(selected)}

**seq #{case['seq']}** · condition=`{case['condition']}` · `{case['res_id']} {case['qid']}` · qtype=`{case['qtype']}`

| | correctness | completeness | faithfulness | relevance | average |
|---|---:|---:|---:|---:|---:|
| Human | {case['h']['correctness']} | {case['h']['completeness']} | {case['h']['faithfulness']} | {case['h']['relevance']} | **{case['h_avg']:.2f}** |
| LLM ens | {case['llm']['correctness']:.2f} | {case['llm']['completeness']:.2f} | {case['llm']['faithfulness']:.2f} | {case['llm']['relevance']:.2f} | **{case['l_avg']:.2f}** |
| **Δ** | | | | | **{case['delta']:+.2f}** |

Per-model average (LLM ensemble breakdown):
"""
        for j, jv in case['per_model'].items():
            if jv and 'average' in jv:
                md += f"- {j}: {jv['average']:.2f}\n"
            else:
                md += f"- {j}: (no score)\n"

        md += f"""

## Question
> {case['question']}

## Source transcript
```
{case['transcript']}
```

## Gold answer
```
{case['gold']}
```

## Generated answer
```
{case['generated']}
```

## Human summary (from spot-check)
{case['h_summary']}

---

{SCHEMA_TEXT}

## Your classification

```
category: <A|B|C|D|E|F|G>
notes: <optional 1-2 sentences>
```
"""
        (OUT / f"case_{i:03d}.md").write_text(md, encoding="utf-8")

    # Manifest
    manifest = [{
        "case_idx": i + 1, "seq": c["seq"], "delta": c["delta"],
        "abs_delta": c["abs_delta"], "h_avg": c["h_avg"], "l_avg": c["l_avg"],
        "condition": c["condition"], "qtype": c["qtype"], "kind": "hard" if c["abs_delta"] > 1.0 else "mid",
    } for i, c in enumerate(selected)]
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))

    (OUT / "README.md").write_text(f"""# Failure-mode taxonomy worksheet

{len(selected)} cases ({len(hard)} hard + {len(mid)} mid disagreements between
human and LLM ensemble), sorted by |Δ| descending.

## Workflow

1. Read `case_001.md` … `case_{len(selected):03d}.md`
2. Inside each, fill the trailing block with your classification:
   ```
   category: A
   notes: LLM treated the structure (3 sections labeled "Reported / Denied / Plan") as evidence the answer was complete, but factually it missed the chronic Pa diagnosis from D-12.
   ```
3. Save the file. Once done, run:
   ```
   python /home/ruiding/Hackathon2026/nac_paper/scripts/aggregate_failure_taxonomy.py
   ```
   It will tally A/B/C/D/E/F/G distribution, dump `taxonomy_results.json`, and
   surface examples per category for the paper appendix.

## Schema
{SCHEMA_TEXT}
""")
    print(f"Wrote {len(selected)} case files to {OUT}/case_NNN.md")
    print(f"+ manifest.json + README.md")
    print(f"\nAfter classification:")
    print(f"  python /home/ruiding/Hackathon2026/nac_paper/scripts/aggregate_failure_taxonomy.py")


if __name__ == "__main__":
    main()
