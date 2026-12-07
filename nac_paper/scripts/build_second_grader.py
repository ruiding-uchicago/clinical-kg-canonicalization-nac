"""B.1 — Prepare second-human-grader package on 50 questions.

Pulls 50 of the 100 spot-check questions (stratified across the 5 conditions
and 7 question types) and copies the prompt files to a new b/ subdirectory
under prompts/, named b001.txt … b050.txt.

Selection: take seqs 1, 3, 5, …, 99 (every other question). This preserves
the original stratified mix (5 conditions × 10 questions each = 50, balanced
on qtype within each condition).

The second grader writes JSON answers to b001.txt … b050.txt using the
SAME schema as the first grader.
"""
import json
import shutil
from pathlib import Path

SPOT = Path("/home/ruiding/Hackathon2026/nac_paper/results/spotcheck")
OUT_DIR = SPOT / "second_grader"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    sample = json.load(open(SPOT / "sample.json"))
    selected = [s for s in sample if s["seq"] % 2 == 1]   # 50 odd-numbered seqs
    print(f"Selected {len(selected)} questions for second grader (every other seq)")

    # Renumber 1..50 inside this batch but keep the original seq for traceability
    mapping = []
    for new_seq, orig in enumerate(selected, 1):
        old_q = SPOT / "prompts" / f"q{orig['seq']:03d}.txt"
        new_q = OUT_DIR / f"b{new_seq:03d}_q.txt"
        if not old_q.exists():
            print(f"  WARN: missing source {old_q}")
            continue
        # Replace the header so it's clear this is for the second grader
        old_text = old_q.read_text(encoding="utf-8")
        new_text = (
            f"# Second-grader Question {new_seq:03d} / 50\n"
            f"# (originally seq #{orig['seq']:03d} of 100; first grader's answer is hidden)\n"
            f"# condition={orig['condition']}  res_id={orig['res_id']}  "
            f"qid={orig['qid']}  qtype={orig['qtype']}\n\n"
        ) + old_text.split("\n", 3)[-1]   # drop the original 3-line header
        new_q.write_text(new_text, encoding="utf-8")
        mapping.append({
            "new_seq": new_seq, "orig_seq": orig["seq"],
            "condition": orig["condition"], "res_id": orig["res_id"],
            "qid": orig["qid"], "qtype": orig["qtype"],
        })

    (OUT_DIR / "mapping.json").write_text(json.dumps(mapping, indent=2))
    print(f"Wrote {len(mapping)} prompts to {OUT_DIR}/")

    # Quick stratification check
    from collections import Counter
    cond_counts = Counter(m["condition"] for m in mapping)
    qtype_counts = Counter(m["qtype"] for m in mapping)
    print(f"\nCondition mix: {dict(cond_counts)}")
    print(f"Qtype mix:     {dict(qtype_counts)}")

    # Write README
    (OUT_DIR / "README.md").write_text(f"""# Second human grader — instructions

## What is this

50 of the 100 questions from the spot-check, **with the first grader's answers
hidden**. The second grader reads each `b001_q.txt`...`b050_q.txt` (full prompt
including SYSTEM rubric, transcript, gold answer, generated answer) and writes
their answer JSON to `b001.txt`...`b050.txt`.

Output schema is **identical** to the first grader's:

```json
{{
  "reasoning": {{
    "correctness": "...",
    "completeness": "...",
    "faithfulness": "...",
    "relevance": "..."
  }},
  "scores": {{
    "correctness": <int 1-5>,
    "completeness": <int 1-5>,
    "faithfulness": <int 1-5>,
    "relevance": <int 1-5>
  }},
  "average_score": <float>,
  "summary": "<one sentence>"
}}
```

## Why a second grader

Computes:
- inter-rater human↔human ICC and Spearman ρ
- 3-way agreement (h1, h2, ensemble)
- Reframes the human↔ensemble ICC=0.804 vs the (likely similar) human↔human number,
  so reviewers can see the LLM ensemble is as well-calibrated as a second human.

## After grading

```
python /home/ruiding/Hackathon2026/nac_paper/scripts/analyze_second_grader.py
```
will compute and archive all the agreement statistics.

## Mapping

`mapping.json` maps the second-grader sequence (1-50) back to the original
100-question sequence, so we can compare h1 and h2 on the SAME questions.
""")
    print(f"README in {OUT_DIR / 'README.md'}")


if __name__ == "__main__":
    main()
