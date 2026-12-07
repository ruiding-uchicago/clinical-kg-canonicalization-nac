"""B.2 (txt-format) — Build failure-mode taxonomy worksheet in plain .txt.

Mirror of `build_failure_taxonomy.py` but emits .txt (q/r pair convention,
matching the spot-check `q.txt` / `a.txt` workflow).

Output:
  nac_paper/results/spotcheck/taxonomy/
    ├── README.txt
    ├── SCHEMA.txt
    ├── c001.txt  — case 1 (read this)
    ├── c002.txt
    ├── ...
    ├── c043.txt
    └── (expert writes)
        ├── r001.txt  — your response (just the JSON category + notes)
        ├── r002.txt
        ├── ...
        └── r043.txt
"""
import json
from pathlib import Path

SPOT = Path("/home/ruiding/Hackathon2026/nac_paper/results/spotcheck")
OUT = SPOT / "taxonomy"
OUT.mkdir(parents=True, exist_ok=True)


SCHEMA = """\
=========================================================================
FAILURE-MODE TAXONOMY  —  category schema
=========================================================================

For each case, decide which category the disagreement between the human
expert and the 4-LLM ensemble best fits. Pick ONE letter.

  A   LLM over-credits answer structure
      The generated answer LOOKS complete (sections, citations, headers)
      but is FACTUALLY wrong. LLM judges fall for the form; human catches
      the content error.

  B   LLM under-credits unconventional form
      The generated answer is CORRECT but in a non-standard form
      (no citations, terse, prose vs bullets). LLM judges over-penalize
      form; human gives credit for getting the right answer.

  C   LLM hallucinates faithfulness
      The generated answer cites a turn-id (e.g., "[D-12]") that does
      NOT support the cited claim, but LLM judges accept the citation
      at face value. Human verifies and disagrees.

  D   Human misses transcript detail
      LLM is right; human read the transcript too quickly and missed a
      detail that supports/contradicts the generated answer.

  E   Question is genuinely ambiguous (rubric breaks down)
      The question or gold answer is unclear; reasonable people give
      different scores. Not a fixable disagreement.

  F   Gold answer is incomplete or contains errors
      The reference gold answer itself misses key points or has factual
      issues; both human and LLM are reasonable but the rubric is wrong.

  G   Other
      Anything else. Write a short description after "category: G".

=========================================================================
RESPONSE FORMAT  —  what to write in r{NNN}.txt
=========================================================================

A single JSON object with:

{
  "category": "A",
  "notes": "<optional 1-2 sentence comment, e.g., 'LLM treated the section
            headers as evidence of completeness, but the Plan section
            misses the chronic Pa diagnosis from D-12.'>"
}

Examples:

{
  "category": "C",
  "notes": "Generated answer cites [D-15] for hay fever treatment, but D-15 is
            actually about the patient's mother's anxiety."
}

{
  "category": "G",
  "notes": "Both human and LLM gave middling scores but for different reasons —
            LLM penalized missing citation count, human penalized factual
            misalignment of dose."
}

=========================================================================
"""


def main():
    # Need the same case data the .md version generated
    grades = json.load(open(SPOT / "human_grades.json"))
    sample = json.load(open(SPOT / "sample.json"))
    sample_by_seq = {s["seq"]: s for s in sample}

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

    hard = [it for it in items if it["abs_delta"] > 1.0]
    mid = sorted([it for it in items if 0.5 <= it["abs_delta"] <= 1.0],
                 key=lambda x: -x["abs_delta"])[:30]
    selected = hard + mid
    selected.sort(key=lambda x: -x["abs_delta"])

    print(f"Hard disagreements (|Δ|>1.0): {len(hard)}")
    print(f"Mid disagreements (0.5≤|Δ|≤1.0), top 30: {len(mid)}")
    print(f"Total cases: {len(selected)}")

    # SCHEMA.txt (one-shot reference)
    (OUT / "SCHEMA.txt").write_text(SCHEMA, encoding="utf-8")

    # README.txt — workflow instructions
    readme = f"""\
=========================================================================
B.2 — FAILURE-MODE TAXONOMY  (txt-format, mirrors spot-check q.txt/a.txt)
=========================================================================

Total cases: {len(selected)}  ({len(hard)} hard disagreements + {len(mid)} mid)

WORKFLOW
--------
1. Read SCHEMA.txt once to learn the 7 categories (A-G).
2. For each case file c{{NNN}}.txt:
   - Read the case (question, transcript, gold answer, generated answer,
     and the human/LLM scores that disagreed).
   - Decide which category fits best.
   - Create a response file r{{NNN}}.txt containing a single JSON object:
       {{ "category": "A", "notes": "<optional comment>" }}
3. Once all 43 r{{NNN}}.txt files exist, run:
       python /home/ruiding/Hackathon2026/nac_paper/scripts/aggregate_taxonomy_txt.py
   It will tally the A-G distribution, dump taxonomy_results.json, and
   surface examples per category for the paper appendix.

FILE NAMING (mirror of spot-check)
----------------------------------
  c001.txt … c043.txt  =  case prompts (provided; read-only)
  r001.txt … r043.txt  =  your responses (you create these)

The cNNN files are sorted by |Δ| descending — hardest disagreements first.
You can fill r files in any order; the aggregator reads them all together.

ESTIMATED TIME
--------------
~3 hours total (~4 minutes per case: read + decide + write JSON).

OUTPUT WHEN DONE
----------------
  taxonomy_results.json  (auto-generated by aggregator)
  Per-category counts + example case-ids you can cite in the paper appendix.
"""
    (OUT / "README.txt").write_text(readme, encoding="utf-8")

    # cNNN.txt — one per case
    for i, case in enumerate(selected, 1):
        per_model_str = "\n".join(
            f"    {j}: {jv['average']:.2f}" if (jv and 'average' in jv) else f"    {j}: (no score)"
            for j, jv in case["per_model"].items()
        )
        body = f"""# Case c{i:03d} / {len(selected)}
# spot-check seq #{case['seq']} · condition={case['condition']} · {case['res_id']} {case['qid']} · qtype={case['qtype']}
# |Δ| = {case['abs_delta']:.2f}  ({'HARD' if case['abs_delta'] > 1.0 else 'mid'})

=========================================================================
SCORES IN DISAGREEMENT
=========================================================================

                  correctness  completeness  faithfulness  relevance  AVG
Human               {case['h']['correctness']}            {case['h']['completeness']}             {case['h']['faithfulness']}             {case['h']['relevance']}        {case['h_avg']:.2f}
LLM ensemble        {case['llm']['correctness']:.2f}         {case['llm']['completeness']:.2f}          {case['llm']['faithfulness']:.2f}          {case['llm']['relevance']:.2f}     {case['l_avg']:.2f}
Δ (human − LLM)                                                     {case['delta']:+.2f}

Per-model LLM averages:
{per_model_str}

Human's spot-check summary (one-line):
  {case['h_summary'] or '(no note)'}

=========================================================================
QUESTION
=========================================================================

{case['question']}

=========================================================================
SOURCE TRANSCRIPT
=========================================================================

{case['transcript']}

=========================================================================
GOLD ANSWER
=========================================================================

{case['gold']}

=========================================================================
GENERATED ANSWER (from GraphRAG QA pipeline)
=========================================================================

{case['generated']}

=========================================================================
YOUR TASK
=========================================================================

Decide which of categories A-G best explains why human and LLM disagreed.
See SCHEMA.txt for the full category descriptions.

Write your response in r{i:03d}.txt as ONE JSON object:

  {{
    "category": "<A|B|C|D|E|F|G>",
    "notes": "<optional 1-2 sentence comment>"
  }}
"""
        (OUT / f"c{i:03d}.txt").write_text(body, encoding="utf-8")

    # manifest.json
    manifest = [{
        "case_idx": i + 1, "seq": c["seq"], "delta": c["delta"],
        "abs_delta": c["abs_delta"], "h_avg": c["h_avg"], "l_avg": c["l_avg"],
        "condition": c["condition"], "res_id": c["res_id"], "qid": c["qid"],
        "qtype": c["qtype"],
        "kind": "hard" if c["abs_delta"] > 1.0 else "mid",
    } for i, c in enumerate(selected)]
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print(f"\nWrote:")
    print(f"  {OUT}/SCHEMA.txt")
    print(f"  {OUT}/README.txt")
    print(f"  {OUT}/c001.txt … c{len(selected):03d}.txt  ({len(selected)} case files)")
    print(f"  {OUT}/manifest.json")


if __name__ == "__main__":
    main()
