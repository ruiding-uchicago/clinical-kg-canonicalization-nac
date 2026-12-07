# Human spot-check — usage guide

100 stratified questions, byte-for-byte equivalent to what the 4 LLM judges
(gpt-5.2, claude-sonnet-4-5, gemini-3-flash-preview, grok-4-1-fast-reasoning)
saw. Output schema identical to LLM judges.

## Files in this directory

| File | What it is |
|---|---|
| `system_prompt.md` | The exact rubric all judges (LLM and human) use |
| `output_schema.md` | The required JSON output format |
| `prompts/q001.txt` … `q100.txt` | Per-question full prompts (`<<SYSTEM>>` + `<<USER>>` blocks) |
| `all_prompts.md` | All 100 prompts concatenated, with output stubs (offline mode) |
| `sample.json` | Stratification metadata + raw fields (kept for analyzer) |
| **`grade_promptformat.html`** | **Recommended UI**: shows full SYSTEM+USER prompts, accepts JSON output with live validation |
| `grade.html` | Older simpler UI: 4 radio buttons per question (kept as fallback) |

## Three ways to grade

### Option A (recommended) — browser UI with prompt format
```
xdg-open grade_promptformat.html
```
Each question shows the same SYSTEM+USER prompts the LLM judges saw. Type/paste
JSON in the textarea. Live validation: green border = valid schema, red = error.
Auto-saves to localStorage. Click "Export" to download `human_grades.json`.

### Option B — offline / external LLM sanity check
The 100 prompt files in `prompts/` are independent. You can:
- Read each `.txt` file, write the JSON answer manually
- Or paste each into another LLM (e.g., a model NOT in the ensemble) as a
  fifth-judge sanity check — outputs will match the LLM-ensemble schema
  and can be analyzed with the same script

If grading offline, save your responses keyed by `seq` in a file like:
```json
[
  {"seq": 1,
   "output": { "reasoning": {...}, "scores": {...}, "average_score": ..., "summary": "..." }},
  ...
]
```

### Option C — older radio-button UI
```
xdg-open grade.html
```
Simpler 1-5 radio buttons; no JSON authoring. Less faithful to LLM prompt
but faster to fill (no typing).

## Output schema (required for all options)

```json
{
  "reasoning": {
    "correctness":  "<1-3 sentence explanation>",
    "completeness": "<1-3 sentence explanation>",
    "faithfulness": "<1-3 sentence explanation>",
    "relevance":    "<1-3 sentence explanation>"
  },
  "scores": {
    "correctness":  <integer 1-5>,
    "completeness": <integer 1-5>,
    "faithfulness": <integer 1-5>,
    "relevance":    <integer 1-5>
  },
  "average_score": <float, mean of the 4 scores>,
  "summary": "<one-sentence overall assessment>"
}
```

## After grading — analysis

```
python /home/ruiding/Hackathon2026/nac_paper/scripts/analyze_human_spotcheck.py \
  --grades /path/to/human_grades.json
```

Outputs Spearman ρ, qw-κ, ICC(3,k=2) of human vs LLM ensemble; also per-judge,
per-dimension, per-condition breakdown; and a list of "hard disagreement" items
(|human - ensemble| > 1.0) for paper case-study material.

Saved to `nac_paper/results/spotcheck/agreement.json`.

## Sampling design

100 = 5 conditions × 20 questions, stratified by question type within condition.
Conditions chosen to span the A↔B decoupling axis:
- `team1_orig` (strong hackathon KG)
- `team6_orig` (strong KG with team's own canon@0.70)
- `team6_NAC0.85` (NAC applied to team6's RAW KG)
- `LCGT` (industry default LLM baseline)
- `medspaCy` (non-LLM baseline)

Random shuffle (seed=42) hides condition→position correlation.
LLM-ensemble scores are NOT shown to grader.

## What we expect

Substantively-strong agreement: Spearman ρ ≥ 0.7 between human and 4-LLM
ensemble would be sufficient to defend the B-score evidence in the paper.
ICC(3,k=2) ≥ 0.6 would be standard for "good" agreement.

If agreement is weaker (ρ < 0.5), the B-score-based findings need to be
reframed — but Findings 2 (polarity safety, 6 catches) and 3 (BC5CDR direct
measurement) survive regardless of judge agreement.
