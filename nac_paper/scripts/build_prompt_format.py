"""Build standardized prompt format for the 100-question human spot-check.

This produces the SAME prompt the 4 LLM judges received, exported as both:
  (a) Individual per-question prompt files (for copy-paste to LLM or manual reading)
  (b) One combined `all_prompts.md` for offline review
  (c) An updated HTML UI that displays the exact system+user prompts and accepts
      the same JSON output schema as the LLM judges produce

Goal: human evaluator's task is byte-for-byte isomorphic to LLM judge's task,
so the agreement statistic measures judgment, not prompt-difference.
"""
import json
import sys
from pathlib import Path

OUT = Path("/home/ruiding/Hackathon2026/nac_paper/results/spotcheck")
PROMPTS_DIR = OUT / "prompts"
PROMPTS_DIR.mkdir(parents=True, exist_ok=True)

# ─── Lifted verbatim from llm_judge_batch_parallel.py ─────────────────────
SYSTEM_PROMPT = """You are an expert clinical QA evaluator. Your task is to evaluate a Generated Answer against a Gold Answer for a clinical question.

## Evaluation Dimensions

Rate each dimension from 1-5 using these criteria:

### 1. CORRECTNESS (Factual accuracy compared to Gold Answer)
- 5: All facts fully consistent with Gold Answer, no errors
- 4: Minor discrepancies, core facts correct
- 3: Some factual errors but main point correct
- 2: Significant factual errors or contradictions
- 1: Mostly incorrect or contradicts Gold Answer

### 2. COMPLETENESS (Coverage of key points from Gold Answer)
- 5: Covers 100% of Gold Answer key points
- 4: Covers 80-99% of key points
- 3: Covers 50-79% of key points
- 2: Covers 20-49% of key points
- 1: Covers <20% of key points

### 3. FAITHFULNESS (Grounded in transcript, no hallucination)
- 5: All claims verifiable in transcript, citations accurate
- 4: Minor unverifiable details, mostly grounded
- 3: Some claims not in transcript but plausible
- 2: Multiple hallucinated facts
- 1: Largely fabricated content

### 4. RELEVANCE (Directly addresses the question)
- 5: Perfectly focused, no irrelevant content
- 4: Mostly relevant, minor tangents
- 3: Partially relevant, some off-topic content
- 2: Largely off-topic
- 1: Does not address the question

Think step-by-step for each dimension before scoring. Calculate average_score as the mean of all 4 scores."""


def build_user_prompt(question, transcript, gold_answer, generated_answer):
    return f"""## Question
{question}

## Source Transcript
{transcript}

## Gold Answer
{gold_answer}

## Generated Answer
{generated_answer}

Please evaluate the Generated Answer according to the rubric."""


# ─── Output schema spec — same as LLM judges produce ─────────────────────
OUTPUT_SCHEMA_DOC = """\
## Required Output Format (JSON)

```json
{
  "reasoning": {
    "correctness":  "<1-3 sentence explanation of your correctness score>",
    "completeness": "<1-3 sentence explanation of your completeness score>",
    "faithfulness": "<1-3 sentence explanation of your faithfulness score>",
    "relevance":    "<1-3 sentence explanation of your relevance score>"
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

Output the JSON only. Do not wrap in code fences. Do not add commentary outside the JSON.
"""


def per_question_prompt(item):
    """Return a single combined prompt that mimics what the LLM judges received."""
    user = build_user_prompt(
        question=item["question"],
        transcript=item["transcript"],
        gold_answer=item["gold_answer"],
        generated_answer=item["generated"],
    )
    return f"""<<SYSTEM>>
{SYSTEM_PROMPT}

<<USER>>
{user}

{OUTPUT_SCHEMA_DOC}"""


def main():
    sample_path = OUT / "sample.json"
    if not sample_path.exists():
        print(f"ERROR: {sample_path} not found. Run build_human_spotcheck.py first.")
        sys.exit(1)
    sample = json.load(open(sample_path))
    print(f"Loaded {len(sample)} questions from {sample_path}")

    # ── (a) per-question prompt files ──
    for item in sample:
        seq = item["seq"]
        prompt = per_question_prompt(item)
        meta_header = (
            f"# Spot-check Question {seq:03d} / {len(sample)}\n"
            f"# condition={item['condition']}  res_id={item['res_id']}  "
            f"qid={item['qid']}  qtype={item['qtype']}\n"
            f"# (LLM-ensemble score is HIDDEN from human grader — do not look)\n\n"
        )
        (PROMPTS_DIR / f"q{seq:03d}.txt").write_text(meta_header + prompt, encoding="utf-8")
    print(f"Wrote {len(sample)} per-question prompt files to {PROMPTS_DIR}/")

    # ── (b) combined all_prompts.md for offline review ──
    combined = ["# 100-question human spot-check — combined prompt sheet",
                "",
                "Same prompt format as the 4 LLM judges (gpt-5.2, claude-sonnet-4-5, "
                "gemini-3-flash-preview, grok-4-1-fast-reasoning) received.",
                "",
                "For each question, output a JSON object matching the schema at the "
                "end of each prompt block.",
                "",
                "Total: 100 questions, stratified across 5 conditions × 20 each, "
                "shuffled. Condition labels are visible to grader (transparency) but "
                "LLM-ensemble scores are hidden until after grading.",
                "",
                "---",
                ""]
    for item in sample:
        seq = item["seq"]
        prompt = per_question_prompt(item)
        combined.append(f"## Question {seq:03d}")
        combined.append(f"`condition={item['condition']}` `res_id={item['res_id']}` "
                       f"`qid={item['qid']}` `qtype={item['qtype']}`")
        combined.append("")
        combined.append("```")
        combined.append(prompt)
        combined.append("```")
        combined.append("")
        combined.append(f"### Your output (Q{seq:03d})")
        combined.append("```json")
        combined.append('{ "reasoning": {...}, "scores": {...}, "average_score": ..., "summary": "..." }')
        combined.append("```")
        combined.append("")
        combined.append("---")
        combined.append("")
    (OUT / "all_prompts.md").write_text("\n".join(combined), encoding="utf-8")
    print(f"Wrote combined prompt sheet to {OUT / 'all_prompts.md'}")

    # ── (c) emit a static system_prompt.md and output_schema.md for reference ──
    (OUT / "system_prompt.md").write_text(SYSTEM_PROMPT, encoding="utf-8")
    (OUT / "output_schema.md").write_text(OUTPUT_SCHEMA_DOC, encoding="utf-8")
    print(f"Wrote {OUT / 'system_prompt.md'} and {OUT / 'output_schema.md'}")

    # ── (d) build an UPGRADED HTML UI that shows the full prompt + JSON-output editor ──
    build_prompt_html(sample)


def build_prompt_html(sample):
    """A second HTML that displays the full SYSTEM/USER prompt, lets grader fill
    JSON directly (with auto-validation against the schema)."""
    light = [
        {
            "seq": it["seq"], "condition": it["condition"], "res_id": it["res_id"],
            "qid": it["qid"], "qtype": it["qtype"],
            "system_prompt": SYSTEM_PROMPT,
            "user_prompt": build_user_prompt(it["question"], it["transcript"],
                                              it["gold_answer"], it["generated"]),
        } for it in sample
    ]
    data = json.dumps(light, ensure_ascii=False)
    schema = OUTPUT_SCHEMA_DOC.replace("`", "\\`")
    html = f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="UTF-8">
<title>NAC paper — Human spot-check (prompt-format)</title>
<style>
 body {{ font-family: -apple-system, BlinkMacSystemFont, sans-serif; max-width: 1200px; margin: 20px auto; padding: 0 24px; line-height: 1.55; color: #1a1a1a; }}
 h1 {{ font-size: 22px; }}
 .item {{ border: 1px solid #ddd; border-radius: 6px; padding: 16px; margin: 22px 0; background: #fafafa; }}
 .meta {{ font-size: 12px; color: #888; margin-bottom: 10px; font-family: monospace; }}
 .promptbox {{ background: #1e1e1e; color: #e8e8e8; padding: 16px; border-radius: 4px; font-family: ui-monospace, SFMono-Regular, monospace; font-size: 12.5px; white-space: pre-wrap; max-height: 400px; overflow-y: auto; margin: 8px 0; }}
 .promptbox.user {{ background: #233d4d; }}
 .label {{ font-weight: 600; margin-top: 12px; color: #444; font-size: 12px; text-transform: uppercase; letter-spacing: 0.5px; }}
 .schema-info {{ background: #fff8dc; padding: 10px 14px; border: 1px solid #d4b86a; border-radius: 4px; font-size: 12.5px; margin: 12px 0; }}
 textarea.json {{ width: 100%; min-height: 240px; font-family: ui-monospace, SFMono-Regular, monospace; font-size: 13px; padding: 10px; border: 2px solid #2563eb; border-radius: 4px; }}
 textarea.json.invalid {{ border-color: #dc2626; }}
 textarea.json.valid {{ border-color: #16a34a; }}
 .status {{ font-size: 13px; margin-top: 4px; }}
 .status.invalid {{ color: #dc2626; }}
 .status.valid {{ color: #16a34a; }}
 .progress {{ position: fixed; top: 10px; right: 10px; background: white; padding: 8px 14px; border: 1px solid #2563eb; border-radius: 4px; font-size: 13px; z-index: 100; }}
 button.export {{ padding: 12px 24px; background: #2563eb; color: white; border: none; border-radius: 6px; cursor: pointer; font-size: 16px; }}
 button.export:disabled {{ background: #999; cursor: not-allowed; }}
 details {{ margin: 8px 0; }}
 summary {{ cursor: pointer; font-weight: 600; color: #2563eb; font-size: 13px; }}
 details[open] summary {{ margin-bottom: 8px; }}
 .seed-btn {{ font-size: 11px; padding: 3px 8px; border: 1px solid #ccc; background: white; cursor: pointer; border-radius: 3px; margin-left: 8px; }}
</style>
</head>
<body>
<h1>NAC paper — human spot-check (prompt-format, n=100)</h1>
<div class="schema-info">
<strong>Task:</strong> for each question, you receive the same SYSTEM and USER prompts the 4 LLM judges saw. Output a JSON object matching this schema:
<pre style="margin: 8px 0; font-size: 12px;">{schema}</pre>
The textarea below each question accepts JSON. Live validation: green border when valid, red when malformed. Progress saves automatically to localStorage.
</div>

<div class="progress" id="progress">0 / 100</div>
<div id="items"></div>

<div style="text-align: center; margin: 30px 0;">
  <button class="export" id="exportBtn" disabled onclick="exportJSON()">Export grades (JSON) — finish all to enable</button>
</div>

<script>
const SAMPLE = {data};
const STORAGE_KEY = "nac_spotcheck_prompts_v1";
const SCHEMA_DIMS = ["correctness","completeness","faithfulness","relevance"];

function loadGrades() {{
  try {{ return JSON.parse(localStorage.getItem(STORAGE_KEY) || "{{}}"); }}
  catch(e) {{ return {{}}; }}
}}
function saveGrades(g) {{ localStorage.setItem(STORAGE_KEY, JSON.stringify(g)); }}
let grades = loadGrades();

function escapeHtml(s) {{
  return (s||"").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}}

function validate(jsonText) {{
  if (!jsonText.trim()) return {{valid: false, msg: "empty"}};
  let obj;
  try {{ obj = JSON.parse(jsonText); }}
  catch(e) {{ return {{valid: false, msg: "JSON parse error: " + e.message}}; }}
  if (!obj.scores) return {{valid: false, msg: "missing 'scores' object"}};
  for (const d of SCHEMA_DIMS) {{
    const v = obj.scores[d];
    if (typeof v !== "number" || !Number.isInteger(v) || v < 1 || v > 5) {{
      return {{valid: false, msg: `scores.${{d}} must be integer 1-5 (got ${{JSON.stringify(v)}})`}};
    }}
  }}
  if (!obj.reasoning) return {{valid: false, msg: "missing 'reasoning' object"}};
  for (const d of SCHEMA_DIMS) {{
    if (typeof obj.reasoning[d] !== "string" || !obj.reasoning[d].trim()) {{
      return {{valid: false, msg: `reasoning.${{d}} must be a non-empty string`}};
    }}
  }}
  if (typeof obj.average_score !== "number") return {{valid: false, msg: "missing/invalid 'average_score'"}};
  if (typeof obj.summary !== "string" || !obj.summary.trim()) return {{valid: false, msg: "missing 'summary'"}};
  // Optional sanity: check average matches scores
  const expected = SCHEMA_DIMS.reduce((s,d) => s + obj.scores[d], 0) / 4;
  if (Math.abs(obj.average_score - expected) > 0.01) {{
    return {{valid: true, msg: `valid (note: average_score ${{obj.average_score}} ≠ mean of scores ${{expected}}; will be auto-corrected on export)`}};
  }}
  return {{valid: true, msg: "valid"}};
}}

function seedTemplate(seq) {{
  const tpl = {{
    "reasoning": {{
      "correctness": "...",
      "completeness": "...",
      "faithfulness": "...",
      "relevance": "..."
    }},
    "scores": {{
      "correctness": 0,
      "completeness": 0,
      "faithfulness": 0,
      "relevance": 0
    }},
    "average_score": 0.0,
    "summary": "..."
  }};
  const ta = document.querySelector(`textarea[data-seq="${{seq}}"]`);
  if (ta) {{
    ta.value = JSON.stringify(tpl, null, 2);
    onJsonChange(seq, ta);
  }}
}}

function renderItems() {{
  const root = document.getElementById("items");
  root.innerHTML = "";
  SAMPLE.forEach(it => {{
    const div = document.createElement("div");
    div.className = "item";
    div.innerHTML = `
      <div class="meta">#${{it.seq}} / ${{SAMPLE.length}} &nbsp;·&nbsp; condition=${{it.condition}} &nbsp;·&nbsp; ${{it.res_id}} ${{it.qid}} (${{it.qtype}})</div>

      <details>
        <summary>SYSTEM prompt (rubric — same for every question, click to expand)</summary>
        <div class="promptbox">${{escapeHtml(it.system_prompt)}}</div>
      </details>

      <div class="label">USER prompt (this question's content)</div>
      <div class="promptbox user">${{escapeHtml(it.user_prompt)}}</div>

      <div class="label">Your output JSON <button class="seed-btn" onclick="seedTemplate(${{it.seq}})">insert blank template</button></div>
      <textarea class="json" data-seq="${{it.seq}}" placeholder='paste/type JSON here matching the schema (click "insert blank template" if you want a starting point)' oninput="onJsonChange(${{it.seq}}, this)"></textarea>
      <div class="status" id="status_${{it.seq}}">empty</div>
    `;
    root.appendChild(div);
  }});
  // Restore saved
  Object.keys(grades).forEach(seq => {{
    const ta = document.querySelector(`textarea[data-seq="${{seq}}"]`);
    if (ta && grades[seq]) {{
      ta.value = grades[seq];
      onJsonChange(parseInt(seq), ta);
    }}
  }});
  updateProgress();
}}

function onJsonChange(seq, ta) {{
  grades[seq] = ta.value;
  saveGrades(grades);
  const v = validate(ta.value);
  ta.classList.remove("valid", "invalid");
  const status = document.getElementById(`status_${{seq}}`);
  status.classList.remove("valid", "invalid");
  if (!ta.value.trim()) {{
    status.innerText = "empty";
  }} else if (v.valid) {{
    ta.classList.add("valid");
    status.classList.add("valid");
    status.innerText = "✓ " + v.msg;
  }} else {{
    ta.classList.add("invalid");
    status.classList.add("invalid");
    status.innerText = "✗ " + v.msg;
  }}
  updateProgress();
}}

function updateProgress() {{
  const complete = SAMPLE.filter(it => {{
    const v = grades[it.seq];
    if (!v) return false;
    return validate(v).valid;
  }}).length;
  document.getElementById("progress").innerText = `${{complete}} / ${{SAMPLE.length}}`;
  document.getElementById("exportBtn").disabled = complete < SAMPLE.length;
}}

function exportJSON() {{
  const out = SAMPLE.map(it => {{
    let parsed = null;
    try {{ parsed = JSON.parse(grades[it.seq] || ""); }} catch(e) {{}}
    if (parsed) {{
      // Auto-correct average_score
      const dims = ["correctness","completeness","faithfulness","relevance"];
      parsed.average_score = dims.reduce((s,d) => s + (parsed.scores[d]||0), 0) / 4;
    }}
    return {{
      seq: it.seq, condition: it.condition, res_id: it.res_id,
      qid: it.qid, qtype: it.qtype,
      output: parsed,
      // Flatten for compatibility with analyze_human_spotcheck.py
      scores: parsed ? parsed.scores : null,
      note: parsed ? parsed.summary : "",
    }};
  }});
  const blob = new Blob([JSON.stringify(out, null, 2)], {{type: "application/json"}});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "human_grades.json";
  a.click();
}}

renderItems();
</script>
</body>
</html>
"""
    out_html = OUT / "grade_promptformat.html"
    out_html.write_text(html, encoding="utf-8")
    print(f"Wrote {out_html}")


if __name__ == "__main__":
    main()
