"""Build the 100-question human spot-check sampling table + HTML grading UI.

Stratification:
  - 5 conditions × 20 questions each = 100 total
    Conditions sampled: team1, team6 orig, LCGT, medspaCy, plus ONE of NAC variants
    (team6 NAC@0.85+pol — we want a NAC vs orig comparison signal)
  - Within each condition: stratify by question type (7 types) — proportional
  - Within each (condition, type): random sample, seed=42

For each sampled item, copy the same 4 fields the LLM judge sees:
  question, transcript, gold_answer, generated_answer
plus the current LLM-ensemble score (NOT shown to grader; used for blinding/comparison).

Output:
  nac_paper/results/spotcheck/sample.json   — 100 entries with all fields
  nac_paper/results/spotcheck/grade.html    — single-file UI; grader fills 4×100 = 400 scores
                                              and clicks "Export JSON"
"""
import glob
import json
import random
import re
from collections import defaultdict
from pathlib import Path

random.seed(42)

OUT = Path("/home/ruiding/Hackathon2026/nac_paper/results/spotcheck")
OUT.mkdir(parents=True, exist_ok=True)

BUNDLE = Path("/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/src/Clinical_KG_OS_LLM/transcripts")

# 5 conditions to sample from (20 each = 100 total)
CONDITIONS = [
    ("team1_orig",
     "/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/eval_runs/team1/qa_results",
     "/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/eval_runs/team1/judge_scores"),
    ("team6_orig",
     "/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/eval_runs/team6/qa_results",
     "/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/eval_runs/team6/judge_scores"),
    ("team6_NAC0.85",
     "/home/ruiding/Hackathon2026/nac_paper/results/nac_eval/team6/qa_results",
     "/home/ruiding/Hackathon2026/nac_paper/results/nac_eval/team6/judge_scores"),
    ("LCGT",
     "/home/ruiding/Hackathon2026/nac_paper/results/baselines/lcgt/eval/qa_results",
     "/home/ruiding/Hackathon2026/nac_paper/results/baselines/lcgt/eval/judge_scores"),
    ("medspaCy",
     "/home/ruiding/Hackathon2026/nac_paper/results/baselines/medspacy/eval/qa_results",
     "/home/ruiding/Hackathon2026/nac_paper/results/baselines/medspacy/eval/judge_scores"),
]

PER_CONDITION = 20


def load_condition(cond_name, qa_dir, judge_dir):
    """Returns list of dicts, one per (res_id, qid) for this condition."""
    items = []
    for pt_dir in sorted(Path(qa_dir).iterdir()):
        if not pt_dir.is_dir():
            continue
        res_id = pt_dir.name
        ans_file = pt_dir / f"{res_id}_answers.json"
        if not ans_file.exists():
            continue
        for ans in json.load(open(ans_file)):
            qid = ans["id"]
            ens_path = Path(judge_dir) / f"{res_id}_{qid}_ensemble_result.json"
            if not ens_path.exists():
                continue
            ens = json.load(open(ens_path))
            items.append({
                "condition": cond_name,
                "res_id": res_id,
                "qid": qid,
                "qtype": ans.get("type", ""),
                "question": ans["question"],
                "generated": ans["answer"],
                "llm_ensemble": ens["ensemble"],
                "llm_per_model": ens.get("per_model", {}),
            })
    return items


def stratified_sample(items, n_target):
    """Sample n_target items, balanced across qtype."""
    by_qtype = defaultdict(list)
    for it in items:
        by_qtype[it["qtype"]].append(it)
    qtypes = sorted(by_qtype)
    per_qtype = n_target // len(qtypes)
    remainder = n_target - per_qtype * len(qtypes)
    out = []
    for i, qt in enumerate(qtypes):
        n = per_qtype + (1 if i < remainder else 0)
        pool = by_qtype[qt]
        if len(pool) <= n:
            out.extend(pool)
        else:
            out.extend(random.sample(pool, n))
    return out


def main():
    # Cache transcripts and gold answers per patient
    transcripts = {}
    gold_by_pt = {}
    for pt_dir in sorted(BUNDLE.iterdir()):
        if not pt_dir.is_dir():
            continue
        rid = pt_dir.name
        txt = pt_dir / f"{rid}.txt"
        if txt.exists():
            transcripts[rid] = txt.read_text(encoding="utf-8")
        gp = pt_dir / f"{rid}_standard_answer.json"
        if gp.exists():
            gold_by_pt[rid] = {q["id"]: q for q in json.load(open(gp))}

    sample = []
    print("Building stratified sample…")
    for cond_name, qa_dir, judge_dir in CONDITIONS:
        if not Path(qa_dir).exists():
            print(f"  {cond_name}: NOT FOUND at {qa_dir}; skipping")
            continue
        all_items = load_condition(cond_name, qa_dir, judge_dir)
        print(f"  {cond_name}: {len(all_items)} total items, sampling {PER_CONDITION}")
        picks = stratified_sample(all_items, PER_CONDITION)
        for it in picks:
            it["transcript"] = transcripts.get(it["res_id"], "")
            it["gold_answer"] = gold_by_pt.get(it["res_id"], {}).get(it["qid"], {}).get("gold_answer", "")
        sample.extend(picks)

    random.shuffle(sample)
    # Assign sequential numbers
    for i, it in enumerate(sample, 1):
        it["seq"] = i

    print(f"\nTotal sampled: {len(sample)}")
    out_json = OUT / "sample.json"
    out_json.write_text(json.dumps(sample, indent=2, ensure_ascii=False))
    print(f"Saved {out_json}")

    # ── Build HTML grading UI ──
    # Inline the sample data; minimal vanilla JS; export-to-JSON button.
    html = build_html(sample)
    out_html = OUT / "grade.html"
    out_html.write_text(html, encoding="utf-8")
    print(f"Saved {out_html}")
    print(f"\nOpen {out_html} in a browser to grade.")


def build_html(sample):
    # Compact embed: just what the grader needs. Hide LLM scores.
    light_sample = [
        {
            "seq": it["seq"],
            "condition": it["condition"],
            "res_id": it["res_id"],
            "qid": it["qid"],
            "qtype": it["qtype"],
            "question": it["question"],
            "transcript": it["transcript"],
            "gold_answer": it["gold_answer"],
            "generated": it["generated"],
        }
        for it in sample
    ]
    data_json = json.dumps(light_sample, ensure_ascii=False)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>NAC paper — Human spot-check grading</title>
<style>
 body {{ font-family: -apple-system, BlinkMacSystemFont, sans-serif; max-width: 1100px; margin: 20px auto; padding: 0 20px; line-height: 1.55; color: #222; }}
 h1 {{ font-size: 22px; }}
 .item {{ border: 1px solid #ddd; border-radius: 6px; padding: 16px; margin: 18px 0; background: #fafafa; }}
 .meta {{ font-size: 12px; color: #888; margin-bottom: 8px; }}
 .label {{ font-weight: 600; margin-top: 12px; color: #444; font-size: 13px; text-transform: uppercase; letter-spacing: 0.5px; }}
 pre {{ background: #fff; border: 1px solid #e5e5e5; padding: 8px 10px; border-radius: 4px; max-height: 320px; overflow-y: auto; white-space: pre-wrap; font-size: 13px; }}
 .scoring {{ display: grid; grid-template-columns: 130px 1fr; gap: 8px 12px; margin-top: 12px; align-items: center; }}
 .dim-name {{ font-weight: 600; }}
 .scale-buttons label {{ display: inline-block; padding: 6px 12px; margin-right: 4px; border: 1px solid #ccc; border-radius: 4px; cursor: pointer; background: #fff; font-size: 13px; }}
 .scale-buttons label:hover {{ background: #eef; }}
 .scale-buttons input[type=radio] {{ display: none; }}
 .scale-buttons input[type=radio]:checked + span {{ font-weight: bold; }}
 .scale-buttons label:has(input:checked) {{ background: #2563eb; color: white; border-color: #2563eb; }}
 .progress {{ position: fixed; top: 10px; right: 10px; background: white; padding: 8px 14px; border: 1px solid #2563eb; border-radius: 4px; font-size: 13px; }}
 button.export {{ padding: 12px 24px; background: #2563eb; color: white; border: none; border-radius: 6px; cursor: pointer; font-size: 16px; }}
 button.export:disabled {{ background: #999; cursor: not-allowed; }}
 .rubric {{ background: #fff8dc; padding: 12px 16px; border: 1px solid #d4b86a; border-radius: 6px; margin-bottom: 20px; font-size: 13px; }}
 .reasoning {{ width: 100%; min-height: 50px; font-family: inherit; font-size: 13px; padding: 6px; border: 1px solid #ccc; border-radius: 4px; }}
</style>
</head>
<body>
<h1>NAC paper human spot-check (n=100)</h1>
<div class="rubric">
<strong>Score each dimension 1–5</strong> (same rubric as the LLM judges):
<ul style="margin: 4px 0;">
  <li><b>Correctness</b>: factual accuracy vs Gold Answer (5=all correct, 1=mostly wrong)</li>
  <li><b>Completeness</b>: coverage of Gold Answer key points (5=100%, 3=50-79%, 1=&lt;20%)</li>
  <li><b>Faithfulness</b>: grounded in transcript / no hallucination (5=all verifiable, 1=fabricated)</li>
  <li><b>Relevance</b>: addresses the question (5=focused, 1=off-topic)</li>
</ul>
Optional: add a one-line note for each item if you spot something interesting (e.g., "wrong organ").
</div>

<div class="progress" id="progress">0 / 100</div>

<div id="items"></div>

<div style="text-align: center; margin: 30px 0;">
  <button class="export" id="exportBtn" disabled onclick="exportJSON()">Export grades (JSON) — finish all to enable</button>
</div>

<script>
const SAMPLE = {data_json};
const DIMS = ["correctness", "completeness", "faithfulness", "relevance"];
const STORAGE_KEY = "nac_spotcheck_grades_v1";

function loadGrades() {{
  try {{ return JSON.parse(localStorage.getItem(STORAGE_KEY) || "{{}}"); }}
  catch(e) {{ return {{}}; }}
}}
function saveGrades(g) {{ localStorage.setItem(STORAGE_KEY, JSON.stringify(g)); }}

let grades = loadGrades();

function renderItems() {{
  const root = document.getElementById("items");
  root.innerHTML = "";
  SAMPLE.forEach((it, idx) => {{
    const itemId = it.seq;
    const div = document.createElement("div");
    div.className = "item";
    div.innerHTML = `
      <div class="meta">#${{itemId}} / ${{SAMPLE.length}} &nbsp;·&nbsp; condition=${{it.condition}} &nbsp;·&nbsp; ${{it.res_id}} ${{it.qid}} (${{it.qtype}})</div>
      <div class="label">Question</div><pre>${{escapeHtml(it.question)}}</pre>
      <div class="label">Source transcript</div><pre>${{escapeHtml(it.transcript)}}</pre>
      <div class="label">Gold answer</div><pre>${{escapeHtml(it.gold_answer)}}</pre>
      <div class="label">Generated answer</div><pre>${{escapeHtml(it.generated)}}</pre>
      <div class="scoring">
        ${{DIMS.map(d => `
          <div class="dim-name">${{d}}</div>
          <div class="scale-buttons" data-item="${{itemId}}" data-dim="${{d}}">
            ${{[1,2,3,4,5].map(v => `
              <label><input type="radio" name="${{itemId}}_${{d}}" value="${{v}}" onchange="onScore(${{itemId}},'${{d}}',${{v}})"><span>${{v}}</span></label>
            `).join("")}}
          </div>
        `).join("")}}
        <div class="dim-name">note (optional)</div>
        <textarea class="reasoning" data-item="${{itemId}}" oninput="onNote(${{itemId}}, this.value)"></textarea>
      </div>
    `;
    root.appendChild(div);
  }});
  // Restore saved
  Object.keys(grades).forEach(seq => {{
    const g = grades[seq];
    DIMS.forEach(d => {{
      if (g[d]) {{
        const r = document.querySelector(`input[name="${{seq}}_${{d}}"][value="${{g[d]}}"]`);
        if (r) r.checked = true;
      }}
    }});
    if (g.note) {{
      const t = document.querySelector(`textarea[data-item="${{seq}}"]`);
      if (t) t.value = g.note;
    }}
  }});
  updateProgress();
}}

function escapeHtml(s) {{
  return (s||"").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}}

function onScore(seq, dim, value) {{
  grades[seq] = grades[seq] || {{}};
  grades[seq][dim] = value;
  saveGrades(grades);
  updateProgress();
}}
function onNote(seq, txt) {{
  grades[seq] = grades[seq] || {{}};
  grades[seq].note = txt;
  saveGrades(grades);
}}

function updateProgress() {{
  const complete = SAMPLE.filter(it => {{
    const g = grades[it.seq] || {{}};
    return DIMS.every(d => g[d]);
  }}).length;
  document.getElementById("progress").innerText = `${{complete}} / ${{SAMPLE.length}}`;
  document.getElementById("exportBtn").disabled = complete < SAMPLE.length;
}}

function exportJSON() {{
  const out = SAMPLE.map(it => {{
    const g = grades[it.seq] || {{}};
    return {{ seq: it.seq, condition: it.condition, res_id: it.res_id, qid: it.qid,
             qtype: it.qtype, scores: {{
               correctness: g.correctness, completeness: g.completeness,
               faithfulness: g.faithfulness, relevance: g.relevance,
             }}, note: g.note || "" }};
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


if __name__ == "__main__":
    main()
