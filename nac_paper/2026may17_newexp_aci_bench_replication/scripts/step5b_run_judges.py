#!/usr/bin/env python3
"""
Run the 4-LLM judge ensemble on every (condition, ACI_id, question, generated_answer).

Judges: gpt-5.2, claude-sonnet-4-5, gemini-3-flash-preview, grok-4-1-fast-reasoning.
Single trial per (judge, question, condition) to stay within budget.

Total calls = 3 conditions × 131 questions × 4 judges = 1572 calls.

Output:
  results/judge_scores/<condition>/<ACI_id>/<ACI_id>_<Q>_<judge>_result.json
  results/_cost_step5b.json with running cost.
"""
from __future__ import annotations
import json
import os
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock

ROOT = Path(__file__).resolve().parent.parent
TRANSCRIPT_DIR = ROOT / "data" / "aci_transcripts"
QA_BASE = ROOT / "results" / "qa_generated"
OUT_BASE = ROOT / "results" / "judge_scores"
COST_FILE = ROOT / "results" / "_cost_step5b.json"
COST_FILE.parent.mkdir(parents=True, exist_ok=True)

API_KEYS = json.loads(Path("/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/api_keys.json").read_text())

CONDITIONS = ["original", "canon085", "nac085pol"]
JUDGES = ["gpt", "claude", "gemini", "grok"]
MAX_WORKERS = 8
API_TIMEOUT = 120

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

Output a single JSON object with these exact keys:
{
  "scores": {"correctness": int, "completeness": int, "faithfulness": int, "relevance": int},
  "average_score": float,
  "summary": "one sentence"
}
Use 1-5 integers. Compute average_score as the mean. Output ONLY JSON."""


def build_user_prompt(question, transcript, gold, gen):
    return (
        f"## Question\n{question}\n\n## Source Transcript\n{transcript}\n\n"
        f"## Gold Answer\n{gold}\n\n## Generated Answer\n{gen}\n\n"
        "Please evaluate the Generated Answer according to the rubric. Output ONLY JSON."
    )


cost_lock = Lock()
total_cost = [0.0]
n_calls = [0]
print_lock = Lock()


def safe_print(*a, **kw):
    with print_lock:
        print(*a, **kw, flush=True)


def parse_json(text: str) -> dict:
    import re as _re
    text = text.strip()
    # strip code fences
    if text.startswith("```"):
        parts = text.split("```")
        if len(parts) >= 2:
            inner = parts[1]
            if inner.lstrip().startswith("json"):
                inner = inner.lstrip()[4:]
            text = inner.strip()
    try:
        return json.loads(text)
    except Exception:
        m = _re.search(r"\{[\s\S]*\}", text)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                return None
    return None


# ── Judges ──
def judge_gpt(user_prompt):
    from openai import OpenAI
    client = OpenAI(api_key=API_KEYS["openai"])
    r = client.responses.create(
        model="gpt-5.2",
        input=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        reasoning={"effort": "low"},
    )
    # gpt-5 series doesn't return usage with this signature directly, estimate later
    return parse_json(r.output_text or ""), 0.0


def judge_claude(user_prompt):
    import anthropic
    client = anthropic.Anthropic(api_key=API_KEYS["anthropic"])
    r = client.messages.create(
        model="claude-sonnet-4-5-20250929",
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_prompt}],
    )
    return parse_json(r.content[0].text), 0.0


def judge_gemini(user_prompt):
    from google import genai
    client = genai.Client(api_key=API_KEYS["gemini"])
    full = SYSTEM_PROMPT + "\n\n" + user_prompt
    r = client.models.generate_content(
        model="gemini-3-flash-preview",
        contents=full,
        config={"response_mime_type": "application/json", "temperature": 0.0},
    )
    return parse_json(r.text or ""), 0.0


def judge_grok(user_prompt):
    from xai_sdk import Client
    from xai_sdk.chat import system, user
    client = Client(api_key=API_KEYS["xai"])
    chat = client.chat.create(model="grok-4-1-fast-reasoning")
    chat.append(system(SYSTEM_PROMPT))
    chat.append(user(user_prompt + "\n\nOutput ONLY the JSON object."))
    r = chat.sample()
    return parse_json(r.content), 0.0


JUDGE_FN = {
    "gpt": judge_gpt,
    "claude": judge_claude,
    "gemini": judge_gemini,
    "grok": judge_grok,
}


def run_one(task):
    cond, aci_id, qrec, gen_answer, transcript, judge = task
    qid = qrec["id"]
    out_dir = OUT_BASE / cond / aci_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{aci_id}_{qid}_{judge}.json"
    if out_path.exists():
        return judge, "cached"
    user_prompt = build_user_prompt(qrec["question"], transcript, qrec["gold_answer"], gen_answer)
    # threading-based timeout via signal alarm not portable; use raw call but expect provider timeouts
    import threading
    rb = {"ok": None, "err": None}

    def call():
        try:
            rb["ok"], _ = JUDGE_FN[judge](user_prompt)
        except Exception as e:
            rb["err"] = str(e)

    th = threading.Thread(target=call)
    th.start()
    th.join(API_TIMEOUT)
    if th.is_alive():
        return judge, f"TIMEOUT_{API_TIMEOUT}s"
    if rb["err"]:
        return judge, f"ERR: {rb['err'][:80]}"
    result = rb["ok"]
    if not result or "scores" not in result:
        return judge, "NO_JSON"
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    with cost_lock:
        n_calls[0] += 1
    return judge, "ok"


def main():
    tasks = []
    for cond in CONDITIONS:
        for tdir in sorted(TRANSCRIPT_DIR.iterdir()):
            if not tdir.is_dir() or not tdir.name.startswith("ACI"):
                continue
            aci_id = tdir.name
            gold_path = tdir / f"{aci_id}_answers.json"
            if not gold_path.exists(): continue
            gold = json.loads(gold_path.read_text())
            if not gold: continue
            tx = (tdir / f"{aci_id}.txt").read_text()
            gen_path = QA_BASE / cond / aci_id / f"{aci_id}_answers.json"
            if not gen_path.exists():
                print(f"  WARNING: missing {gen_path}")
                continue
            gens = {g["id"]: g for g in json.loads(gen_path.read_text())}
            for qrec in gold:
                gen = gens.get(qrec["id"])
                if not gen: continue
                for judge in JUDGES:
                    tasks.append((cond, aci_id, qrec, gen["answer"], tx, judge))

    print(f"[step5b] total judge calls planned: {len(tasks)}", flush=True)
    summary = {"ok": 0, "cached": 0, "fail": 0, "by_judge": {j: {"ok": 0, "cached": 0, "fail": 0} for j in JUDGES}}
    t_start = time.time()
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(run_one, t): t for t in tasks}
        done = 0
        for fut in as_completed(futs):
            judge, status = fut.result()
            if status == "ok":
                summary["ok"] += 1; summary["by_judge"][judge]["ok"] += 1
            elif status == "cached":
                summary["cached"] += 1; summary["by_judge"][judge]["cached"] += 1
            else:
                summary["fail"] += 1; summary["by_judge"][judge]["fail"] += 1
            done += 1
            if done % 50 == 0 or done == len(tasks):
                el = time.time() - t_start
                safe_print(f"  ... {done}/{len(tasks)}  ok={summary['ok']} cached={summary['cached']} fail={summary['fail']}  elapsed={el:.0f}s")
    COST_FILE.write_text(json.dumps({
        "n_tasks_planned": len(tasks),
        "summary": summary,
        "elapsed_s": round(time.time() - t_start, 1),
    }, indent=2))
    print(f"\n[step5b] DONE. {summary}")


if __name__ == "__main__":
    main()
