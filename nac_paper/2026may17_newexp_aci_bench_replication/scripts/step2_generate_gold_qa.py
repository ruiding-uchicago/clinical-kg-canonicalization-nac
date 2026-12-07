#!/usr/bin/env python3
"""
Generate 7-question gold QA per ACI transcript using 3-way LLM consensus.

Approach (cost-conscious — single shot per (transcript, qtype, model)):
  1. For each transcript and each of 7 qtypes, GPT-5.2 generates ONE question
     (deterministic, structured prompt).
  2. For each (transcript, question), 3 LLMs (gpt-5.2, claude-sonnet-4-5,
     gemini-3-flash-preview) each produce a gold answer in parallel.
  3. We compute pairwise embedding similarity between the 3 answers using
     BGE-M3. We define "consensus" as 2 of 3 pairs having cosine >= 0.70.
       - If consensus: take the answer whose mean similarity to the other two
         is highest as the canonical gold answer.
       - Else: flag the question as low_confidence_gold and exclude it from
         primary analysis.

Output:
  data/aci_transcripts/ACI*/ACI*_answers.json  (only those that passed consensus)
  data/aci_transcripts/ACI*/ACI*_qa_debug.json (all 3 answers + sims for audit)
  data/aci_transcripts/_qa_consensus_summary.json
"""
from __future__ import annotations
import json
import re
import sys
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = Path(__file__).resolve().parent.parent
TRANSCRIPT_DIR = ROOT / "data" / "aci_transcripts"
API_KEYS = json.loads((Path("/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal") / "api_keys.json").read_text())

QTYPES = [
    "symptom_recall",
    "diagnostic_reasoning",
    "clinical_plan",
    "treatment_inventory",
    "temporal_progression",
    "risk_factors",
    "ruled_out",
]

QTYPE_DESCRIPTIONS = {
    "symptom_recall": "What specific symptoms did the patient report or deny? Include character/duration/associated features and explicit denials.",
    "diagnostic_reasoning": "What evidence supports the doctor's diagnostic conclusion? Include positive findings and ruled-out alternatives.",
    "clinical_plan": "What is the doctor's complete management plan (medications, follow-up, instructions, tests)?",
    "treatment_inventory": "What medications/treatments was the patient already on or did the doctor newly prescribe? Include dose changes.",
    "temporal_progression": "Describe the chronological progression of the patient's symptoms from onset to the visit.",
    "risk_factors": "What risk factors (history, social, family, occupational) were identified and how do they relate to the presentation?",
    "ruled_out": "What conditions were considered and ruled out? Include the rationale (tests, denials, findings).",
}

QUESTION_GEN_PROMPT = """You are a clinical QA designer creating ONE evaluation question for a clinical encounter transcript.

TRANSCRIPT:
{transcript}

QUESTION TYPE: {qtype}
QUESTION INTENT: {qdesc}

Write ONE specific, detailed question targeting this transcript's content for the given type. The question must:
- Be answerable directly from the transcript (no outside knowledge required)
- Reference concrete details from the encounter
- Be in the style of clinical case questions (1-2 sentences, ~30-50 words)
- NOT include the answer

Output ONLY the question text, no preamble, no quotation marks.
"""

ANSWER_GEN_PROMPT = """You are a clinical expert producing a reference answer for a clinical QA evaluation.

TRANSCRIPT:
{transcript}

QUESTION ({qtype}):
{question}

Write a precise, complete reference answer based STRICTLY on the transcript. Cite turn_ids in square brackets like [P-7] or [D-12]. Do not add information not in the transcript. Keep the answer focused (target 80-200 words). Do not hedge.

Output ONLY the answer text, no preamble.
"""


# ─────────────────── LLM CLIENTS (deterministic) ───────────────────
def call_gpt(prompt: str) -> str:
    from openai import OpenAI
    client = OpenAI(api_key=API_KEYS["openai"])
    r = client.responses.create(
        model="gpt-5.2",
        input=[{"role": "user", "content": prompt}],
        reasoning={"effort": "low"},
    )
    return (r.output_text or "").strip()


def call_claude(prompt: str) -> str:
    import anthropic
    client = anthropic.Anthropic(api_key=API_KEYS["anthropic"])
    r = client.messages.create(
        model="claude-sonnet-4-5-20250929",
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    )
    return r.content[0].text.strip()


def call_gemini(prompt: str) -> str:
    from google import genai
    client = genai.Client(api_key=API_KEYS["gemini"])
    r = client.models.generate_content(
        model="gemini-3-flash-preview",
        contents=prompt,
        config={"temperature": 0.0, "max_output_tokens": 1024},
    )
    return (r.text or "").strip()


CALLERS = {"gpt": call_gpt, "claude": call_claude, "gemini": call_gemini}


# ─────────────────── EMBEDDINGS ───────────────────
_embed = None
def get_embed():
    global _embed
    if _embed is None:
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding
        print("[step2] loading BGE-M3 ...", flush=True)
        _embed = HuggingFaceEmbedding(model_name="BAAI/bge-m3")
    return _embed


def cosine(a, b):
    import numpy as np
    a = np.asarray(a); b = np.asarray(b)
    n = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / n) if n > 0 else 0.0


# ─────────────────── MAIN PER-TRANSCRIPT ───────────────────
def process_transcript(tdir: Path, summary: dict, cost_tracker: dict):
    aci_id = tdir.name
    transcript = (tdir / f"{aci_id}.txt").read_text()
    answers_out_path = tdir / f"{aci_id}_answers.json"
    debug_out_path = tdir / f"{aci_id}_qa_debug.json"

    # Resumability: if already done, skip
    if answers_out_path.exists() and debug_out_path.exists():
        existing = json.loads(answers_out_path.read_text())
        summary[aci_id] = {
            "passed": len(existing),
            "low_confidence": 7 - len(existing),
            "cached": True,
        }
        print(f"  [{aci_id}] cached ({len(existing)}/7)")
        return

    # 1) generate 7 questions in parallel
    print(f"  [{aci_id}] generating 7 questions ...", flush=True)
    questions = {}

    def gen_q(qtype):
        prompt = QUESTION_GEN_PROMPT.format(
            transcript=transcript, qtype=qtype, qdesc=QTYPE_DESCRIPTIONS[qtype],
        )
        return qtype, call_gpt(prompt)

    with ThreadPoolExecutor(max_workers=4) as ex:
        for qtype, q in ex.map(gen_q, QTYPES):
            questions[qtype] = q

    # 2) for each question, get 3 LLM answers in parallel
    debug_entries = []
    accepted_answers = []
    embed = get_embed()
    for i, qtype in enumerate(QTYPES, start=1):
        question = questions[qtype]
        print(f"    Q{i} {qtype}: generating 3 answers ...", flush=True)
        tasks = []
        ans = {}
        with ThreadPoolExecutor(max_workers=3) as ex:
            futs = {ex.submit(CALLERS[m], ANSWER_GEN_PROMPT.format(
                transcript=transcript, qtype=qtype, question=question)): m for m in CALLERS}
            for fut in as_completed(futs):
                m = futs[fut]
                try:
                    ans[m] = fut.result()
                except Exception as e:
                    print(f"      {m} ERROR: {e}", flush=True)
                    ans[m] = ""

        # Embed + pairwise cosine
        valid_models = [m for m in ans if ans[m]]
        if len(valid_models) < 3:
            verdict = "low_confidence_missing_model"
            pairwise = {}
            chosen = None
        else:
            embs = embed.get_text_embedding_batch([ans[m] for m in valid_models])
            pairwise = {}
            sums = {m: 0.0 for m in valid_models}
            n_passed = 0
            for i_, mi in enumerate(valid_models):
                for j_, mj in enumerate(valid_models):
                    if j_ <= i_: continue
                    s = cosine(embs[i_], embs[j_])
                    pairwise[f"{mi}__{mj}"] = round(s, 4)
                    sums[mi] += s; sums[mj] += s
                    if s >= 0.70:
                        n_passed += 1
            if n_passed >= 2:
                chosen = max(valid_models, key=lambda m: sums[m])
                verdict = "consensus"
            else:
                chosen = None
                verdict = "low_confidence_diverge"

        debug_entries.append({
            "qtype": qtype, "question": question, "answers": ans,
            "pairwise_cosine": pairwise, "verdict": verdict,
            "chosen_model": chosen,
        })
        if verdict == "consensus":
            accepted_answers.append({
                "id": f"Q{i}",
                "type": qtype,
                "question": question,
                "gold_answer": ans[chosen],
                "_consensus_model": chosen,
                "_pairwise_cosine": pairwise,
            })

    answers_out_path.write_text(json.dumps(accepted_answers, indent=2, ensure_ascii=False))
    debug_out_path.write_text(json.dumps(debug_entries, indent=2, ensure_ascii=False))
    summary[aci_id] = {
        "passed": len(accepted_answers),
        "low_confidence": 7 - len(accepted_answers),
        "cached": False,
    }
    print(f"  [{aci_id}] {len(accepted_answers)}/7 passed consensus")


def main():
    summary = {}
    cost_tracker = {}
    tdirs = sorted([d for d in TRANSCRIPT_DIR.iterdir() if d.is_dir() and d.name.startswith("ACI")])
    for tdir in tdirs:
        try:
            process_transcript(tdir, summary, cost_tracker)
        except Exception as e:
            print(f"  [{tdir.name}] FATAL: {e}", flush=True)
            summary[tdir.name] = {"error": str(e)}

    total_passed = sum(v.get("passed", 0) for v in summary.values())
    total_low = sum(v.get("low_confidence", 0) for v in summary.values())
    summary_path = TRANSCRIPT_DIR / "_qa_consensus_summary.json"
    summary_path.write_text(json.dumps({
        "per_transcript": summary,
        "total_passed": total_passed,
        "total_low_confidence": total_low,
        "low_conf_rate": round(total_low / max(1, total_low + total_passed), 4),
    }, indent=2))
    print(f"\nTOTAL passed:       {total_passed}/140")
    print(f"TOTAL low-conf:    {total_low}/140")
    print(f"Low-conf rate:     {100*total_low/max(1,total_low+total_passed):.1f}%")
    if total_low / max(1, total_low + total_passed) > 0.30:
        print("\n!!! Low-confidence rate > 30%. STOP — see plan step 2 BLOCKED rule.")


if __name__ == "__main__":
    main()
