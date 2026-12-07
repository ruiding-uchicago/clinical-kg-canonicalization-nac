"""
Run 4-LLM judge ensemble on dual-index answers.

For each (team, RES, Q): call gpt-5.2, claude-sonnet-4-5, gemini-3-flash-preview,
grok-4-1-fast-reasoning with the same rubric used by the baseline pipeline.
Save per-judge JSON and ensemble averages.

Total calls = 5 teams * 20 patients * 7 questions * 4 judges = 2800.
"""

import argparse
import concurrent.futures
import json
import time
from pathlib import Path
from threading import Lock

from pydantic import BaseModel, Field
from typing import Literal

ROOT = Path("/home/ruiding/Hackathon2026/nac_paper/2026may17_newexp_dual_index_retrieval")
ANSWERS_DIR = ROOT / "data" / "dual_index_answers"
JUDGE_DIR = ROOT / "data" / "dual_index_judge_scores"
BUNDLE = Path("/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/src/Clinical_KG_OS_LLM/transcripts")
API_KEYS_PATH = Path("/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/api_keys.json")

with open(API_KEYS_PATH) as f:
    api_keys = json.load(f)

API_TIMEOUT = 180
MAX_WORKERS = 4          # judges-within-one-question parallel
QUESTION_WORKERS = 4     # parallel across questions
NUM_TRIALS = 1  # baseline used 1 trial

print_lock = Lock()


def safe_print(*a, **k):
    with print_lock:
        print(*a, **k, flush=True)


class ReasoningDetails(BaseModel):
    correctness: str = Field(description="Step-by-step analysis of factual accuracy vs Gold Answer")
    completeness: str = Field(description="List key points covered vs missed from Gold Answer")
    faithfulness: str = Field(description="Verify claims against transcript, check for hallucination")
    relevance: str = Field(description="Assess how well answer addresses the question")


class EvaluationScores(BaseModel):
    correctness: Literal[1, 2, 3, 4, 5]
    completeness: Literal[1, 2, 3, 4, 5]
    faithfulness: Literal[1, 2, 3, 4, 5]
    relevance: Literal[1, 2, 3, 4, 5]


class EvaluationResult(BaseModel):
    reasoning: ReasoningDetails
    scores: EvaluationScores
    average_score: float
    summary: str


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

CLAUDE_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {
            "type": "object",
            "properties": {
                "correctness": {"type": "string"},
                "completeness": {"type": "string"},
                "faithfulness": {"type": "string"},
                "relevance": {"type": "string"},
            },
            "required": ["correctness", "completeness", "faithfulness", "relevance"],
            "additionalProperties": False,
        },
        "scores": {
            "type": "object",
            "properties": {
                "correctness": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
                "completeness": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
                "faithfulness": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
                "relevance": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
            },
            "required": ["correctness", "completeness", "faithfulness", "relevance"],
            "additionalProperties": False,
        },
        "average_score": {"type": "number"},
        "summary": {"type": "string"},
    },
    "required": ["reasoning", "scores", "average_score", "summary"],
    "additionalProperties": False,
}


def build_user_prompt(question, transcript, gold, generated):
    return f"""## Question
{question}

## Source Transcript
{transcript}

## Gold Answer
{gold}

## Generated Answer
{generated}

Please evaluate the Generated Answer according to the rubric."""


def evaluate_gpt(user_prompt):
    from openai import OpenAI
    client = OpenAI(api_key=api_keys["openai"])
    response = client.responses.parse(
        model="gpt-5.2",
        input=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        text_format=EvaluationResult,
        reasoning={"effort": "high"},
    )
    return response.output_parsed.model_dump()


def evaluate_claude(user_prompt):
    import anthropic
    client = anthropic.Anthropic(api_key=api_keys["anthropic"])
    response = client.messages.create(
        model="claude-sonnet-4-5-20250929",
        max_tokens=4096,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_prompt}],
        output_config={"format": {"type": "json_schema", "schema": CLAUDE_SCHEMA}},
    )
    return json.loads(response.content[0].text)


def evaluate_gemini(user_prompt):
    from google import genai
    client = genai.Client(api_key=api_keys["gemini"])
    full = SYSTEM_PROMPT + "\n\n" + user_prompt
    response = client.models.generate_content(
        model="gemini-3-flash-preview",
        contents=full,
        config={
            "response_mime_type": "application/json",
            "response_json_schema": EvaluationResult.model_json_schema(),
        },
    )
    return EvaluationResult.model_validate_json(response.text).model_dump()


def evaluate_grok(user_prompt):
    from xai_sdk import Client as XAIClient
    from xai_sdk.chat import system, user
    client = XAIClient(api_key=api_keys["xai"])
    chat = client.chat.create(model="grok-4-1-fast-reasoning")
    chat.append(system(SYSTEM_PROMPT))
    chat.append(user(user_prompt))
    _, result = chat.parse(EvaluationResult)
    return result.model_dump()


EVALUATORS = {
    "gpt": evaluate_gpt,
    "claude": evaluate_claude,
    "gemini": evaluate_gemini,
    "grok": evaluate_grok,
}


def run_single_trial(args):
    res_id, qid, model, trial, user_prompt, out_dir = args
    trial_path = out_dir / f"{res_id}_{qid}_{model}_trial{trial}_result.json"
    if trial_path.exists():
        try:
            r = json.load(open(trial_path))
            return (model, trial, r)
        except Exception:
            pass

    import threading
    result_container = [None]
    err_container = [None]

    def call():
        try:
            result_container[0] = EVALUATORS[model](user_prompt)
        except Exception as e:
            err_container[0] = e

    th = threading.Thread(target=call)
    th.start()
    th.join(timeout=API_TIMEOUT)
    if th.is_alive():
        safe_print(f"    {model}: TIMEOUT")
        return (model, trial, None)
    if err_container[0]:
        safe_print(f"    {model}: ERROR {err_container[0]}")
        return (model, trial, None)
    r = result_container[0]
    if r:
        with open(trial_path, "w") as f:
            json.dump(r, f, indent=2, ensure_ascii=False)
        safe_print(f"    {model} trial{trial}: {r['average_score']:.2f}")
    return (model, trial, r)


def evaluate_question(res_id, qid, gold_q, gen_a, transcript, out_dir, models, trials):
    user_prompt = build_user_prompt(gold_q["question"], transcript, gold_q["gold_answer"], gen_a["answer"])

    tasks = []
    for m in models:
        for t in range(1, trials + 1):
            tasks.append((res_id, qid, m, t, user_prompt, out_dir))

    results = {m: {"trials": [], "avg_scores": {}} for m in models}
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(run_single_trial, t): t for t in tasks}
        for fut in concurrent.futures.as_completed(futs):
            m, tr, r = fut.result()
            if r:
                results[m]["trials"].append(r)

    for m in models:
        trs = results[m]["trials"]
        if trs:
            for dim in ["correctness", "completeness", "faithfulness", "relevance"]:
                results[m]["avg_scores"][dim] = sum(t["scores"][dim] for t in trs) / len(trs)
            results[m]["avg_scores"]["average"] = sum(t["average_score"] for t in trs) / len(trs)
    return results


def run_team(team, res_ids=None, questions=None, models=None):
    models = models or list(EVALUATORS.keys())
    answers_root = ANSWERS_DIR / team
    if not answers_root.exists():
        safe_print(f"NO answers for {team}, skip")
        return

    out_dir = JUDGE_DIR / team
    out_dir.mkdir(parents=True, exist_ok=True)

    patient_dirs = sorted([d for d in answers_root.iterdir() if d.is_dir()])
    if res_ids:
        patient_dirs = [d for d in patient_dirs if d.name in res_ids]

    safe_print(f"\n=== JUDGING {team} ({len(patient_dirs)} patients) ===")

    for pd in patient_dirs:
        rid = pd.name
        ans_path = pd / f"{rid}_answers.json"
        if not ans_path.exists():
            continue
        gens = json.load(open(ans_path))
        if questions:
            gens = [g for g in gens if g["id"] in questions]
        gold_path = BUNDLE / rid / f"{rid}_standard_answer.json"
        tx_path = BUNDLE / rid / f"{rid}.txt"
        gold_qs = {g["id"]: g for g in json.load(open(gold_path))}
        transcript = tx_path.read_text(encoding="utf-8")

        question_args = []
        for g in gens:
            qid = g["id"]
            gold = gold_qs.get(qid)
            if not gold:
                continue
            ens_path = out_dir / f"{rid}_{qid}_ensemble_result.json"
            if ens_path.exists():
                continue
            question_args.append((rid, qid, gold, g, transcript, ens_path))

        def _do_question(arg):
            rid_, qid_, gold_, gen_a_, transcript_, ens_path_ = arg
            ans_text = (gen_a_.get("answer") or "").strip()
            if not ans_text or ans_text.startswith("[ERROR"):
                safe_print(f"  [{rid_} {qid_}] empty answer -> auto 1.0")
                zero = {
                    "reasoning": {k: "Empty answer." for k in ["correctness", "completeness", "faithfulness", "relevance"]},
                    "scores": {"correctness": 1, "completeness": 1, "faithfulness": 1, "relevance": 1},
                    "average_score": 1.0,
                    "summary": "Empty answer.",
                }
                for m in models:
                    for tr in range(1, NUM_TRIALS + 1):
                        json.dump(zero, open(out_dir / f"{rid_}_{qid_}_{m}_trial{tr}_result.json", "w"), indent=2)
                ens = {
                    "res_id": rid_, "qid": qid_, "question_type": gold_.get("type", ""),
                    "per_model": {m: {"correctness": 1.0, "completeness": 1.0, "faithfulness": 1.0, "relevance": 1.0, "average": 1.0} for m in models},
                    "ensemble": {"correctness": 1.0, "completeness": 1.0, "faithfulness": 1.0, "relevance": 1.0, "average": 1.0},
                }
                json.dump(ens, open(ens_path_, "w"), indent=2)
                return
            t0 = time.time()
            res = evaluate_question(rid_, qid_, gold_, gen_a_, transcript_, out_dir, models, NUM_TRIALS)
            elapsed = time.time() - t0
            ens_scores = {}
            for dim in ["correctness", "completeness", "faithfulness", "relevance", "average"]:
                vals = [res[m]["avg_scores"].get(dim, 0) for m in models if res[m]["avg_scores"]]
                if vals:
                    ens_scores[dim] = sum(vals) / len(vals)
            ens = {
                "res_id": rid_, "qid": qid_, "question_type": gold_.get("type", ""),
                "per_model": {m: res[m]["avg_scores"] for m in models},
                "ensemble": ens_scores,
            }
            json.dump(ens, open(ens_path_, "w"), indent=2)
            safe_print(f"  [{rid_} {qid_}] ensemble {ens_scores.get('average', 0):.2f} ({elapsed:.1f}s)")

        if question_args:
            with concurrent.futures.ThreadPoolExecutor(max_workers=QUESTION_WORKERS) as ex:
                futs = [ex.submit(_do_question, a) for a in question_args]
                for f in concurrent.futures.as_completed(futs):
                    try:
                        f.result()
                    except Exception as e:
                        safe_print(f"  QUESTION TASK FAILED: {e}")
        continue

        # legacy: unreachable, but kept for reference if needed
        for g in gens:
            qid = g["id"]
            gold = gold_qs.get(qid)
            if not gold:
                continue
            ens_path = out_dir / f"{rid}_{qid}_ensemble_result.json"
            if ens_path.exists():
                continue

            ans_text = (g.get("answer") or "").strip()
            if not ans_text or ans_text.startswith("[ERROR"):
                safe_print(f"  [{rid} {qid}] empty answer -> auto 1.0")
                zero = {
                    "reasoning": {k: "Empty answer." for k in ["correctness", "completeness", "faithfulness", "relevance"]},
                    "scores": {"correctness": 1, "completeness": 1, "faithfulness": 1, "relevance": 1},
                    "average_score": 1.0,
                    "summary": "Empty answer.",
                }
                for m in models:
                    for tr in range(1, NUM_TRIALS + 1):
                        json.dump(zero, open(out_dir / f"{rid}_{qid}_{m}_trial{tr}_result.json", "w"), indent=2)
                ens = {
                    "res_id": rid,
                    "qid": qid,
                    "question_type": gold.get("type", ""),
                    "per_model": {m: {"correctness": 1.0, "completeness": 1.0, "faithfulness": 1.0, "relevance": 1.0, "average": 1.0} for m in models},
                    "ensemble": {"correctness": 1.0, "completeness": 1.0, "faithfulness": 1.0, "relevance": 1.0, "average": 1.0},
                }
                json.dump(ens, open(ens_path, "w"), indent=2)
                continue

            safe_print(f"  [{rid} {qid}] judging...")
            t0 = time.time()
            res = evaluate_question(rid, qid, gold, g, transcript, out_dir, models, NUM_TRIALS)
            elapsed = time.time() - t0

            ens_scores = {}
            for dim in ["correctness", "completeness", "faithfulness", "relevance", "average"]:
                vals = [res[m]["avg_scores"].get(dim, 0) for m in models if res[m]["avg_scores"]]
                if vals:
                    ens_scores[dim] = sum(vals) / len(vals)
            ens = {
                "res_id": rid,
                "qid": qid,
                "question_type": gold.get("type", ""),
                "per_model": {m: res[m]["avg_scores"] for m in models},
                "ensemble": ens_scores,
            }
            json.dump(ens, open(ens_path, "w"), indent=2)
            safe_print(f"  [{rid} {qid}] ensemble {ens_scores.get('average', 0):.2f} ({elapsed:.1f}s)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--teams", nargs="+", default=["team1", "team2", "team3", "team4", "team5"])
    p.add_argument("--res-ids", nargs="+", default=None)
    p.add_argument("--questions", nargs="+", default=None)
    p.add_argument("--models", nargs="+", default=None)
    args = p.parse_args()
    for t in args.teams:
        run_team(t, args.res_ids, args.questions, args.models)


if __name__ == "__main__":
    main()
