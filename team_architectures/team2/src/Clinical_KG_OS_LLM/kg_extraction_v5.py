"""
KG Extraction Pipeline v5 — Node/Edge with Doctor Review
=========================================================
Six-stage pipeline per transcript:
  1. Node extract         (LLM): single pass, all 7 node types
  2. Node doctor review   (LLM): clinician critiques node list
  3. Node refine          (LLM): apply critique to nodes
  4. Edge extract         (LLM): given refined nodes, extract 6 edge types
  5. Edge doctor review   (LLM): clinician critiques edge list
  6. Edge refine          (LLM): apply critique to edges

Usage:
    uv run python -m Clinical_KG_OS_LLM.kg_extraction_v5 --output ./my_kg_v5
    uv run python -m Clinical_KG_OS_LLM.kg_extraction_v5 --output ./my_kg_v5 --res-ids RES0198 RES0199
"""

import json
import re
import argparse
import time
from pathlib import Path

from Clinical_KG_OS_LLM.paths import transcripts_dir

# === Configuration ===
TRANSCRIPT_DIR = transcripts_dir()
MAX_RETRIES = 3
OPENROUTER_MODEL = "z-ai/glm-4.7-flash"
OUTPUT_SUFFIX = "v5"


# =====================================================
# Prompts
# =====================================================

NODE_EXTRACT_PROMPT = """Extract clinical knowledge-graph NODES from the transcript below.

## Node types (use ONLY these 7):
- SYMPTOM: patient-reported or observed findings (cough, shortness of breath, fatigue, headache). Include explicitly denied symptoms, named as "absent X" or "no X".
- DIAGNOSIS: named conditions, active / suspected / ruled out (pneumonia, COVID-19, COPD exacerbation)
- TREATMENT: medications, therapies, management actions (Tylenol, inhaler, self-isolation, hydration, lifestyle modification)
- PROCEDURE: tests, exams, imaging (physical exam, chest X-ray, COVID swab, blood work, auscultation)
- LOCATION: anatomical body parts (chest, throat, sinuses, behind left knee). Do NOT use non-anatomical locations (home, work, daycare).
- MEDICAL_HISTORY: pre-existing conditions, risk factors, family history, exposures (diabetes, smoking history, sick contact exposure, past ER visits)
- LAB_RESULT: measured values or concrete test results (temperature 101 F, oxygen saturation 95%, positive COVID swab)

## Rules:
- Every node must be grounded in a specific transcript quote.
- turn_id must be in "P-X" or "D-X" format (from [P-1], [D-39] in transcript).
- Node IDs must be "N_001", "N_002", ... numbered in order.
- Be thorough. Extract every clinically meaningful item.

TRANSCRIPT:
{transcript}

## Output JSON only in this exact shape:
{{
  "nodes": [
    {{"id": "N_001", "text": "dry cough", "type": "SYMPTOM", "evidence": "[P-3] I have this dry cough", "turn_id": "P-3"}}
  ]
}}

Output ONLY valid JSON."""


NODE_DOCTOR_REVIEW_PROMPT = """You are an experienced clinician reviewing a medical scribe's work. The scribe extracted a list of clinical entities (nodes) from a patient-doctor transcript. Your job is to find concrete problems.

TRANSCRIPT:
{transcript}

EXTRACTED NODES:
{nodes_json}

## Review for each of these issues, using transcript quotes:
1. Missing clinically important entities — symptoms, medications, procedures, diagnoses, exposures, or history the scribe skipped.
2. Wrong type — e.g., a medication labeled DIAGNOSIS, a body part labeled SYMPTOM.
3. Wrong granularity or naming — raw adjectives instead of noun phrases (e.g., "red" instead of "redness"), fragments, run-on descriptions.
4. Non-clinical noise that should be removed — towns, relatives, employers, generic time spans, containers, logistics.
5. Denied items that should be named "absent X" or "no X".
6. Anatomical LOCATION nodes that are actually non-anatomical (e.g., "home", "daycare", "work").

Write your review as a numbered list of concrete issues. Each issue should name what is wrong and, when possible, quote the transcript turn.
Output plain text. Do not output JSON."""


NODE_REFINE_PROMPT = """You are correcting a clinical entity list based on the clinician's review.

TRANSCRIPT:
{transcript}

ORIGINAL NODES:
{nodes_json}

CLINICIAN'S REVIEW:
{critique}

## Produce the corrected node list:
- Add every missing entity the clinician pointed out.
- Fix every wrong type, wrong name, or wrong granularity.
- Remove every non-clinical item.
- Use ONLY these 7 types: SYMPTOM, DIAGNOSIS, TREATMENT, PROCEDURE, LOCATION, MEDICAL_HISTORY, LAB_RESULT.
- Denied symptoms and denied history should be named "absent X" or "no X".
- Every node must have transcript evidence and a turn_id in "P-X" / "D-X" format.
- Renumber IDs as N_001, N_002, ... from scratch.

## Output JSON only:
{{
  "nodes": [
    {{"id": "N_001", "text": "...", "type": "...", "evidence": "...", "turn_id": "..."}}
  ]
}}

Output ONLY valid JSON."""


EDGE_EXTRACT_PROMPT = """Extract clinical RELATIONSHIPS (edges) between the nodes below, grounded in the transcript.

TRANSCRIPT:
{transcript}

NODES:
{nodes_listing}

## Edge types (use ONLY these 6):
- CAUSES: a risk factor or exposure causes a condition (smoking CAUSES COPD; daycare exposure CAUSES viral infection)
- INDICATES: a symptom indicates a diagnosis (cough INDICATES pneumonia; green sputum INDICATES respiratory infection)
- LOCATED_AT: a symptom or condition is located at a body part (chest pain LOCATED_AT chest)
- RULES_OUT: a procedure or negative finding rules out a diagnosis (COVID swab RULES_OUT COVID-19)
- TAKEN_FOR: a treatment is taken for a condition or symptom (insulin TAKEN_FOR diabetes; Tylenol TAKEN_FOR fever)
- CONFIRMS: a procedure or lab result confirms a diagnosis (positive swab CONFIRMS COVID-19; elevated BNP CONFIRMS heart failure)

## Rules:
- source_id and target_id must be node IDs exactly as listed above.
- Every edge must be supported by a transcript quote.
- Do not invent edges that the transcript does not support.
- A single node can participate in multiple edges. One symptom may INDICATE several candidate diagnoses.

## Output JSON only:
{{
  "edges": [
    {{"source_id": "N_005", "target_id": "N_012", "type": "INDICATES", "evidence": "[D-22] ...", "turn_id": "D-22"}}
  ]
}}

Output ONLY valid JSON."""


EDGE_DOCTOR_REVIEW_PROMPT = """You are an experienced clinician reviewing a medical scribe's extracted relationships between clinical entities.

TRANSCRIPT:
{transcript}

NODES:
{nodes_listing}

EXTRACTED EDGES:
{edges_json}

## Review for each of these issues, using transcript quotes:
1. Missing clinically meaningful relationships — e.g., symptom -> diagnosis, treatment -> condition, exposure -> disease, test -> ruled-out diagnosis, lab -> confirmed diagnosis.
2. Edges not supported by the transcript — relationships the scribe invented.
3. Wrong edge type — e.g., used INDICATES when CAUSES is correct.
4. Reversed direction — source and target swapped.
5. Source or target ID that is not in the node list.

Write your review as a numbered list of concrete issues. Each issue should name what is wrong and, when possible, quote the transcript turn.
Output plain text. Do not output JSON."""


EDGE_REFINE_PROMPT = """You are correcting an edge list based on the clinician's review.

TRANSCRIPT:
{transcript}

NODES:
{nodes_listing}

ORIGINAL EDGES:
{edges_json}

CLINICIAN'S REVIEW:
{critique}

## Produce the corrected edge list:
- Add every missing edge the clinician pointed out.
- Remove every unsupported edge.
- Fix every wrong edge type and every reversed direction.
- Use ONLY these 6 edge types: CAUSES, INDICATES, LOCATED_AT, RULES_OUT, TAKEN_FOR, CONFIRMS.
- source_id and target_id must be node IDs exactly from the node list above.
- Every edge must have transcript evidence and a turn_id in "P-X" / "D-X" format.

## Output JSON only:
{{
  "edges": [
    {{"source_id": "...", "target_id": "...", "type": "...", "evidence": "...", "turn_id": "..."}}
  ]
}}

Output ONLY valid JSON."""


# =====================================================
# Model Client
# =====================================================

class OpenRouterClient:
    """Client for OpenRouter API."""

    def __init__(self, api_key: str, model: str = OPENROUTER_MODEL):
        from openai import OpenAI
        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key
        )
        self.model = model

    def generate(self, prompt: str) -> tuple:
        """Generate response. Returns (content, usage_dict)."""
        for attempt in range(MAX_RETRIES):
            try:
                stream = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    stream=True
                )

                content = ""
                last_chunk = None
                for chunk in stream:
                    last_chunk = chunk
                    delta = chunk.choices[0].delta
                    if delta.content:
                        content += delta.content

                usage = None
                if last_chunk and hasattr(last_chunk, 'usage') and last_chunk.usage:
                    u = last_chunk.usage
                    usage = {
                        "prompt_tokens": u.prompt_tokens,
                        "completion_tokens": u.completion_tokens,
                    }

                if content:
                    return content, usage

            except Exception as e:
                print(f"(error: {e}, retry {attempt + 1})", end=" ", flush=True)
                time.sleep(2 ** attempt)

        return "", None


def get_client(api_keys: dict) -> OpenRouterClient:
    key = api_keys.get("openrouter")
    if not key:
        raise SystemExit("api_keys.json must contain a non-empty \"openrouter\" key")
    return OpenRouterClient(key, OPENROUTER_MODEL)


# =====================================================
# Utilities
# =====================================================

def read_transcript(file_path: Path) -> str:
    with open(file_path, 'r') as f:
        return f.read()


def extract_json_from_response(response_text: str) -> dict:
    """Extract JSON from LLM response, with graceful fallback."""
    try:
        return json.loads(response_text)
    except json.JSONDecodeError:
        pass

    if response_text.strip().startswith('```'):
        parts = response_text.split('```')
        if len(parts) >= 2:
            inner = parts[1]
            if inner.startswith('json'):
                inner = inner[4:]
            inner = inner.strip()
            try:
                return json.loads(inner)
            except json.JSONDecodeError:
                pass

    json_match = re.search(r'\{[\s\S]*\}', response_text)
    if json_match:
        json_str = json_match.group(0)
        try:
            return json.loads(json_str)
        except json.JSONDecodeError:
            fixed = re.sub(r',(\s*[}\]])', r'\1', json_str)
            try:
                return json.loads(fixed)
            except json.JSONDecodeError:
                pass

    return None


def add_usage(total: dict, u: dict):
    if u:
        total["prompt_tokens"] += u.get("prompt_tokens", 0)
        total["completion_tokens"] += u.get("completion_tokens", 0)


def format_nodes_listing(nodes: list) -> str:
    """Render nodes as a compact listing for prompts."""
    lines = []
    for n in nodes:
        lines.append(f"  {n.get('id','?')}: [{n.get('type','?')}] {n.get('text','')}")
    return "\n".join(lines)


def validate_edges(nodes: list, edges: list) -> list:
    """Drop edges that reference unknown node IDs."""
    node_ids = {n["id"] for n in nodes}
    return [e for e in edges
            if e.get("source_id") in node_ids and e.get("target_id") in node_ids]


def get_transcript_files():
    files = []
    for res_dir in sorted(TRANSCRIPT_DIR.glob("RES*")):
        if res_dir.is_dir():
            txt_file = res_dir / f"{res_dir.name}.txt"
            if txt_file.exists():
                files.append(txt_file)
    return files


# =====================================================
# Stage runners
# =====================================================

def run_node_extract(transcript: str, client: OpenRouterClient) -> tuple:
    prompt = NODE_EXTRACT_PROMPT.format(transcript=transcript)
    content, usage = client.generate(prompt)
    if not content:
        return [], usage
    data = extract_json_from_response(content)
    nodes = data.get("nodes", []) if data else []
    return nodes, usage


def run_node_doctor_review(transcript: str, nodes: list, client: OpenRouterClient) -> tuple:
    nodes_json = json.dumps(nodes, indent=2, ensure_ascii=False)
    prompt = NODE_DOCTOR_REVIEW_PROMPT.format(transcript=transcript, nodes_json=nodes_json)
    content, usage = client.generate(prompt)
    return content or "", usage


def run_node_refine(transcript: str, nodes: list, critique: str, client: OpenRouterClient) -> tuple:
    nodes_json = json.dumps(nodes, indent=2, ensure_ascii=False)
    prompt = NODE_REFINE_PROMPT.format(transcript=transcript, nodes_json=nodes_json, critique=critique)
    content, usage = client.generate(prompt)
    if not content:
        return nodes, usage
    data = extract_json_from_response(content)
    if not data or "nodes" not in data:
        return nodes, usage
    return data["nodes"], usage


def run_edge_extract(transcript: str, nodes: list, client: OpenRouterClient) -> tuple:
    nodes_listing = format_nodes_listing(nodes)
    prompt = EDGE_EXTRACT_PROMPT.format(transcript=transcript, nodes_listing=nodes_listing)
    content, usage = client.generate(prompt)
    if not content:
        return [], usage
    data = extract_json_from_response(content)
    edges = data.get("edges", []) if data else []
    return edges, usage


def run_edge_doctor_review(transcript: str, nodes: list, edges: list, client: OpenRouterClient) -> tuple:
    nodes_listing = format_nodes_listing(nodes)
    edges_json = json.dumps(edges, indent=2, ensure_ascii=False)
    prompt = EDGE_DOCTOR_REVIEW_PROMPT.format(
        transcript=transcript, nodes_listing=nodes_listing, edges_json=edges_json
    )
    content, usage = client.generate(prompt)
    return content or "", usage


def run_edge_refine(transcript: str, nodes: list, edges: list, critique: str,
                    client: OpenRouterClient) -> tuple:
    nodes_listing = format_nodes_listing(nodes)
    edges_json = json.dumps(edges, indent=2, ensure_ascii=False)
    prompt = EDGE_REFINE_PROMPT.format(
        transcript=transcript,
        nodes_listing=nodes_listing,
        edges_json=edges_json,
        critique=critique
    )
    content, usage = client.generate(prompt)
    if not content:
        return edges, usage
    data = extract_json_from_response(content)
    if not data or "edges" not in data:
        return edges, usage
    return data["edges"], usage


# =====================================================
# Main pipeline per transcript
# =====================================================

def extract_v5(transcript: str, client: OpenRouterClient) -> tuple:
    total = {"prompt_tokens": 0, "completion_tokens": 0}

    # Stage 1: node extract
    print("N1..", end="", flush=True)
    nodes, u = run_node_extract(transcript, client)
    add_usage(total, u)
    if not nodes:
        print("FAILED at node_extract")
        return None, total

    # Stage 2: doctor review of nodes
    print("N2..", end="", flush=True)
    node_critique, u = run_node_doctor_review(transcript, nodes, client)
    add_usage(total, u)

    # Stage 3: node refine
    print("N3..", end="", flush=True)
    if node_critique.strip():
        nodes, u = run_node_refine(transcript, nodes, node_critique, client)
        add_usage(total, u)
    print(f"[{len(nodes)}n]", end=" ", flush=True)

    # Stage 4: edge extract
    print("E1..", end="", flush=True)
    edges, u = run_edge_extract(transcript, nodes, client)
    add_usage(total, u)

    # Stage 5: doctor review of edges
    print("E2..", end="", flush=True)
    edge_critique, u = run_edge_doctor_review(transcript, nodes, edges, client)
    add_usage(total, u)

    # Stage 6: edge refine
    print("E3..", end="", flush=True)
    if edge_critique.strip():
        edges, u = run_edge_refine(transcript, nodes, edges, edge_critique, client)
        add_usage(total, u)

    # Drop orphan edges
    edges = validate_edges(nodes, edges)
    print(f"[{len(edges)}e]", flush=True)

    return {"nodes": nodes, "edges": edges}, total


def process_one(txt_path: Path, client: OpenRouterClient, output_dir: Path, suffix: str) -> tuple:
    res_id = txt_path.stem
    output_file = output_dir / f"{res_id}_{suffix}.json"

    if output_file.exists():
        return res_id, "SKIP", 0, 0, None

    try:
        transcript = read_transcript(txt_path)
        print(f"  {res_id}: ", end="", flush=True)
        kg, usage = extract_v5(transcript, client)

        if not kg:
            return res_id, "FAILED", 0, 0, None

        n, e = len(kg.get("nodes", [])), len(kg.get("edges", []))
        kg["_usage"] = usage

        with open(output_file, 'w') as f:
            json.dump(kg, f, indent=2, ensure_ascii=False)

        return res_id, "OK", n, e, usage

    except Exception as ex:
        print(f"ERROR: {ex}")
        return res_id, f"ERROR: {ex}", 0, 0, None


def main():
    parser = argparse.ArgumentParser(description="KG Extraction Pipeline v5 (node/edge with doctor review)")
    parser.add_argument("--output", type=str, required=True,
                        help="Output directory for sub-KG JSON files")
    parser.add_argument("--res-ids", nargs="+", default=None,
                        help="Optional list of patient IDs to process. Processes all if omitted.")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open("api_keys.json") as f:
        api_keys = json.load(f)

    client = get_client(api_keys)
    suffix = OUTPUT_SUFFIX

    transcript_files = get_transcript_files()
    if args.res_ids:
        transcript_files = [f for f in transcript_files if f.parent.name in args.res_ids]

    print("KG Extraction Pipeline v5 (node/edge with doctor review)")
    print(f"Model: {OPENROUTER_MODEL}")
    print(f"Output: {output_dir}")
    print(f"Processing {len(transcript_files)} transcripts")
    print("=" * 60)

    success = 0
    failed = 0
    total_tokens = {"prompt": 0, "completion": 0}
    all_stats = []

    for txt_path in transcript_files:
        res_id, status, nodes, edges, usage = process_one(
            txt_path, client, output_dir, suffix
        )
        if status == "OK":
            success += 1
            if usage:
                total_tokens["prompt"] += usage.get("prompt_tokens", 0)
                total_tokens["completion"] += usage.get("completion_tokens", 0)
                all_stats.append({"res_id": res_id, "nodes": nodes, "edges": edges, **usage})
        elif status == "SKIP":
            print(f"  {res_id}: SKIP (exists)")
            success += 1
        else:
            failed += 1
        time.sleep(0.3)

    stats_file = output_dir / "_stats.json"
    with open(stats_file, 'w') as f:
        json.dump({
            "method": "v5_node_edge_doctor_review",
            "model": OPENROUTER_MODEL,
            "total_tokens": total_tokens,
            "success": success,
            "failed": failed,
            "details": all_stats
        }, f, indent=2)

    print("=" * 60)
    print(f"Done! Success: {success}, Failed: {failed}")
    print(f"Total tokens: {total_tokens['prompt'] + total_tokens['completion']}")
    print(f"Output: {output_dir}/")


if __name__ == "__main__":
    main()
