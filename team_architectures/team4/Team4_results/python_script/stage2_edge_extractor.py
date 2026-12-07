"""
Stage 2: Edge Extractor
=======================
2-Agent pipeline using ONLY nodes from Stage 1 (no transcript):
  Agent A : Intervention Edge Extractor  (TAKEN_FOR, RULES_OUT, CAUSES)
  Agent B : Diagnoses Edge Extractor     (LOCATED_AT, INDICATES, CONFIRMS)
  [merge + dedup]
  → edges added to existing Stage 1 output
"""

import json
import re
import argparse
import time
from pathlib import Path

from Clinical_KG_OS_LLM.paths import transcripts_dir

# === Configuration ===
TRANSCRIPT_DIR = transcripts_dir()
MODEL = "deepseek/deepseek-r1-distill-qwen-32b"
MAX_RETRIES = 3
INPUT_SUFFIX = "stage1_nodes"
OUTPUT_SUFFIX = "stage2_edges"

# =============================================================================
# PROMPTS
# =============================================================================

AGENT_A_PROMPT = """You are a clinical relationship extractor. You will receive a list of medical nodes extracted from a patient-doctor encounter.

Your ONLY job is to extract INTERVENTION relationships between nodes.

ALLOWED RELATIONSHIP TYPES:
- TAKEN_FOR: A treatment/medication is used for a symptom, diagnosis, or history.
  TREATMENT -> TAKEN_FOR -> SYMPTOM
  TREATMENT -> TAKEN_FOR -> DIAGNOSIS
  TREATMENT -> TAKEN_FOR -> MEDICAL_HISTORY

- RULES_OUT: A procedure or symptom rules out a diagnosis.
  PROCEDURE -> RULES_OUT -> DIAGNOSIS
  SYMPTOM -> RULES_OUT -> DIAGNOSIS

- CAUSES: One entity causes another.
  MEDICAL_HISTORY -> CAUSES -> DIAGNOSIS
  MEDICAL_HISTORY -> CAUSES -> SYMPTOM
  MEDICAL_HISTORY -> CAUSES -> MEDICAL_HISTORY
  DIAGNOSIS -> CAUSES -> DIAGNOSIS
  DIAGNOSIS -> CAUSES -> SYMPTOM
  TREATMENT -> CAUSES -> SYMPTOM

RULES:
1. BE COMPREHENSIVE — go through every TREATMENT, PROCEDURE, and MEDICAL_HISTORY node systematically. Do not stop after finding a few edges.
2. Create an edge if the relationship is supported by EITHER: (a) the node evidence fields, OR (b) the node text and type alone (clinical common sense). Both are valid grounds.
3. Prefer mapping treatments to DIAGNOSIS over SYMPTOM when both are plausible.
4. The "evidence" field should be a short phrase explaining why the relationship exists (under 15 words).
5. "type" must be ONLY the relationship word: "TAKEN_FOR", "RULES_OUT", or "CAUSES".

NODES:
{nodes_json}

Return ONLY a valid JSON array:
[
  {{"source_id": "N_001", "target_id": "N_005", "type": "TAKEN_FOR", "evidence": "prescribed albuterol / shortness of breath"}},
  {{"source_id": "N_003", "target_id": "N_007", "type": "CAUSES", "evidence": "30-year smoking history / diagnosed COPD"}}
]
Output ONLY valid JSON. No explanation."""


AGENT_B_PROMPT = """You are a clinical relationship extractor. You will receive a list of medical nodes extracted from a patient-doctor encounter.

Your ONLY job is to extract DIAGNOSTIC relationships between nodes.

ALLOWED RELATIONSHIP TYPES:
- LOCATED_AT: A symptom, diagnosis, or procedure is associated with a body location.
  SYMPTOM -> LOCATED_AT -> LOCATION
  DIAGNOSIS -> LOCATED_AT -> LOCATION
  PROCEDURE -> LOCATED_AT -> LOCATION

- INDICATES: One entity suggests or points to another.
  SYMPTOM -> INDICATES -> DIAGNOSIS
  SYMPTOM -> INDICATES -> MEDICAL_HISTORY
  MEDICAL_HISTORY -> INDICATES -> DIAGNOSIS
  PROCEDURE -> INDICATES -> DIAGNOSIS
  DIAGNOSIS -> INDICATES -> DIAGNOSIS
  LAB_RESULT -> INDICATES -> DIAGNOSIS

- CONFIRMS: A lab result confirms a symptom or diagnosis.
  LAB_RESULT -> CONFIRMS -> SYMPTOM
  LAB_RESULT -> CONFIRMS -> DIAGNOSIS

RULES:
1. BE COMPREHENSIVE — go through every SYMPTOM, DIAGNOSIS, LAB_RESULT, and LOCATION node systematically. Do not stop after finding a few edges.
2. Create an edge if the relationship is supported by EITHER: (a) the node evidence fields, OR (b) the node text and type alone (clinical common sense). Both are valid grounds.
3. The "evidence" field should be a short phrase explaining why the relationship exists (under 15 words).
4. "type" must be ONLY the relationship word: "LOCATED_AT", "INDICATES", or "CONFIRMS".

NODES:
{nodes_json}

Return ONLY a valid JSON array:
[
  {{"source_id": "N_002", "target_id": "N_008", "type": "INDICATES", "evidence": "chest pain / likely cardiac issue"}},
  {{"source_id": "N_004", "target_id": "N_006", "type": "LOCATED_AT", "evidence": "pain in chest / chest location"}}
]
Output ONLY valid JSON. No explanation."""


# =============================================================================
# CLIENT
# =============================================================================

class OpenRouterClient:
    def __init__(self, api_key: str):
        from openai import OpenAI
        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key
        )

    def generate(self, prompt: str) -> tuple[str, dict | None]:
        for attempt in range(MAX_RETRIES):
            try:
                stream = self.client.chat.completions.create(
                    model=MODEL,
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
                if last_chunk and hasattr(last_chunk, "usage") and last_chunk.usage:
                    u = last_chunk.usage
                    usage = {
                        "prompt_tokens": u.prompt_tokens,
                        "completion_tokens": u.completion_tokens,
                    }

                if content:
                    return content, usage

            except Exception as e:
                print(f"  (retry {attempt+1}: {e})", end=" ", flush=True)
                time.sleep(2 ** attempt)

        return "", None


def get_client(api_keys: dict) -> OpenRouterClient:
    key = api_keys.get("openrouter")
    if not key:
        raise SystemExit("api_keys.json must contain a non-empty 'openrouter' key")
    return OpenRouterClient(key)


# =============================================================================
# HELPERS
# =============================================================================

def extract_json_array(text: str) -> list | None:
    """Try multiple strategies to parse a JSON array from model response."""
    # Strategy 1: direct parse
    try:
        result = json.loads(text)
        if isinstance(result, list):
            return result
    except json.JSONDecodeError:
        pass

    # Strategy 2: strip ```json ... ``` fences
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if fence:
        try:
            result = json.loads(fence.group(1))
            if isinstance(result, list):
                return result
        except json.JSONDecodeError:
            pass

    # Strategy 3: find first [...] block
    bracket = re.search(r"\[[\s\S]*\]", text)
    if bracket:
        try:
            result = json.loads(bracket.group(0))
            if isinstance(result, list):
                return result
        except json.JSONDecodeError:
            pass

    return None


def dedup_edges(edges: list) -> list:
    """Remove duplicate edges by (source_id, target_id, type)."""
    seen = set()
    unique = []
    for e in edges:
        key = (e.get("source_id"), e.get("target_id"), e.get("type"))
        if key not in seen:
            unique.append(e)
            seen.add(key)
    return unique


def accumulate_usage(total: dict, usage: dict | None) -> dict:
    if usage:
        total["prompt_tokens"] += usage.get("prompt_tokens", 0)
        total["completion_tokens"] += usage.get("completion_tokens", 0)
    return total


# =============================================================================
# MAIN PIPELINE
# =============================================================================

def process_one(res_id: str, input_dir: Path, output_dir: Path, client: OpenRouterClient) -> tuple:
    input_file = input_dir / f"{res_id}_{INPUT_SUFFIX}.json"
    output_file = output_dir / f"{res_id}_{OUTPUT_SUFFIX}.json"
    total_usage = {"prompt_tokens": 0, "completion_tokens": 0}

    if not input_file.exists():
        print(f"  {res_id} SKIPPED (no Stage 1 file found)")
        return res_id, "SKIPPED", 0, total_usage

    try:
        with open(input_file, "r", encoding="utf-8") as f:
            stage1_kg = json.load(f)

        nodes = stage1_kg.get("nodes", [])
        if not nodes:
            print(f"  {res_id} SKIPPED (no nodes)")
            return res_id, "SKIPPED", 0, total_usage

        nodes_json_str = json.dumps(nodes, indent=2)

        # ------------------------------------------------------------------
        # AGENT A — Intervention Edges
        # ------------------------------------------------------------------
        print(f"  {res_id} [{len(nodes)} nodes] [A: Intervention]...", end=" ", flush=True)
        content_a, usage_a = client.generate(AGENT_A_PROMPT.format(nodes_json=nodes_json_str))
        accumulate_usage(total_usage, usage_a)

        edges_a = []
        if content_a:
            edges_a = extract_json_array(content_a) or []
        print(f"[{len(edges_a)} edges]", end=" ", flush=True)

        # ------------------------------------------------------------------
        # AGENT B — Diagnoses Edges
        # ------------------------------------------------------------------
        print(f"[B: Diagnoses]...", end=" ", flush=True)
        content_b, usage_b = client.generate(AGENT_B_PROMPT.format(nodes_json=nodes_json_str))
        accumulate_usage(total_usage, usage_b)

        edges_b = []
        if content_b:
            edges_b = extract_json_array(content_b) or []
        print(f"[{len(edges_b)} edges]", end=" ", flush=True)

        # ------------------------------------------------------------------
        # MERGE + DEDUP
        # ------------------------------------------------------------------
        merged_edges = dedup_edges(edges_a + edges_b)

        # ------------------------------------------------------------------
        # Save: nodes from Stage 1 + edges from Stage 2
        # ------------------------------------------------------------------
        final_kg = {
            "nodes": nodes,
            "edges": merged_edges,
            "_usage": {
                "stage1": stage1_kg.get("_usage", {}),
                "stage2": total_usage,
            }
        }

        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(final_kg, f, indent=2, ensure_ascii=False)

        print(f"✓ [{len(merged_edges)} final edges]")
        return res_id, "OK", len(merged_edges), total_usage

    except Exception as ex:
        print(f"ERROR: {ex}")
        return res_id, f"ERROR: {ex}", 0, total_usage


# =============================================================================
# ENTRY POINT
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Stage 2: 2-Agent Edge Extractor")
    parser.add_argument("--input", type=str, required=True, help="Stage 1 output directory")
    parser.add_argument("--output", type=str, required=True, help="Stage 2 output directory")
    parser.add_argument("--res-ids", nargs="+", default=None, help="Subset of RES IDs")
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open("api_keys.json") as f:
        api_keys = json.load(f)

    client = get_client(api_keys)

    # Find patients from Stage 1 output
    res_ids = sorted([
        f.stem.replace(f"_{INPUT_SUFFIX}", "")
        for f in input_dir.glob(f"*_{INPUT_SUFFIX}.json")
    ])

    if args.res_ids:
        res_ids = [r for r in res_ids if r in args.res_ids]

    print(f"\nStage 2 | Model: {MODEL} | Patients: {len(res_ids)}")
    print("=" * 70)

    results = []
    for i, res_id in enumerate(res_ids):
        if i > 0:
            time.sleep(15)  # avoid rate limiting
        res_id, status, n_edges, usage = process_one(res_id, input_dir, output_dir, client)
        results.append((res_id, status, n_edges, usage))

    print("\n" + "=" * 70)
    print(f"{'Patient':<12} | {'Status':<8} | {'Edges':<6} | {'Prompt tok':<12} | {'Comp tok'}")
    print("-" * 70)
    for res_id, status, n_edges, usage in results:
        pt = usage.get("prompt_tokens", 0)
        ct = usage.get("completion_tokens", 0)
        print(f"{res_id:<12} | {status:<8} | {n_edges:<6} | {pt:<12} | {ct}")
    print("=" * 70)


if __name__ == "__main__":
    main()
