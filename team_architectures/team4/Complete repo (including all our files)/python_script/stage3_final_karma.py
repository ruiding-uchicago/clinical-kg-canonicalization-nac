"""
Stage 3: Final KG KARMA
=======================
1-Agent final refinement pass on the complete graph (nodes + edges):
  Agent : Final KARMA  (deepseek-r1-distill-qwen-32b)
  - Reviews full graph structure (nodes + edges together)
  - Removes orphan nodes with no clinical value
  - Catches missing edges between connected nodes
  - Final schema + normalization pass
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
INPUT_SUFFIX = "stage2_edges"
OUTPUT_SUFFIX = "stage3_final"

# =============================================================================
# PROMPT
# =============================================================================

AGENT_FINAL_KARMA_PROMPT = """You are a senior clinical knowledge graph architect. You are given a complete Knowledge Graph (nodes + edges) extracted from a patient-doctor clinical transcript.

Your job is to perform a final quality pass on the ENTIRE graph as a connected structure.

═══════════════════════════════════════════════
TASK 1 — STRUCTURAL REVIEW
═══════════════════════════════════════════════
Review nodes and edges TOGETHER as a graph:

1. ORPHAN NODE CHECK:
   - Identify nodes with NO edges connecting them to the rest of the graph.
   - KEEP orphan nodes if they are clinically significant (e.g., a key diagnosis, treatment, or abnormal lab result).
   - DELETE orphan nodes only if they are low-value (e.g., a generic location, a minor negation with no diagnostic relevance).

2. MISSING EDGE CHECK:
   - Look for pairs of nodes that are clearly related based on their text/type but have NO edge between them.
   - Add missing edges ONLY if the relationship is clinically obvious and directly supported by the node texts.
   - Use only allowed types: TAKEN_FOR, RULES_OUT, CAUSES, LOCATED_AT, INDICATES, CONFIRMS.

═══════════════════════════════════════════════
TASK 2 — FINAL NORMALIZATION
═══════════════════════════════════════════════
3. ENTITY CONSISTENCY:
   - Ensure all node texts are consistently normalized (e.g., no mix of "hypertension" and "high blood pressure").
   - Standardize capitalization: diagnoses and medical history → Title Case, symptoms → lowercase.

4. SCHEMA FINAL CHECK:
   - Every node MUST use one of: SYMPTOM | DIAGNOSIS | TREATMENT | PROCEDURE | LOCATION | MEDICAL_HISTORY | LAB_RESULT
   - Every edge type MUST be one of: TAKEN_FOR | RULES_OUT | CAUSES | LOCATED_AT | INDICATES | CONFIRMS

5. EDGE VALIDITY:
   - Remove edges where source_id or target_id no longer exists in the node list.
   - Remove duplicate edges (same source, target, type).

═══════════════════════════════════════════════
CRITICAL RULES
═══════════════════════════════════════════════
- DO NOT hallucinate new nodes or edges without clear justification.
- DO NOT remove clinically significant nodes even if isolated.
- Preserve all node IDs — only reassign at the very end sequentially.
- Final node IDs: "N_001", "N_002", etc.
- Final edge IDs: "E_001", "E_002", etc.

NODES:
{nodes_json}

EDGES:
{edges_json}

Return ONLY valid JSON:
{{
  "nodes": [
    {{"id": "N_001", "text": "Dyspnea", "type": "SYMPTOM", "turn_id": "P-1", "evidence": "I can't catch my breath"}}
  ],
  "edges": [
    {{"id": "E_001", "source_id": "N_001", "target_id": "N_005", "type": "INDICATES", "evidence": "dyspnea / suspected COPD exacerbation"}}
  ]
}}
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

def extract_json(text: str) -> dict | None:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if fence:
        try:
            return json.loads(fence.group(1))
        except json.JSONDecodeError:
            pass

    brace = re.search(r"\{[\s\S]*\}", text)
    if brace:
        try:
            return json.loads(brace.group(0))
        except json.JSONDecodeError:
            pass

    return None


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
        print(f"  {res_id} SKIPPED (no Stage 2 file found)")
        return res_id, "SKIPPED", 0, 0, total_usage

    try:
        with open(input_file, "r", encoding="utf-8") as f:
            stage2_kg = json.load(f)

        nodes = stage2_kg.get("nodes", [])
        edges = stage2_kg.get("edges", [])

        print(f"  {res_id} [{len(nodes)} nodes, {len(edges)} edges] [Final KARMA]...", end=" ", flush=True)

        nodes_json_str = json.dumps(nodes, indent=2)
        edges_json_str = json.dumps(edges, indent=2)

        content, usage = client.generate(
            AGENT_FINAL_KARMA_PROMPT.format(
                nodes_json=nodes_json_str,
                edges_json=edges_json_str
            )
        )
        accumulate_usage(total_usage, usage)

        if not content:
            print("FAILED (empty response)")
            return res_id, "FAILED", 0, 0, total_usage

        kg = extract_json(content)
        if not kg or "nodes" not in kg or "edges" not in kg:
            print("FAILED (bad JSON)")
            return res_id, "FAILED", 0, 0, total_usage

        # Reassign sequential IDs
        final_nodes = []
        id_map = {}  # old_id → new_id
        for i, n in enumerate(kg["nodes"]):
            new_id = f"N_{i:03d}"
            id_map[n.get("id", "")] = new_id
            final_nodes.append({
                "id": new_id,
                "text": n.get("text", ""),
                "type": n.get("type", "UNKNOWN"),
                "turn_id": n.get("turn_id", ""),
                "evidence": n.get("evidence", ""),
            })

        final_edges = []
        seen = set()
        for i, e in enumerate(kg["edges"]):
            src = id_map.get(e.get("source_id", ""), e.get("source_id", ""))
            tgt = id_map.get(e.get("target_id", ""), e.get("target_id", ""))
            key = (src, tgt, e.get("type", ""))
            if key in seen:
                continue
            seen.add(key)
            final_edges.append({
                "id": f"E_{len(final_edges):03d}",
                "source_id": src,
                "target_id": tgt,
                "type": e.get("type", ""),
                "evidence": e.get("evidence", ""),
            })

        final_kg = {
            "nodes": final_nodes,
            "edges": final_edges,
            "_usage": {
                "stage1": stage2_kg.get("_usage", {}).get("stage1", {}),
                "stage2": stage2_kg.get("_usage", {}).get("stage2", {}),
                "stage3": total_usage,
            }
        }

        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(final_kg, f, indent=2, ensure_ascii=False)

        print(f"✓ [{len(final_nodes)} nodes, {len(final_edges)} edges]")
        return res_id, "OK", len(final_nodes), len(final_edges), total_usage

    except Exception as ex:
        print(f"ERROR: {ex}")
        return res_id, f"ERROR: {ex}", 0, 0, total_usage


# =============================================================================
# ENTRY POINT
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Stage 3: Final KG KARMA")
    parser.add_argument("--input", type=str, required=True, help="Stage 2 output directory")
    parser.add_argument("--output", type=str, required=True, help="Stage 3 output directory")
    parser.add_argument("--res-ids", nargs="+", default=None, help="Subset of RES IDs")
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open("api_keys.json") as f:
        api_keys = json.load(f)

    client = get_client(api_keys)

    res_ids = sorted([
        f.stem.replace(f"_{INPUT_SUFFIX}", "")
        for f in input_dir.glob(f"*_{INPUT_SUFFIX}.json")
    ])

    if args.res_ids:
        res_ids = [r for r in res_ids if r in args.res_ids]

    print(f"\nStage 3 | Model: {MODEL} | Patients: {len(res_ids)}")
    print("=" * 70)

    results = []
    for i, res_id in enumerate(res_ids):
        if i > 0:
            time.sleep(15)  # avoid rate limiting
        res_id, status, n_nodes, n_edges, usage = process_one(res_id, input_dir, output_dir, client)
        results.append((res_id, status, n_nodes, n_edges, usage))

    print("\n" + "=" * 70)
    print(f"{'Patient':<12} | {'Status':<8} | {'Nodes':<6} | {'Edges':<6} | {'Prompt tok':<12} | {'Comp tok'}")
    print("-" * 70)
    for res_id, status, n_nodes, n_edges, usage in results:
        pt = usage.get("prompt_tokens", 0)
        ct = usage.get("completion_tokens", 0)
        print(f"{res_id:<12} | {status:<8} | {n_nodes:<6} | {n_edges:<6} | {pt:<12} | {ct}")
    print("=" * 70)


if __name__ == "__main__":
    main()
