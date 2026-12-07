"""
Unified KG Extraction Pipeline
==============================
Extract clinical knowledge graphs from transcripts using a single-pass LLM call
(OpenRouter `z-ai/glm-4.7-flash`).

Usage:
    python kg_extraction.py --output baseline_naive/sub_kgs

After extraction, merge with:
    python dump_graph.py --input baseline_naive/sub_kgs --output baseline_naive/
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
OPENROUTER_MODEL = "qwen/qwen3-14b"
OUTPUT_SUFFIX = "naive_glm"

# === Prompts ===
EXTRACTION_PROMPT = """Extract clinical knowledge graph from transcript.

## NODE TYPES:
- SYMPTOM: Patient-reported or observed symptoms (chest pain, shortness of breath)
- DIAGNOSIS: Active or suspected conditions (COPD exacerbation, pneumonia)
- TREATMENT: Medications, therapies, interventions (Aspirin, Metformin, DASH diet)
- PROCEDURE: Tests, exams, surgeries (ECG, stress test, CT angiography)
- LOCATION: Body parts and anatomical locations (chest, left arm, heart)
- MEDICAL_HISTORY: Pre-existing conditions, risk factors (diabetes, smoking)
- LAB_RESULT: Lab values and vital signs (A1C 7.2%, BP 148/90, BNP elevated)

## EDGE TYPES:
- CAUSES: Risk factor causes condition (smoking CAUSES heart disease)
- INDICATES: Symptom indicates diagnosis (chest pain INDICATES angina)
- LOCATED_AT: Symptom at body location (pain LOCATED_AT chest)
- RULES_OUT: Test rules out condition (ECG RULES_OUT arrhythmia)
- TAKEN_FOR: Treatment for condition (Aspirin TAKEN_FOR angina)
- CONFIRMS: Lab/test confirms diagnosis (elevated BNP CONFIRMS heart failure)

TRANSCRIPT:
{transcript}

## FORMAT REQUIREMENTS:
- Node IDs: "N_001", "N_002", etc.
- turn_id: String format "P-X" or "D-X" (P=Patient, D=Doctor, X=turn number)
  Example: "P-1", "D-39" (from [P-1], [D-39] in transcript)

Output JSON with nodes (id, text, type, evidence, turn_id) and edges (source_id, target_id, type, evidence, turn_id).
Output ONLY valid JSON."""


# === Model Client ===
class OpenRouterClient:
    """Client for OpenRouter API (GLM, etc.)"""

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


# === Utilities ===
def read_transcript(file_path: Path) -> str:
    with open(file_path, 'r') as f:
        return f.read()


def extract_json_from_response(response_text: str) -> dict:
    """Extract JSON from LLM response."""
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
            fixed_json = re.sub(r',(\s*[}\]])', r'\1', json_str)
            try:
                return json.loads(fixed_json)
            except json.JSONDecodeError:
                pass

    return None


def validate_knowledge_graph(kg: dict) -> dict:
    """Validate and fix knowledge graph integrity."""
    if not kg or 'nodes' not in kg or 'edges' not in kg:
        return kg

    node_ids = {node['id'] for node in kg.get('nodes', [])}

    valid_edges = []
    invalid_count = 0

    for edge in kg.get('edges', []):
        source = edge.get('source_id')
        target = edge.get('target_id')
        if source in node_ids and target in node_ids:
            valid_edges.append(edge)
        else:
            invalid_count += 1

    if invalid_count > 0:
        print(f"    Removed {invalid_count} invalid edges")
        kg['edges'] = valid_edges

    return kg


def get_transcript_files():
    """Get all transcript files."""
    files = []
    for res_dir in sorted(TRANSCRIPT_DIR.glob("RES*")):
        if res_dir.is_dir():
            txt_file = res_dir / f"{res_dir.name}.txt"
            if txt_file.exists():
                files.append(txt_file)
    return files


def extract_naive(transcript: str, client: OpenRouterClient) -> tuple:
    """Single-pass naive extraction."""
    prompt = EXTRACTION_PROMPT.format(transcript=transcript)
    content, usage = client.generate(prompt)

    if content:
        kg = extract_json_from_response(content)
        if kg:
            kg = validate_knowledge_graph(kg)
        return kg, usage
    return None, usage


def my_func(transcript: str, client:OpenRouterClient) -> tuple:
    """
    Multi-agent KG extraction pipeline (drop-in for extract_naive).

    Stages
    ------
    1. Segmenter   – 1 LLM call  – splits transcript into thematic chunks
    2. Extractors  – 3 LLM calls – specialist agents (A/B/C) per chunk
                     Agent A: SYMPTOM / DIAGNOSIS / MEDICAL_HISTORY / LAB_RESULT
                     Agent B: TREATMENT / PROCEDURE
                     Agent C: LOCATION + cross-entity relational edges
    3. Critic      – 1 LLM call  – audits draft KG, returns add/remove patch
    4. Merge/dedup – 0 LLM calls – canonical IDs, text-dedup, edge cleanup

    Returns: (kg_dict, usage_dict)  — same contract as extract_naive()
    """
    import json, re

    # ── shared usage accumulator ──────────────────────────────────────────────
    usage_acc = {"prompt_tokens": 0, "completion_tokens": 0}

    # ── inner: fire one LLM call, accumulate tokens ───────────────────────────
    def _call(prompt: str) -> str:
        content, usage = client.generate(prompt)
        print("content: ",content)
        if usage:
            usage_acc["prompt_tokens"]     += usage.get("prompt_tokens", 0)
            usage_acc["completion_tokens"] += usage.get("completion_tokens", 0)
        return content or ""

    # ── inner: robustly extract JSON from LLM output ──────────────────────────
    def _parse_json(text: str):
        try:                                          # 1. direct parse
            return json.loads(text)
        except json.JSONDecodeError:
            pass
        if "```" in text:                             # 2. strip markdown fences
            for part in text.split("```")[1::2]:
                inner = part.strip().lstrip("json").strip()
                try:
                    return json.loads(inner)
                except json.JSONDecodeError:
                    continue
        m = re.search(r'\{[\s\S]*\}', text)          # 3. regex hunt
        if m:
            for candidate in [m.group(0), re.sub(r',(\s*[}\]])', r'\1', m.group(0))]:
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError:
                    pass
        return None

    # ── inner: map turn_id → raw transcript line ──────────────────────────────
    def _turn_map():
        mapping = {}
        for line in transcript.splitlines():
            m = re.match(r'\[([DP]-\d+)\]', line.strip())
            if m:
                mapping[m.group(1)] = line.strip()
        return mapping

    # =========================================================================
    # STAGE 1 — Segmenter
    # =========================================================================
    seg_prompt = (
        "You are a clinical transcript analyst.\n\n"
        "Split the transcript below into semantically cohesive segments.\n"
        "Each segment should cover ONE thematic area, e.g.:\n"
        "  - Chief complaint / presenting symptoms\n"
        "  - Symptom characterisation (onset, duration, quality, modifiers)\n"
        "  - Review of systems\n"
        "  - Past medical / surgical / medication / allergy history\n"
        "  - Social history (occupation, substances, living situation)\n"
        "  - Family history\n"
        "  - Treatment discussion / plan\n\n"
        'Return ONLY valid JSON: {{"segments":[{{"label":"<label>","turns":["P-X","D-X",...]}}]}}\n\n'
        "TRANSCRIPT:\n{transcript}"
    ).format(transcript=transcript)

    tmap = _turn_map()
    parsed_seg = _parse_json(_call(seg_prompt))

    if parsed_seg and "segments" in parsed_seg:
        segments = []
        for s in parsed_seg["segments"]:
            lines = [tmap[t] for t in s.get("turns", []) if t in tmap]
            segments.append({
                "label": s.get("label", "segment"),
                "text" : "\n".join(lines) if lines else transcript,
            })
        segments = segments or [{"label": "full", "text": transcript}]
    else:
        segments = [{"label": "full", "text": transcript}]

    # =========================================================================
    # STAGE 2 — Specialist extraction agents (A / B / C) × each segment
    # =========================================================================
    _SCHEMA = (
        'Return ONLY valid JSON (no markdown):\n'
        '{{"nodes":[{{"id":"<id>","text":"<text>","type":"<TYPE>",'
        '"evidence":"<snippet>","turn_id":"<P-X|D-X>"}}],'
        '"edges":[{{"source_id":"<id>","target_id":"<id>","type":"<EDGE_TYPE>",'
        '"evidence":"<snippet>","turn_id":"<P-X|D-X>"}}]}}\n'
    )

    AGENTS = {
        "A": (
            "You are a clinical NLP specialist. Extract CLINICAL ENTITIES only.\n"
            "Node types : SYMPTOM, DIAGNOSIS, MEDICAL_HISTORY, LAB_RESULT\n"
            "Edge types : INDICATES (SYMPTOM->DIAGNOSIS), CONFIRMS (LAB_RESULT->DIAGNOSIS),\n"
            "             CAUSES (MEDICAL_HISTORY->DIAGNOSIS)\n"
            "Node ID prefix: 'A_'\n\n" + _SCHEMA +
            "\nTRANSCRIPT SEGMENT ({label}):\n{text}"
        ),
        "B": (
            "You are a clinical NLP specialist. Extract INTERVENTIONS only.\n"
            "Node types : TREATMENT, PROCEDURE\n"
            "Edge types : TAKEN_FOR (TREATMENT->DIAGNOSIS or SYMPTOM),\n"
            "             RULES_OUT (PROCEDURE->DIAGNOSIS)\n"
            "Node ID prefix: 'B_'\n\n" + _SCHEMA +
            "\nTRANSCRIPT SEGMENT ({label}):\n{text}"
        ),
        "C": (
            "You are a clinical NLP specialist. Extract LOCATIONS and RELATIONAL EDGES.\n"
            "Node types : LOCATION (body parts / anatomical sites)\n"
            "Edge types : LOCATED_AT (any node -> LOCATION);\n"
            "             also any implicit CAUSES / INDICATES / TAKEN_FOR edges\n"
            "             the doctor's reasoning implies but agents A/B may have missed.\n"
            "Node ID prefix: 'C_'\n\n" + _SCHEMA +
            "\nTRANSCRIPT SEGMENT ({label}):\n{text}"
        ),
    }

    raw_nodes, raw_edges = [], []

    print("***********")
    print("no of segemnts: ",len(segments))
    print("***********")

    for seg in segments:
        for agent_key, tpl in AGENTS.items():
            print("agent key: ",agent_key)
            print("TPL: ",tpl)
            prompt = tpl.format(label=seg["label"], text=seg["text"])
            result = _parse_json(_call(prompt)) or {}
            print("result: ",result)
            raw_nodes.extend(result.get("nodes", []))
            raw_edges.extend(result.get("edges", []))

    # =========================================================================
    # STAGE 3 — Critic / Patch agent
    # =========================================================================
    nodes_summary = "\n".join(
        f"  [{n.get('id','')}] ({n.get('type','?')}) {n.get('text','')}"
        for n in raw_nodes
    ) or "(none)"
    edges_summary = "\n".join(
        f"  {e.get('source_id','')} --{e.get('type','')}-> {e.get('target_id','')}"
        for e in raw_edges
    ) or "(none)"

    critic_prompt = (
        "You are a senior clinical KG auditor.\n\n"
        "Given the original transcript and a draft KG extracted by multiple agents:\n"
        "  A. Identify entities MISSING from the KG (in transcript, absent from KG).\n"
        "  B. Identify edges that are WRONG or unsupported by the transcript.\n"
        "  C. Return a JSON patch.\n\n"
        'Return ONLY valid JSON:\n'
        '{{"add_nodes":[{{"id":"P_XXX","text":"...","type":"...","evidence":"...","turn_id":"..."}}],'
        '"add_edges":[{{"source_id":"...","target_id":"...","type":"...","evidence":"...","turn_id":"..."}}],'
        '"remove_edges":["source_id->target_id"]}}\n'
        'If nothing to patch: {{"add_nodes":[],"add_edges":[],"remove_edges":[]}}\n\n'
        "ORIGINAL TRANSCRIPT:\n{transcript}\n\n"
        "DRAFT KG NODES:\n{nodes_summary}\n\n"
        "DRAFT KG EDGES:\n{edges_summary}"
    ).format(
        transcript    = transcript,
        nodes_summary = nodes_summary,
        edges_summary = edges_summary,
    )

    patch = _parse_json(_call(critic_prompt)) or {}
    raw_nodes.extend(patch.get("add_nodes", []))
    raw_edges.extend(patch.get("add_edges", []))

    remove_set = set(patch.get("remove_edges", []))
    if remove_set:
        raw_edges = [
            e for e in raw_edges
            if f"{e.get('source_id','')}->{e.get('target_id','')}" not in remove_set
        ]

    # =========================================================================
    # STAGE 4 — Merge + dedup (pure Python, 0 LLM calls)
    # =========================================================================
    TYPE_RANK = {
        "SYMPTOM": 0, "DIAGNOSIS": 1, "MEDICAL_HISTORY": 2, "LAB_RESULT": 3,
        "TREATMENT": 4, "PROCEDURE": 5, "LOCATION": 6,
    }

    def _norm(t: str) -> str:
        return re.sub(r'\s+', ' ', t.lower().strip())

    # --- Node dedup: first seen (by type priority) wins ----------------------
    seen_text   = {}   # norm_text -> canonical_id
    id_remap    = {}   # old_id    -> canonical_id
    canon_nodes = []
    counter     = 1

    for node in sorted(raw_nodes, key=lambda n: TYPE_RANK.get(n.get("type", ""), 99)):
        old_id = node.get("id", "")
        norm   = _norm(node.get("text", ""))
        if not norm:
            continue
        if norm in seen_text:
            id_remap[old_id] = seen_text[norm]
        else:
            new_id           = f"N_{counter:03d}"
            counter         += 1
            seen_text[norm]  = new_id
            id_remap[old_id] = new_id
            canon_nodes.append({**node, "id": new_id})

    # --- Edge dedup + remap --------------------------------------------------
    node_id_set = {n["id"] for n in canon_nodes}
    seen_edges  = set()
    canon_edges = []

    for edge in raw_edges:
        src   = id_remap.get(edge.get("source_id", ""), edge.get("source_id", ""))
        tgt   = id_remap.get(edge.get("target_id", ""), edge.get("target_id", ""))
        etype = edge.get("type", "")
        if src == tgt or src not in node_id_set or tgt not in node_id_set:
            continue
        key = (src, tgt, etype)
        if key in seen_edges:
            continue
        seen_edges.add(key)
        canon_edges.append({**edge, "source_id": src, "target_id": tgt})

    # ── final assembly ────────────────────────────────────────────────────────
    final_kg = {"nodes": canon_nodes, "edges": canon_edges}
    if not canon_nodes:
        return None, usage_acc

    return final_kg, {
        "prompt_tokens":     usage_acc["prompt_tokens"],
        "completion_tokens": usage_acc["completion_tokens"],
    }


def process_one(txt_path: Path, client: OpenRouterClient, output_dir: Path, suffix: str) -> tuple:
    """Process single transcript."""
    res_id = txt_path.stem
    output_file = output_dir / f"{res_id}_{suffix}.json"

    # Skip if already exists
    if output_file.exists():
        return res_id, "SKIP", 0, 0, None

    try:
        transcript = read_transcript(txt_path)
        print(transcript)
        print(f"  {res_id}...", end=" ", flush=True)
        #kg, usage = extract_naive(transcript, client)
        kg, usage = my_func(transcript,client)

        if not kg:
            print("FAILED")
            return res_id, "FAILED", 0, 0, None

        n, e = len(kg.get('nodes', [])), len(kg.get('edges', []))

        kg['_usage'] = usage

        with open(output_file, 'w') as f:
            json.dump(kg, f, indent=2, ensure_ascii=False)

        print(f"({n}n/{e}e)")
        return res_id, "OK", n, e, usage

    except Exception as ex:
        print(f"ERROR: {ex}")
        return res_id, f"ERROR: {ex}", 0, 0, None


def main():
    parser = argparse.ArgumentParser(description="KG Extraction Pipeline (naive, GLM via OpenRouter)")
    parser.add_argument("--output", type=str, required=True,
                        help="Output directory for sub-KG JSON files")
    parser.add_argument("--res-ids", nargs="+", default=None,
                        help="Optional list of patient IDs to process (e.g. RES0198 RES0199). Processes all if omitted.")
    args = parser.parse_args()

    output_dir = Path(args.output)
    print("output dir:  ",output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open("api_keys.json") as f:
        api_keys = json.load(f)

    client = get_client(api_keys)
    suffix = OUTPUT_SUFFIX

    transcript_files = get_transcript_files()
    if args.res_ids:
        transcript_files = [f for f in transcript_files if f.parent.name in args.res_ids]
    print("KG Extraction Pipeline")
    print(f"Method: naive ({OPENROUTER_MODEL})")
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
            "method": "naive",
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
