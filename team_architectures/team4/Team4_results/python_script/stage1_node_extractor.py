"""
Stage 1: Node Extractor
=======================
3-Agent pipeline:
  Agent A : Symptom Extractor         (deepseek-r1-distill-qwen-32b)
  Agent B : Medical History Extractor (deepseek-r1-distill-qwen-32b)
  [merge A + B]
  Agent C : Prune + KARMA combined    (deepseek-r1-distill-qwen-32b)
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
OUTPUT_SUFFIX = "stage1_nodes"

# =============================================================================
# PROMPTS
# =============================================================================

AGENT_A_PROMPT = """You are a specialist clinical scribe. Your ONLY job is to extract SYMPTOM nodes from the patient-doctor transcript below.

FOCUS ONLY ON:
- SYMPTOM: Any symptom or physical complaint the patient reports or the doctor observes.
  (e.g., chest pain, runny nose, shortness of breath, fatigue)
- LAB_RESULT: Vital signs or lab values that reflect a symptom state.
  (e.g., BP 148/90, SpO2 92%, elevated BNP)
- LOCATION: Body parts related to symptoms.
  (e.g., chest, left arm, lower back)

DO NOT extract diagnoses, medications, history, or procedures.

CRITICAL RULES:
1. LAYMAN LANGUAGE: Use the patient's exact words. Do NOT translate to medical jargon.
   - "runny nose" NOT "rhinorrhea"
   - "chest tightness" NOT "angina"
2. ATOMICITY: One entity per node. Never group.
   - NOT "chest pain and shortness of breath" → TWO separate nodes
3. NEGATION: For symptoms the patient DENIES, prefix with "absent".
   - "absent fever", "absent chest pain"
4. MODIFIERS: 
   - Triggers: "[cause] trigger" (e.g., "cold air trigger", "exertion trigger")
   - Duration/severity if mentioned: include as part of the text (e.g., "3-day cough")
TRANSCRIPT:
{transcript}

Return ONLY valid JSON:
{{
  "nodes": [
    {{"text": "chest tightness", "turn_id": "P-1", "type": "SYMPTOM"}},
    {{"text": "absent fever", "turn_id": "P-3", "type": "SYMPTOM"}},
    {{"text": "chest", "turn_id": "P-1", "type": "LOCATION"}}
  ]
}}
Output ONLY valid JSON. No explanation."""


AGENT_B_PROMPT = """You are a specialist clinical scribe. Your ONLY job is to extract MEDICAL HISTORY nodes from the patient-doctor transcript below.

FOCUS ONLY ON:
- MEDICAL_HISTORY: Pre-existing conditions, chronic diseases, past diagnoses, social history, risk factors.
  (e.g., hypertension, smoking history, diabetes, prior heart attack)
- DIAGNOSIS: Active or suspected conditions the doctor mentions.
  (e.g., COPD exacerbation, suspected pneumonia, pneumonia ruled out)
- TREATMENT: Medications and therapies the patient is currently on or prescribed.
  (e.g., albuterol, metformin, DASH diet)
- PROCEDURE: Tests, exams, or surgeries mentioned.
  (e.g., ECG, chest X-ray, stress test)

DO NOT extract symptoms, vital signs, or body locations.

CRITICAL RULES:
1. ATOMICITY: One entity per node. Never group.
   - NOT "CBC and electrolytes" → TWO separate nodes: "CBC", "electrolytes"
2. BRAND NAMES: Keep exact brand names as spoken.
   - "Advil" NOT "ibuprofen", "Tylenol" NOT "acetaminophen"
3. NEGATION for history: prefix with "no".
   - "no allergies", "no prior surgeries", "no drug allergies"
4. FAMILY HISTORY: prefix with "family history".
   - "family history of asthma", "family history heart attack"
5. EXPOSURES: suffix with "exposure".
   - "sick contact exposure", "daycare exposure"
6. DIAGNOSTIC QUALIFIERS:
   - Uncertain diagnosis: "suspected [condition]"
   - Ruled out: "[condition] ruled out"
TRANSCRIPT:
{transcript}

Return ONLY valid JSON:
{{
  "nodes": [
    {{"text": "COPD", "turn_id": "D-5", "type": "MEDICAL_HISTORY"}},
    {{"text": "albuterol", "turn_id": "D-12", "type": "TREATMENT"}},
    {{"text": "chest X-ray", "turn_id": "D-8", "type": "PROCEDURE"}},
    {{"text": "no allergies", "turn_id": "P-4", "type": "MEDICAL_HISTORY"}}
  ]
}}
Output ONLY valid JSON. No explanation."""


AGENT_C_PROMPT = """You are a senior clinical ontologist and Chief Medical Officer. You have received a raw merged list of clinical entities extracted by two specialist scribes.

Your job has TWO phases: first prune noise, then normalize and complete the knowledge graph.

═══════════════════════════════════════════════
PHASE 1 — PRUNE (Keep only what is clinically actionable)
═══════════════════════════════════════════════
DELETE nodes that meet any of these criteria:
1. Pure conversational noise with zero clinical value (e.g., standalone "apartment", "car", "school").
2. Exact duplicates (identical text + identical type) — keep the first occurrence only.
3. Illicit drug/alcohol history (e.g., "no heroin") UNLESS the chief complaint is substance-related.
4. Review-of-Systems negatives (e.g., "absent rashes", "absent dizziness"): DELETE unless it is a direct differential for the chief complaint. For example, keep "absent chest pain" for a cardiac case, but delete "absent rashes" for a respiratory case.
5. Redundant anatomical locations that add no clinical context beyond what symptoms already capture.

ALWAYS KEEP (never delete these):
- All active symptoms, primary diagnoses, current treatments, abnormal lab results, procedures.
- Negative baselines: "no allergies", "no chronic conditions", "no drug allergies".
- Exposures: "daycare exposure", "sick contact", "travel history".
- Family history entries.

═══════════════════════════════════════════════
PHASE 2 — KARMA (normalize, complete, enforce)
═══════════════════════════════════════════════

TASK A — GAP ANALYSIS (Add Missing Nodes)
Carefully re-read the transcript. Add any clinical entity NOT already in the list.
- Look for: subtle symptoms, lifestyle factors (smoking, exercise, diet), lab values, anatomical locations.
- Use temporary IDs "N_900", "N_901", ... for new nodes.

TASK B — ENTITY RESOLUTION & NORMALIZATION
Standardize to formal medical terminology:
- "high blood pressure" → "Hypertension"
- "sugar" (disease context) → "Diabetes Mellitus"
- "flu shot" → "Influenza Vaccination"
- "water pill" → specific drug name if mentioned, else "Diuretic"
- Keep brand name medications capitalized (Advil, Tylenol, Claritin).
- Merge near-duplicates: "short of breath" + "dyspnea" → single node "Dyspnea".

TASK C — SCHEMA ENFORCEMENT
Every node MUST use one of these 7 types EXACTLY:
  SYMPTOM | DIAGNOSIS | TREATMENT | PROCEDURE | LOCATION | MEDICAL_HISTORY | LAB_RESULT
- Remap: "VITAL_SIGN" → LAB_RESULT, "MEDICATION" → TREATMENT, any other → closest match.

TASK D — CONFLICT RESOLUTION
- Preserve "absent [symptom]" and "no [condition]" prefixes after normalization.
- If two nodes refer to the same entity, keep the more normalized/specific one.

CRITICAL RULES:
- DO NOT hallucinate. Every new node must have direct evidence in the transcript.
- Assign final sequential IDs: "N_001", "N_002", etc.

TRANSCRIPT:
{transcript}

RAW MERGED NODES:
{raw_json}

Return ONLY valid JSON:
{{
  "nodes": [
    {{"id": "N_001", "text": "Dyspnea", "type": "SYMPTOM", "turn_id": "P-1", "evidence": "I can't catch my breath"}},
    {{"id": "N_002", "text": "Hypertension", "type": "MEDICAL_HISTORY", "turn_id": "D-3", "evidence": "history of high blood pressure"}}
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

def read_transcript(path: Path) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def extract_json(text: str) -> dict | None:
    """Try multiple strategies to parse JSON from model response."""
    # Strategy 1: direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Strategy 2: strip ```json ... ``` fences
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if fence:
        try:
            return json.loads(fence.group(1))
        except json.JSONDecodeError:
            pass

    # Strategy 3: find first {...} block
    brace = re.search(r"\{[\s\S]*\}", text)
    if brace:
        try:
            return json.loads(brace.group(0))
        except json.JSONDecodeError:
            pass

    return None


def merge_nodes(nodes_a: list, nodes_b: list) -> list:
    """Concatenate nodes from Agent A and B (dedup by text+type later in KARMA)."""
    return nodes_a + nodes_b


def accumulate_usage(total: dict, usage: dict | None) -> dict:
    if usage:
        total["prompt_tokens"] += usage.get("prompt_tokens", 0)
        total["completion_tokens"] += usage.get("completion_tokens", 0)
    return total


# =============================================================================
# MAIN PIPELINE
# =============================================================================

def process_one(txt_path: Path, client: OpenRouterClient, output_dir: Path) -> tuple:
    res_id = txt_path.stem
    output_file = output_dir / f"{res_id}_{OUTPUT_SUFFIX}.json"
    total_usage = {"prompt_tokens": 0, "completion_tokens": 0}

    try:
        transcript = read_transcript(txt_path)

        # ------------------------------------------------------------------
        # AGENT A — Symptom Extractor
        # ------------------------------------------------------------------
        print(f"  {res_id} [A: Symptoms]...", end=" ", flush=True)
        content_a, usage_a = client.generate(AGENT_A_PROMPT.format(transcript=transcript))
        accumulate_usage(total_usage, usage_a)

        if not content_a:
            print("FAILED (Agent A empty)")
            return res_id, "FAILED", 0, total_usage

        kg_a = extract_json(content_a)
        if not kg_a or "nodes" not in kg_a:
            print("FAILED (Agent A bad JSON)")
            return res_id, "FAILED", 0, total_usage

        print(f"[{len(kg_a['nodes'])} nodes]", end=" ", flush=True)

        # ------------------------------------------------------------------
        # AGENT B — Medical History Extractor
        # ------------------------------------------------------------------
        print(f"[B: History]...", end=" ", flush=True)
        content_b, usage_b = client.generate(AGENT_B_PROMPT.format(transcript=transcript))
        accumulate_usage(total_usage, usage_b)

        if not content_b:
            print("FAILED (Agent B empty)")
            return res_id, "FAILED", 0, total_usage

        kg_b = extract_json(content_b)
        if not kg_b or "nodes" not in kg_b:
            print("FAILED (Agent B bad JSON)")
            return res_id, "FAILED", 0, total_usage

        print(f"[{len(kg_b['nodes'])} nodes]", end=" ", flush=True)

        # ------------------------------------------------------------------
        # MERGE A + B
        # ------------------------------------------------------------------
        merged = merge_nodes(kg_a["nodes"], kg_b["nodes"])
        merged_json_str = json.dumps({"nodes": merged}, indent=2)
        print(f"→ merged [{len(merged)}]", end=" ", flush=True)

        # ------------------------------------------------------------------
        # AGENT C — Prune + KARMA (combined)
        # ------------------------------------------------------------------
        print(f"[C: Prune+KARMA]...", end=" ", flush=True)
        content_c, usage_c = client.generate(
            AGENT_C_PROMPT.format(transcript=transcript, raw_json=merged_json_str)
        )
        accumulate_usage(total_usage, usage_c)

        if not content_c:
            print("FAILED (Agent C empty)")
            return res_id, "FAILED", 0, total_usage

        kg_c = extract_json(content_c)
        if not kg_c or "nodes" not in kg_c:
            print("FAILED (Agent C bad JSON)")
            return res_id, "FAILED", 0, total_usage

        # ------------------------------------------------------------------
        # Post-process: reassign sequential IDs, preserve type from Agent C
        # ------------------------------------------------------------------
        final_nodes = []
        for i, n in enumerate(kg_c["nodes"]):
            final_nodes.append({
                "id": f"N_{i:03d}",
                "text": n.get("text", ""),
                "type": n.get("type", "UNKNOWN"),
                "turn_id": n.get("turn_id", ""),
                "evidence": n.get("evidence", ""),
            })

        final_kg = {
            "nodes": final_nodes,
            "edges": [],
            "_usage": total_usage,
        }

        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(final_kg, f, indent=2, ensure_ascii=False)

        print(f"✓ [{len(final_nodes)} final nodes]")
        return res_id, "OK", len(final_nodes), total_usage

    except Exception as ex:
        print(f"ERROR: {ex}")
        return res_id, f"ERROR: {ex}", 0, total_usage


# =============================================================================
# ENTRY POINT
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Stage 1: 4-Agent Node Extractor")
    parser.add_argument("--output", type=str, required=True, help="Output directory")
    parser.add_argument("--res-ids", nargs="+", default=None, help="Subset of RES IDs to process")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open("api_keys.json") as f:
        api_keys = json.load(f)

    client = get_client(api_keys)

    transcript_files = []
    for res_dir in sorted(TRANSCRIPT_DIR.glob("RES*")):
        if res_dir.is_dir():
            if args.res_ids and res_dir.name not in args.res_ids:
                continue
            txt_file = res_dir / f"{res_dir.name}.txt"
            if txt_file.exists():
                transcript_files.append(txt_file)

    print(f"\nStage 1 | Model: {MODEL} | Patients: {len(transcript_files)}")
    print("=" * 70)

    results = []
    for i, txt_path in enumerate(transcript_files):
        if i > 0:
            time.sleep(15)  # avoid rate limiting
        res_id, status, n_nodes, usage = process_one(txt_path, client, output_dir)
        results.append((res_id, status, n_nodes, usage))

    print("\n" + "=" * 70)
    print(f"{'Patient':<12} | {'Status':<8} | {'Nodes':<6} | {'Prompt tok':<12} | {'Comp tok'}")
    print("-" * 70)
    for res_id, status, n_nodes, usage in results:
        pt = usage.get("prompt_tokens", 0)
        ct = usage.get("completion_tokens", 0)
        print(f"{res_id:<12} | {status:<8} | {n_nodes:<6} | {pt:<12} | {ct}")
    print("=" * 70)


if __name__ == "__main__":
    main()
