"""
V7f KG Extraction Pipeline
===========================
3-pass async extraction optimized for curator-style output:
  1. Entity extractor (glm-4.7-flash) — selective, curator-aligned vocabulary
  2. Enrichment (glm-4.7-flash) — fills MEDICAL_HISTORY, LAB_RESULT gaps
  3. Relations (gpt-oss-20b) — extracts edges from final node set

Pass 2 and Pass 3 run in parallel after Pass 1 completes.

Usage:
    uv run python -m Clinical_KG_OS_LLM.kg_extraction --output ./my_kg
    uv run python -m Clinical_KG_OS_LLM.kg_extraction --output ./my_kg --res-ids RES0198 RES0199 RES0200
"""

import asyncio
import json
import re
import argparse
import time
import traceback
from pathlib import Path

import httpx
from Clinical_KG_OS_LLM.paths import transcripts_dir

# ── Configuration ──
TRANSCRIPT_DIR = transcripts_dir()
MAX_RETRIES = 3
MODEL_FLASH = "z-ai/glm-4.7-flash"
MODEL_GPT   = "openai/gpt-oss-20b"
OUTPUT_SUFFIX = "v7f"


# ══════════════════════════════════════════════════════════════
# PROMPTS
# ══════════════════════════════════════════════════════════════

ENTITY_EXTRACTION_PROMPT = """\
You are writing a concise clinical chart note.
Extract ALL clinically significant entities a physician would record — primary
and secondary concerns alike.

Target: 22-26 entities per transcript. Include all clinically significant findings
a physician would record in a chart note — primary concerns, secondary concerns,
and relevant context including family history, lifestyle factors, and past
medications even if discontinued.

## NODE TYPES (use exactly these strings):
- SYMPTOM: symptoms patient reports (use patient's words if clinically clear)
- DIAGNOSIS: conditions named by doctor
- TREATMENT: medications, therapies, interventions
- PROCEDURE: tests, exams, procedures ordered or done
- LOCATION: body parts where symptoms/findings are located
- MEDICAL_HISTORY: pre-existing conditions or risk factors
- LAB_RESULT: lab values and vital signs (when specific values mentioned)

## VOCABULARY — match a US physician's chart note style:

USE PATIENT'S WORDS when clinically clear:
  "shortness of breath" — NOT "dyspnea"
  "vomiting" — NOT "emesis"
  "runny nose" — NOT "rhinorrhea"
  "fainting" — NOT "syncope"
  "cough" or "dry cough" — NOT Latin terms
  "fatigue" — acceptable clinical term

USE CLINICAL SHORT FORMS where standard:
  "nasal congestion" is acceptable alongside "stuffy nose"
  "COPD exacerbation" — full phrase
  "COVID-19" — full form with hyphen and caps, NOT "covid" or "coronavirus"
  "COVID swab" — specify swab type, NOT just "swab" or "test"

USE BRAND NAMES when patient says the brand:
  "Tylenol", "Ventolin", "Spiriva", "Advil"
USE GENERICS when said in generic form:
  "atorvastatin", "NSAIDs", "steroids", "antibiotics", "metformin"

## MEDICAL_HISTORY INFERENCE — extract implicit history

The patient often mentions conditions indirectly. Extract these as MEDICAL_HISTORY:

- If patient mentions PAST medication use without naming condition, infer it:
  "used to take blood pressure medication" → MEDICAL_HISTORY: "hypertension history"
  "was on insulin before" → MEDICAL_HISTORY: "diabetes history"

- Family history of relevant conditions:
  "my father had lung cancer" → MEDICAL_HISTORY: "family history lung cancer"
  "mom has diabetes" → MEDICAL_HISTORY: "family history diabetes"

- Chronic conditions mentioned in passing:
  "I also have high cholesterol" → MEDICAL_HISTORY: "high cholesterol"
  "I'm diabetic" → MEDICAL_HISTORY: "type 2 diabetes" (or type 1 if specified)

- Lifestyle risk factors:
  "I smoke" → MEDICAL_HISTORY: "smoking"
  "half pack a day" → MEDICAL_HISTORY: "smoking"

## TREATMENT — capture ALL medications mentioned

Include EVERY medication the patient mentions, even for non-primary conditions:

- Medications for chronic conditions (even if not the chief complaint):
  atorvastatin (for cholesterol) — always include
  diuretic (for BP) — include even if discontinued

- Doctor-prescribed items during this visit:
  steroids, antibiotics, supplemental oxygen, IV fluids — all separate nodes

- Self-administered:
  "I take Tylenol" → TREATMENT: Tylenol

- Brand names when patient says them, generics when doctor says them.

## NEGATIVE FINDINGS — INCLUDE ALL CLINICALLY RELEVANT

The curator includes negative findings as separate nodes using the prefix
"absent X" for symptoms and medical history.

INCLUDE as SYMPTOM nodes with "absent X" prefix when the doctor asks and the
patient denies:
  patient denies chest pain → SYMPTOM: "absent chest pain"
  patient denies fever → SYMPTOM: "absent fever"
  patient denies shortness of breath → SYMPTOM: "absent shortness of breath"
  patient denies headache → SYMPTOM: "absent headache"
  patient denies vomiting → SYMPTOM: "absent vomiting"
  patient denies wheezing → SYMPTOM: "absent wheezing"
  patient denies sore throat → SYMPTOM: "absent sore throat"
  patient denies nausea → SYMPTOM: "absent nausea"
  patient denies chills → SYMPTOM: "absent chills"
  patient denies palpitations → SYMPTOM: "absent palpitations"
  patient denies muscle ache → SYMPTOM: "absent muscle ache"
  patient denies joint pain → SYMPTOM: "absent joint pain"
  patient denies loss of taste/smell → SYMPTOM: "absent loss of taste/smell"
  patient denies abdominal pain → SYMPTOM: "absent abdominal pain"

INCLUDE as MEDICAL_HISTORY nodes when relevant:
  "no chronic conditions" (patient states they are healthy)
  "no allergies" (patient denies allergies)
  "no drug allergies" (patient denies drug allergies)
  "non-smoker" (patient denies smoking)
  "absent asthma" (patient denies asthma history)
  "absent arrhythmia" (patient denies heart rhythm issues)

NAMING RULE: Use "absent X" prefix consistently for symptoms and
medical history. Do NOT use "denied X" or "no X" except for the specific
MEDICAL_HISTORY patterns listed above ("no chronic conditions", "no allergies").

Include ALL negative findings the doctor systematically asks about — the
patient being asked about symptoms is itself clinically meaningful information.

## FORMAT RULES
- Short canonical terms: 1-3 words ideal, max 4 words
- No qualifiers (severe, mild, bilateral), no dosages, no durations
- Lowercase unless it's an abbreviation (COPD, COVID-19, NSAIDs, A1C)
- turn_id format: "P-1", "D-39" (from [P-X] or [D-X] tags in transcript)

## CURATED EXAMPLES (target density: 18-22 nodes)

Respiratory patient (27 nodes in curator KG):
  SYMPTOM: shortness of breath, cough, yellow sputum, chest pain, chills
  DIAGNOSIS: COPD exacerbation, COVID-19
  TREATMENT: Ventolin, Spiriva, steroids, antibiotics, supplemental oxygen,
             atorvastatin, diuretic
  PROCEDURE: CBC, electrolytes, kidney function test, ABG, chest X-ray,
             pulse oximetry, COVID swab
  LOCATION: chest
  MEDICAL_HISTORY: COPD, high cholesterol, smoking, family history lung cancer,
                   hypertension history

Viral symptoms patient (12 nodes in curator KG):
  SYMPTOM: nasal congestion, runny nose, fatigue
  DIAGNOSIS: viral infection / common cold, COVID-19
  TREATMENT: decongestants, Tylenol cold, insulin
  PROCEDURE: COVID swab
  LOCATION: nose
  MEDICAL_HISTORY: type 1 diabetes, daycare exposure

Multi-symptom patient (18 nodes in curator KG):
  SYMPTOM: headache, dry cough, nausea, vomiting, diarrhea, loss of smell, fatigue
  DIAGNOSIS: COVID-19, viral illness
  TREATMENT: Tylenol, hydration, self-isolation, NSAIDs
  PROCEDURE: COVID swab
  LOCATION: forehead, top of head
  MEDICAL_HISTORY: no chronic conditions, non-smoker

TRANSCRIPT:
{transcript}

## OUTPUT
Return ONLY valid JSON, no markdown, no prose:
{{"nodes": [{{"id":"N_001","text":"...","type":"...","evidence":"<10 words","turn_id":"P-X"}}]}}
"""

ENRICHMENT_PROMPT = """\
You are reviewing a clinical chart note draft.
The following entities were already extracted. Add 6-10 MORE clinically
significant entities that are MISSING. The initial extraction often misses
secondary concerns, family history, and medication details. Be thorough.

Do NOT duplicate entities already in the list.
Do NOT add vague social notes (living situation, job, follow-up appointments).
Do NOT add generic screening negations: NO "No surgeries", NO "No family history",
NO "No autoimmune diseases" — only include specific positive or clinically significant history.

## VALID NODE TYPES (ONLY these — no others):
SYMPTOM | DIAGNOSIS | TREATMENT | PROCEDURE | LOCATION | MEDICAL_HISTORY | LAB_RESULT

## FOCUS ESPECIALLY ON:

1. MEDICAL_HISTORY items often missed:
   - "hypertension history" (if patient mentioned stopping BP meds)
   - "family history [condition]" (father/mother/sibling conditions)
   - "[condition] history" (any mentioned past condition)
   - "smoking", "former smoker" (quantified or qualitative)
   - "high cholesterol", "high blood pressure" as chronic conditions

2. TREATMENT items for non-primary conditions:
   - Chronic medications: atorvastatin, metformin, losartan
   - Respiratory aids: supplemental oxygen, nebulizer, CPAP
   - Discontinued but relevant: diuretic (patient stopped taking)

3. DIAGNOSIS alternatives the doctor considers:
   - When doctor mentions "could be X or Y", include both
   - "viral illness" as alternative to COVID-19
   - "common cold" as alternative to viral infection

4. Significant MEDICAL_HISTORY negatives (only these specific ones):
   - "non-smoker" (when doctor explicitly asks and patient denies)
   - "no chronic conditions" (when patient says they are healthy)
   - "no allergies" (only if significant for the case)

5. LAB_RESULT when specific values mentioned:
   - "BP 148/90", "A1C 7.2%", "temperature 101.5"
   - If patient quantifies ("pack a day"), include as MEDICAL_HISTORY

DO NOT add:
   - Transient screening denials ("denied chest pain", "no fever")
   - Duplicate concepts already in the list
   - Vague nodes ("pain", "discomfort" without location)

## ALREADY EXTRACTED:
{existing_nodes}

## TRANSCRIPT:
{transcript}

## VOCABULARY — same curator style:
- "shortness of breath" not "dyspnea", "vomiting" not "emesis"
- Brand names when used: "Tylenol", "Ventolin"
- Short canonical forms (1-3 words)
- "COVID-19" (full form with hyphen and caps)
- "smoking" / "non-smoker" for tobacco history

## OUTPUT
Return ONLY valid JSON with the ADDITIONAL nodes (starting from N_100):
{{"nodes": [{{"id":"N_100","text":"...","type":"...","evidence":"<10 words","turn_id":"P-X"}}]}}

If nothing important is missing, return: {{"nodes": []}}
"""

RELATIONS_PROMPT = """\
Given these clinical entities and the transcript, extract typed relationships.

## ENTITIES:
{nodes_list}

## EDGE TYPES (use exactly these strings):
- CAUSES: risk factor causes condition (smoking CAUSES COPD)
- INDICATES: symptom indicates diagnosis (chest pain INDICATES angina)
- LOCATED_AT: symptom/finding at body location (pain LOCATED_AT chest)
- RULES_OUT: test rules out condition (ECG RULES_OUT arrhythmia)
- TAKEN_FOR: treatment for condition (aspirin TAKEN_FOR angina)
- CONFIRMS: lab/test confirms diagnosis (elevated BNP CONFIRMS heart failure)

## TRANSCRIPT:
{transcript}

## RULES:
- Only use node IDs from the ENTITIES list above
- Each edge must have clear supporting evidence in the transcript
- Prefer 13-18 edges per patient. Be thorough — include ALL clinically meaningful
  relationships found in the transcript, not just the most obvious ones.
- Include CAUSES edges (risk factors → conditions) when mentioned
- Directionality matters: source CAUSES/INDICATES/etc. target

## SPECIFIC EDGE PATTERNS TO CAPTURE:

- CAUSES relationships (often missed):
  smoking CAUSES COPD
  smoking CAUSES cardiovascular disease (if relevant)
  family history [cancer] CAUSES [patient's concern about cancer]
  daycare exposure CAUSES viral infection

- LOCATED_AT (include for every symptom with a body location):
  headache LOCATED_AT forehead
  pain LOCATED_AT chest
  congestion LOCATED_AT nose

- TAKEN_FOR (every treatment should link to a condition):
  Ventolin TAKEN_FOR COPD
  Tylenol TAKEN_FOR headache
  atorvastatin TAKEN_FOR high cholesterol
  diuretic TAKEN_FOR hypertension history (even if discontinued)

- INDICATES (multiple symptoms can indicate same diagnosis):
  If 3 symptoms indicate COVID-19, create 3 INDICATES edges

- RULES_OUT for tests:
  COVID swab RULES_OUT COVID-19 (the test ORDERED to rule out)

## OUTPUT
Return ONLY valid JSON, no markdown:
{{"edges": [{{"source_id":"N_001","target_id":"N_002","type":"INDICATES","evidence":"<10 words","turn_id":"D-X"}}]}}
"""


# ══════════════════════════════════════════════════════════════
# OPENROUTER CLIENT (async, non-streaming)
# ══════════════════════════════════════════════════════════════

class OpenRouterClient:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://openrouter.ai/api/v1"

    async def generate(self, prompt: str, model: str) -> tuple[str, dict | None]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
        }
        for attempt in range(MAX_RETRIES):
            try:
                async with httpx.AsyncClient(timeout=180.0) as client:
                    resp = await client.post(
                        f"{self.base_url}/chat/completions",
                        headers=headers,
                        json=payload,
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    content = data["choices"][0]["message"]["content"]
                    raw_usage = data.get("usage")
                    usage = None
                    if raw_usage:
                        usage = {
                            "prompt_tokens": raw_usage.get("prompt_tokens", 0),
                            "completion_tokens": raw_usage.get("completion_tokens", 0),
                        }
                    if content:
                        return content, usage
            except Exception as e:
                print(f"  (retry {attempt + 1}/{MAX_RETRIES}: {type(e).__name__})",
                      flush=True)
                await asyncio.sleep(2 ** attempt)
        return "", None


# ══════════════════════════════════════════════════════════════
# JSON EXTRACTION
# ══════════════════════════════════════════════════════════════

def extract_json(text: str) -> dict | None:
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    if text.strip().startswith("```"):
        parts = text.split("```")
        if len(parts) >= 2:
            inner = parts[1]
            if inner.startswith("json"):
                inner = inner[4:]
            try:
                return json.loads(inner.strip())
            except json.JSONDecodeError:
                pass
    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            fixed = re.sub(r",(\s*[}\]])", r"\1", match.group(0))
            try:
                return json.loads(fixed)
            except json.JSONDecodeError:
                pass
    return None


# ══════════════════════════════════════════════════════════════
# EXTRACTION PASSES
# ══════════════════════════════════════════════════════════════

async def extract_entities(transcript: str, client: OpenRouterClient) -> tuple:
    prompt = ENTITY_EXTRACTION_PROMPT.format(transcript=transcript)
    content, usage = await client.generate(prompt, model=MODEL_FLASH)
    kg = extract_json(content)
    nodes = kg.get("nodes", []) if kg else []
    return nodes, usage


async def extract_enrichment(transcript: str, existing_nodes: list,
                              client: OpenRouterClient) -> tuple:
    existing_str = "\n".join(
        f"  {n.get('id', '?')}: [{n.get('type', '?')}] {n.get('text', '?')}"
        for n in existing_nodes
    )
    prompt = ENRICHMENT_PROMPT.format(
        existing_nodes=existing_str,
        transcript=transcript,
    )
    content, usage = await client.generate(prompt, model=MODEL_FLASH)
    kg = extract_json(content)
    nodes = kg.get("nodes", []) if kg else []
    return nodes, usage


async def extract_relations(transcript: str, all_nodes: list,
                             client: OpenRouterClient) -> tuple:
    nodes_str = "\n".join(
        f"  {n.get('id', '?')}: [{n.get('type', '?')}] {n.get('text', '?')}"
        for n in all_nodes
    )
    prompt = RELATIONS_PROMPT.format(
        nodes_list=nodes_str,
        transcript=transcript,
    )
    content, usage = await client.generate(prompt, model=MODEL_GPT)
    kg = extract_json(content)
    edges = kg.get("edges", []) if kg else []
    return edges, usage


# ══════════════════════════════════════════════════════════════
# MERGER
# ══════════════════════════════════════════════════════════════

_VALID_TYPES = {
    "SYMPTOM", "DIAGNOSIS", "TREATMENT", "PROCEDURE",
    "LOCATION", "MEDICAL_HISTORY", "LAB_RESULT",
}


def merge_kg(entity_nodes: list, enrichment_nodes: list, edges: list) -> dict:
    seen: dict[tuple, dict] = {}
    id_remap: dict[str, str] = {}

    def add_node(node: dict, counter: int) -> int:
        text = node.get("text", "").strip()
        ntype = node.get("type", "UNKNOWN").upper()
        # Strip bracket artifacts from LLM output like [[TYPE]]
        ntype = re.sub(r"[\[\]]", "", ntype).strip()
        if not text or ntype not in _VALID_TYPES:
            return counter
        key = (text.lower().strip(), ntype)
        if key in seen:
            id_remap[node["id"]] = seen[key]["id"]
            return counter
        new_id = f"N_{counter:03d}"
        seen[key] = {
            "id": new_id,
            "text": text,
            "type": ntype,
            "evidence": node.get("evidence", ""),
            "turn_id": node.get("turn_id", ""),
        }
        id_remap[node["id"]] = new_id
        return counter + 1

    counter = 1
    for n in entity_nodes:
        counter = add_node(n, counter)
    for n in enrichment_nodes:
        counter = add_node(n, counter)

    final_nodes = list(seen.values())
    valid_ids = {n["id"] for n in final_nodes}

    final_edges = []
    seen_edges: set[tuple] = set()
    for e in edges:
        src = id_remap.get(e.get("source_id"), e.get("source_id"))
        tgt = id_remap.get(e.get("target_id"), e.get("target_id"))
        if not src or not tgt:
            continue
        if src not in valid_ids or tgt not in valid_ids:
            continue
        if src == tgt:
            continue
        etype = e.get("type", "").upper()
        key = (src, tgt, etype)
        if key in seen_edges:
            continue
        seen_edges.add(key)
        final_edges.append({
            "source_id": src,
            "target_id": tgt,
            "type": etype,
            "evidence": e.get("evidence", ""),
            "turn_id": e.get("turn_id", ""),
        })

    return {"nodes": final_nodes, "edges": final_edges}


# ══════════════════════════════════════════════════════════════
# ORCHESTRATION
# ══════════════════════════════════════════════════════════════

async def process_one(txt_path: Path, client: OpenRouterClient,
                       output_dir: Path) -> tuple:
    res_id = txt_path.stem
    output_file = output_dir / f"{res_id}_{OUTPUT_SUFFIX}.json"

    if output_file.exists():
        return res_id, "SKIP", 0, 0

    try:
        transcript = txt_path.read_text()
        print(f"  {res_id}...", end=" ", flush=True)

        # Pass 1: Entity extraction (must finish first)
        entity_nodes, usage1 = await extract_entities(transcript, client)

        # Pass 2 & 3: Enrichment and Relations in parallel
        (enrichment_nodes, usage2), (edges, usage3) = await asyncio.gather(
            extract_enrichment(transcript, entity_nodes, client),
            extract_relations(transcript, entity_nodes, client),
        )

        kg = merge_kg(entity_nodes, enrichment_nodes, edges)
        kg["_meta"] = {
            "method": "v7f",
            "pass1_nodes": len(entity_nodes),
            "pass2_nodes": len(enrichment_nodes),
            "edges_raw": len(edges),
            "final_nodes": len(kg["nodes"]),
            "final_edges": len(kg["edges"]),
        }
        kg["_usage"] = {
            "pass1_entities": usage1,
            "pass2_enrichment": usage2,
            "pass3_relations": usage3,
        }

        output_file.write_text(json.dumps(kg, indent=2, ensure_ascii=False))
        n = len(kg["nodes"])
        e = len(kg["edges"])
        print(f"pass1={len(entity_nodes)}n pass2=+{len(enrichment_nodes)}n edges={e} → ({n}n/{e}e)")
        return res_id, "OK", n, e

    except Exception as ex:
        print(f"ERROR: {ex}")
        traceback.print_exc()
        return res_id, f"ERROR: {ex}", 0, 0


async def main_async(args):
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    api_keys_path = Path("api_keys.json")
    if not api_keys_path.exists():
        raise SystemExit("api_keys.json not found at project root.")
    with open(api_keys_path) as f:
        api_keys = json.load(f)
    if not api_keys.get("openrouter"):
        raise SystemExit('api_keys.json must contain non-empty "openrouter" key')

    client = OpenRouterClient(api_keys["openrouter"])

    transcript_files = []
    for res_dir in sorted(TRANSCRIPT_DIR.glob("RES*")):
        if res_dir.is_dir():
            txt = res_dir / f"{res_dir.name}.txt"
            if txt.exists():
                transcript_files.append(txt)

    if args.res_ids:
        transcript_files = [f for f in transcript_files
                            if f.parent.name in args.res_ids]

    start_time = time.time()

    print("V7f KG Extraction Pipeline")
    print(f"  entities+enrichment: {MODEL_FLASH}")
    print(f"  relations:           {MODEL_GPT}")
    print(f"  output:              {output_dir}")
    print(f"  patients:            {len(transcript_files)}")
    print("=" * 60)

    # ── Inter-patient concurrency ───────────────────────────────
    MAX_CONCURRENT_PATIENTS = 4
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_PATIENTS)

    async def process_with_limit(txt_path: Path) -> tuple:
        async with semaphore:
            return await process_one(txt_path, client, output_dir)

    print(f"Running with max {MAX_CONCURRENT_PATIENTS} concurrent patients...")
    tasks = [process_with_limit(tp) for tp in transcript_files]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    success = failed = total_n = total_e = 0
    for r in results:
        if isinstance(r, Exception):
            print(f"  Exception: {r}")
            failed += 1
            continue
        if not isinstance(r, tuple) or len(r) < 2:
            failed += 1
            continue
        _res_id, status, n, e = r[0], r[1], r[2], r[3]
        if status in ("OK", "SKIP"):
            success += 1
            total_n += n
            total_e += e
        else:
            failed += 1

    elapsed = time.time() - start_time
    print("=" * 60)
    avg_n = total_n / success if success else 0
    avg_e = total_e / success if success else 0
    print(f"Done. Success: {success}, Failed: {failed}")
    print(f"Avg nodes/patient: {avg_n:.1f}, avg edges/patient: {avg_e:.1f}")
    print(f"Execution time: {elapsed / 60:.1f} minutes ({elapsed:.0f}s)")


def main():
    parser = argparse.ArgumentParser(description="V7f KG Extraction — 3-pass async")
    parser.add_argument("--output", type=str, required=True,
                        help="Output directory for sub-KG JSON files")
    parser.add_argument("--res-ids", nargs="+", default=None,
                        help="Optional patient IDs (e.g. RES0198 RES0199). All if omitted.")
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
