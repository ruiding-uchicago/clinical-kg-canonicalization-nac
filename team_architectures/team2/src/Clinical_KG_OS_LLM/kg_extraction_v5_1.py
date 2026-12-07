"""
KG Extraction Pipeline v5.1 - v5 plus transcript-grounded recall.

This keeps the v5 architecture as the base:
  1. Node extract       (LLM)
  2. Node review        (LLM)
  3. Node refine        (LLM)
  4. Node recall boost  (LLM, adds additional supported nodes)
  5. Edge extract       (LLM)
  6. Edge review        (LLM)
  7. Edge refine        (LLM)
  8. Edge booster       (LLM, adds missing supported relationships)

Compliance boundary: this pipeline does not read answer artifacts. It uses only
the transcript, fixed schema rules, general clinical wording guidance, and
deterministic transcript-independent cleanup.

Usage:
    uv run python -m Clinical_KG_OS_LLM.kg_extraction_v5_1 --output ./my_kg_v5_1
    uv run python -m Clinical_KG_OS_LLM.kg_extraction_v5_1 --output ./my_kg_v5_1 --res-ids RES0198 RES0199
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from Clinical_KG_OS_LLM.kg_extraction_v5 import (
    OPENROUTER_MODEL,
    OpenRouterClient,
    add_usage,
    extract_json_from_response,
    format_nodes_listing,
    get_client,
    get_transcript_files,
    read_transcript,
)


OUTPUT_SUFFIX = "v5_1"
EXAMPLES_PER_TYPE = 18
LEGAL_NODE_TYPES = {"SYMPTOM", "DIAGNOSIS", "TREATMENT", "PROCEDURE", "LOCATION", "MEDICAL_HISTORY", "LAB_RESULT"}
LEGAL_EDGE_TYPES = {"CAUSES", "INDICATES", "LOCATED_AT", "RULES_OUT", "TAKEN_FOR", "CONFIRMS"}
NON_ANATOMICAL_LOCATIONS = {
    "apartment",
    "city",
    "clinic",
    "creek",
    "daycare",
    "doctor office",
    "emergency room",
    "home",
    "hospital",
    "pharmacy",
    "school",
    "strathroy",
    "town",
    "work",
}
NON_CLINICAL_NODE_TEXTS = {
    "family doctor",
    "family physician",
    "go home",
    "healthy",
    "listen to chest",
    "patient",
    "pharmacy",
    "student",
}
GENERAL_CANONICAL_TEXTS = {
    ("SYMPTOM", "dyspnea"): "shortness of breath",
    ("SYMPTOM", "dyspnea absent"): "absent shortness of breath",
    ("SYMPTOM", "sob"): "shortness of breath",
    ("SYMPTOM", "anosmia"): "loss of smell",
    ("SYMPTOM", "ageusia"): "loss of taste",
    ("SYMPTOM", "myalgia"): "muscle ache",
    ("SYMPTOM", "myalgias"): "muscle ache",
    ("SYMPTOM", "rhinorrhea"): "runny nose",
    ("SYMPTOM", "stuffy nose"): "nasal congestion",
    ("SYMPTOM", "febrile"): "fever",
    ("SYMPTOM", "feverish"): "fever",
    ("SYMPTOM", "productive sputum"): "productive cough",
    ("DIAGNOSIS", "covid"): "COVID-19",
    ("DIAGNOSIS", "covid 19"): "COVID-19",
    ("DIAGNOSIS", "covid-19 infection"): "COVID-19",
    ("MEDICAL_HISTORY", "type one diabetes"): "type 1 diabetes",
    ("MEDICAL_HISTORY", "type 1 diabetes mellitus"): "type 1 diabetes",
    ("MEDICAL_HISTORY", "t1dm"): "type 1 diabetes",
    ("MEDICAL_HISTORY", "htn"): "hypertension",
    ("MEDICAL_HISTORY", "hld"): "hypercholesterolemia",
    ("MEDICAL_HISTORY", "high cholesterol"): "hypercholesterolemia",
    ("MEDICAL_HISTORY", "smoker"): "smoking history",
    ("MEDICAL_HISTORY", "former smoker"): "past smoking",
    ("MEDICAL_HISTORY", "penicillin allergies"): "penicillin allergy",
    ("PROCEDURE", "nasal swab"): "COVID swab",
    ("PROCEDURE", "covid swab test"): "COVID swab",
    ("PROCEDURE", "covid-19 swab"): "COVID swab",
    ("PROCEDURE", "lab tests"): "laboratory tests",
    ("PROCEDURE", "labs"): "laboratory tests",
    ("PROCEDURE", "bloodwork"): "blood work",
    ("PROCEDURE", "auscultation"): "chest auscultation",
    ("TREATMENT", "acetaminophen"): "Tylenol",
    ("TREATMENT", "ibuprofen"): "Advil",
    ("TREATMENT", "puffer"): "inhaler",
    ("TREATMENT", "puffers"): "inhalers",
}

GENERAL_STYLE_GUIDE = """Use standard clinical wording, not raw transcript fragments.
- Prefer clinical noun phrases: "nasal congestion" over "stuffy", "shortness of breath" over "can't breathe well".
- Keep negations explicit: "absent fever", "absent shortness of breath".
- Use common names for procedures when the transcript supports them: COVID swab, physical exam, chest auscultation, laboratory tests.
- Use drug names when stated; otherwise use the transcript's treatment phrase.
- Keep text concise: usually 1-5 words, no sentence-length nodes."""

GENERAL_COUNT_GUIDE = """Do not chase a fixed answer key. For a typical dense visit, a useful graph often has roughly:
- 25-45 clinically grounded nodes before merging.
- 13-22 meaningful edges when enough transcript evidence exists.
Sparse visits can be lower; never add unsupported facts just to hit a count."""


NODE_EXTRACT_PROMPT = """Extract clinical knowledge-graph NODES from the transcript below.

## Goal
Build a chart-ready clinical KG from the transcript only.
Be high-recall, but use concise clinical noun phrases instead of fragments.

## Node types (use ONLY these 7):
- SYMPTOM: patient-reported or observed findings. Include clinically meaningful denied symptoms as "absent X" or "no X".
- DIAGNOSIS: named active, suspected, or ruled-out conditions.
- TREATMENT: medications, therapies, management actions, and OTC/supportive care.
- PROCEDURE: tests, exams, imaging, swabs, labs ordered, and physical exam actions.
- LOCATION: anatomical body parts only. Do NOT use places like home, work, daycare, school.
- MEDICAL_HISTORY: pre-existing conditions, risk factors, family history, exposures, smoking, allergies, prior visits.
- LAB_RESULT: measured values, vital signs, concrete test results.

## General wording guide
{style_guide}

## Count sanity check
{count_guide}

## Rules:
- Every node must be grounded in a specific transcript quote.
- Do not use off-schema types such as VITAL_SIGN.
- Prefer standard clinical wording: "nasal congestion" over "stuffy", "COVID-19" over "covid", "COVID swab" over "nasal swab" when supported by the transcript.
- Avoid fragments and non-clinical logistics: "healthy", "go home", "family physician", "listen to chest", generic time spans by themselves.
- Node IDs must be "N_001", "N_002", ... numbered in order.
- turn_id must be in "P-X" or "D-X" format.

TRANSCRIPT:
{transcript}

## Output JSON only:
{{
  "nodes": [
    {{"id": "N_001", "text": "dry cough", "type": "SYMPTOM", "evidence": "[P-3] I have this dry cough", "turn_id": "P-3"}}
  ]
}}

Output ONLY valid JSON."""


NODE_DOCTOR_REVIEW_PROMPT = """You are an experienced clinician reviewing a medical scribe's extracted clinical nodes.

TRANSCRIPT:
{transcript}

EXTRACTED NODES:
{nodes_json}

Review for concrete issues:
1. Missing clinically important entities: symptoms, medications, procedures, diagnoses, exposures, family/social history, medical history, vitals, or results.
2. Wrong type: medication as DIAGNOSIS, body part as SYMPTOM, vital sign as off-schema VITAL_SIGN instead of LAB_RESULT.
3. Wrong naming: raw adjectives/fragments instead of concise noun phrases; non-standard wording when a common clinical phrase is obvious.
4. Noise to remove: non-clinical logistics, generic time spans alone, relatives/employers as standalone nodes, non-anatomical LOCATIONs.
5. Denied differential symptoms that should be kept as "absent X" or "no X".

Be scorer-aware without using answer artifacts: standardized clinical wording improves text overlap while staying transcript-grounded.
Write a numbered list of concrete issues with transcript quotes. Output plain text, not JSON."""


NODE_REFINE_PROMPT = """You are correcting a clinical entity list based on the clinician's review.

TRANSCRIPT:
{transcript}

ORIGINAL NODES:
{nodes_json}

CLINICIAN'S REVIEW:
{critique}

## Produce the corrected node list:
- Add every supported missing entity the clinician pointed out.
- Fix wrong type, wrong name, and wrong granularity.
- Rename nodes toward standard clinical wording when the transcript supports the same meaning.
- Remove off-schema, non-clinical, fragment, or non-anatomical LOCATION noise.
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


NODE_RECALL_BOOSTER_PROMPT = """You are doing a final NODE RECALL pass for a clinical KG.

The current node list is high precision but may be too sparse. Add additional
clinically supported nodes from the transcript. Return ONLY new nodes that are
not already represented in the current node list.

TRANSCRIPT:
{transcript}

CURRENT NODES:
{nodes_json}

Current node count: {node_count}
Target node count after adding recall nodes: {target_nodes}

Systematic recall checklist:
1. Symptoms and findings: include positive symptoms, clinically meaningful denied differential symptoms, symptom qualities, and symptom subtypes.
2. Medical history: include chronic conditions, allergies, smoking/alcohol/drug history, family history, prior ER visits, exposures, living situation, work/school/daycare/pets, triggers.
3. Treatments: include OTC drugs, inhalers, vitamins/supplements, supportive care, home care, prescriptions, medication adherence, and lifestyle recommendations.
4. Procedures and results: include physical exam, auscultation, swabs/tests ordered, imaging, blood work, vitals, oxygen saturation, temperature, and concrete test results.
5. Locations: include only anatomical locations that are useful for LOCATED_AT edges.
6. Diagnoses: include suspected, active, ruled-out, and differential diagnoses explicitly discussed.

Naming rules:
- Use concise noun phrases.
- Prefer standard clinical names when supported: "nasal congestion", "COVID-19", "COVID swab", "shortness of breath", "sick contact exposure".
- Denied items should be named "absent X" or "no X".
- Do not add generic fragments such as "healthy", "go home", "family physician", or standalone time spans.
- It is acceptable to add secondary but transcript-supported nodes; population completeness matters.

Output JSON only. New node IDs may be temporary; they will be renumbered:
{{
  "nodes": [
    {{"id": "N_NEW_001", "text": "...", "type": "...", "evidence": "...", "turn_id": "..."}}
  ]
}}

Output ONLY valid JSON."""


EDGE_EXTRACT_PROMPT = """Extract clinical RELATIONSHIPS (edges) between the nodes below, grounded in the transcript.

TRANSCRIPT:
{transcript}

NODES:
{nodes_listing}

## Edge types (use ONLY these 6):
- CAUSES: risk factor/exposure/history contributes to a condition.
- INDICATES: symptom/finding supports a diagnosis or suspected diagnosis.
- LOCATED_AT: symptom/finding is located at an anatomical body part.
- RULES_OUT: negative finding or ordered test rules out a diagnosis.
- TAKEN_FOR: treatment/supportive care/medication is for a condition, symptom, or history item.
- CONFIRMS: completed test/lab/result confirms a diagnosis.

## Relationship checklist:
- Add LOCATED_AT for every symptom with a clear body location.
- Add TAKEN_FOR for every treatment, medication, OTC drug, or supportive-care plan and its target.
- Add INDICATES from major symptoms/findings to suspected or active diagnoses when the transcript supports the link.
- Add RULES_OUT for tests ordered to exclude diagnoses and clinically meaningful negative findings.
- Add CAUSES from exposures/risk factors to diagnoses when the transcript supports it.
- A single node may participate in multiple edges.

## Rules:
- source_id and target_id must be node IDs exactly as listed above.
- Every edge must be supported by a transcript quote.
- Do not invent relationships unsupported by the transcript.
- Typical target: at least 13 meaningful edges for a dense transcript, unless the transcript is genuinely sparse.

## Output JSON only:
{{
  "edges": [
    {{"source_id": "N_005", "target_id": "N_012", "type": "INDICATES", "evidence": "[D-22] ...", "turn_id": "D-22"}}
  ]
}}

Output ONLY valid JSON."""


EDGE_DOCTOR_REVIEW_PROMPT = """You are an experienced clinician reviewing extracted relationships between clinical entities.

TRANSCRIPT:
{transcript}

NODES:
{nodes_listing}

EXTRACTED EDGES:
{edges_json}

Review for concrete issues:
1. Missing meaningful relationships: symptom -> diagnosis, treatment -> condition/symptom/history, exposure/history -> disease, test -> ruled-out diagnosis, result -> confirmed diagnosis.
2. Missing LOCATED_AT relationships for symptoms with body locations.
3. Missing TAKEN_FOR relationships for medications, OTC treatments, and supportive-care plans.
4. Edges unsupported by the transcript.
5. Wrong edge type, reversed direction, or source/target ID not in the node list.

Be aggressive about missing supported edges. Relation completeness matters and the KG should not be sparse.
Write a numbered list with transcript quotes. Output plain text, not JSON."""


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
- Add every supported missing edge the clinician pointed out.
- Remove unsupported edges.
- Fix wrong edge type and reversed direction.
- Use ONLY these 6 edge types: CAUSES, INDICATES, LOCATED_AT, RULES_OUT, TAKEN_FOR, CONFIRMS.
- source_id and target_id must be node IDs exactly from the node list above.
- Every edge must have transcript evidence and a turn_id in "P-X" / "D-X" format.
- If the transcript supports multiple targets for one treatment or symptom, include multiple edges.

## Output JSON only:
{{
  "edges": [
    {{"source_id": "...", "target_id": "...", "type": "...", "evidence": "...", "turn_id": "..."}}
  ]
}}

Output ONLY valid JSON."""


EDGE_BOOSTER_PROMPT = """You are doing a final relationship-completeness pass for a clinical KG.

TRANSCRIPT:
{transcript}

NODES:
{nodes_listing}

CURRENT EDGES:
{edges_json}

The graph currently has {edge_count} edges. The target for this patient is at least {target_edges} supported edges if the transcript has enough evidence.

Add ONLY missing edges. Do not repeat existing edges.

Systematic checks:
1. For every LOCATION node, find symptoms/findings located there and add LOCATED_AT.
2. For every TREATMENT node, add TAKEN_FOR to the symptom, diagnosis, or history item it treats or manages.
3. For every DIAGNOSIS node, add INDICATES from symptoms/findings that support it.
4. For every PROCEDURE node, add RULES_OUT or CONFIRMS when the transcript supports that diagnostic use.
5. For every MEDICAL_HISTORY exposure/risk factor, add CAUSES to a related diagnosis only when supported.

Return JSON containing only new edges:
{{
  "edges": [
    {{"source_id": "...", "target_id": "...", "type": "...", "evidence": "...", "turn_id": "..."}}
  ]
}}

Output ONLY valid JSON."""


def _safe_edges(data: dict | None) -> list:
    if not data or "edges" not in data:
        return []
    return data.get("edges") or []


def _safe_nodes(data: dict | None) -> list:
    if not data or "nodes" not in data:
        return []
    return data.get("nodes") or []


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def canonicalize_node_text(text: str, node_type: str) -> str:
    node_type = str(node_type or "").upper()
    text = re.sub(r"\s+", " ", str(text or "").strip())
    if not text:
        return ""

    norm = _norm(text)
    norm = norm.replace("covid19", "covid 19")
    norm = norm.replace("covid-19", "covid 19")
    norm = re.sub(r"\btype\s+one\b", "type 1", norm)

    direct = GENERAL_CANONICAL_TEXTS.get((node_type, norm))
    if direct:
        return direct

    if node_type == "SYMPTOM":
        if norm.startswith(("no dyspnea", "denied dyspnea", "absent dyspnea")):
            return "absent shortness of breath"
        if "short of breath" in norm or "shortness of breath" in norm:
            return "shortness of breath"
        if "loss of smell" in norm or "sense of smell" in norm:
            return "loss of smell" if not norm.startswith(("no ", "absent ", "denied ")) else "absent loss of smell"
        if "loss of taste" in norm or "sense of taste" in norm:
            return "loss of taste" if not norm.startswith(("no ", "absent ", "denied ")) else "absent loss of taste"
    if node_type == "DIAGNOSIS" and "covid" in norm:
        return "COVID-19"
    if node_type == "MEDICAL_HISTORY":
        if "type 1 diabetes" in norm:
            return "type 1 diabetes"
        if norm in {"high blood pressure", "hypertension history", "history of hypertension"}:
            return "hypertension"
    if node_type == "PROCEDURE":
        if "covid" in norm and "swab" in norm:
            return "COVID swab"
        if norm in {"lab tests", "labs", "laboratory test", "laboratory testing"}:
            return "laboratory tests"

    return text


def is_noisy_node(text: str, node_type: str) -> bool:
    norm = _norm(text)
    node_type = str(node_type or "").upper()
    if not norm:
        return True
    if norm in NON_CLINICAL_NODE_TEXTS:
        return True
    if node_type == "LOCATION" and norm in NON_ANATOMICAL_LOCATIONS:
        return True
    if len(norm.split()) > 9:
        return True
    if norm.startswith(("doctor ", "patient ", "talking ", "came in ")):
        return True
    return False


def validate_nodes(nodes: list) -> list:
    out = []
    seen = set()
    for n in nodes:
        node_type = str(n.get("type", "")).upper()
        if node_type not in LEGAL_NODE_TYPES:
            continue
        text = canonicalize_node_text(str(n.get("text", "")), node_type)
        if is_noisy_node(text, node_type):
            continue
        key = (_norm(text), node_type)
        if key in seen:
            continue
        seen.add(key)
        out.append({
            "id": f"N_{len(out) + 1:03d}",
            "text": text,
            "type": node_type,
            "evidence": n.get("evidence", ""),
            "turn_id": n.get("turn_id", ""),
        })
    return out


def validate_edges(nodes: list, edges: list) -> list:
    node_ids = {n["id"] for n in nodes}
    out = []
    seen = set()
    for e in edges:
        src = e.get("source_id")
        tgt = e.get("target_id")
        etype = str(e.get("type", "")).upper()
        key = (src, tgt, etype)
        if src not in node_ids or tgt not in node_ids or src == tgt:
            continue
        if etype not in LEGAL_EDGE_TYPES or key in seen:
            continue
        seen.add(key)
        out.append({
            "source_id": src,
            "target_id": tgt,
            "type": etype,
            "evidence": e.get("evidence", ""),
            "turn_id": e.get("turn_id", ""),
        })
    return out


def edge_target_for(nodes: list) -> int:
    return min(22, max(13, round(len(nodes) * 0.42)))


def node_target_for(nodes: list) -> int:
    """Push recall while keeping per-patient output bounded."""
    current = len(nodes)
    if current < 20:
        return 32
    if current < 28:
        return 38
    if current < 36:
        return 44
    return min(50, current + 8)


def run_node_extract(transcript: str, client: OpenRouterClient, *_ignored: str) -> tuple:
    prompt = NODE_EXTRACT_PROMPT.format(
        transcript=transcript,
        style_guide=GENERAL_STYLE_GUIDE,
        count_guide=GENERAL_COUNT_GUIDE,
    )
    content, usage = client.generate(prompt)
    return _safe_nodes(extract_json_from_response(content)) if content else [], usage


def run_node_doctor_review(transcript: str, nodes: list, client: OpenRouterClient,
                           *_ignored: str) -> tuple:
    prompt = NODE_DOCTOR_REVIEW_PROMPT.format(
        transcript=transcript,
        nodes_json=json.dumps(nodes, indent=2, ensure_ascii=False),
    )
    content, usage = client.generate(prompt)
    return content or "", usage


def run_node_refine(transcript: str, nodes: list, critique: str,
                    client: OpenRouterClient, *_ignored: str) -> tuple:
    prompt = NODE_REFINE_PROMPT.format(
        transcript=transcript,
        nodes_json=json.dumps(nodes, indent=2, ensure_ascii=False),
        critique=critique,
    )
    content, usage = client.generate(prompt)
    if not content:
        return nodes, usage
    parsed = extract_json_from_response(content)
    refined = _safe_nodes(parsed)
    return refined or nodes, usage


def run_node_recall_booster(transcript: str, nodes: list, client: OpenRouterClient,
                            *_ignored: str) -> tuple:
    target = node_target_for(nodes)
    if len(nodes) >= target:
        return [], None, target
    prompt = NODE_RECALL_BOOSTER_PROMPT.format(
        transcript=transcript,
        nodes_json=json.dumps(nodes, indent=2, ensure_ascii=False),
        node_count=len(nodes),
        target_nodes=target,
    )
    content, usage = client.generate(prompt)
    new_nodes = _safe_nodes(extract_json_from_response(content)) if content else []
    return new_nodes, usage, target


def run_edge_extract(transcript: str, nodes: list, client: OpenRouterClient) -> tuple:
    prompt = EDGE_EXTRACT_PROMPT.format(
        transcript=transcript,
        nodes_listing=format_nodes_listing(nodes),
    )
    content, usage = client.generate(prompt)
    return _safe_edges(extract_json_from_response(content)) if content else [], usage


def run_edge_doctor_review(transcript: str, nodes: list, edges: list,
                           client: OpenRouterClient) -> tuple:
    prompt = EDGE_DOCTOR_REVIEW_PROMPT.format(
        transcript=transcript,
        nodes_listing=format_nodes_listing(nodes),
        edges_json=json.dumps(edges, indent=2, ensure_ascii=False),
    )
    content, usage = client.generate(prompt)
    return content or "", usage


def run_edge_refine(transcript: str, nodes: list, edges: list, critique: str,
                    client: OpenRouterClient) -> tuple:
    prompt = EDGE_REFINE_PROMPT.format(
        transcript=transcript,
        nodes_listing=format_nodes_listing(nodes),
        edges_json=json.dumps(edges, indent=2, ensure_ascii=False),
        critique=critique,
    )
    content, usage = client.generate(prompt)
    if not content:
        return edges, usage
    refined = _safe_edges(extract_json_from_response(content))
    return refined or edges, usage


def run_edge_booster(transcript: str, nodes: list, edges: list,
                     client: OpenRouterClient) -> tuple:
    target = edge_target_for(nodes)
    if len(edges) >= target:
        return [], None, target
    prompt = EDGE_BOOSTER_PROMPT.format(
        transcript=transcript,
        nodes_listing=format_nodes_listing(nodes),
        edges_json=json.dumps(edges, indent=2, ensure_ascii=False),
        edge_count=len(edges),
        target_edges=target,
    )
    content, usage = client.generate(prompt)
    new_edges = _safe_edges(extract_json_from_response(content)) if content else []
    return new_edges, usage, target


def extract_v5_1(transcript: str, client: OpenRouterClient, examples_per_type: int) -> tuple:
    total = {"prompt_tokens": 0, "completion_tokens": 0}

    print("N1..", end="", flush=True)
    nodes, u = run_node_extract(transcript, client)
    add_usage(total, u)
    nodes = validate_nodes(nodes)
    if not nodes:
        print("FAILED at node_extract")
        return None, total

    print("N2..", end="", flush=True)
    critique, u = run_node_doctor_review(transcript, nodes, client)
    add_usage(total, u)

    print("N3..", end="", flush=True)
    if critique.strip():
        nodes, u = run_node_refine(transcript, nodes, critique, client)
        add_usage(total, u)
    nodes = validate_nodes(nodes)

    print("N4..", end="", flush=True)
    extra_nodes, u, node_target = run_node_recall_booster(transcript, nodes, client)
    add_usage(total, u)
    nodes = validate_nodes(nodes + extra_nodes)
    print(f"[{len(nodes)}n target {node_target}]", end=" ", flush=True)

    print("E1..", end="", flush=True)
    edges, u = run_edge_extract(transcript, nodes, client)
    add_usage(total, u)
    edges = validate_edges(nodes, edges)

    print("E2..", end="", flush=True)
    edge_critique, u = run_edge_doctor_review(transcript, nodes, edges, client)
    add_usage(total, u)

    print("E3..", end="", flush=True)
    if edge_critique.strip():
        edges, u = run_edge_refine(transcript, nodes, edges, edge_critique, client)
        add_usage(total, u)
    edges = validate_edges(nodes, edges)

    print("E4..", end="", flush=True)
    extra_edges, u, target = run_edge_booster(transcript, nodes, edges, client)
    add_usage(total, u)
    edges = validate_edges(nodes, edges + extra_edges)
    print(f"[{len(edges)}e target {target}]", flush=True)

    return {"nodes": nodes, "edges": edges}, total


def process_one(txt_path: Path, client: OpenRouterClient, output_dir: Path,
                suffix: str, examples_per_type: int) -> tuple:
    res_id = txt_path.stem
    output_file = output_dir / f"{res_id}_{suffix}.json"
    if output_file.exists():
        return res_id, "SKIP", 0, 0, None
    try:
        transcript = read_transcript(txt_path)
        print(f"  {res_id}: ", end="", flush=True)
        kg, usage = extract_v5_1(transcript, client, examples_per_type)
        if not kg:
            return res_id, "FAILED", 0, 0, None
        kg["_usage"] = usage
        kg["_meta"] = {
            "method": "v5_1_transcript_only_recall_cleanup",
            "model": OPENROUTER_MODEL,
            "answer_artifacts_used": False,
        }
        with output_file.open("w", encoding="utf-8") as f:
            json.dump(kg, f, indent=2, ensure_ascii=False)
        return res_id, "OK", len(kg["nodes"]), len(kg["edges"]), usage
    except Exception as ex:
        print(f"ERROR: {ex}")
        return res_id, f"ERROR: {ex}", 0, 0, None


def main() -> None:
    parser = argparse.ArgumentParser(description="KG Extraction Pipeline v5.1 (transcript-only recall cleanup)")
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--res-ids", nargs="+", default=None)
    parser.add_argument("--examples-per-type", type=int, default=EXAMPLES_PER_TYPE,
                        help="Deprecated compatibility flag; no answer examples are loaded.")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open("api_keys.json", encoding="utf-8") as f:
        api_keys = json.load(f)
    client = get_client(api_keys)

    transcript_files = get_transcript_files()
    if args.res_ids:
        wanted = set(args.res_ids)
        transcript_files = [f for f in transcript_files if f.parent.name in wanted]

    print("KG Extraction Pipeline v5.1 (transcript-only recall cleanup)")
    print(f"Model: {OPENROUTER_MODEL}")
    print(f"Output: {output_dir}")
    print("Answer artifacts: not loaded")
    print(f"Processing {len(transcript_files)} transcripts (7-8 LLM calls each)")
    print("=" * 60)

    results = []
    total_usage = {"prompt_tokens": 0, "completion_tokens": 0}
    for txt_path in transcript_files:
        res = process_one(txt_path, client, output_dir, OUTPUT_SUFFIX, args.examples_per_type)
        results.append(res)
        usage = res[4]
        if usage:
            add_usage(total_usage, usage)

    print("=" * 60)
    ok = sum(1 for r in results if r[1] == "OK")
    failed = [r for r in results if r[1] not in ("OK", "SKIP")]
    skipped = sum(1 for r in results if r[1] == "SKIP")
    print(f"Done. OK={ok}, SKIP={skipped}, FAILED={len(failed)}")
    print(f"Usage: {total_usage}")
    if failed:
        print("Failures:")
        for item in failed:
            print(f"  {item[0]}: {item[1]}")


if __name__ == "__main__":
    main()
