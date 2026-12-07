#!/usr/bin/env python3
"""
Extract per-transcript KGs from ACI transcripts using a 1-pass GLM extraction.

Uses the same EXTRACTION_PROMPT as the platform's kg_extraction.py naive mode.
Outputs unified per-transcript KGs to data/aci_kgs/student_original/ACI*.json.

The output schema matches the unified-graph minimal interchange format expected
by nac.py and graphrag_qa_pipeline.py — nodes have id, text, type, occurrences
(list of {res_id, turn_id}). Edges reference source_id/target_id and carry
res_id/turn_id. We use a flat scheme (one transcript → one unified KG) so each
per-transcript KG can be canonicalized and queried independently.

Cost target: 20 transcripts × ~1 GLM call (~3000 in / ~1500 out tokens) ≈ $0.50.
"""
from __future__ import annotations
import json
import re
import time
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = Path(__file__).resolve().parent.parent
TRANSCRIPT_DIR = ROOT / "data" / "aci_transcripts"
OUT_DIR = ROOT / "data" / "aci_kgs" / "student_original"
OUT_DIR.mkdir(parents=True, exist_ok=True)

API_KEYS = json.loads(Path("/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/api_keys.json").read_text())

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

NEGATION: When the patient denies a symptom (e.g., "no chest pain", "denied shortness of breath"),
record it as a SYMPTOM node with text prefix 'absent ' (e.g., "absent chest pain", "absent shortness of breath").

TRANSCRIPT:
{transcript}

## FORMAT REQUIREMENTS:
- Node IDs: "N_001", "N_002", etc.
- turn_id: String format "P-X" or "D-X" (P=Patient, D=Doctor, X=turn number)
  Example: "P-1", "D-39" (from [P-1], [D-39] in transcript)

Output JSON with nodes (id, text, type, evidence, turn_id) and edges (source_id, target_id, type, evidence, turn_id).
Output ONLY valid JSON."""


def call_glm(prompt: str, max_tokens: int = 8000) -> tuple[str, dict]:
    from openai import OpenAI
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=API_KEYS["openrouter"])
    for attempt in range(3):
        try:
            r = client.chat.completions.create(
                model="z-ai/glm-4.7-flash",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=0.0,
                extra_body={"reasoning": {"enabled": False}},
            )
            content = r.choices[0].message.content or ""
            usage = {
                "prompt_tokens": r.usage.prompt_tokens,
                "completion_tokens": r.usage.completion_tokens,
            }
            if hasattr(r.usage, "cost") and r.usage.cost:
                usage["cost"] = r.usage.cost
            return content, usage
        except Exception as e:
            print(f"  (glm err: {e}, retry {attempt+1})", flush=True)
            time.sleep(2 ** attempt)
    return "", {}


def extract_json(text: str) -> dict | None:
    try:
        return json.loads(text)
    except Exception:
        pass
    if text.strip().startswith("```"):
        parts = text.split("```")
        for p in parts:
            p = p.strip()
            if p.startswith("json"):
                p = p[4:].strip()
            try:
                return json.loads(p)
            except Exception:
                continue
    m = re.search(r"\{[\s\S]*\}", text)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            try:
                fixed = re.sub(r",(\s*[}\]])", r"\1", m.group(0))
                return json.loads(fixed)
            except Exception:
                return None
    return None


def to_unified_format(kg: dict, res_id: str) -> dict:
    """Convert per-transcript KG to the unified minimal-interchange schema
    expected by graphrag_qa_pipeline. Each node gets occurrences=[{res_id,turn_id}];
    each edge gets res_id/turn_id."""
    nodes = []
    for n in kg.get("nodes", []):
        nodes.append({
            "id": n["id"],
            "text": n["text"],
            "type": (n.get("type") or "").upper(),
            "evidence": n.get("evidence", ""),
            "turn_id": n.get("turn_id", ""),
            "occurrences": [{"res_id": res_id, "turn_id": n.get("turn_id", "")}],
        })
    valid_ids = {n["id"] for n in nodes}
    edges = []
    for e in kg.get("edges", []):
        if e.get("source_id") in valid_ids and e.get("target_id") in valid_ids:
            edges.append({
                "source_id": e["source_id"],
                "target_id": e["target_id"],
                "type": (e.get("type") or "").upper(),
                "evidence": e.get("evidence", ""),
                "turn_id": e.get("turn_id", ""),
                "res_id": res_id,
            })
    return {"nodes": nodes, "edges": edges}


def process_one(tdir: Path) -> dict:
    aci_id = tdir.name
    out_path = OUT_DIR / f"{aci_id}.json"
    if out_path.exists():
        try:
            existing = json.loads(out_path.read_text())
            return {"aci_id": aci_id, "n_nodes": len(existing.get("nodes", [])),
                    "n_edges": len(existing.get("edges", [])), "cached": True}
        except Exception:
            pass
    transcript = (tdir / f"{aci_id}.txt").read_text()
    prompt = EXTRACTION_PROMPT.format(transcript=transcript)
    content, usage = call_glm(prompt)
    kg = extract_json(content)
    if not kg or "nodes" not in kg:
        return {"aci_id": aci_id, "error": "no_kg", "raw_len": len(content),
                "usage": usage}
    unified = to_unified_format(kg, aci_id)
    out_path.write_text(json.dumps(unified, indent=2, ensure_ascii=False))
    return {"aci_id": aci_id, "n_nodes": len(unified["nodes"]),
            "n_edges": len(unified["edges"]), "usage": usage}


def main():
    tdirs = sorted([d for d in TRANSCRIPT_DIR.iterdir()
                    if d.is_dir() and d.name.startswith("ACI")])
    results = []
    print(f"Extracting KGs for {len(tdirs)} transcripts via GLM-4.7-flash naive ...", flush=True)
    # Run with concurrency=3 (OpenRouter rate friendly).
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = {ex.submit(process_one, td): td for td in tdirs}
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            tag = " (cached)" if r.get("cached") else ""
            err = f" ERR: {r['error']}" if "error" in r else ""
            cost = ""
            if r.get("usage", {}).get("cost"):
                cost = f" cost=${r['usage']['cost']:.4f}"
            print(f"  {r['aci_id']:8} nodes={r.get('n_nodes', '-'):>3}"
                  f" edges={r.get('n_edges', '-'):>3}{tag}{cost}{err}", flush=True)
    # Summary
    summary_path = OUT_DIR / "_extraction_summary.json"
    total_cost = sum(r.get("usage", {}).get("cost", 0) or 0 for r in results)
    summary_path.write_text(json.dumps({
        "results": sorted(results, key=lambda r: r["aci_id"]),
        "total_estimated_cost_usd": round(total_cost, 4),
        "n_total": len(results),
        "n_errors": sum(1 for r in results if "error" in r),
    }, indent=2))
    print(f"\nTotal cost: ${total_cost:.4f}")
    print(f"Wrote summary: {summary_path}")


if __name__ == "__main__":
    main()
