"""iText2KG baseline runner — clinical-aware via DocumentsDistiller.

Pipeline (recommended by iText2KG paper):
  1. DocumentsDistiller: distill transcript into structured clinical findings
     using a Pydantic schema covering our 7 entity types + 6 edge types.
  2. Pass the distilled JSON (formatted as natural-language sections) to
     iText2KG.build_graph for entity/relation extraction + dedup.
  3. Convert iText2KG's KnowledgeGraph to our unified_graph schema.
  4. Run dump_graph to merge per-patient KGs.

Reference: https://github.com/AuvaLab/itext2kg, WISE 2024
"""
import asyncio
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

OPENROUTER_KEY = os.environ["OPENROUTER_API_KEY"]
TRANSCRIPTS_DIR = Path("/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/src/Clinical_KG_OS_LLM/transcripts")
OUT_DIR = Path("/home/ruiding/Hackathon2026/nac_paper/results/baselines/itext2kg")
PER_PATIENT = OUT_DIR / "per_patient_kgs"
PER_PATIENT.mkdir(parents=True, exist_ok=True)

print("[itext2kg] importing…", flush=True)
from itext2kg import iText2KG
from itext2kg.documents_distiller import DocumentsDistiller
from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings
from pydantic import BaseModel, Field

# ─── Pydantic schema for clinical findings ───────────────────────────────
class ClinicalEntity(BaseModel):
    text: str = Field(description="The clinical entity text as mentioned in the transcript (preserve negation, e.g. 'absent cough')")
    type: str = Field(description="One of: SYMPTOM, DIAGNOSIS, TREATMENT, PROCEDURE, LOCATION, MEDICAL_HISTORY, LAB_RESULT")

class ClinicalRelation(BaseModel):
    subject: str = Field(description="Subject entity text (must match an entity above)")
    relation: str = Field(description="One of: INDICATES, CAUSES, CONFIRMS, RULES_OUT, TAKEN_FOR, LOCATED_AT")
    object: str = Field(description="Object entity text (must match an entity above)")

class ClinicalDistillation(BaseModel):
    entities: List[ClinicalEntity] = Field(default_factory=list, description="All clinical entities in the transcript")
    relations: List[ClinicalRelation] = Field(default_factory=list, description="All clinical relations between entities")

IE_QUERY = (
    "Extract all clinical entities from the doctor-patient transcript and the relations between them. "
    "Entities must be one of 7 types: SYMPTOM, DIAGNOSIS, TREATMENT, PROCEDURE, LOCATION, MEDICAL_HISTORY, LAB_RESULT. "
    "Relations must be one of 6 types: INDICATES, CAUSES, CONFIRMS, RULES_OUT, TAKEN_FOR, LOCATED_AT. "
    "Preserve negations (e.g. 'absent cough', 'no chest pain'). Do NOT extract conversational structure (speaker, dialogue turn). "
    "Only clinical content."
)

# ─── LLM ─────────────────────────────────────────────────────────────────
print("[itext2kg] LLM = openai/gpt-oss-20b via OpenRouter", flush=True)
llm = ChatOpenAI(
    model="openai/gpt-oss-20b",
    api_key=OPENROUTER_KEY,
    base_url="https://openrouter.ai/api/v1",
    temperature=0.0,
    max_tokens=4096,
    timeout=180,
    max_retries=5,
)

print("[itext2kg] loading BGE-M3…", flush=True)
embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-m3")

distiller = DocumentsDistiller(llm_model=llm)
extractor = iText2KG(llm_model=llm, embeddings_model=embeddings, sleep_time=2)

def find_first_turn_id(transcript: str, name: str) -> str:
    if not name: return ""
    n = name.lower()
    for line in transcript.split("\n"):
        m = re.match(r"\[([PD]-\d+)\]", line.strip())
        if not m: continue
        rest = line[m.end():].lower()
        if n in rest:
            return m.group(1)
    return ""

patients = sorted(p for p in TRANSCRIPTS_DIR.iterdir() if p.is_dir() and p.name.startswith("RES"))
print(f"[itext2kg] {len(patients)} patients\n", flush=True)

for i, p in enumerate(patients, 1):
    res_id = p.name
    out_path = PER_PATIENT / f"{res_id}_itext2kg.json"
    if out_path.exists():
        print(f"  [{i}/{len(patients)}] {res_id}: SKIP (already done)", flush=True)
        continue
    txt_path = p / f"{res_id}.txt"
    if not txt_path.exists():
        print(f"  [{i}/{len(patients)}] {res_id}: no .txt", flush=True)
        continue
    text = txt_path.read_text(encoding="utf-8")
    print(f"  [{i}/{len(patients)}] {res_id}: distilling…", flush=True)

    # Step 1: distill to clinical schema (async)
    try:
        distilled = asyncio.run(distiller.distill(
            documents=[text],
            output_data_structure=ClinicalDistillation,
            IE_query=IE_QUERY,
        ))
        if isinstance(distilled, list):
            # combine entries
            all_ents = []
            all_rels = []
            for d in distilled:
                if hasattr(d, 'entities'): all_ents.extend(d.entities)
                if hasattr(d, 'relations'): all_rels.extend(d.relations)
            ents = all_ents
            rels = all_rels
        elif hasattr(distilled, 'entities'):
            ents = distilled.entities
            rels = distilled.relations
        else:
            print(f"    distillation returned unexpected type: {type(distilled)}", flush=True)
            continue
        print(f"    distilled: {len(ents)} entities, {len(rels)} relations", flush=True)
    except Exception as ex:
        print(f"    distillation FAILED: {ex}", flush=True)
        continue

    # Step 2: convert to our unified_graph per-patient schema
    name_to_id = {}
    nodes = []
    for j, e in enumerate(ents):
        name = e.text.strip()
        if not name or name.lower() in name_to_id:
            continue
        nid = f"N_{j+1:03d}"
        name_to_id[name.lower()] = nid
        # Map to our 7 types (default to SYMPTOM if invalid)
        valid_types = {"SYMPTOM","DIAGNOSIS","TREATMENT","PROCEDURE","LOCATION","MEDICAL_HISTORY","LAB_RESULT"}
        ntype = e.type.upper().strip() if e.type else "SYMPTOM"
        if ntype not in valid_types:
            ntype = "SYMPTOM"
        nodes.append({
            "id": nid,
            "text": name,
            "type": ntype,
            "evidence": "",
            "turn_id": find_first_turn_id(text, name),
        })
    edges = []
    for r in rels:
        src = r.subject.strip().lower()
        tgt = r.object.strip().lower()
        if src not in name_to_id or tgt not in name_to_id:
            continue
        valid_rels = {"INDICATES","CAUSES","CONFIRMS","RULES_OUT","TAKEN_FOR","LOCATED_AT"}
        rtype = r.relation.upper().strip() if r.relation else "INDICATES"
        if rtype not in valid_rels:
            rtype = "INDICATES"
        edges.append({
            "source_id": name_to_id[src],
            "target_id": name_to_id[tgt],
            "type": rtype,
            "evidence": "",
            "turn_id": "",
        })

    out_path.write_text(json.dumps({"nodes": nodes, "edges": edges}, indent=2, ensure_ascii=False))
    print(f"    saved {out_path.name} ({len(nodes)}n / {len(edges)}e)", flush=True)

# ─── Merge per-patient → unified ───────────────────────────────────────────
print("\n[itext2kg] merging per-patient KGs via dump_graph…", flush=True)
INTERNAL_SRC = "/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/src"
env = {**os.environ, "PYTHONPATH": INTERNAL_SRC}
result = subprocess.run(
    [sys.executable, "-m", "Clinical_KG_OS_LLM.dump_graph",
     "--input", str(PER_PATIENT),
     "--output", str(OUT_DIR)],
    env=env,
    capture_output=True, text=True,
)
print(result.stdout[-1500:])
if result.returncode != 0:
    print(f"  stderr: {result.stderr[-500:]}")

print(f"\n[itext2kg] DONE. Look for unified_graph_per_patient_kgs.json in {OUT_DIR}")
