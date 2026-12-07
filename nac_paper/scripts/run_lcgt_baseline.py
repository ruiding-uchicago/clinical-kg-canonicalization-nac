"""LangChain LLMGraphTransformer (LCGT) baseline runner.

Industry-standard "production engineering" baseline for KG extraction.
For each of 20 patient transcripts:
  1. Run LLMGraphTransformer with constrained schema (7 entity types + 6 relations)
  2. Convert to per-patient unified_graph schema (nodes/edges with turn_id)
After all 20: dump_graph → unified KG. Then external scorer + QA pipeline.
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

OPENROUTER_KEY = os.environ["OPENROUTER_API_KEY"]
TRANSCRIPTS_DIR = Path("/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/src/Clinical_KG_OS_LLM/transcripts")
OUT_DIR = Path("/home/ruiding/Hackathon2026/nac_paper/results/baselines/lcgt")
PER_PATIENT = OUT_DIR / "per_patient_kgs"
PER_PATIENT.mkdir(parents=True, exist_ok=True)

print("[lcgt] importing…", flush=True)
from langchain_openai import ChatOpenAI
from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_core.documents import Document

ALLOWED_NODES = ["SYMPTOM", "DIAGNOSIS", "TREATMENT", "PROCEDURE", "LOCATION", "MEDICAL_HISTORY", "LAB_RESULT"]
ALLOWED_RELATIONSHIPS = ["INDICATES", "CAUSES", "CONFIRMS", "RULES_OUT", "TAKEN_FOR", "LOCATED_AT"]

print("[lcgt] LLM = qwen/qwen3-14b via OpenRouter (non-reasoning, prompt-based extraction)", flush=True)
# GLM-4.7-flash burns all tokens on hidden reasoning; gpt-oss-20b returns empty.
# qwen3-14b is non-reasoning + tool_choice-friendly + reliable for this LangChain pattern.
llm = ChatOpenAI(
    model="qwen/qwen3-14b",
    api_key=OPENROUTER_KEY,
    base_url="https://openrouter.ai/api/v1",
    temperature=0.0,
    max_tokens=4096,
    timeout=180,
    max_retries=5,
)

transformer = LLMGraphTransformer(
    llm=llm,
    allowed_nodes=ALLOWED_NODES,
    allowed_relationships=ALLOWED_RELATIONSHIPS,
    node_properties=False,
    relationship_properties=False,
    strict_mode=False,           # accept slightly off-schema outputs (we filter post-hoc)
    ignore_tool_usage=True,      # use prompt-based extraction (more compatible across models)
    additional_instructions=(
        "Entities are clinical concepts mentioned in a doctor-patient consultation. "
        "Preserve negation in entity ids when present (e.g., 'absent cough', 'no chest pain'). "
        "Do NOT extract conversational structure like Speaker, Question, or DialogueTurn — only clinical content."
    ),
)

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
print(f"[lcgt] {len(patients)} patients\n", flush=True)

for i, p in enumerate(patients, 1):
    res_id = p.name
    out_path = PER_PATIENT / f"{res_id}_lcgt.json"
    if out_path.exists():
        print(f"  [{i}/{len(patients)}] {res_id}: SKIP", flush=True)
        continue
    txt_path = p / f"{res_id}.txt"
    if not txt_path.exists():
        print(f"  [{i}/{len(patients)}] {res_id}: no .txt", flush=True)
        continue
    text = txt_path.read_text(encoding="utf-8")
    print(f"  [{i}/{len(patients)}] {res_id}: extracting…", flush=True)

    doc = Document(page_content=text)
    try:
        graph_docs = transformer.convert_to_graph_documents([doc])
    except Exception as ex:
        print(f"    FAILED: {ex}", flush=True)
        continue
    if not graph_docs:
        print(f"    no graph_documents returned", flush=True)
        continue
    gd = graph_docs[0]

    # GraphDocument has .nodes and .relationships
    name_to_id = {}
    nodes = []
    for j, n in enumerate(gd.nodes):
        name = (n.id or "").strip()
        if not name or name.lower() in name_to_id:
            continue
        nid = f"N_{j+1:03d}"
        name_to_id[name.lower()] = nid
        nodes.append({
            "id": nid,
            "text": name,
            "type": (n.type or "SYMPTOM").upper(),
            "evidence": "",
            "turn_id": find_first_turn_id(text, name),
        })

    edges = []
    for r in gd.relationships:
        src = (r.source.id or "").strip().lower()
        tgt = (r.target.id or "").strip().lower()
        if src not in name_to_id or tgt not in name_to_id:
            continue
        edges.append({
            "source_id": name_to_id[src],
            "target_id": name_to_id[tgt],
            "type": (r.type or "INDICATES").upper().replace(" ", "_"),
            "evidence": "",
            "turn_id": "",
        })

    out_path.write_text(json.dumps({"nodes": nodes, "edges": edges}, indent=2, ensure_ascii=False))
    print(f"    saved {out_path.name} ({len(nodes)}n / {len(edges)}e)", flush=True)

# Merge
print("\n[lcgt] merging via dump_graph…", flush=True)
INTERNAL_SRC = "/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/src"
env = {**os.environ, "PYTHONPATH": INTERNAL_SRC}
result = subprocess.run(
    [sys.executable, "-m", "Clinical_KG_OS_LLM.dump_graph",
     "--input", str(PER_PATIENT),
     "--output", str(OUT_DIR)],
    env=env,
    capture_output=True, text=True,
)
print(result.stdout[-1200:])
if result.returncode != 0:
    print(f"  stderr: {result.stderr[-500:]}")
print(f"\n[lcgt] DONE")
