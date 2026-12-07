"""medspaCy + ScispaCy non-LLM clinical baseline.

For each of 20 patient transcripts:
  1. Parse turn-by-turn (preserve [D-N]/[P-N] turn_id)
  2. Run scispacy en_core_sci_md NER on each turn
  3. Run medspaCy ConText for negation detection
  4. Heuristic-type entities (SYMPTOM/DIAGNOSIS/TREATMENT/PROCEDURE/LOCATION/
     MEDICAL_HISTORY/LAB_RESULT) using keyword cues
  5. Preserve negation polarity in entity text ("no X", "absent X") when ConText
     marks is_negated, mirroring the hackathon convention
  6. Edges = co-occurrence within the same turn (rate-limited per turn)
After all 20: dump_graph → unified KG. Then external scorer + QA pipeline.

This is a non-LLM rhetorical anchor: shows the floor of clinical NLP without LLMs.
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import spacy
import medspacy
from medspacy.context import ConTextRule

TRANSCRIPTS_DIR = Path("/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/src/Clinical_KG_OS_LLM/transcripts")
OUT_DIR = Path("/home/ruiding/Hackathon2026/nac_paper/results/baselines/medspacy")
PER_PATIENT = OUT_DIR / "per_patient_kgs"
PER_PATIENT.mkdir(parents=True, exist_ok=True)

# ─── Build pipeline: scispacy NER + medspaCy ConText ─────────────────────
print("[medspacy] loading scispacy en_core_sci_md…", flush=True)
nlp = spacy.load("en_core_sci_md")
# Add medspaCy ConText (the canonical clinical-NLP negation handler)
print("[medspacy] adding medspacy_context…", flush=True)
nlp.add_pipe("medspacy_context")

# ─── Heuristic type assignment ───────────────────────────────────────────
DIAGNOSIS_KW = {
    "covid","flu","influenza","pneumonia","bronchitis","asthma","diabetes",
    "hypertension","copd","cancer","tumor","stroke","infarction","sepsis",
    "anemia","arthritis","depression","anxiety","gerd","reflux","cold",
    "migraine","embolism","fracture","tear","rupture","apnea","insomnia",
    "ulcer","cirrhosis","hepatitis","gastritis","colitis","obesity",
}
TREATMENT_KW = {
    "tylenol","acetaminophen","ibuprofen","advil","aspirin","metformin",
    "lisinopril","atorvastatin","amlodipine","insulin","penicillin",
    "amoxicillin","prednisone","albuterol","ventolin","ozempic","statin",
    "antibiotic","antibiotics","medication","medications","tablet","pill",
    "capsule","inhaler","puffer","spray","cream","ointment","therapy",
}
PROCEDURE_KW = {
    "surgery","biopsy","x-ray","xray","ct","mri","scan","ultrasound",
    "endoscopy","colonoscopy","ekg","ecg","catheter","intubation",
    "transfusion","dialysis","vaccination","vaccine","operation","procedure",
}
LAB_KW = {
    "glucose","hemoglobin","creatinine","cholesterol","triglycerides",
    "wbc","rbc","platelet","sodium","potassium","tsh","a1c","ldl","hdl",
    "blood pressure","bp","heart rate","temperature","pulse","oximetry",
}
LOCATION_KW = {
    "chest","throat","nose","head","stomach","abdomen","back","leg","arm",
    "knee","ankle","shoulder","neck","ear","eye","mouth","lung","heart",
    "liver","kidney","brain","spine","skin","foot","hand","hip","sinus",
    "nostril","sinuses","trachea","bronchi","esophagus","intestine",
}
HISTORY_TRIGGER = re.compile(
    r"\b(history of|hx of|past medical|previously|years? ago|months? ago|"
    r"diagnosed with|had .* before|used to have)\b", re.I,
)

def assign_type(text: str, in_history_context: bool) -> str:
    t = text.lower().strip()
    # strip leading negation tokens to inspect base concept
    base = re.sub(r"^(no|not|absent|denies|denied|without|never)\s+", "", t)
    if any(kw in base for kw in DIAGNOSIS_KW):
        return "MEDICAL_HISTORY" if in_history_context else "DIAGNOSIS"
    if any(kw in base for kw in TREATMENT_KW):
        return "TREATMENT"
    if any(kw in base for kw in PROCEDURE_KW):
        return "PROCEDURE"
    if any(kw in base for kw in LAB_KW):
        return "LAB_RESULT"
    if any(kw in base for kw in LOCATION_KW):
        return "LOCATION"
    return "MEDICAL_HISTORY" if in_history_context else "SYMPTOM"

def parse_turns(text: str):
    """Yield (turn_id, content) tuples from a transcript."""
    pattern = re.compile(r"^\[([DP]-\d+)\]\s*[DP]?:?\s*(.*)$", re.M)
    for m in pattern.finditer(text):
        tid = m.group(1)
        rest = m.group(2).strip()
        # Pull continuation lines until next turn marker
        yield tid, rest

# Default INDICATES edge between symptom-like and disease-like things;
# fall back to a generic association otherwise. Keep edge volume bounded.
def edge_type(src_type: str, tgt_type: str) -> str:
    if {src_type, tgt_type} == {"SYMPTOM", "DIAGNOSIS"}:
        return "INDICATES"
    if {src_type, tgt_type} == {"TREATMENT", "DIAGNOSIS"}:
        return "TAKEN_FOR"
    if {src_type, tgt_type} == {"SYMPTOM", "LOCATION"}:
        return "LOCATED_AT"
    if {src_type, tgt_type} == {"PROCEDURE", "DIAGNOSIS"}:
        return "CONFIRMS"
    return "INDICATES"

# ─── Run on all 20 transcripts ───────────────────────────────────────────
patients = sorted(p for p in TRANSCRIPTS_DIR.iterdir()
                  if p.is_dir() and p.name.startswith("RES"))
print(f"[medspacy] {len(patients)} patients\n", flush=True)

for i, p in enumerate(patients, 1):
    res_id = p.name
    out_path = PER_PATIENT / f"{res_id}_medspacy.json"
    if out_path.exists():
        print(f"  [{i}/{len(patients)}] {res_id}: SKIP", flush=True)
        continue
    txt_path = p / f"{res_id}.txt"
    if not txt_path.exists():
        print(f"  [{i}/{len(patients)}] {res_id}: no .txt", flush=True)
        continue
    text = txt_path.read_text(encoding="utf-8")
    print(f"  [{i}/{len(patients)}] {res_id}: extracting…", flush=True)

    name_to_id = {}     # canonical key (lowercased text) → node id
    nodes = []
    edges = []
    seen_edges = set()

    for tid, content in parse_turns(text):
        if not content:
            continue
        in_hist = bool(HISTORY_TRIGGER.search(content))
        doc = nlp(content)
        # entities in this turn (collect ids in order to build co-occurrence edges)
        turn_ids = []
        for ent in doc.ents:
            ent_text = ent.text.strip().rstrip(",.;:!?")
            if not ent_text or len(ent_text) < 3:
                continue
            low = ent_text.lower()
            # Drop conversational/non-clinical fillers
            if low in {"yes","no","ok","okay","um","uh","sure","right","yeah",
                       "well","like","kind","sort","stuff","things","thing",
                       "case","time","day","days","week","weeks","month",
                       "months","year","years","today","tomorrow","yesterday",
                       "now","then","here","there","what","who","why","how"}:
                continue
            # Drop if any token is a contraction/pronoun-led phrase
            if any(t.text.lower() in {"i","i'm","i've","i'll","you","you're",
                                       "he","she","we","they","my","your"}
                   for t in ent):
                continue
            # Require ≥1 NOUN/PROPN/ADJ-of-substantive-form
            if not any(t.pos_ in {"NOUN","PROPN"} for t in ent):
                continue
            # Polarity preservation via ConText
            is_negated = bool(getattr(ent._, "is_negated", False))
            display = f"absent {ent_text.lower()}" if is_negated else ent_text.lower()
            key = display.lower()
            etype = assign_type(display, in_hist)

            if key not in name_to_id:
                nid = f"N_{len(nodes)+1:03d}"
                name_to_id[key] = nid
                nodes.append({
                    "id": nid,
                    "text": display,
                    "type": etype,
                    "evidence": ent.sent.text.strip()[:200] if ent.sent else "",
                    "turn_id": tid,
                })
            turn_ids.append((name_to_id[key], etype))

        # Build co-occurrence edges within this turn (cap fan-out at 6 to avoid blowup)
        for a_idx, (src_id, src_type) in enumerate(turn_ids):
            for tgt_id, tgt_type in turn_ids[a_idx+1:a_idx+7]:
                if src_id == tgt_id:
                    continue
                key = (src_id, tgt_id)
                if key in seen_edges:
                    continue
                seen_edges.add(key)
                edges.append({
                    "source_id": src_id,
                    "target_id": tgt_id,
                    "type": edge_type(src_type, tgt_type),
                    "evidence": "",
                    "turn_id": tid,
                })

    out_path.write_text(json.dumps({"nodes": nodes, "edges": edges},
                                   indent=2, ensure_ascii=False))
    print(f"    saved {out_path.name} ({len(nodes)}n / {len(edges)}e)", flush=True)

# ─── Merge via dump_graph (uses uv-managed env in internal repo) ─────────
print("\n[medspacy] merging via dump_graph (uv run from internal repo)…", flush=True)
INTERNAL_REPO = "/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal"
result = subprocess.run(
    ["uv", "run", "python", "-m", "Clinical_KG_OS_LLM.dump_graph",
     "--input", str(PER_PATIENT),
     "--output", str(OUT_DIR)],
    cwd=INTERNAL_REPO,
    capture_output=True, text=True,
)
print(result.stdout[-1200:])
if result.returncode != 0:
    print(f"  stderr: {result.stderr[-500:]}")
print(f"\n[medspacy] DONE")
