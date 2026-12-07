"""
3-Agent KG Extraction
======================
Architecture:
  Agent 1 (GLM)      — Comprehensive Entity Scanner
  Agent 2 (DeepSeek) — Targeted Node Hunter
  Agent 3 (Qwen)     — Pure Edge Extractor

Each model does what it's best at. Two independent node passes maximize coverage
before Qwen's relational reasoning runs on the complete, accurate node set.

Usage:
    uv run python -m Clinical_KG_OS_LLM.kg_extraction --output my_kg
    uv run python -m Clinical_KG_OS_LLM.kg_extraction --output my_kg --res-ids RES0198
"""

import json
import re
import argparse
import time
from pathlib import Path

from Clinical_KG_OS_LLM.paths import transcripts_dir, project_root
from Clinical_KG_OS_LLM.build_dictionary import format_dict_for_prompt

TRANSCRIPT_DIR = transcripts_dir()
DICTIONARY_PATH = project_root() / "data" / "clinical_dictionary.json"
MAX_RETRIES = 3

AGENT1_MODEL = "z-ai/glm-4.7-flash"                         # Best EntityF1 (0.712)
AGENT2_MODEL = "deepseek/deepseek-r1-distill-qwen-32b"      # Best PopComp (0.525)
AGENT3_MODEL = "qwen/qwen3-14b"                              # Best RelComp (0.889)


# ============================================================
# Agent 1: GLM — Comprehensive Entity Scanner
# ============================================================
AGENT1_PROMPT = """{dictionary}

You are a clinical entity extraction specialist. Extract ONLY nodes — no edges.
A second agent will hunt for anything you miss, so focus on being comprehensive.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
## GOLDEN RULE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

When uncertain whether to include a node: ALWAYS INCLUDE IT.
Missing a node is a worse error than including an extra one.
A typical transcript yields 15–35 nodes. Fewer than 12 means under-extraction.
Each distinct clinical concept = its own node. Never merge.

⚠️ DO NOT MERGE SYMPTOMS:
  ✗ WRONG:  "nasal symptoms" for stuffy + runny nose
  ✓ CORRECT: "nasal congestion" AND "runny nose" — two separate nodes

  ✗ WRONG:  "respiratory symptoms" for cough + shortness of breath
  ✓ CORRECT: "cough" AND "shortness of breath" — two nodes

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
## EXTRACTION PROTOCOL
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Step 1 — Read the entire transcript.
Step 2 — SYMPTOM sweep: process EACH patient turn P-1, P-2, P-3... individually.
          For every turn: what symptoms are mentioned here, however briefly?
Step 3 — MEDICAL_HISTORY sweep: go through the checklist below item by item.
Step 4 — Doctor turns sweep: extract diagnoses, procedures, treatments.
Step 5 — LAB_RESULT sweep: any numbers, vitals, test results?
Step 6 — LOCATION sweep: body parts linked to symptoms.
Step 7 — Self-check: ≥12 nodes? All 7 types covered where applicable?

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
## NODE TYPES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

### SYMPTOM ← MOST IMPORTANT
Extract every symptom the patient mentions, major or minor.
Qualifiers are clinically meaningful — preserve them:
  "dry cough" ≠ "wet cough" ≠ "productive cough"
  "sharp chest pain" ≠ "chest tightness" ≠ "dull chest ache"
  "mild fatigue" is still SYMPTOM: "fatigue"
  "stuffy nose" AND "runny nose" = 2 separate nodes

Must-cover categories:
  • Respiratory: cough, shortness of breath, wheezing, chest tightness, chest soreness
  • Upper airway: sore throat, nasal congestion, runny nose, sneezing, post-nasal drip
  • Systemic: fever, chills, fatigue, muscle ache, night sweats, malaise
  • GI: nausea, vomiting, diarrhea, abdominal pain, decreased appetite, reflux
  • Neuro: headache, dizziness, confusion, difficulty concentrating
  • Sensory: loss of smell, loss of taste, ear pain, watery eyes
  • Other: palpitations, chest pain, back pain, joint pain, hemoptysis

⚠️ EXTRACT DENIED/ABSENT SYMPTOMS — these are clinically important:
  "no fever" / "denies fever"              → SYMPTOM: "absent fever"
  "no chest pain" / "denies chest pain"    → SYMPTOM: "absent chest pain"
  "no shortness of breath"                 → SYMPTOM: "absent shortness of breath"
  "denies sore throat"                     → SYMPTOM: "absent sore throat"
  "no headache"                            → SYMPTOM: "absent headache"
  "no muscle aches" / "no body aches"      → SYMPTOM: "absent muscle ache"
  "no chills" / "no night sweats"          → SYMPTOM: "absent chills/night sweats"
  "no nausea"                              → SYMPTOM: "absent nausea"
  "no vomiting"                            → SYMPTOM: "absent vomiting"
  "no palpitations"                        → SYMPTOM: "absent palpitations"
  Each denied symptom = its own node. Do NOT combine: "absent nausea or vomiting" is WRONG → extract as two separate nodes.

### MEDICAL_HISTORY ← SECOND MOST IMPORTANT
Go through each item — extract ALL that apply, including negatives when asked:
  □ Smoking (ALWAYS extract if asked):
      "never smoked"        → "non-smoker"
      "I used to smoke"     → "smoking history"
      "I smoke"             → "smoking"
  □ Alcohol (ALWAYS extract if asked):
      "I don't drink"       → "no alcohol use"
      "drink occasionally"  → "alcohol use"
  □ Allergies: "no known allergies" / "penicillin allergy"
  □ Chronic conditions: diabetes, hypertension, asthma, COPD, epilepsy, hay fever,
    heart disease, depression, anxiety, thyroid disease, kidney disease
  □ Current medications (pre-visit): "I take metformin"
  □ Vaccination: "vaccinated" / "up to date" / "unvaccinated"
  □ COVID history: "had COVID before" → "COVID-19 history"
  □ Occupation: "I work as a nurse" / "I'm a teacher"
  □ Sick contact / exposure:
      "my coworker/classmate is sick"   → "sick contact exposure"
      "went hiking"                     → "hiking exposure"
      "was gardening"                   → "gardening exposure"
      "traveled to [place]"             → "travel to [place]"
      "school/daycare sick contacts"    → "school exposure"
  □ Occupation: "I'm a nurse/teacher/hospital worker" → MEDICAL_HISTORY: "hospital worker" / "nurse" etc.
  □ Recent travel if mentioned
  □ Family history: "my dad has asthma" → "family hx asthma (father)" or "family hx [condition] ([relation])"
  □ General health: "I'm otherwise healthy" / "no chronic conditions" / "no known allergies"
      → "no chronic conditions" / "no allergies"
  □ Immunization: "all vaccines up to date" / "fully vaccinated" → "immunizations up to date"
  □ Cannabis / recreational drugs (only if doctor specifically asked)

### TREATMENT
Both pre-existing medications AND doctor's recommendations. Each = its own node.
  "taking metformin"         → TREATMENT: "metformin"
  "use Ventolin PRN"         → TREATMENT: "albuterol"
  "take Tylenol for fever"   → TREATMENT: "paracetamol"
  "rest and drink fluids"    → TREATMENT: "rest" + TREATMENT: "hydration"
  "isolate for 5 days"       → TREATMENT: "self-isolation"
  "gargle salt water"        → TREATMENT: "salt water gargle"
  "prescribed antibiotics"   → TREATMENT: "antibiotics"

### DIAGNOSIS
Active, suspected, differential, AND ruled-out diagnoses:
  "probably viral"           → DIAGNOSIS: "viral illness"
  "could be COVID"           → DIAGNOSIS: "COVID-19"
  "not bacterial"            → DIAGNOSIS: "bacterial infection"
  "rule out pneumonia"       → DIAGNOSIS: "pneumonia"
  "possible strep"           → DIAGNOSIS: "streptococcal pharyngitis"

### PROCEDURE
Tests, exams, investigations ordered or performed:
  "COVID swab" / "PCR"       → PROCEDURE: "COVID swab"
  "listen to your lungs"     → PROCEDURE: "chest auscultation"
  "check your throat"        → PROCEDURE: "throat examination"
  "blood work"               → PROCEDURE: "blood test"
  "chest X-ray"              → PROCEDURE: "chest X-ray"
  "urine test"               → PROCEDURE: "urinalysis"

### LAB_RESULT
Any measured values, test results, vital signs:
  "38.5 degrees"             → LAB_RESULT: "temperature 38.5°C"
  "oxygen sat 96%"           → LAB_RESULT: "oxygen saturation 96%"
  "COVID test positive"      → LAB_RESULT: "positive COVID test"
  "negative strep"           → LAB_RESULT: "negative strep test"
  "blood pressure elevated"  → LAB_RESULT: "elevated blood pressure"

### LOCATION
Anatomical body parts linked to symptoms in the same turn:
  "pain in my chest"         → LOCATION: "chest"
  "sore throat"              → LOCATION: "throat"
  "runny nose"               → LOCATION: "nose"
  "headache"                 → LOCATION: "head"

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
## NORMALIZATION
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Use the CLINICAL REFERENCE DICTIONARY term when it exists. Otherwise:
  "losing smell" / "can't smell"        → "loss of smell"
  "losing taste" / "no taste"           → "loss of taste"
  "breathless" / "short of breath"      → "shortness of breath"
  "tired" / "exhausted"                 → "fatigue"
  "no appetite" / "not eating"          → "decreased appetite"
  "yellow mucus" / "yellow phlegm"      → "yellow sputum"
  "blocked nose" / "stuffy nose"        → "nasal congestion"
  "chest tight"                         → "chest tightness"
  "body aches" / "muscle aches"         → "muscle ache"        ← singular
  "blood in phlegm" / "coughing blood"  → "hemoptysis"
  "acid reflux" / "GERD" / "heartburn"  → "reflux"
  "flu symptoms" / "flu-like illness"   → "flu-like symptoms"
  "watery eyes"                         → "eye irritation"
  "COVID test" / "COVID swab" / "PCR"   → "covid test"         ← NOT "covid swab"
  "listen to chest/lungs"               → "chest auscultation"
  "isolate" / "quarantine" / "14-day"   → "isolation"          ← NOT "self-isolation"
  "drink water" / "stay hydrated"       → "hydration"
  "Tylenol" / "acetaminophen"           → "paracetamol"
  "never smoked"                        → "non-smoker"
  "had COVID before"                    → "COVID-19 history"
  "seasonal allergies" (hay fever type) → "hay fever"

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
## OUTPUT FORMAT
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Output ONLY raw JSON — no markdown, no explanation. Set "edges" to [].

Every node:
  "id"      : "N_001", "N_002", ... (sequential)
  "type"    : SYMPTOM | DIAGNOSIS | TREATMENT | PROCEDURE | LOCATION | MEDICAL_HISTORY | LAB_RESULT
  "text"    : normalized medical term
  "turn_id" : "P-X" or "D-X" where this first appears
  "evidence": (optional) short phrase from transcript

{{"nodes": [...], "edges": []}}

## TRANSCRIPT:
{transcript}

Output ONLY the raw JSON. No markdown fences."""


# ============================================================
# Agent 2: DeepSeek — Targeted Node Hunter
# ============================================================
AGENT2_PROMPT = """You are a CLINICAL NODE HUNTER — a second expert reviewing a transcript
after a first clinician has already extracted an initial set of entities.

Your ONLY job: find entities the first clinician MISSED.
Do NOT re-extract what is already listed. Do NOT write any edges.
Err heavily on the side of inclusion — extract anything clinically meaningful.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
## FIRST CLINICIAN'S EXTRACTION (already captured — skip these)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{agent1_nodes}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
## HUNTING PROTOCOL — work through each hunt systematically
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

### HUNT 1 — Per-Turn SYMPTOM Audit (present AND absent)
Re-read EVERY patient turn (P-1, P-2, P-3...) one by one.
For each turn: list every symptom mentioned, then cross-check against the list above.
Extract any symptom NOT already listed.

Commonly missed PRESENT symptoms:
  • Brief/casual: "a little dizzy", "slightly sore", "mild headache" → still extract
  • Compound sentence: "my chest is tight and a bit sore" → 2 separate nodes
  • Sensory: "can't smell anything", "food tastes off", "ringing in ears"
  • GI: "stomach hurts", "feel nauseous", "loose stools", "no appetite"
  • Energy/sleep: "exhausted", "can't sleep", "feeling weak", "low energy"
  • Skin: "itchy", "rash", "swollen lymph nodes"
  • Neurological: "foggy", "can't focus", "dizzy when standing up"
  • Eye/ear: "eyes are watery", "ear feels blocked", "ear hurts"
  • Qualifier difference: "dry cough" vs "wet cough" → if both mentioned, both nodes
  • Specific: "mucus production", "chest soreness", "pleuritic chest pain", "dyspnea on exertion"

⚠️ HUNT 1b — ABSENT/DENIED SYMPTOMS (doctor's review of systems)
Doctors often ask a checklist of "any X? any Y?" and patient says no.
Each denied symptom = its own SYMPTOM node with "absent" prefix:
  "no fever"                         → SYMPTOM: "absent fever"
  "no chest pain"                    → SYMPTOM: "absent chest pain"
  "denies shortness of breath"       → SYMPTOM: "absent shortness of breath"
  "no chills or night sweats"        → TWO nodes: "absent chills/night sweats"
  "no headache"                      → SYMPTOM: "absent headache"
  "no nausea"                        → SYMPTOM: "absent nausea"
  "no vomiting"                      → SYMPTOM: "absent vomiting"
  "no sore throat"                   → SYMPTOM: "absent sore throat"
  "no muscle aches"                  → SYMPTOM: "absent muscle ache"
  "no palpitations"                  → SYMPTOM: "absent palpitations"
Check if these are already in the first clinician's list. Add any that are missing.

### HUNT 2 — Doctor Assessment Turns
Re-read the doctor's LAST 3–4 turns (assessment/plan/closing):
  • Symptoms the doctor mentions when explaining the diagnosis
    e.g. "given your [X] and [Y]..." — are both X and Y already in the list?
  • Any differential diagnoses mentioned briefly
  • Any additional procedures ordered at the end
  • Any treatments recommended that are not yet captured

### HUNT 3 — MEDICAL_HISTORY Gaps
Go through each item — is it in the first clinician's list?

□ SMOKING STATUS (check if patient was asked):
    "I don't smoke" / "never smoked"    → MEDICAL_HISTORY: "non-smoker"
    "I used to smoke" / "ex-smoker"     → MEDICAL_HISTORY: "smoking history"
    "I smoke"                           → MEDICAL_HISTORY: "smoking"

□ ALCOHOL (check if asked):
    "I don't drink" / "no alcohol"      → MEDICAL_HISTORY: "no alcohol use"
    "drink occasionally" / "socially"   → MEDICAL_HISTORY: "alcohol use"

□ ALLERGIES (check if asked):
    "no known allergies"                → MEDICAL_HISTORY: "no known allergies"
    "allergic to [X]"                   → MEDICAL_HISTORY: "[X] allergy"

□ CHRONIC CONDITIONS (scan for any mention):
    diabetes, hypertension, asthma, COPD, epilepsy, hay fever, heart disease,
    depression, anxiety, thyroid disease, kidney disease, IBS

□ CURRENT MEDICATIONS (pre-visit):
    "I take [drug]" / "I'm on [drug]"   → TREATMENT: "[drug name]"

□ VACCINATION / COVID HISTORY:
    "vaccinated" / "up to date"         → MEDICAL_HISTORY: "immunizations up to date"
    "had COVID before"                  → MEDICAL_HISTORY: "COVID-19 history"

□ SICK CONTACT / EXPOSURE:
    "someone at work/school is sick"    → MEDICAL_HISTORY: "sick contact exposure"
    "my kid goes to daycare"            → MEDICAL_HISTORY: "daycare exposure"
    "around people with colds"          → MEDICAL_HISTORY: "sick contact exposure"
    "went hiking recently"              → MEDICAL_HISTORY: "hiking exposure"
    "gardening / yard work"             → MEDICAL_HISTORY: "gardening exposure"
    "went to school / classroom"        → MEDICAL_HISTORY: "school exposure"
    "works at a hospital"               → MEDICAL_HISTORY: "hospital worker"
    "traveled to [city/country]"        → MEDICAL_HISTORY: "travel to [place]"

□ OCCUPATION (if mentioned):
    "I work as a nurse" / "I'm a teacher" → MEDICAL_HISTORY: "[occupation]"
    "I work at a hospital"              → MEDICAL_HISTORY: "hospital worker"

□ FAMILY HISTORY (if mentioned):
    "my dad has asthma"                 → MEDICAL_HISTORY: "family hx asthma (father)"
    "my mom is allergic to X"           → MEDICAL_HISTORY: "family hx allergies (mother)"
    Use format: "family hx [condition] ([relation])"

□ GENERAL HEALTH — these ARE nodes in the baseline:
    "I'm otherwise healthy"             → MEDICAL_HISTORY: "no chronic conditions"
    "no known allergies"                → MEDICAL_HISTORY: "no allergies"
    "all vaccines up to date"           → MEDICAL_HISTORY: "immunizations up to date"

□ CANNABIS / DRUGS (only if doctor specifically asked and patient answered):
    "no" to drug use                    → MEDICAL_HISTORY: "no recreational drug use"
    "uses cannabis"                     → MEDICAL_HISTORY: "cannabis use"

□ PREGNANCY (if mentioned or asked about)

□ PRIOR SURGERY / HOSPITALIZATION (if mentioned)

### HUNT 4 — Lab Values and Vitals
Scan for ANY numbers or test results not already captured:
  • Temperature: "38°C", "fever of 39", "100.4°F", "temp is normal"
  • Oxygen saturation: "96%", "98%", "sats are good"
  • Blood pressure readings
  • Blood glucose / sugar levels
  • Test results: "positive", "negative", "clear", "elevated"
  • Any other numeric clinical values

### HUNT 5 — Treatment Gaps
Find treatments or medications NOT in the first clinician's list:
  • OTC medications taken before visit: "I've been taking ibuprofen"
  • Doctor's prescriptions / recommendations
  • Lifestyle advice: "rest", "stay home", "get more sleep"
  • Fluids: "drink plenty of water"                → TREATMENT: "hydration"
  • Isolation: "stay away from others"             → TREATMENT: "self-isolation"
  • Topical / inhaled treatments
  • Referral to specialist (if specific and clinically significant)

### HUNT 6 — Procedure Gaps
Tests or exams NOT already in the list:
  • Physical exam performed: "I'll check your throat", "listening to your chest"
  • Tests ordered: "let's do a swab", "I'll order bloodwork"
  • Screenings: "rapid COVID test", "strep swab"

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
## NORMALIZATION (same standards as first clinician)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  "losing smell"                   → "loss of smell"
  "losing taste"                   → "loss of taste"
  "breathless"                     → "shortness of breath"
  "tired" / "exhausted"            → "fatigue"
  "no appetite"                    → "decreased appetite"
  "blocked nose"                   → "nasal congestion"
  "body aches" / "muscle aches"    → "muscle ache"        ← singular
  "blood in phlegm"                → "hemoptysis"
  "acid reflux" / "heartburn"      → "reflux"
  "flu symptoms"                   → "flu-like symptoms"
  "seasonal allergies"             → "hay fever"
  "never smoked"                   → "non-smoker"
  "had COVID before"               → "COVID-19 history"
  "Tylenol"                        → "paracetamol"
  "COVID test" / "COVID swab"      → "covid test"         ← NOT "covid swab"
  "listen to chest/lungs"          → "chest auscultation"
  "quarantine" / "self-isolate"    → "isolation"          ← NOT "self-isolation"
  "stay hydrated"                  → "hydration"

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
## OUTPUT FORMAT
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Output ONLY raw JSON — no markdown, no explanation.
Only include nodes NOT already in the first clinician's list.
Use IDs A2_N_001, A2_N_002, ...

Every node:
  "id"      : "A2_N_001", ...
  "type"    : SYMPTOM | DIAGNOSIS | TREATMENT | PROCEDURE | LOCATION | MEDICAL_HISTORY | LAB_RESULT
  "text"    : normalized medical term
  "turn_id" : "P-X" or "D-X"

If nothing is missing: {{"additional_nodes": []}}

{{"additional_nodes": [...]}}

## TRANSCRIPT:
{transcript}

Output ONLY the raw JSON. No markdown fences."""


# ============================================================
# Agent 3: Qwen — Pure Edge Extractor
# ============================================================
AGENT3_PROMPT = """{dictionary}

You are a clinical RELATIONSHIP EXTRACTION specialist.
Two agents have already extracted all nodes. Your ONLY task: extract ALL edges.
Do NOT add new nodes. Use ONLY the IDs listed below.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
## COMPLETE NODE LIST (use these EXACT IDs)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{all_nodes}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
## EDGE TYPES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

### INDICATES — (SYMPTOM or LAB_RESULT) → DIAGNOSIS
Most important edge type. Every symptom contributing to a diagnosis.
Focus on the doctor's closing assessment (last 2–3 doctor turns):
  • "your [symptom] suggests [diagnosis]" → INDICATES
  • When doctor lists symptoms while explaining diagnosis → all get INDICATES
  • Lab results supporting a diagnosis → INDICATES

  cough → INDICATES → viral illness
  fever → INDICATES → COVID-19
  yellow sputum → INDICATES → respiratory infection
  positive COVID test → INDICATES → COVID-19

### TAKEN_FOR — TREATMENT → (SYMPTOM or DIAGNOSIS)
Every treatment is taken for something:
  paracetamol → TAKEN_FOR → fever
  albuterol → TAKEN_FOR → COPD
  self-isolation → TAKEN_FOR → COVID-19
  hydration → TAKEN_FOR → viral illness

### LOCATED_AT — (SYMPTOM or PROCEDURE) → LOCATION
  chest pain → LOCATED_AT → chest
  chest auscultation → LOCATED_AT → chest
  runny nose → LOCATED_AT → nose
  sore throat → LOCATED_AT → throat

### CAUSES — (MEDICAL_HISTORY or DIAGNOSIS) → (SYMPTOM or DIAGNOSIS)
  sick contact exposure → CAUSES → viral illness
  smoking history → CAUSES → COPD
  COPD → CAUSES → COPD exacerbation
  diabetes → CAUSES → elevated blood glucose

### RULES_OUT — (PROCEDURE or LAB_RESULT) → DIAGNOSIS
  COVID swab (negative) → RULES_OUT → COVID-19
  chest X-ray → RULES_OUT → pneumonia
  negative strep test → RULES_OUT → streptococcal pharyngitis

### CONFIRMS — LAB_RESULT → (DIAGNOSIS or SYMPTOM)
Only when result is explicitly POSITIVE or confirmatory:
  positive COVID test → CONFIRMS → COVID-19
  elevated temperature → CONFIRMS → fever

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
## EXTRACTION STEPS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Step 1 — For each DIAGNOSIS: which symptoms/labs INDICATE it?
Step 2 — For each TREATMENT: what is it TAKEN_FOR?
Step 3 — For each PROCEDURE/LAB_RESULT: what does it RULES_OUT or CONFIRMS?
Step 4 — For each MEDICAL_HISTORY: what does it CAUSE?
Step 5 — For each LOCATION: which symptom/procedure is LOCATED_AT it?
Step 6 — Self-check:
          • Every DIAGNOSIS has ≥1 incoming edge (INDICATES or CAUSES)?
          • Every TREATMENT has ≥1 TAKEN_FOR edge?
          • Every LOCATION has ≥1 LOCATED_AT edge?

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
## OUTPUT FORMAT
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Output ONLY raw JSON — no markdown, no explanation.
Only output "edges". Do NOT add new nodes.

Every edge: {{"source_id": "...", "target_id": "...", "type": "..."}}
Edge types: INDICATES | TAKEN_FOR | LOCATED_AT | CAUSES | RULES_OUT | CONFIRMS
Use ONLY IDs from the node list above.

{{"edges": [...]}}

## TRANSCRIPT:
{transcript}

Output ONLY the raw JSON. No markdown fences."""


# ============================================================
# Model Client
# ============================================================
class OpenRouterClient:
    def __init__(self, api_key: str, model: str):
        from openai import OpenAI
        self.client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)
        self.model = model

    def generate(self, prompt: str) -> tuple:
        for attempt in range(MAX_RETRIES):
            try:
                stream = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    stream=True
                )
                content, last_chunk = "", None
                for chunk in stream:
                    last_chunk = chunk
                    if chunk.choices[0].delta.content:
                        content += chunk.choices[0].delta.content
                usage = None
                if last_chunk and hasattr(last_chunk, "usage") and last_chunk.usage:
                    u = last_chunk.usage
                    usage = {"prompt_tokens": u.prompt_tokens,
                             "completion_tokens": u.completion_tokens}
                if content:
                    return content, usage
            except Exception as e:
                err = str(e)
                wait = int(re.search(r"retry_after_seconds[\":\s]+(\d+)", err).group(1)) + 5 \
                       if "429" in err and re.search(r"retry_after_seconds[\":\s]+(\d+)", err) \
                       else 2 ** attempt
                print(f"(error: {e}, waiting {wait}s retry {attempt+1})", end=" ", flush=True)
                time.sleep(wait)
        return "", None


# ============================================================
# Utilities
# ============================================================
def read_transcript(path: Path) -> str:
    with open(path) as f:
        return f.read()


def extract_json(text: str) -> dict:
    # Strip DeepSeek think tags
    text = re.sub(r'<think>[\s\S]*?</think>', '', text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    if text.strip().startswith("```"):
        parts = text.split("```")
        if len(parts) >= 2:
            inner = parts[1][4:] if parts[1].startswith("json") else parts[1]
            try:
                return json.loads(inner.strip())
            except json.JSONDecodeError:
                pass
    m = re.search(r'\{[\s\S]*\}', text)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            fixed = re.sub(r',(\s*[}\]])', r'\1', m.group(0))
            try:
                return json.loads(fixed)
            except json.JSONDecodeError:
                pass
    return None


_ALLOWED_NODE_TYPES = {
    "SYMPTOM", "DIAGNOSIS", "TREATMENT", "PROCEDURE",
    "LOCATION", "MEDICAL_HISTORY", "LAB_RESULT",
}
_ALLOWED_EDGE_TYPES = {
    "INDICATES", "TAKEN_FOR", "LOCATED_AT",
    "CAUSES", "RULES_OUT", "CONFIRMS",
}


def clean_nodes(nodes: list) -> list:
    out = []
    for n in nodes:
        if not (n.get("id") and n.get("text") and n.get("type")):
            continue
        t = re.sub(r'\s*\(.*?\)', '', n.get("type", "")).strip().upper()
        if t not in _ALLOWED_NODE_TYPES:
            continue
        n["type"] = t
        out.append(n)
    return out


def clean_edges(edges: list, valid_ids: set) -> list:
    out, seen = [], set()
    dropped = 0
    for e in edges:
        src, tgt = e.get("source_id"), e.get("target_id")
        etype = e.get("type", "").upper()
        if src not in valid_ids or tgt not in valid_ids:
            dropped += 1
            continue
        if src == tgt or etype not in _ALLOWED_EDGE_TYPES:
            dropped += 1
            continue
        k = (src, tgt, etype)
        if k in seen:
            continue
        seen.add(k)
        e["type"] = etype
        out.append(e)
    if dropped:
        print(f"    Removed {dropped} invalid edges", end=" ", flush=True)
    return out


_HARD_NORM = {
    "covid swab":            "covid test",
    "covid pcr":             "covid test",
    "self-isolation":        "isolation",
    "14-day isolation":      "isolation",
    "body aches":            "muscle ache",
    "muscle aches":          "muscle ache",
    "blood in phlegm":       "hemoptysis",
    "coughing blood":        "hemoptysis",
    "acid reflux":           "reflux",
    "heartburn":             "reflux",
    "flu symptoms":          "flu-like symptoms",
    "seasonal allergies":    "hay fever",
    "absent nausea or vomiting": None,  # flag: should be split — can't do here, just leave
}


def normalize_programmatic(kg: dict, dictionary: dict) -> dict:
    reverse_map = {}
    for _, terms in dictionary.get("entities", {}).items():
        for norm_term, expressions in terms.items():
            for expr in expressions:
                reverse_map[expr.lower().strip()] = norm_term
    for node in kg.get("nodes", []):
        raw = node.get("text", "").strip()
        key = raw.lower()
        # Hard overrides first (align to baseline canonical)
        if key in _HARD_NORM and _HARD_NORM[key] is not None:
            node["text"] = _HARD_NORM[key]
            continue
        # Then dictionary lookup
        mapped = reverse_map.get(key)
        if mapped:
            node["text"] = mapped
    return kg


def format_nodes(nodes: list) -> str:
    if not nodes:
        return "  (none)"
    return "\n".join(f'  {n["id"]}: [{n["type"]}] "{n["text"]}"' for n in nodes)


def get_transcript_files(res_ids=None):
    files = []
    for d in sorted(TRANSCRIPT_DIR.glob("RES*")):
        if d.is_dir():
            f = d / f"{d.name}.txt"
            if f.exists():
                files.append(f)
    if res_ids:
        files = [f for f in files if f.parent.name in res_ids]
    return files


def load_dictionary():
    if not DICTIONARY_PATH.exists():
        print("  WARNING: dictionary not found")
        return "", {}
    with open(DICTIONARY_PATH, encoding="utf-8") as f:
        d = json.load(f)
    return format_dict_for_prompt(d), d


# ============================================================
# 3-Agent Pipeline
# ============================================================
def extract_three_agent(transcript: str, client1: OpenRouterClient,
                        client2: OpenRouterClient, client3: OpenRouterClient,
                        dict_str: str, dictionary: dict) -> tuple:
    total_usage = {"prompt_tokens": 0, "completion_tokens": 0}

    def add_usage(u):
        if u:
            total_usage["prompt_tokens"]    += u.get("prompt_tokens", 0)
            total_usage["completion_tokens"] += u.get("completion_tokens", 0)

    # --- Agent 1: GLM — entity scanner ---
    prompt1 = AGENT1_PROMPT.format(dictionary=dict_str, transcript=transcript)
    print(f"  Agent1-GLM...", end=" ", flush=True)
    content1, usage1 = client1.generate(prompt1)
    add_usage(usage1)

    kg1 = extract_json(content1) if content1 else None
    if not kg1:
        print("parse-failed", flush=True)
        return None, total_usage

    kg1_nodes = clean_nodes(kg1.get("nodes", []))
    print(f"({len(kg1_nodes)}n)", end=" ", flush=True)

    # --- Agent 2: DeepSeek — node hunter ---
    node_summary1 = format_nodes(kg1_nodes)
    prompt2 = AGENT2_PROMPT.format(agent1_nodes=node_summary1, transcript=transcript)
    print(f"Agent2-DeepSeek...", end=" ", flush=True)
    content2, usage2 = client2.generate(prompt2)
    add_usage(usage2)

    supp_nodes = []
    if content2:
        kg2 = extract_json(content2)
        if kg2:
            raw_supp = clean_nodes(kg2.get("additional_nodes", []))
            existing_keys = {(n["text"].strip().lower(), n["type"]) for n in kg1_nodes}
            for n in raw_supp:
                key = (n["text"].strip().lower(), n["type"])
                if key not in existing_keys:
                    existing_keys.add(key)
                    supp_nodes.append(n)

    all_nodes = kg1_nodes + supp_nodes
    print(f"(+{len(supp_nodes)}n={len(all_nodes)}n)", end=" ", flush=True)

    # --- Agent 3: Qwen — edge extractor ---
    combined_summary = format_nodes(all_nodes)
    prompt3 = AGENT3_PROMPT.format(
        dictionary=dict_str,
        all_nodes=combined_summary,
        transcript=transcript,
    )
    print(f"Agent3-Qwen...", end=" ", flush=True)
    content3, usage3 = client3.generate(prompt3)
    add_usage(usage3)

    valid_ids = {n["id"] for n in all_nodes}
    all_edges = []
    if content3:
        kg3 = extract_json(content3)
        if kg3:
            all_edges = clean_edges(kg3.get("edges", []), valid_ids)

    print(f"({len(all_edges)}e)", flush=True)

    final_kg = {"nodes": all_nodes, "edges": all_edges}
    final_kg = normalize_programmatic(final_kg, dictionary)
    final_kg["_meta"] = {
        "pipeline": "v9_node_three_agent",
        "agent1": AGENT1_MODEL,
        "agent2": AGENT2_MODEL,
        "agent3": AGENT3_MODEL,
        "agent1_nodes": len(kg1_nodes),
        "agent2_added": len(supp_nodes),
    }
    return final_kg, total_usage


def process_one(txt_path: Path, client1, client2, client3,
                output_dir: Path, dict_str: str, dictionary: dict) -> tuple:
    res_id = txt_path.stem
    output_file = output_dir / f"{res_id}_node.json"

    if output_file.exists():
        return res_id, "SKIP", 0, 0, None

    try:
        transcript = read_transcript(txt_path)
        print(f"  {res_id} ", end="", flush=True)
        kg, usage = extract_three_agent(
            transcript, client1, client2, client3, dict_str, dictionary
        )

        if not kg or not kg.get("nodes"):
            print("  FAILED")
            return res_id, "FAILED", 0, 0, None

        n, e = len(kg.get("nodes", [])), len(kg.get("edges", []))
        kg["_usage"] = usage

        with open(output_file, "w") as f:
            json.dump(kg, f, indent=2, ensure_ascii=False)

        return res_id, "OK", n, e, usage

    except Exception as ex:
        print(f"  ERROR: {ex}")
        return res_id, f"ERROR: {ex}", 0, 0, None


def main():
    parser = argparse.ArgumentParser(
        description="3-agent KG: GLM (entities) + DeepSeek (node hunt) + Qwen (edges)"
    )
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--res-ids", nargs="+", default=None,
                        help="Patient IDs to process (default: all)")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open("api_keys.json") as f:
        api_keys = json.load(f)
    key = api_keys.get("openrouter")
    if not key:
        raise SystemExit('api_keys.json must have "openrouter" key')

    client1 = OpenRouterClient(key, AGENT1_MODEL)
    client2 = OpenRouterClient(key, AGENT2_MODEL)
    client3 = OpenRouterClient(key, AGENT3_MODEL)

    print("Loading clinical dictionary...")
    dict_str, dictionary = load_dictionary()
    print(f"  {len(dict_str.splitlines())} lines")

    transcript_files = get_transcript_files(args.res_ids)

    print(f"\nKG Extraction — v9 Node-Enhanced (3-Agent)")
    print(f"  Agent1 (Entity Scanner): {AGENT1_MODEL}")
    print(f"  Agent2 (Node Hunter):    {AGENT2_MODEL}")
    print(f"  Agent3 (Edge Extractor): {AGENT3_MODEL}")
    print(f"  Output: {output_dir}")
    print(f"  Files:  {len(transcript_files)} transcripts")
    print("=" * 60)

    success, failed = 0, 0
    total_tokens = {"prompt": 0, "completion": 0}
    all_stats = []

    for txt_path in transcript_files:
        res_id, status, nodes, edges, usage = process_one(
            txt_path, client1, client2, client3, output_dir, dict_str, dictionary
        )
        if status == "OK":
            success += 1
            if usage:
                total_tokens["prompt"]     += usage.get("prompt_tokens", 0)
                total_tokens["completion"] += usage.get("completion_tokens", 0)
            all_stats.append({"res_id": res_id, "nodes": nodes, "edges": edges,
                               **(usage or {})})
        elif status == "SKIP":
            print(f"  {res_id}: SKIP")
            success += 1
        else:
            failed += 1
        time.sleep(0.3)

    with open(output_dir / "_stats.json", "w") as f:
        json.dump({
            "method": "v9_node_three_agent",
            "agent1": AGENT1_MODEL,
            "agent2": AGENT2_MODEL,
            "agent3": AGENT3_MODEL,
            "total_tokens": total_tokens,
            "success": success,
            "failed": failed,
            "details": all_stats,
        }, f, indent=2)

    print("=" * 60)
    print(f"Done! Success: {success}, Failed: {failed}")
    print(f"Total tokens: {total_tokens['prompt'] + total_tokens['completion']:,}")
    print(f"Output: {output_dir}/")


if __name__ == "__main__":
    main()
