"""Commercial LLMs as the KG-extraction stage — the collaborator's "gut check".

The collaborator asked: *"The hackathon teams used open source models... would it
make sense to incorporate one of the LLMs in the KG generation stage and compare
the results? If the commercial and open source models are comparable in terms of
the comparison to the ground truth..."*

"KG generation stage" = building the KG; "comparison to the ground truth" = the
A-score against the curated baseline graph. So: build a KG from the same 20
transcripts with each of the four commercial models, push it through the SAME
shared entity-resolution step the platform gave every team (BGE-M3 cosine at
tau=0.85), and score it with the SAME scorer (code/kg_similarity_scorer.py)
against the same curated gold graph (222 nodes / 171 edges).

Reference distribution — the six hackathon teams, all open-weight:
    team6 0.9356 | team2 0.8843 | team3 0.8729 | team1 0.8281 | team5 0.8160 | team4 0.7961
    (n=6, mean 0.8555, SD 0.0517)

Fairness notes, stated up front:
  * Extraction prompt is the platform's naive 1-pass prompt, identical across the
    four models. The teams instead built multi-stage engineered pipelines (3-13
    LLM calls, review/critique loops - App. H). This comparison is therefore
    "one commercial model, one naive pass" vs "six open models, engineered
    pipelines" and is DESCRIPTIVE. It is not a controlled model comparison and
    must not be reported as one.
  * n=4 commercial vs n=6 open. Report where the commercial points land relative
    to the open-weight range; do NOT run a significance test on 4 vs 6 models.

Output: results/commercial_kg_extraction.json + per-model unified graphs.
"""
import argparse
import json
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HACK = Path("/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_public")
NAC = Path("/home/ruiding/Hackathon2026/nac_paper")
OUT = NAC / "2026aug07_newexp_commercial_embedders"
KG_DIR = OUT / "kgs"
KG_DIR.mkdir(parents=True, exist_ok=True)
KEYS = json.loads(Path("/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/api_keys.json").read_text())

GOLD = HACK / "data/baseline_curated/unified_graph_curated.json"
TRANSCRIPTS = HACK / "data/transcripts"
ER_THRESHOLD = 0.85

MODELS = {
    # commercial
    "gpt-5.2":            ("openai", "gpt-5.2"),
    "claude-sonnet-4-5":  ("anthropic", "claude-sonnet-4-5-20250929"),
    "gemini-3-flash":     ("google", "gemini-3-flash-preview"),
    "grok-4-1":           ("xai", "grok-4-1-fast-reasoning"),
    # open-weight MATCHED CONTROLS — same naive 1-pass prompt, same merge, same
    # scorer. Without these the commercial numbers are uninterpretable: the six
    # hackathon teams ran engineered multi-stage pipelines, so commercial-naive
    # vs team-engineered confounds model with pipeline. These two arms are the
    # apples-to-apples comparison the collaborator's question actually needs.
    "glm-4.7-flash":      ("openrouter", "z-ai/glm-4.7-flash"),
    "qwen3-14b":          ("openrouter", "qwen/qwen3-14b"),
}
COMMERCIAL = {"gpt-5.2", "claude-sonnet-4-5", "gemini-3-flash", "grok-4-1"}

# Verbatim from the platform's naive extraction mode (same prompt the ACI
# replication used for GLM-4.7-flash), so the only thing that varies is the model.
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


def call(provider, model, prompt, max_tokens=16000):
    if provider == "openai":
        import openai
        c = openai.OpenAI(api_key=KEYS["openai"])
        r = c.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}],
                                      max_completion_tokens=max_tokens)
        return r.choices[0].message.content or ""
    if provider == "anthropic":
        import anthropic
        c = anthropic.Anthropic(api_key=KEYS["anthropic"])
        r = c.messages.create(model=model, max_tokens=8000,
                              messages=[{"role": "user", "content": prompt}])
        return "".join(b.text for b in r.content if hasattr(b, "text"))
    if provider == "google":
        import google.generativeai as g
        g.configure(api_key=KEYS["gemini"])
        return g.GenerativeModel(model).generate_content(prompt).text
    if provider == "openrouter":
        import openai
        c = openai.OpenAI(api_key=KEYS["openrouter"], base_url="https://openrouter.ai/api/v1")
        r = c.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}],
                                      max_tokens=max_tokens)
        return r.choices[0].message.content or ""
    import openai
    c = openai.OpenAI(api_key=KEYS["xai"], base_url="https://api.x.ai/v1")
    r = c.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}],
                                  max_tokens=max_tokens)
    return r.choices[0].message.content or ""


def parse_json(raw):
    if not raw:
        return None
    s = raw.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    try:
        return json.loads(s)
    except Exception:
        m = re.search(r"\{.*\}", s, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                return None
    return None


def extract_one(provider, model, res_id, text, cache_dir):
    cf = cache_dir / f"{res_id}.json"
    if cf.exists():
        return res_id, json.loads(cf.read_text()), True
    prompt = EXTRACTION_PROMPT.format(transcript=text)
    for attempt in range(4):
        try:
            kg = parse_json(call(provider, model, prompt))
            if kg and isinstance(kg.get("nodes"), list):
                cf.write_text(json.dumps(kg, ensure_ascii=False))
                return res_id, kg, False
        except Exception:
            pass
        time.sleep(2 * (attempt + 1))
    cf.write_text(json.dumps({"nodes": [], "edges": []}))
    return res_id, {"nodes": [], "edges": []}, False


# ── shared ER merge, mirroring code/dump_graph.py ───────────────────────────
def normalize(name):
    return re.sub(r"\s+", " ", (name or "").strip().lower())


def is_negated(name):
    n = normalize(name)
    return n.startswith("absent ") or n.startswith("no ") or n.startswith("denies ")


_MODEL = None
def embed(texts):
    global _MODEL
    from sentence_transformers import SentenceTransformer
    if _MODEL is None:
        _MODEL = SentenceTransformer("BAAI/bge-m3", device="cuda")
    return _MODEL.encode(texts, batch_size=128, convert_to_numpy=True,
                         normalize_embeddings=True, show_progress_bar=False).astype(np.float32)


def merge_unified(per_transcript):
    """Collect raw entities across transcripts, entity-resolve within (type,
    negation-status) at BGE-M3 cosine >= 0.85, emit a unified graph in the
    curated-baseline interchange format."""
    raw = []           # (res_id, local_id, text, type, turn_id)
    raw_edges = []
    for res_id, kg in per_transcript.items():
        for n in kg.get("nodes", []):
            if not isinstance(n, dict) or not n.get("text"):
                continue
            raw.append((res_id, str(n.get("id")), str(n["text"]), str(n.get("type", "SYMPTOM")),
                        str(n.get("turn_id", ""))))
        for e in kg.get("edges", []):
            if not isinstance(e, dict):
                continue
            raw_edges.append((res_id, str(e.get("source_id")), str(e.get("target_id")),
                              str(e.get("type", "")), str(e.get("turn_id", ""))))

    by_bucket = defaultdict(list)
    for r in raw:
        by_bucket[(r[3], is_negated(r[2]))].append(r)

    canonical = {}      # (res_id, local_id) -> canonical text
    for (ntype, neg), items in by_bucket.items():
        names = sorted({normalize(i[2]) for i in items})
        if not names:
            continue
        embs = embed(names) if len(names) > 1 else np.zeros((1, 1), dtype=np.float32)
        assigned, clusters = set(), []
        for i, ni in enumerate(names):
            if ni in assigned:
                continue
            cluster = [ni]; assigned.add(ni)
            if len(names) > 1:
                for j in range(i + 1, len(names)):
                    nj = names[j]
                    if nj in assigned:
                        continue
                    if float(embs[i] @ embs[j]) >= ER_THRESHOLD:
                        cluster.append(nj); assigned.add(nj)
            clusters.append(cluster)
        cmap = {}
        for cl in clusters:
            rep = min(cl, key=len)          # dump_graph.py: canonical = min(cluster, key=len)
            for nm in cl:
                cmap[nm] = rep
        for it in items:
            canonical[(it[0], it[1])] = cmap.get(normalize(it[2]), normalize(it[2]))

    text2id, nodes = {}, []
    occ = defaultdict(list)
    ntype_of = {}
    for res_id, lid, text, ntype, turn in raw:
        c = canonical.get((res_id, lid), normalize(text))
        key = (c, ntype)
        if key not in text2id:
            text2id[key] = f"E_{len(text2id)+1:04d}"
            ntype_of[key] = ntype
        occ[key].append({"res_id": res_id, "turn_id": turn})
    for key, nid in text2id.items():
        nodes.append({"id": nid, "text": key[0], "type": ntype_of[key],
                      "occurrences": occ[key]})

    local2canon = {}
    for res_id, lid, text, ntype, turn in raw:
        c = canonical.get((res_id, lid), normalize(text))
        local2canon[(res_id, lid)] = text2id.get((c, ntype))
    edges, seen_e = [], set()
    for res_id, s, t, etype, turn in raw_edges:
        si, ti = local2canon.get((res_id, s)), local2canon.get((res_id, t))
        if not si or not ti or si == ti:
            continue
        k = (si, ti, etype)
        if k in seen_e:
            continue
        seen_e.add(k)
        edges.append({"source_id": si, "target_id": ti, "type": etype,
                      "res_id": res_id, "turn_id": turn})
    return {"nodes": nodes, "edges": edges}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="all")
    args = ap.parse_args()

    transcripts = {}
    for d in sorted(TRANSCRIPTS.iterdir()):
        f = d / f"{d.name}.txt"
        if f.exists():
            transcripts[d.name] = f.read_text(encoding="utf-8", errors="ignore")
    print(f"transcripts: {len(transcripts)}")

    import sys
    sys.path.insert(0, str(NAC / "code"))
    from kg_similarity_scorer import compute_similarity
    gold = json.loads(GOLD.read_text())
    print(f"gold KG: {len(gold['nodes'])} nodes / {len(gold['edges'])} edges")

    want = MODELS if args.models == "all" else {k: v for k, v in MODELS.items()
                                                if k in args.models.split(",")}
    results = {}
    for label, (provider, model) in want.items():
        t0 = time.time()
        cache = KG_DIR / label
        cache.mkdir(parents=True, exist_ok=True)
        print(f"\n[{label}] extracting {len(transcripts)} transcripts …", flush=True)
        per = {}
        n_cached = 0
        with ThreadPoolExecutor(max_workers=5) as ex:
            futs = [ex.submit(extract_one, provider, model, rid, txt, cache)
                    for rid, txt in transcripts.items()]
            for fu in as_completed(futs):
                rid, kg, cached = fu.result()
                per[rid] = kg
                n_cached += cached
        n_raw = sum(len(k.get("nodes", [])) for k in per.values())
        empty = sum(1 for k in per.values() if not k.get("nodes"))
        print(f"  raw nodes {n_raw} | empty transcripts {empty} | cached {n_cached}")

        unified = merge_unified(per)
        (KG_DIR / f"unified_{label}.json").write_text(json.dumps(unified, ensure_ascii=False, indent=1))
        sim = compute_similarity(unified, gold)
        results[label] = {"A_composite": sim["composite_score"],
                          "n_nodes": len(unified["nodes"]), "n_edges": len(unified["edges"]),
                          "n_raw_nodes": n_raw, "n_empty_transcripts": empty,
                          "detail": sim, "runtime_sec": round(time.time() - t0, 1)}
        print(f"  unified: {len(unified['nodes'])} nodes / {len(unified['edges'])} edges"
              f"  →  A_composite = {sim['composite_score']:.4f}   ({time.time()-t0:.0f}s)")

    ref = {"team6": 0.9356, "team2": 0.8843, "team3": 0.8729,
           "team1": 0.8281, "team5": 0.8160, "team4": 0.7961}
    comm = {k: v for k, v in results.items() if k in COMMERCIAL}
    openw = {k: v for k, v in results.items() if k not in COMMERCIAL}
    payload = {
        "reference_open_weight_teams_ENGINEERED": ref,
        "open_weight_engineered_range": [min(ref.values()), max(ref.values())],
        "matched_condition_naive_1pass": {
            "commercial": {k: v["A_composite"] for k, v in comm.items()},
            "open_weight": {k: v["A_composite"] for k, v in openw.items()},
        },
        "detail": results,
        "caveat": ("DESCRIPTIVE ONLY. The PRIMARY comparison is commercial-naive vs "
                   "open-weight-naive (matched prompt, merge and scorer). The six hackathon "
                   "teams are shown for context only — they ran engineered multi-stage "
                   "pipelines (App. H), so comparing a naive 1-pass arm against them "
                   "confounds model with pipeline. n is 4 commercial vs 2 open; no "
                   "significance test is reported."),
    }
    (OUT / "results" / "commercial_kg_extraction.json").write_text(json.dumps(payload, indent=2))

    print("\n=== A_composite vs curated gold KG ===")
    print("--- MATCHED CONDITION (naive 1-pass prompt, identical merge + scorer) ---")
    for k, v in sorted(results.items(), key=lambda kv: -kv[1]["A_composite"]):
        tag = "commercial" if k in COMMERCIAL else "OPEN-WEIGHT"
        print(f"  {k:20s} {v['A_composite']:.4f}   [{tag}]")
    if comm and openw:
        cv = [v["A_composite"] for v in comm.values()]
        ov = [v["A_composite"] for v in openw.values()]
        print(f"\n  commercial  range {min(cv):.4f} – {max(cv):.4f}")
        print(f"  open-weight range {min(ov):.4f} – {max(ov):.4f}")
    print("\n--- context only: the 6 teams' ENGINEERED pipelines (not matched) ---")
    for k, v in sorted(ref.items(), key=lambda kv: -kv[1]):
        print(f"  {k:20s} {v:.4f}")
    print(f"  range {min(ref.values()):.4f} – {max(ref.values()):.4f}")


if __name__ == "__main__":
    main()
