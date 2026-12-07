#!/usr/bin/env python3
"""
GraphRAG-style QA over 3 KG conditions × 20 transcripts × 7 questions = 420 generations.

For each (KG-condition, ACI_id, question):
  1. Compute BGE-M3 embedding of the question.
  2. Retrieve top-10 most similar nodes IN THIS TRANSCRIPT's KG.
  3. Build context: KG triples whose endpoints were retrieved + transcript
     turn segments touched by those nodes/edges.
  4. Call GLM-4.7-flash (reasoning disabled) with a clinical-QA prompt.
  5. Save answer to results/qa_generated/<condition>/ACI*/ACI*_answers.json.

Conditions:
  original   — data/aci_kgs/student_original
  canon085   — data/aci_kgs/canon085
  nac085pol  — data/aci_kgs/nac085pol

Embedding cache is per (condition, ACI_id) to avoid recomputing.

Cost estimate: ~420 generations × (3.5k prompt + 0.5k completion) × $1/1M ≈ $1.5-3.
"""
from __future__ import annotations
import json
import re
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = Path(__file__).resolve().parent.parent
TRANSCRIPT_DIR = ROOT / "data" / "aci_transcripts"
KG_BASE = ROOT / "data" / "aci_kgs"
OUT_BASE = ROOT / "results" / "qa_generated"
EMB_CACHE = ROOT / "data" / "_embed_cache"
EMB_CACHE.mkdir(parents=True, exist_ok=True)
COST_FILE = ROOT / "results" / "_cost_step5.json"

API_KEYS = json.loads(Path("/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/api_keys.json").read_text())

TOP_K = 10
CONDITIONS = ["original", "canon085", "nac085pol"]


def turn_sort_key(tid):
    try:
        parts = tid.split("-")
        return (parts[0], int(parts[1]))
    except Exception:
        return ("", 0)


def parse_transcript(p: Path) -> dict:
    turn_dict = {}
    text = p.read_text()
    for m in re.finditer(r"\[(D-\d+|P-\d+)\]\s*[DP]:\s*(.*?)(?=\n\[|\n*$)", text, re.DOTALL):
        turn_dict[m.group(1)] = m.group(2).strip()
    return turn_dict


def cosine(a, b):
    import numpy as np
    a = np.asarray(a); b = np.asarray(b)
    n = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / n) if n > 0 else 0.0


def embed_kg(kg: dict, embed_model, cache_key: str):
    import numpy as np
    cp = EMB_CACHE / f"{cache_key}.npz"
    texts = [n["text"] for n in kg["nodes"]]
    if cp.exists():
        data = np.load(cp, allow_pickle=True)
        if list(data["texts"]) == texts:
            return data["embeddings"], texts
    embs = embed_model.get_text_embedding_batch(texts) if texts else []
    arr = np.array(embs) if embs else np.zeros((0, 1024))
    np.savez(cp, embeddings=arr, texts=texts)
    return arr, texts


def retrieve_context(question: str, res_id: str, turn_dict: dict, kg: dict,
                     node_embs, embed_model) -> str:
    import numpy as np
    if len(kg["nodes"]) == 0:
        return "=== Knowledge Graph Information ===\n(No nodes)\n\n=== Relevant Transcript Segments ===\n(No segments)"
    qemb = np.array(embed_model.get_text_embedding(question))
    # All nodes in this KG already belong to one transcript (res_id);
    # we still verify via occurrences for robustness.
    candidate_idx = []
    for i, n in enumerate(kg["nodes"]):
        for occ in n.get("occurrences", []):
            if occ.get("res_id") == res_id:
                candidate_idx.append(i)
                break
    if not candidate_idx:
        candidate_idx = list(range(len(kg["nodes"])))
    sims = [(i, cosine(qemb, node_embs[i])) for i in candidate_idx]
    sims.sort(key=lambda x: x[1], reverse=True)
    top = [i for i, _ in sims[:TOP_K]]
    retrieved_texts = {kg["nodes"][i]["text"] for i in top}
    node_by_text = {n["text"]: n for n in kg["nodes"]}
    node_by_id = {n["id"]: n for n in kg["nodes"]}
    turn_ids = set()
    kg_lines = []
    for txt in retrieved_texts:
        n = node_by_text.get(txt)
        if not n: continue
        for occ in n.get("occurrences", []):
            if occ.get("res_id") == res_id and occ.get("turn_id"):
                turn_ids.add(occ["turn_id"])
    for e in kg["edges"]:
        if e.get("res_id") != res_id and e.get("res_id") is not None:
            # this KG might or might not have res_id on edges, accept either
            pass
        src = node_by_id.get(e["source_id"])
        tgt = node_by_id.get(e["target_id"])
        if not src or not tgt: continue
        if src["text"] in retrieved_texts or tgt["text"] in retrieved_texts:
            etype = e.get("type", "RELATED_TO")
            stype = src.get("type", "ENTITY")
            ttype = tgt.get("type", "ENTITY")
            kg_lines.append(f"[{stype}] {src['text']} --[{etype}]--> [{ttype}] {tgt['text']}")
            if e.get("turn_id"):
                turn_ids.add(e["turn_id"])
    transcript_lines = []
    for tid in sorted(turn_ids, key=turn_sort_key):
        if tid in turn_dict:
            sp = "Doctor" if tid.startswith("D") else "Patient"
            transcript_lines.append(f"[{tid}] {sp}: {turn_dict[tid]}")
    kg_ctx = "\n".join(kg_lines) if kg_lines else "(No KG triples retrieved)"
    tx_ctx = "\n".join(transcript_lines) if transcript_lines else "(No transcript segments)"
    return (
        "=== Knowledge Graph Information ===\n" + kg_ctx + "\n\n"
        "=== Relevant Transcript Segments ===\n" + tx_ctx
    )


PROMPT_TEMPLATE = (
    "You are a clinical documentation expert. Based on the following clinical "
    "information extracted from a doctor-patient consultation, answer the question "
    "thoroughly and accurately. Reference specific turn IDs (e.g., [P-1], [D-39]) "
    "when citing evidence from the transcript.\n\n"
    "{context}\n\n"
    "Question: {question}\n\n"
    "Answer:"
)


def call_glm(prompt: str, max_tokens: int = 2048) -> tuple[str, float]:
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
            cost = getattr(r.usage, "cost", 0.0) or 0.0
            return content, cost
        except Exception as e:
            time.sleep(2 ** attempt)
    return "", 0.0


def process_one(cond: str, aci_id: str, embed_model, total_cost: list, errors: list):
    out_dir = OUT_BASE / cond / aci_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{aci_id}_answers.json"

    answers_path = TRANSCRIPT_DIR / aci_id / f"{aci_id}_answers.json"
    if not answers_path.exists():
        return  # transcript with no gold QAs
    gold = json.loads(answers_path.read_text())
    if not gold:
        return

    # Resume: if existing has same #questions, skip
    if out_path.exists():
        existing = json.loads(out_path.read_text())
        if len(existing) == len(gold):
            return

    kg_path = KG_BASE / ("student_original" if cond == "original" else cond) / f"{aci_id}.json"
    if not kg_path.exists():
        errors.append({"cond": cond, "aci_id": aci_id, "err": "kg_missing"})
        return
    kg = json.loads(kg_path.read_text())
    turn_dict = parse_transcript(TRANSCRIPT_DIR / aci_id / f"{aci_id}.txt")
    node_embs, _ = embed_kg(kg, embed_model, cache_key=f"{cond}_{aci_id}")

    out_records = []
    for q in gold:
        ctx = retrieve_context(q["question"], aci_id, turn_dict, kg, node_embs, embed_model)
        prompt = PROMPT_TEMPLATE.format(context=ctx, question=q["question"])
        content, cost = call_glm(prompt)
        total_cost[0] += cost
        out_records.append({
            "id": q["id"], "type": q["type"], "question": q["question"],
            "answer": content.strip(),
        })
    out_path.write_text(json.dumps(out_records, indent=2, ensure_ascii=False))


def main():
    print("[step5] loading BGE-M3 ...", flush=True)
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-m3")

    tdirs = sorted([d for d in TRANSCRIPT_DIR.iterdir()
                    if d.is_dir() and d.name.startswith("ACI")])
    total_cost = [0.0]
    errors = []
    t_start = time.time()

    # Sequential per (cond, aci) — embedding is cheap, GLM is per-question.
    # But we can parallelize across (cond, aci) pairs since embed_model is thread-safe enough.
    pairs = [(c, td.name) for c in CONDITIONS for td in tdirs]
    print(f"[step5] processing {len(pairs)} (condition, transcript) pairs (= {len(pairs)*7} generations)", flush=True)

    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(process_one, c, a, embed_model, total_cost, errors): (c, a) for c, a in pairs}
        done = 0
        for fut in as_completed(futs):
            c, a = futs[fut]
            try:
                fut.result()
            except Exception as e:
                errors.append({"cond": c, "aci_id": a, "err": str(e)})
            done += 1
            if done % 5 == 0 or done == len(pairs):
                print(f"  ... {done}/{len(pairs)} pairs done, cost so far ${total_cost[0]:.4f}", flush=True)

    elapsed = time.time() - t_start
    COST_FILE.write_text(json.dumps({
        "total_cost_usd": round(total_cost[0], 4),
        "elapsed_s": round(elapsed, 1),
        "n_errors": len(errors),
        "errors": errors[:50],
    }, indent=2))
    print(f"\n[step5] DONE. cost=${total_cost[0]:.4f} elapsed={elapsed:.0f}s errors={len(errors)}")


if __name__ == "__main__":
    main()
