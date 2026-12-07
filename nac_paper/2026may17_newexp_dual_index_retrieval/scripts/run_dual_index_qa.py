"""
Dual-index (Variant B) GraphRAG-QA runner for NAC paper experiment 3.

For each KG node, embed BOTH `text` (canonical) and `text_original` (surface form).
Retrieval similarity = max(cos(q, e_text), cos(q, e_text_original)).
If text_original missing/empty/equal to text -> single embedding fallback.

All other pipeline steps (top-k=10, patient-scoped retrieval, GLM-4.7-flash via
OpenRouter, same prompt) match the canonical baseline.

Usage:
    python run_dual_index_qa.py --team team1 [--res-ids RES0198 ...] [--questions Q1 ...]
"""

import argparse
import concurrent.futures
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import requests
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

_print_lock = threading.Lock()
_emb_lock = threading.Lock()
_save_lock = threading.Lock()


def safe_print(*a, **k):
    with _print_lock:
        print(*a, **k, flush=True)

# Paths
ROOT = Path("/home/ruiding/Hackathon2026/nac_paper/2026may17_newexp_dual_index_retrieval")
KG_DIR = Path("/home/ruiding/Hackathon2026/nac_paper/results/cross_team_canon085")
BUNDLE = Path("/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/src/Clinical_KG_OS_LLM/transcripts")
API_KEYS_PATH = Path("/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/api_keys.json")
EMB_CACHE_DIR = ROOT / "data" / "embeddings_cache"
ANSWERS_OUT = ROOT / "data" / "dual_index_answers"

# Pipeline constants (match baseline)
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODEL = "z-ai/glm-4.7-flash"
LLM_MODEL = "glm-4.7-flash"
OPENROUTER_TIMEOUT = 180
SIMILARITY_TOP_K = 10

with open(API_KEYS_PATH) as f:
    OPENROUTER_KEY = json.load(f)["openrouter"]


# ---- helpers from baseline pipeline (verbatim semantics) ----
def parse_transcript(txt_path: str) -> dict:
    import re
    turn_dict = {}
    text = Path(txt_path).read_text(encoding="utf-8")
    for m in re.finditer(
        r"\[(D-\d+|P-\d+)\]\s*[DP]:\s*(.*?)(?=\n\[|\n*$)", text, flags=2 + 8 + 16  # MULTILINE+DOTALL
    ):
        pass
    import re as _re
    turn_dict = {}
    for m in _re.finditer(r"\[(D-\d+|P-\d+)\]\s*[DP]:\s*(.*?)(?=\n\[|\n*$)", text, _re.DOTALL):
        turn_dict[m.group(1)] = m.group(2).strip()
    return turn_dict


def turn_sort_key(tid):
    if isinstance(tid, int):
        return ("", tid)
    if tid is None:
        return ("", 0)
    tid_str = str(tid).strip().strip("[]")
    parts = tid_str.split("-")
    if len(parts) == 2:
        try:
            return (parts[0], int(parts[1]))
        except ValueError:
            pass
    import re
    nums = re.findall(r"\d+", tid_str)
    if nums:
        return ("", int(nums[0]))
    return ("", 0)


def cosine_sim_matrix(q: np.ndarray, M: np.ndarray) -> np.ndarray:
    qn = q / (np.linalg.norm(q) + 1e-12)
    Mn = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
    return Mn @ qn


# ---- dual embeddings ----
def load_or_compute_dual_embeddings(kg, kg_path: Path, embed_model):
    """
    Returns:
        emb_text:     (N, D)
        emb_original: (N, D) with rows for nodes lacking text_original equal to emb_text rows
        has_orig:     (N,) bool — True iff node has non-empty text_original != text
    """
    cache = EMB_CACHE_DIR / f"{kg_path.parent.name}_dual.npz"
    nodes = kg["nodes"]
    texts = [n["text"] for n in nodes]
    originals_raw = [n.get("text_original", "") for n in nodes]
    # Build effective original text per node
    has_orig = []
    originals = []
    for t, o in zip(texts, originals_raw):
        o_eff = (o or "").strip()
        if o_eff and o_eff != t:
            has_orig.append(True)
            originals.append(o_eff)
        else:
            has_orig.append(False)
            originals.append(t)  # placeholder
    has_orig = np.array(has_orig, dtype=bool)

    if cache.exists():
        data = np.load(cache, allow_pickle=True)
        cached_texts = list(data["texts"])
        cached_orig = list(data["originals"])
        if cached_texts == texts and cached_orig == originals:
            print(f"  Loaded cached dual embeddings from {cache}")
            return data["emb_text"], data["emb_original"], has_orig
        print(f"  Cache mismatch ({cache}), recomputing")

    print(f"  Computing text embeddings for {len(texts)} nodes...")
    emb_text = np.array(embed_model.get_text_embedding_batch(texts, show_progress=True))

    # Only embed original for rewritten nodes — others reuse emb_text
    rewritten_idx = [i for i, h in enumerate(has_orig) if h]
    rewritten_texts = [originals[i] for i in rewritten_idx]
    print(f"  Computing original-text embeddings for {len(rewritten_texts)} rewritten nodes...")
    if rewritten_texts:
        emb_rewritten = np.array(embed_model.get_text_embedding_batch(rewritten_texts, show_progress=True))
    else:
        emb_rewritten = np.zeros((0, emb_text.shape[1]))

    emb_original = emb_text.copy()
    for k, i in enumerate(rewritten_idx):
        emb_original[i] = emb_rewritten[k]

    EMB_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(cache, emb_text=emb_text, emb_original=emb_original, texts=texts, originals=originals, has_orig=has_orig)
    print(f"  Cached dual embeddings to {cache}")
    return emb_text, emb_original, has_orig


# ---- retrieval (dual-max) ----
def retrieve_context_dual(question, res_id, turn_dict, kg, emb_text, emb_original, embed_model):
    node_by_text = {n["text"]: n for n in kg["nodes"]}
    node_by_id = {n["id"]: n for n in kg["nodes"]}

    patient_idx = []
    for i, node in enumerate(kg["nodes"]):
        for occ in node.get("occurrences", []):
            if occ["res_id"] == res_id:
                patient_idx.append(i)
                break

    if not patient_idx:
        return "=== Knowledge Graph Information ===\n(No KG triples retrieved)\n\n=== Relevant Transcript Segments ===\n(No transcript segments)"

    # Embedding model is not necessarily thread-safe -> serialize calls
    with _emb_lock:
        q_emb = np.array(embed_model.get_text_embedding(question))
    patient_idx = np.array(patient_idx)
    sub_text = emb_text[patient_idx]
    sub_orig = emb_original[patient_idx]
    sim_t = cosine_sim_matrix(q_emb, sub_text)
    sim_o = cosine_sim_matrix(q_emb, sub_orig)
    sims = np.maximum(sim_t, sim_o)  # dual-embedding max

    order = np.argsort(-sims)[:SIMILARITY_TOP_K]
    top_indices = patient_idx[order].tolist()

    texts_arr = [n["text"] for n in kg["nodes"]]
    retrieved_entities = {texts_arr[i] for i in top_indices}

    kg_lines = []
    turn_ids = set()

    for entity_text in retrieved_entities:
        node = node_by_text.get(entity_text)
        if node:
            for occ in node.get("occurrences", []):
                if occ["res_id"] == res_id and occ.get("turn_id"):
                    turn_ids.add(occ["turn_id"])

    for e in kg["edges"]:
        if e.get("res_id") != res_id:
            continue
        s = node_by_id.get(e["source_id"])
        t = node_by_id.get(e["target_id"])
        if not s or not t:
            continue
        if s["text"] in retrieved_entities or t["text"] in retrieved_entities:
            et = e.get("type", "RELATED_TO")
            st = s.get("type", "ENTITY")
            tt = t.get("type", "ENTITY")
            kg_lines.append(f"[{st}] {s['text']} --[{et}]--> [{tt}] {t['text']}")
            if e.get("turn_id"):
                turn_ids.add(e["turn_id"])

    transcript_lines = []
    for tid in sorted(turn_ids, key=turn_sort_key):
        if tid in turn_dict:
            speaker = "Doctor" if tid.startswith("D") else "Patient"
            transcript_lines.append(f"[{tid}] {speaker}: {turn_dict[tid]}")

    kg_ctx = "\n".join(kg_lines) if kg_lines else "(No KG triples retrieved)"
    tx_ctx = "\n".join(transcript_lines) if transcript_lines else "(No transcript segments)"

    return (
        "=== Knowledge Graph Information ===\n"
        f"{kg_ctx}\n\n"
        "=== Relevant Transcript Segments ===\n"
        f"{tx_ctx}"
    )


def build_prompt(question, context):
    return (
        "You are a clinical documentation expert. Based on the following clinical "
        "information extracted from a doctor-patient consultation, answer the question "
        "thoroughly and accurately. Reference specific turn IDs (e.g., [P-1], [D-39]) "
        "when citing evidence from the transcript.\n\n"
        f"{context}\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )


def generate_answer_openrouter(prompt: str) -> str:
    resp = requests.post(
        OPENROUTER_URL,
        headers={"Authorization": f"Bearer {OPENROUTER_KEY}", "Content-Type": "application/json"},
        json={
            "model": OPENROUTER_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "stream": True,
        },
        timeout=OPENROUTER_TIMEOUT,
        stream=True,
    )
    resp.raise_for_status()
    content = ""
    for line in resp.iter_lines():
        if not line:
            continue
        line = line.decode("utf-8")
        if line.startswith("data: "):
            data = line[6:]
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
                delta = chunk.get("choices", [{}])[0].get("delta", {})
                if "content" in delta:
                    content += delta["content"]
            except json.JSONDecodeError:
                pass
    return content.strip()


def _process_question(task):
    """task = (kg_ref, embeds_ref, embed_model_ref, res_id, qid, qtxt, qtype, turn_dict)"""
    kg, emb_text, emb_original, embed_model, res_id, qid, qtxt, qtype, turn_dict = task
    t0 = time.time()
    try:
        context = retrieve_context_dual(qtxt, res_id, turn_dict, kg, emb_text, emb_original, embed_model)
    except Exception as e:
        safe_print(f"      [{res_id} {qid}] RETRIEVAL ERROR: {e}")
        context = "=== Knowledge Graph Information ===\n(error)\n\n=== Relevant Transcript Segments ===\n"
    t_ret = time.time() - t0

    prompt = build_prompt(qtxt, context)
    ans, t_gen, method = None, 0.0, "openrouter"
    for attempt in range(2):
        try:
            t1 = time.time()
            ans = generate_answer_openrouter(prompt)
            t_gen = time.time() - t1
            if ans and ans.strip():
                break
        except Exception as e:
            safe_print(f"      [{res_id} {qid}] OPENROUTER FAIL attempt {attempt+1}: {e}")
            ans = None
    if not ans or not ans.strip():
        ans = "[ERROR: Answer generation failed - empty response after retry]"
        method = "FAILED"
    safe_print(f"      [{res_id} {qid}] retrieve {t_ret:.2f}s, generate {t_gen:.1f}s")
    return {
        "res_id": res_id,
        "id": qid,
        "type": qtype,
        "question": qtxt,
        "answer": ans,
        "prompt": prompt,
        "retrieval_time_s": round(t_ret, 2),
        "generation_time_s": round(t_gen, 2),
        "model": LLM_MODEL,
        "method": method,
        "variant": "dual_index_max",
    }


def run_team(team: str, res_ids=None, questions=None, max_workers: int = 8):
    kg_path = KG_DIR / team / "kg.json"
    out_dir = ANSWERS_OUT / team
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}\nTEAM: {team}\nKG: {kg_path}\n{'='*60}")

    with open(kg_path) as f:
        kg = json.load(f)
    print(f"  {len(kg['nodes'])} nodes, {len(kg['edges'])} edges")

    print("  Loading BGE-M3...")
    embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-m3")

    emb_text, emb_original, has_orig = load_or_compute_dual_embeddings(kg, kg_path, embed_model)
    n_rewritten = int(has_orig.sum())
    print(f"  Rewritten nodes (text_original != text): {n_rewritten}/{len(kg['nodes'])}")

    all_res_ids = sorted({occ["res_id"] for n in kg["nodes"] for occ in n["occurrences"]})
    query_res = res_ids if res_ids else all_res_ids

    # Build the full task list across patients × questions (skip ones already done)
    tasks = []
    per_patient_existing = {}
    per_patient_questions = {}
    per_patient_turndicts = {}
    for res_id in query_res:
        tx_path = BUNDLE / res_id / f"{res_id}.txt"
        qa_path = BUNDLE / res_id / f"{res_id}_standard_answer.json"
        if not tx_path.exists() or not qa_path.exists():
            safe_print(f"  SKIP {res_id}: missing transcript or gold")
            continue
        turn_dict = parse_transcript(str(tx_path))
        with open(qa_path) as f:
            qs = json.load(f)
        if questions:
            qs = [q for q in qs if q["id"] in questions]
        res_dir = out_dir / res_id
        res_dir.mkdir(parents=True, exist_ok=True)
        out_path = res_dir / f"{res_id}_answers.json"
        existing = []
        if out_path.exists():
            try:
                existing = json.load(open(out_path))
            except Exception:
                existing = []
        existing_ids = {r["id"] for r in existing}
        per_patient_existing[res_id] = existing
        per_patient_questions[res_id] = qs
        per_patient_turndicts[res_id] = turn_dict
        for q in qs:
            if q["id"] in existing_ids:
                continue
            tasks.append((kg, emb_text, emb_original, embed_model, res_id, q["id"], q["question"], q.get("type", ""), turn_dict))

    safe_print(f"  Queued {len(tasks)} questions for {team} (workers={max_workers})")
    if not tasks:
        return

    completed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(_process_question, t): t for t in tasks}
        for fut in concurrent.futures.as_completed(futures):
            try:
                result = fut.result()
            except Exception as e:
                safe_print(f"  TASK FAILED: {e}")
                continue
            res_id = result.pop("res_id")
            with _save_lock:
                per_patient_existing[res_id].append(result)
                # Reorder by qid to keep consistent layout
                qs_ids = [q["id"] for q in per_patient_questions[res_id]]
                per_patient_existing[res_id].sort(key=lambda r: qs_ids.index(r["id"]) if r["id"] in qs_ids else 999)
                out_path = out_dir / res_id / f"{res_id}_answers.json"
                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump(per_patient_existing[res_id], f, indent=2, ensure_ascii=False)
            completed += 1
            if completed % 5 == 0:
                safe_print(f"  >> progress: {completed}/{len(tasks)}")
    safe_print(f"  Team {team} done.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--team", required=True, help="team1..team5")
    parser.add_argument("--res-ids", nargs="+", default=None)
    parser.add_argument("--questions", nargs="+", default=None)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run_team(args.team, args.res_ids, args.questions, max_workers=args.workers)


if __name__ == "__main__":
    main()
