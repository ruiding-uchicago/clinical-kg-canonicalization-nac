"""T3.2 — Embedding-model swap on the BC5CDR canonicalize-accuracy curve.

Reviewer attack: "BGE-M3 is a general embedder; clinical canonicalization
should use SapBERT/MedCPT/etc. — your boundary-condition result may not
generalize to domain-tuned embeddings."

Method: re-run §7g's BC5CDR boundary experiment with 3 additional embedders.
Same 2318 unique (mention, type, MeSH) test triples; same KB built from
BC5CDR train (1316 canonical labels). Vary only the embedder.

Embedders tested:
  1. BGE-M3 (baseline; from prior run)
  2. SapBERT (cambridgeltl/SapBERT-from-PubMedBERT-fulltext) — UMLS-tuned biomedical
  3. MedCPT-query (ncbi/MedCPT-Query-Encoder) — biomedical retrieval-tuned
  4. OpenAI text-embedding-3-large (commercial, frontier) — needs API

Outputs:
  nac_paper/results/bc5cdr/embedding_swap.json
  Per-embedder threshold curves (rewrite_rate, rewrite_accuracy, effective_correctness)

If SapBERT/MedCPT also fail at low thresholds, the boundary-condition claim
is a property of cosine canonicalization, not of BGE-M3.
"""
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

DATA = Path("/home/ruiding/Hackathon2026/nac_paper/data")
OUT = Path("/home/ruiding/Hackathon2026/nac_paper/results/bc5cdr")
THRESHOLDS = [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]


def parse_pubtator(path: Path):
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or "|t|" in line or "|a|" in line:
            continue
        parts = line.split("\t")
        if len(parts) < 6 or parts[1] == "CID":
            continue
        pmid, _start, _end, mention, ent_type, mesh = parts[:6]
        mesh = mesh.split("|")[0].strip()
        if not mesh or mesh == "-1":
            continue
        yield pmid, mention.strip(), ent_type.strip(), mesh


def build_kb(train_path: Path):
    counter = defaultdict(Counter)
    for _pmid, mention, ent_type, mesh in parse_pubtator(train_path):
        counter[(ent_type, mesh)][mention.lower()] += 1
    kb = []
    for (ent_type, mesh), counts in counter.items():
        most = sorted(counts.items(), key=lambda kv: (-kv[1], -len(kv[0])))[0][0]
        kb.append({"label": most, "type": ent_type, "mesh_id": mesh})
    return kb


def collect_test_mentions(test_path: Path):
    seen = set(); out = []
    for _pmid, mention, ent_type, mesh in parse_pubtator(test_path):
        key = (mention.lower(), ent_type, mesh)
        if key in seen: continue
        seen.add(key)
        out.append({"mention": mention, "type": ent_type, "mesh_id": mesh})
    return out


def cosine_matrix(query_embs: np.ndarray, kb_embs: np.ndarray) -> np.ndarray:
    """Returns (Q, K) cosine matrix."""
    q = query_embs / (np.linalg.norm(query_embs, axis=1, keepdims=True) + 1e-12)
    k = kb_embs / (np.linalg.norm(kb_embs, axis=1, keepdims=True) + 1e-12)
    return q @ k.T


# ─── Embedder backends ────────────────────────────────────────────────────
def encode_bge_m3(texts):
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    embed = HuggingFaceEmbedding(model_name="BAAI/bge-m3")
    return np.array(embed.get_text_embedding_batch(texts))


def encode_hf_pooled(model_name: str, texts: list[str], batch=64) -> np.ndarray:
    """Generic HF transformer encoder using mean-pooled CLS-equivalent."""
    import torch
    from transformers import AutoTokenizer, AutoModel
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()
    all_emb = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            chunk = texts[i:i + batch]
            inputs = tokenizer(chunk, padding=True, truncation=True, max_length=64,
                               return_tensors="pt").to(device)
            out = model(**inputs)
            # SapBERT uses [CLS] (out.last_hidden_state[:, 0]); MedCPT publishes a
            # query encoder where pooler_output is the canonical embedding.
            if hasattr(out, "pooler_output") and out.pooler_output is not None:
                emb = out.pooler_output
            else:
                emb = out.last_hidden_state[:, 0]
            all_emb.append(emb.cpu().numpy())
    return np.concatenate(all_emb, axis=0)


def encode_openai(texts, model="text-embedding-3-large", batch=512):
    """Uses OPENAI_API_KEY env var, falls back gracefully if not set."""
    if not os.environ.get("OPENAI_API_KEY"):
        return None
    from openai import OpenAI
    client = OpenAI()
    out = []
    for i in range(0, len(texts), batch):
        chunk = texts[i:i + batch]
        resp = client.embeddings.create(model=model, input=chunk)
        out.extend([d.embedding for d in resp.data])
    return np.array(out)


def evaluate(kb, kb_embs_by_type, test_mentions, test_embs):
    rows = []
    for m, e in zip(test_mentions, test_embs):
        t = m["type"]
        entries = [k for k in kb if k["type"] == t]
        if not entries:
            rows.append({**m, "best_score": 0.0, "best_kb_mesh": None,
                         "best_kb_label": None, "is_correct": False})
            continue
        # entries is type-filtered; build matching emb subset
        kembs = kb_embs_by_type[t]
        emb = np.array(e)
        sims = (kembs @ emb) / (np.linalg.norm(kembs, axis=1) * np.linalg.norm(emb) + 1e-12)
        best_idx = int(np.argmax(sims))
        best_score = float(sims[best_idx])
        best_entry = entries[best_idx]
        rows.append({
            **m, "best_score": round(best_score, 4),
            "best_kb_mesh": best_entry["mesh_id"],
            "best_kb_label": best_entry["label"],
            "is_correct": best_entry["mesh_id"] == m["mesh_id"],
        })
    summary = []
    n_total = len(rows)
    for thr in THRESHOLDS:
        rewrites = [r for r in rows if r["best_score"] >= thr and r["best_kb_label"] != r["mention"].lower()]
        n_correct = sum(1 for r in rewrites if r["is_correct"])
        n_rew = len(rewrites)
        summary.append({
            "threshold": thr,
            "n_rewrites": n_rew,
            "rewrite_rate": round(n_rew / n_total, 4),
            "rewrite_accuracy": round(n_correct / n_rew, 4) if n_rew else 0.0,
            "effective_correctness": round(n_correct / n_total, 4),
        })
    return summary


def main():
    print("[T3.2] reading BC5CDR data …")
    kb = build_kb(DATA / "bc5cdr_train.txt")
    test_mentions = collect_test_mentions(DATA / "bc5cdr_test.txt")
    print(f"  KB: {len(kb)} canonical labels   test: {len(test_mentions)} mentions")
    kb_labels = [k["label"] for k in kb]
    test_texts = [m["mention"] for m in test_mentions]

    encoders = {
        "BGE-M3":     encode_bge_m3,
        "SapBERT":    lambda t: encode_hf_pooled("cambridgeltl/SapBERT-from-PubMedBERT-fulltext", t),
        "MedCPT":     lambda t: encode_hf_pooled("ncbi/MedCPT-Query-Encoder", t),
        "OpenAI-3L":  encode_openai,
    }

    out_archive = {"thresholds": THRESHOLDS, "embedders": {}}

    for name, enc in encoders.items():
        print(f"\n[T3.2] === {name} ===")
        try:
            kb_embs = enc(kb_labels)
            if kb_embs is None:
                print(f"  {name}: skipped (no API key / unavailable)")
                continue
            test_embs = enc(test_texts)
            if test_embs is None:
                continue
            # Group KB embeddings by type
            kb_embs_by_type = {}
            for t in {k["type"] for k in kb}:
                idxs = [i for i, k in enumerate(kb) if k["type"] == t]
                kb_embs_by_type[t] = kb_embs[idxs]
            summary = evaluate(kb, kb_embs_by_type, test_mentions, test_embs)
            print(f"  {'thr':>5} {'rewrite_rate':>14} {'rewrite_acc':>13} {'wrong_rate':>11} {'effective':>11}")
            for s in summary:
                wrong = 1.0 - s["rewrite_accuracy"]
                print(f"  {s['threshold']:>5.2f} {s['rewrite_rate']:>14.3f} {s['rewrite_accuracy']:>13.3f} {wrong:>11.3f} {s['effective_correctness']:>11.3f}")
            out_archive["embedders"][name] = summary
        except Exception as ex:
            print(f"  {name}: FAILED {ex}")
            out_archive["embedders"][name] = {"error": str(ex)}

    out = OUT / "embedding_swap.json"
    out.write_text(json.dumps(out_archive, indent=2))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
