"""Experiment G (0724 round 4) — CADEC lay-language canonicalization to SNOMED CT.

The strongest test of the paper's central premise (the lay↔clinical gap makes
dense canonicalization dangerous). CADEC v2 is patient-authored AskaPatient
forum text with expert SNOMED CT annotations: real lay language, real clinical
target vocabulary, real gold codes — in the *same* namespace as our retrieval
KB, so correctness is an exact SNOMED-ID match (no bridge).

Task: for each annotated lay mention (e.g. "canker sores"), embed it, retrieve
the nearest SNOMED CT concept (BGE-M3 cosine over 988k SNOMEDCT_US ENG surface
forms), and check whether the retrieved concept ID equals the gold SNOMED ID.
Report wrong-concept rate among accepted rewrites vs threshold.

Bonus (the expert's round-1 "CUI-less" item, for free): CADEC marks 445
mentions CONCEPT_LESS — no SNOMED concept exists. We measure the *forced-linking
rate*: how often cosine still returns a high-confidence (spurious) SNOMED match
for a mention that has no correct concept. Every such link is wrong by
construction; this is exactly the abstention failure the paper argues for.

Data:
  data/cadec_mentions.json         — [(surface_lower, gold_sctid), ...] (8664)
  data/snomed_code2terms.pkl       — {sctid: {surface forms}} (372k concepts)
Outputs:
  results/G_cadec_snomed.json
  data/embeddings/snomed_full_kb.npy (cached, ~4GB)
"""
import json
import pickle
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("/home/ruiding/Hackathon2026/nac_paper")
R4 = ROOT / "2026jul24_newexp_round4"
DATA = R4 / "data"
EMB_DIR = DATA / "embeddings"
EMB_DIR.mkdir(parents=True, exist_ok=True)
OUT = R4 / "results" / "G_cadec_snomed.json"
KB_EMB = EMB_DIR / "snomed_full_kb.npy"
KB_META = EMB_DIR / "snomed_full_kb_meta.json"

THRESHOLDS = [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]


def build_kb_flat():
    # NOTE: sorted() is load-bearing, not cosmetic. Set iteration order for
    # strings varies with PYTHONHASHSEED across processes, so an unsorted build
    # produces a different row order each run and the cached .npy embedding
    # matrix below silently mismatches labels to vectors on re-run.
    code2terms = pickle.load(open(DATA / "snomed_code2terms.pkl", "rb"))
    labels, codes = [], []
    for code in sorted(code2terms):
        for t in sorted(code2terms[code]):
            labels.append(t)
            codes.append(code)
    return labels, codes


def load_cadec_conceptless():
    """Re-parse .sct to recover CONCEPT_LESS mention surfaces."""
    out = []
    for f in (DATA / "cadec" / "sct").glob("*.ann"):
        for line in f.read_text(errors="ignore").splitlines():
            if "CONCEPT_LESS" in line:
                parts = line.split("\t")
                if len(parts) >= 3:
                    out.append(parts[-1].strip().lower())
    return out


def get_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("BAAI/bge-m3", device="cuda")


def main():
    t0 = time.time()
    labels, codes = build_kb_flat()
    codes = np.array(codes)
    print(f"SNOMED KB surface forms: {len(labels):,}")

    # ── embed KB (cache, digest-validated against the exact label list) ──
    import hashlib
    digest = hashlib.md5(" ".join(labels).encode()).hexdigest()
    cached_ok = False
    if KB_EMB.exists() and KB_META.exists():
        m = json.loads(KB_META.read_text())
        cached_ok = m.get("digest") == digest and m.get("n") == len(labels)
        if not cached_ok:
            print("cached KB embeddings do not match current label list — rebuilding")
    if cached_ok:
        print("loading cached KB embeddings …")
        kb = np.load(KB_EMB)
    else:
        model = get_model()
        print("embedding KB (988k, ~15 min) …")
        kb = model.encode(labels, batch_size=256, convert_to_numpy=True,
                          normalize_embeddings=True, show_progress_bar=True).astype(np.float32)
        np.save(KB_EMB, kb)
        KB_META.write_text(json.dumps({"n": len(labels), "digest": digest}))
    print(f"KB embeddings shape {kb.shape} ({time.time()-t0:.0f}s)")

    # ── CADEC mentions (closed-set: gold in KB), dedup unique (surface, gold) ──
    mentions = json.load(open(DATA / "cadec_mentions.json"))
    code_set = set(codes.tolist())
    uniq = sorted({(s, g) for s, g in mentions})
    closed = [(s, g) for s, g in uniq if g in code_set]
    print(f"unique (surface,gold) pairs: {len(uniq)}; closed-set (gold in KB): {len(closed)}")

    conceptless = sorted(set(load_cadec_conceptless()))
    print(f"CONCEPT_LESS unique surfaces: {len(conceptless)}")

    # ── embed queries (closed mentions + conceptless) ──
    model = get_model()
    q_closed = model.encode([s for s, _ in closed], batch_size=256, convert_to_numpy=True,
                            normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    q_cl = model.encode(conceptless, batch_size=256, convert_to_numpy=True,
                        normalize_embeddings=True, show_progress_bar=False).astype(np.float32)

    # ── GPU retrieval (chunked argmax) ──
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    kb_t = torch.from_numpy(kb).to(dev)

    def retrieve(qemb):
        best_idx = np.empty(len(qemb), dtype=np.int64)
        best_sc = np.empty(len(qemb), dtype=np.float32)
        qt = torch.from_numpy(qemb).to(dev)
        CH = 512
        for i in range(0, len(qemb), CH):
            sims = qt[i:i+CH] @ kb_t.T           # (chunk, N)
            mx = torch.max(sims, dim=1)
            best_idx[i:i+CH] = mx.indices.cpu().numpy()
            best_sc[i:i+CH] = mx.values.cpu().numpy()
        return best_idx, best_sc

    bi, bs = retrieve(q_closed)
    rows = []
    for (surf, gold), idx, sc in zip(closed, bi, bs):
        rows.append({"surface": surf, "gold": gold, "best_score": float(sc),
                     "best_code": str(codes[idx]), "best_label": labels[idx],
                     "is_correct": str(codes[idx]) == gold})

    def sweep(subset):
        out = []
        n = len(subset)
        for thr in THRESHOLDS:
            rew = [r for r in subset
                   if r["best_score"] >= thr and r["best_label"].lower() != r["surface"].lower()]
            nc = sum(1 for r in rew if r["is_correct"])
            out.append({"threshold": thr, "n_rewrites": len(rew),
                        "rewrite_rate": round(len(rew)/n, 4) if n else 0,
                        "wrong_rate": round(1 - nc/len(rew), 4) if rew else 0.0,
                        "effective_correctness": round(nc/n, 4) if n else 0})
        return out

    # ── forced-linking on CONCEPT_LESS ──
    _, cl_sc = retrieve(q_cl)
    forced = []
    for thr in THRESHOLDS:
        n_forced = int(np.sum(cl_sc >= thr))
        forced.append({"threshold": thr, "n_forced_links": n_forced,
                       "forced_link_rate": round(n_forced/len(cl_sc), 4) if len(cl_sc) else 0})

    result = {
        "experiment": "G_cadec_lay_language_snomed",
        "embedder": "BGE-M3 (== paper path)",
        "kb": {"snomed_concepts": int(len(set(codes.tolist()))),
               "surface_forms": len(labels)},
        "cadec": {"total_mentions": len(mentions),
                  "unique_surface_gold_pairs": len(uniq),
                  "closed_set_gold_in_kb": len(closed),
                  "closed_set_coverage": round(len(closed)/len(uniq), 4),
                  "conceptless_unique": len(conceptless)},
        "sweep_closed_set": sweep(rows),
        "forced_linking_conceptless": forced,
        "examples_wrong_at_085": [
            {k: r[k] for k in ("surface", "gold", "best_code", "best_label", "best_score")}
            for r in sorted(rows, key=lambda r: -r["best_score"])
            if r["best_score"] >= 0.85 and not r["is_correct"]][:15],
        "runtime_sec": round(time.time()-t0, 1),
    }
    OUT.write_text(json.dumps(result, indent=2))

    print("\n=== CADEC lay→SNOMED wrong-rate (closed-set, n=%d) ===" % len(rows))
    print("thr   rew_rate  wrong%   | CONCEPT_LESS forced-link%")
    for a, b in zip(result["sweep_closed_set"], forced):
        print(f"{a['threshold']:.2f}  {a['rewrite_rate']:.3f}   {a['wrong_rate']*100:5.1f}%   |  {b['forced_link_rate']*100:5.1f}%")
    print(f"\nSaved {OUT}  ({result['runtime_sec']}s)")


if __name__ == "__main__":
    main()
