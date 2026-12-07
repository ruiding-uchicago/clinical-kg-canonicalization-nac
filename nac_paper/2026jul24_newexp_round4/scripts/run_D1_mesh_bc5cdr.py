"""Experiment D1 (0724 round 4) — MeSH 2026 (synonym-expanded) as the BC5CDR
canonicalization target vocabulary.

Expert feedback (round 1, item #1): the 222-label curator KB looks like a
strawman; industry uses UMLS/SNOMED/MeSH. We answer directly: use MeSH 2026 —
the *native gold vocabulary* of BC5CDR (its gold IDs are MeSH descriptor UIs) —
as the canonicalization target, with full entry-term (synonym) expansion, and
measure whether the wrong-concept rate goes away. It does not; a real, large
ontology makes the high-cosine neighborhood *more* crowded, not less.

KB construction (synonym-expanded, as the expert specified "带同义词展开"):
  - Parse desc2026.xml (31,110 descriptors).
  - Disease bucket  = descriptors with a tree number starting 'C' or 'F03'.
  - Chemical bucket = descriptors with a tree number starting 'D'.
  - Every entry term (ConceptList/Concept/TermList/Term/String) becomes a KB
    surface form pointing back to its DescriptorUI.
  - BC5CDR mention type ('Disease'/'Chemical') selects the retrieval bucket
    (type-conditional retrieval, matching the paper's existing pipeline).

Correctness: retrieved surface form → its DescriptorUI == gold MeSH UI.
  - BC5CDR gold IDs that are Supplementary Concept Records (C-prefix, 222/2318)
    are not descriptors and cannot be hit → we report a closed-set wrong-rate
    (gold is a D-prefix descriptor, n=2096) as the primary number, plus the raw
    number, mirroring the paper's §7za closed/open-set split.

Embedder: BGE-M3 dense via sentence-transformers (verified bit-identical to the
paper's llama_index BGE-M3 path, cos=1.000000).

Outputs:
  results/D1_mesh_bc5cdr.json
  data/embeddings/mesh_kb_{disease,chemical}.npy  (cached)
"""
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

NAME_ONLY = "--name-only" in sys.argv   # descriptor name only (1 label/concept)

ROOT = Path("/home/ruiding/Hackathon2026/nac_paper")
R4 = ROOT / "2026jul24_newexp_round4"
MESH_XML = R4 / "data" / "desc2026.xml"
EMB_DIR = R4 / "data" / "embeddings"
EMB_DIR.mkdir(parents=True, exist_ok=True)
OUT = R4 / "results" / ("D1_mesh_bc5cdr_nameonly.json" if NAME_ONLY else "D1_mesh_bc5cdr.json")
_SUF = "_nameonly" if NAME_ONLY else ""

THRESHOLDS = [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]


# ─── BC5CDR test mentions (reuse paper's pubtator parsing) ──────────────────
def load_test_mentions():
    seen, out = set(), []
    for line in (ROOT / "data" / "bc5cdr_test.txt").read_text().splitlines():
        if not line.strip() or "|t|" in line or "|a|" in line:
            continue
        p = line.split("\t")
        if len(p) < 6 or p[1] == "CID":
            continue
        mention, etype, mesh = p[3].strip(), p[4].strip(), p[5].split("|")[0].strip()
        if not mesh or mesh == "-1":
            continue
        k = (mention.lower(), etype, mesh)
        if k in seen:
            continue
        seen.add(k)
        out.append({"mention": mention, "type": etype, "mesh_id": mesh})
    return out


# ─── MeSH KB (synonym-expanded, type-bucketed) ──────────────────────────────
def build_mesh_kb():
    import xml.etree.ElementTree as ET
    disease, chemical = [], []          # each: {"label","mesh_id"}
    n_desc = 0
    ctx = ET.iterparse(str(MESH_XML), events=("end",))
    for _ev, el in ctx:
        if el.tag != "DescriptorRecord":
            continue
        n_desc += 1
        ui = el.findtext("DescriptorUI")
        trees = [t.text for t in el.findall("TreeNumberList/TreeNumber") if t.text]
        if NAME_ONLY:
            nm = el.findtext("DescriptorName/String")
            terms = [nm] if nm else []
        else:
            terms = sorted({s.text for s in el.findall("ConceptList/Concept/TermList/Term/String") if s.text})
        is_dis = any(t.startswith("C") or t.startswith("F03") for t in trees)
        is_chem = any(t.startswith("D") for t in trees)
        for term in terms:
            if is_dis:
                disease.append({"label": term, "mesh_id": ui})
            if is_chem:
                chemical.append({"label": term, "mesh_id": ui})
        el.clear()
    return {"Disease": disease, "Chemical": chemical}, n_desc


# ─── Embedding (BGE-M3 dense, GPU-batched) ──────────────────────────────────
_MODEL = None
def get_model():
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer
        _MODEL = SentenceTransformer("BAAI/bge-m3", device="cuda")
    return _MODEL


def encode(texts, cache=None, batch=256):
    if cache is not None and cache.exists():
        return np.load(cache)
    model = get_model()
    embs = model.encode(texts, batch_size=batch, convert_to_numpy=True,
                        normalize_embeddings=True, show_progress_bar=False)
    embs = embs.astype(np.float32)
    if cache is not None:
        np.save(cache, embs)
    return embs


def main():
    t0 = time.time()
    mentions = load_test_mentions()
    print(f"BC5CDR test mentions: {len(mentions)}")

    kb, n_desc = build_mesh_kb()
    print(f"MeSH descriptors parsed: {n_desc}")
    for tp in ("Disease", "Chemical"):
        n_ui = len({e['mesh_id'] for e in kb[tp]})
        print(f"  {tp}: {len(kb[tp])} surface forms across {n_ui} descriptors")

    # embed KB per type (cached)
    kb_embs = {}
    for tp in ("Disease", "Chemical"):
        labels = [e["label"] for e in kb[tp]]
        cache = EMB_DIR / f"mesh_kb_{tp.lower()}{_SUF}.npy"
        print(f"  embedding {tp} KB ({len(labels)} forms){' [cached]' if cache.exists() else ''} …")
        te = time.time()
        kb_embs[tp] = encode(labels, cache=cache)
        print(f"    done in {time.time()-te:.1f}s, shape {kb_embs[tp].shape}")

    # embed mentions (normalized)
    mret = encode([m["mention"] for m in mentions],
                  cache=EMB_DIR / "bc5cdr_test_mentions.npy")

    # retrieve best per mention (type-conditional)
    rows = []
    for m, e in zip(mentions, mret):
        tp = m["type"]
        K = kb_embs[tp]            # already normalized
        sims = K @ e              # e normalized
        bi = int(np.argmax(sims))
        best = kb[tp][bi]
        rows.append({
            "mention": m["mention"], "type": tp, "gold": m["mesh_id"],
            "best_score": float(sims[bi]), "best_ui": best["mesh_id"],
            "best_label": best["label"],
            "is_correct": best["mesh_id"] == m["mesh_id"],
            "gold_in_kb": m["mesh_id"].startswith("D"),   # descriptor namespace
        })

    # threshold sweep (raw + closed-set)
    def sweep(subset):
        out = []
        n_total = len(subset)
        for thr in THRESHOLDS:
            rew = [r for r in subset
                   if r["best_score"] >= thr and r["best_label"].lower() != r["mention"].lower()]
            n_rew = len(rew)
            n_corr = sum(1 for r in rew if r["is_correct"])
            out.append({
                "threshold": thr, "n_rewrites": n_rew,
                "rewrite_rate": round(n_rew / n_total, 4) if n_total else 0,
                "rewrite_accuracy": round(n_corr / n_rew, 4) if n_rew else 0.0,
                "wrong_rate": round(1 - n_corr / n_rew, 4) if n_rew else 0.0,
                "effective_correctness": round(n_corr / n_total, 4) if n_total else 0,
            })
        return out

    closed = [r for r in rows if r["gold_in_kb"]]
    result = {
        "experiment": "D1_mesh_2026_nameonly" if NAME_ONLY else "D1_mesh_2026_synonym_expanded",
        "kb_mode": "name_only" if NAME_ONLY else "synonym_expanded",
        "embedder": "BGE-M3 (sentence-transformers, == paper llama_index path)",
        "n_test_mentions": len(rows),
        "n_closed_set": len(closed),
        "n_open_set": len(rows) - len(closed),
        "kb": {
            "n_descriptors_total": n_desc,
            "disease_surface_forms": len(kb["Disease"]),
            "chemical_surface_forms": len(kb["Chemical"]),
            "disease_descriptors": len({e['mesh_id'] for e in kb['Disease']}),
            "chemical_descriptors": len({e['mesh_id'] for e in kb['Chemical']}),
            "synonym_expanded": True,
        },
        "sweep_raw_all_mentions": sweep(rows),
        "sweep_closed_set_only": sweep(closed),
        "runtime_sec": round(time.time() - t0, 1),
    }
    OUT.write_text(json.dumps(result, indent=2))
    print("\n=== wrong-rate by threshold ===")
    print("thr   | raw rew_rate wrong% | closed rew_rate wrong%")
    for a, b in zip(result["sweep_raw_all_mentions"], result["sweep_closed_set_only"]):
        print(f"{a['threshold']:.2f}  |  {a['rewrite_rate']:.3f}   {a['wrong_rate']*100:5.1f}% "
              f"|  {b['rewrite_rate']:.3f}   {b['wrong_rate']*100:5.1f}%")
    print(f"\nSaved {OUT}  ({result['runtime_sec']}s)")


if __name__ == "__main__":
    main()
