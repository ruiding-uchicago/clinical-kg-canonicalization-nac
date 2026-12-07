"""B.5 — Build UMLS subset KB and rerun BC5CDR boundary experiment.

Replaces the §7g 1316-label KB (built from BC5CDR train mentions) with a UMLS
subset of similar size, restricted to BC5CDR-relevant semantic types
(Disease, Chemical/Drug). Reruns the rewrite-accuracy curve to test whether
the 26-64% wrong-concept rate generalizes when the KB comes from a
standard clinical ontology instead of being derived from the same corpus.

Key question: is the wrong-concept curve a property of cosine canonicalize,
or a property of the specific KB chosen?

Method:
1. Load scispacy UMLS KB (~3.9M concepts).
2. Filter to:
   - Disease semantic types: T047 (Disease/Syndrome), T191 (Neoplastic), T184 (Sign/Symptom)
   - Chemical semantic types: T121 (Pharmacologic Substance), T109 (Organic Chem), T123 (Biologically Active Substance)
3. Subsample ~500 disease + ~500 chemical labels (total ~1000) by:
   - Filtering to single-word or short multi-word names (≤4 tokens)
   - Stratifying by semantic type within each
4. Map each concept ID to a string label (canonical_name).
5. Use this UMLS subset as KB; rerun the rewrite-accuracy experiment on
   BC5CDR test set.
6. Report: wrong-concept rate per threshold vs the §7g BC5CDR-train KB.

Note on "correctness": since UMLS uses CUIs and BC5CDR uses MeSH IDs, we
need a CUI↔MeSH map. We use scispacy's built-in alias map: each UMLS
concept lists its source vocabularies and can include a MeSH cross-reference.
"""
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

random.seed(42); np.random.seed(42)

DATA = Path("/home/ruiding/Hackathon2026/nac_paper/data")
OUT = Path("/home/ruiding/Hackathon2026/nac_paper/results/bc5cdr")
KB_OUT = Path("/home/ruiding/Hackathon2026/nac_paper/results/umls_subset_kb.json")
THRESHOLDS = [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]

DISEASE_TYPES = {"T047", "T191", "T184", "T046", "T037", "T048"}   # disease/syndrome/symptom variants
CHEMICAL_TYPES = {"T121", "T109", "T123", "T200", "T103", "T125"}   # drug/chemical variants


def parse_pubtator(path):
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or "|t|" in line or "|a|" in line: continue
        parts = line.split("\t")
        if len(parts) < 6 or parts[1] == "CID": continue
        pmid, _s, _e, mention, etype, mesh = parts[:6]
        mesh = mesh.split("|")[0].strip()
        if not mesh or mesh == "-1": continue
        yield pmid, mention.strip(), etype.strip(), mesh


def collect_test_mentions():
    seen = set(); out = []
    for _p, m, t, mesh in parse_pubtator(DATA / "bc5cdr_test.txt"):
        k = (m.lower(), t, mesh)
        if k in seen: continue
        seen.add(k)
        out.append({"mention": m, "type": t, "mesh_id": mesh})
    return out


def build_umls_subset_kb(target_per_type=500):
    """Filter UMLS KB to BC5CDR-relevant types, subsample target_per_type each."""
    if KB_OUT.exists():
        print(f"Loading cached UMLS subset KB from {KB_OUT}")
        return json.loads(KB_OUT.read_text())

    print("Loading UMLS KB (3.9M entities, ~10s) …")
    from scispacy.linking_utils import UmlsKnowledgeBase
    umls = UmlsKnowledgeBase()
    print(f"  loaded {len(umls.cui_to_entity):,} concepts")

    disease_pool = []
    chemical_pool = []
    mesh_to_cui = {}   # for evaluation: CUI we picked → its MeSH alias if any

    for cui, ent in umls.cui_to_entity.items():
        types = set(ent.types) if ent.types else set()
        canonical = (ent.canonical_name or "").strip()
        if not canonical or len(canonical) > 60: continue
        if len(canonical.split()) > 4: continue   # short labels only
        # Find MeSH alias (the entity's aliases list source-prefixed names)
        mesh_id = None
        for alias in (ent.aliases or []):
            if alias.startswith("MSH:") or alias.startswith("MeSH:"):
                mesh_id = alias.split(":", 1)[1].strip()
                break
        # Also check definitions / TUI mapping if available
        is_disease = bool(types & DISEASE_TYPES)
        is_chemical = bool(types & CHEMICAL_TYPES)
        if is_disease and not is_chemical:
            disease_pool.append({"label": canonical.lower(), "type": "Disease",
                                 "cui": cui, "mesh_id": mesh_id})
        elif is_chemical and not is_disease:
            chemical_pool.append({"label": canonical.lower(), "type": "Chemical",
                                  "cui": cui, "mesh_id": mesh_id})

    print(f"  pool sizes: Disease={len(disease_pool):,}  Chemical={len(chemical_pool):,}")
    # Prefer concepts that have a MeSH alias (so accuracy can be measured)
    disease_with_mesh = [e for e in disease_pool if e["mesh_id"]]
    chemical_with_mesh = [e for e in chemical_pool if e["mesh_id"]]
    print(f"  with MeSH alias: Disease={len(disease_with_mesh):,}  Chemical={len(chemical_with_mesh):,}")

    # Sample target_per_type from MeSH-aliased subset
    random.seed(42)
    diseases = random.sample(disease_with_mesh, min(target_per_type, len(disease_with_mesh)))
    chemicals = random.sample(chemical_with_mesh, min(target_per_type, len(chemical_with_mesh)))
    kb = diseases + chemicals
    print(f"  sampled KB: {len(kb)} ({len(diseases)} Disease + {len(chemicals)} Chemical)")
    KB_OUT.write_text(json.dumps(kb, indent=2))
    return kb


def main():
    test_mentions = collect_test_mentions()
    print(f"BC5CDR test: {len(test_mentions)} unique (mention, type, MeSH)")

    kb = build_umls_subset_kb(target_per_type=500)

    # Encode with BGE-M3
    print("\nLoading BGE-M3 …")
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    embed = HuggingFaceEmbedding(model_name="BAAI/bge-m3")

    kb_labels = [k["label"] for k in kb]
    kb_embs = np.array(embed.get_text_embedding_batch(kb_labels))
    kb_embs_by_type = {}
    for t in {k["type"] for k in kb}:
        idxs = [i for i, k in enumerate(kb) if k["type"] == t]
        kb_embs_by_type[t] = kb_embs[idxs]
    kb_by_type = {t: [k for k in kb if k["type"] == t] for t in kb_embs_by_type}

    print(f"Encoding {len(test_mentions)} test mentions …")
    test_embs = np.array(embed.get_text_embedding_batch([m["mention"] for m in test_mentions]))

    # Evaluate
    rows = []
    for m, e in zip(test_mentions, test_embs):
        t = m["type"]
        entries = kb_by_type.get(t, [])
        if not entries:
            rows.append({**m, "best_score": 0.0, "is_correct": False, "best_label": None})
            continue
        kembs = kb_embs_by_type[t]
        emb = np.array(e)
        sims = (kembs @ emb) / (np.linalg.norm(kembs, axis=1) * np.linalg.norm(emb) + 1e-12)
        bi = int(np.argmax(sims))
        best = entries[bi]
        rows.append({
            **m, "best_score": float(sims[bi]),
            "best_label": best["label"], "best_mesh_id": best["mesh_id"],
            "is_correct": best["mesh_id"] == m["mesh_id"],
        })

    # Threshold sweep
    print(f"\nUMLS-KB rewrite-accuracy curve on BC5CDR test (n={len(rows)}):")
    print(f"  {'thr':>5} {'rewrite_rate':>14} {'rewrite_acc':>13} {'wrong_rate':>11} {'effective':>11}")
    summary = []
    n_total = len(rows)
    for thr in THRESHOLDS:
        rewrites = [r for r in rows if r["best_score"] >= thr and r["best_label"] != r["mention"].lower()]
        n_rew = len(rewrites)
        n_corr = sum(1 for r in rewrites if r["is_correct"]) if rewrites else 0
        rate = n_rew / n_total
        acc = n_corr / n_rew if n_rew else 0.0
        eff = n_corr / n_total
        wrong = 1 - acc if n_rew else 0
        summary.append({"threshold": thr, "rewrite_rate": rate, "accuracy": acc,
                        "wrong_rate": wrong, "effective": eff,
                        "n_rewrites": n_rew, "n_correct": n_corr})
        print(f"  {thr:>5.2f} {rate:>14.3f} {acc:>13.3f} {wrong:>11.3f} {eff:>11.3f}")

    archive = {
        "kb_source": "scispacy UMLS subset (Disease + Chemical, MeSH-aliased)",
        "kb_size": len(kb),
        "kb_breakdown": {t: sum(1 for k in kb if k["type"] == t) for t in {"Disease", "Chemical"}},
        "n_test_mentions": n_total,
        "thresholds": summary,
    }
    Path(OUT / "umls_kb_threshold_curve.json").write_text(json.dumps(archive, indent=2))
    print(f"\nSaved {OUT / 'umls_kb_threshold_curve.json'}")


if __name__ == "__main__":
    main()
