"""B.5 (revised) — Cross-KB boundary experiment.

Original plan was UMLS subset KB. Pivot: UMLS aliases don't include MeSH IDs
without a separate license-gated crosswalk. Instead, do a different but
equivalently-strong test: rebuild the KB from a DIFFERENT corpus and rerun
the BC5CDR boundary experiment. This tests "does the wrong-concept rate
generalize across KB-source corpora?"

KB sources tested (all built from train splits of public PubTator-format corpora):
  1. BC5CDR-train (the §7g baseline; 1316 labels)
  2. NCBI-Disease-train (disease-only; ~900 labels)
  3. MedMentions ST21pv 80% split (~25k labels — much larger)
  4. Combined BC5CDR+NCBI-Disease (deduped by canonical_name)

For each KB, evaluate on BC5CDR-test (2318 unique mentions). Note that for
non-BC5CDR KBs, the concept ID space differs — for cross-corpus comparison
we measure correctness via STRING-NORMALIZED match between gold mention
surface form and chosen KB label. Specifically: a rewrite is "correct" if
the chosen KB label string is in the set of all gold-mention surface forms
sharing the same gold concept_id within the eval corpus.

This is an upper bound on real correctness (it counts fuzzy lexical-equivalent
matches as correct), but it lets us compare KB-source effects fairly.
"""
import gzip
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

random.seed(42); np.random.seed(42)

DATA = Path("/home/ruiding/Hackathon2026/nac_paper/data")
OUT = Path("/home/ruiding/Hackathon2026/nac_paper/results/bc5cdr")
THRESHOLDS = [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]


def parse_pubtator(path):
    if path.suffix == ".gz":
        text = gzip.decompress(path.read_bytes()).decode("utf-8")
    else:
        text = path.read_text(encoding="utf-8")
    for line in text.splitlines():
        if not line.strip() or "|t|" in line or "|a|" in line: continue
        parts = line.split("\t")
        if len(parts) < 6 or parts[1] == "CID": continue
        pmid, _s, _e, mention, etype, cid = parts[:6]
        cid = cid.split("|")[0].strip()
        if cid.startswith("UMLS:"): cid = cid[5:]
        if not cid or cid == "-1": continue
        yield pmid, mention.strip(), etype.strip(), cid


def build_kb(path):
    counter = defaultdict(Counter)
    for _p, m, t, cid in parse_pubtator(path):
        counter[(t, cid)][m.lower()] += 1
    kb = []
    for (t, cid), counts in counter.items():
        most = sorted(counts.items(), key=lambda kv: (-kv[1], -len(kv[0])))[0][0]
        kb.append({"label": most, "type": t, "concept_id": cid})
    return kb


def collect_test():
    """BC5CDR test mentions + the set of all gold surface forms per concept_id (for fuzzy correctness)."""
    seen = set(); out = []
    surface_by_cid = defaultdict(set)
    for _p, m, t, mesh in parse_pubtator(DATA / "bc5cdr_test.txt"):
        surface_by_cid[mesh].add(m.lower())
        k = (m.lower(), t, mesh)
        if k in seen: continue
        seen.add(k)
        out.append({"mention": m, "type": t, "mesh_id": mesh})
    return out, dict(surface_by_cid)


def evaluate_kb(kb, kb_embs_all, mentions, ment_embs, surface_by_mesh):
    """KB-source-agnostic eval: search ALL KB labels (no type filter, since
    different corpora use incompatible type-string conventions). Correctness =
    chosen KB label string matches one of the gold surface forms for this test
    mention's gold MeSH ID (or its lowercase form)."""
    rows = []
    for m, e in zip(mentions, ment_embs):
        emb = np.array(e)
        sims = (kb_embs_all @ emb) / (np.linalg.norm(kb_embs_all, axis=1) * np.linalg.norm(emb) + 1e-12)
        bi = int(np.argmax(sims))
        best = kb[bi]
        gold_surface_forms = surface_by_mesh.get(m["mesh_id"], set())
        is_correct = best["label"].lower() in gold_surface_forms
        rows.append({
            **m, "best_score": float(sims[bi]),
            "best_label": best["label"], "is_correct": is_correct,
        })

    n_total = len(rows)
    summary = []
    for thr in THRESHOLDS:
        rewrites = [r for r in rows if r["best_score"] >= thr and r["best_label"] != r["mention"].lower()]
        n_rew = len(rewrites)
        n_corr = sum(1 for r in rewrites if r["is_correct"]) if rewrites else 0
        rate = n_rew / n_total
        acc = n_corr / n_rew if n_rew else 0.0
        summary.append({"threshold": thr, "rewrite_rate": rate, "accuracy": acc,
                        "wrong_rate": 1 - acc if n_rew else 0,
                        "effective": n_corr / n_total,
                        "n_rewrites": n_rew, "n_correct": n_corr})
    return summary


def main():
    print("[B.5] Loading test set …")
    test_mentions, surface_by_mesh = collect_test()
    print(f"BC5CDR test: {len(test_mentions)} unique mentions")
    print(f"Gold surface-form coverage: {sum(len(v) for v in surface_by_mesh.values())} forms across "
          f"{len(surface_by_mesh)} unique MeSH IDs")

    kbs = {}
    print("\nBuilding KBs:")
    kbs["BC5CDR-train"] = build_kb(DATA / "bc5cdr_train.txt")
    kbs["NCBI-Disease"] = build_kb(Path("/tmp/ncbi-disease/original-data/train/NCBItrainset_corpus.txt"))
    kbs["MedMentions"] = build_kb(Path("/tmp/MedMentions/st21pv/data/corpus_pubtator.txt.gz"))
    # Combined: BC5CDR + NCBI, dedupe by (type, label.lower())
    combined = {}
    for src in ["BC5CDR-train", "NCBI-Disease"]:
        for k in kbs[src]:
            key = (k["type"], k["label"].lower())
            if key not in combined: combined[key] = k
    kbs["BC5CDR+NCBI"] = list(combined.values())
    for name, kb in kbs.items():
        type_count = Counter(k["type"] for k in kb)
        print(f"  {name}: {len(kb)} labels  by type: {dict(type_count)}")

    print("\nLoading BGE-M3 …")
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    embed = HuggingFaceEmbedding(model_name="BAAI/bge-m3")

    print(f"Encoding {len(test_mentions)} test mentions …")
    test_embs = np.array(embed.get_text_embedding_batch([m["mention"] for m in test_mentions]))

    archive = {"thresholds": THRESHOLDS, "test_n": len(test_mentions), "kbs": {}}

    for name, kb in kbs.items():
        print(f"\n=== KB = {name} ({len(kb)} labels, no type filter) ===")
        kb_labels = [k["label"] for k in kb]
        kb_embs = np.array(embed.get_text_embedding_batch(kb_labels))
        summary = evaluate_kb(kb, kb_embs, test_mentions, test_embs, surface_by_mesh)
        archive["kbs"][name] = {"size": len(kb), "by_type": dict(Counter(k["type"] for k in kb)),
                                "summary": summary}
        print(f"  {'thr':>5} {'rewrite_rate':>14} {'accuracy':>10} {'wrong':>8}")
        for s in summary:
            print(f"  {s['threshold']:>5.2f} {s['rewrite_rate']:>14.3f} {s['accuracy']:>10.3f} {s['wrong_rate']:>8.3f}")

    Path(OUT / "cross_kb_threshold_curves.json").write_text(json.dumps(archive, indent=2))
    print(f"\nSaved {OUT / 'cross_kb_threshold_curves.json'}")


if __name__ == "__main__":
    main()
