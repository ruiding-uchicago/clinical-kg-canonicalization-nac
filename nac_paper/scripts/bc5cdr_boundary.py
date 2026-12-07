"""BC5CDR boundary-condition experiment for NAC paper.

Hypothesis: when input text and target KB share the same vocabulary register
(in-domain biomedical PubMed abstracts → MeSH-aligned canonical names), NAC
canonicalize is benign or beneficial. This contrasts with the hackathon
finding (lay-language transcripts → clinical-canonical labels) where any
non-zero canonicalize harms downstream B by ~0.5.

We measure on BC5CDR test set:
  • rewrite_rate(threshold)        — % mentions rewritten at threshold
  • rewrite_accuracy(threshold)    — of rewrites, % whose KB label MeSH ID
                                     matches the gold MeSH ID
  • effective_correctness          — rewrite_rate × rewrite_accuracy
                                     (% mentions correctly canonicalized)

Inputs:
  TRAIN: nac_paper/data/bc5cdr_train.txt  → builds MeSH KB
  TEST : nac_paper/data/bc5cdr_test.txt   → mentions to canonicalize
"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

DATA = Path("/home/ruiding/Hackathon2026/nac_paper/data")
OUT = Path("/home/ruiding/Hackathon2026/nac_paper/results/bc5cdr")
OUT.mkdir(parents=True, exist_ok=True)
THRESHOLDS = [0.70, 0.80, 0.85, 0.90, 0.95]


def parse_pubtator(path: Path):
    """Yield (pmid, mention_text, ent_type, mesh_id) for every annotation row.
    Skip relation rows and title/abstract rows.
    """
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or "|t|" in line or "|a|" in line:
            continue
        parts = line.split("\t")
        # Annotation rows: pmid, start, end, mention, type, mesh_id (6 cols)
        # Relation rows:   pmid, "CID", chem_mesh, dis_mesh             (4 cols)
        if len(parts) < 6 or parts[1] == "CID":
            continue
        pmid, _start, _end, mention, ent_type, mesh = parts[0], parts[1], parts[2], parts[3], parts[4], parts[5]
        # Some rows have multiple MeSH IDs joined by '|', take first; skip '-1' (no-link)
        mesh = mesh.split("|")[0].strip()
        if not mesh or mesh == "-1":
            continue
        yield pmid, mention.strip(), ent_type.strip(), mesh


def build_kb(train_path: Path):
    """For each MeSH ID seen in train, pick the most common mention text as
    its preferred label. Returns list of {label, type, mesh_id}.
    """
    counter = defaultdict(Counter)   # (type, mesh_id) -> {mention: count}
    for _pmid, mention, ent_type, mesh in parse_pubtator(train_path):
        counter[(ent_type, mesh)][mention.lower()] += 1
    kb = []
    for (ent_type, mesh), counts in counter.items():
        # most common mention; ties broken by longest (more specific)
        most = sorted(counts.items(), key=lambda kv: (-kv[1], -len(kv[0])))[0][0]
        kb.append({"label": most, "type": ent_type, "mesh_id": mesh})
    return kb


def collect_test_mentions(test_path: Path):
    """Return list of {mention, type, mesh_id} from test set (deduped per
    (mention, type, mesh_id) so we measure per unique surface form, not raw frequency).
    """
    seen = set()
    out = []
    for _pmid, mention, ent_type, mesh in parse_pubtator(test_path):
        key = (mention.lower(), ent_type, mesh)
        if key in seen:
            continue
        seen.add(key)
        out.append({"mention": mention, "type": ent_type, "mesh_id": mesh})
    return out


def main():
    train_path = DATA / "bc5cdr_train.txt"
    test_path = DATA / "bc5cdr_test.txt"

    print(f"[bc5cdr] reading train: {train_path}")
    kb = build_kb(train_path)
    print(f"[bc5cdr] KB: {len(kb)} canonical labels")
    by_type = Counter(e["type"] for e in kb)
    print(f"[bc5cdr]   by type: {dict(by_type)}")

    print(f"[bc5cdr] reading test: {test_path}")
    test_mentions = collect_test_mentions(test_path)
    print(f"[bc5cdr] test: {len(test_mentions)} unique (mention, type, mesh) triples")

    # Encode with BGE-M3 (same as NAC)
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    print("[bc5cdr] loading BGE-M3 …")
    embed = HuggingFaceEmbedding(model_name="BAAI/bge-m3")

    # KB embeddings (group by type so we only search in-type)
    kb_by_type = defaultdict(list)
    for entry in kb:
        kb_by_type[entry["type"]].append(entry)
    kb_embs_by_type = {}
    for t, entries in kb_by_type.items():
        labels = [e["label"] for e in entries]
        print(f"[bc5cdr] embedding {len(labels)} {t} labels …")
        kb_embs_by_type[t] = embed.get_text_embedding_batch(labels)

    import numpy as np

    # For each test mention, find best in-type KB label by cosine
    print(f"[bc5cdr] embedding {len(test_mentions)} test mentions …")
    test_texts = [m["mention"] for m in test_mentions]
    test_embs = embed.get_text_embedding_batch(test_texts)

    rows = []
    for m, e in zip(test_mentions, test_embs):
        t = m["type"]
        entries = kb_by_type.get(t)
        if not entries:
            rows.append({**m, "best_score": 0.0, "best_kb_mesh": None,
                         "best_kb_label": None, "is_correct": False})
            continue
        kembs = np.array(kb_embs_by_type[t])
        emb = np.array(e)
        sims = (kembs @ emb) / (np.linalg.norm(kembs, axis=1) * np.linalg.norm(emb) + 1e-12)
        best_idx = int(np.argmax(sims))
        best_score = float(sims[best_idx])
        best_entry = entries[best_idx]
        rows.append({
            **m,
            "best_score": round(best_score, 4),
            "best_kb_mesh": best_entry["mesh_id"],
            "best_kb_label": best_entry["label"],
            "is_correct": best_entry["mesh_id"] == m["mesh_id"],
        })

    # Aggregate per threshold
    summary = []
    n_total = len(rows)
    for thr in THRESHOLDS:
        rewrites = [r for r in rows if r["best_score"] >= thr and r["best_kb_label"] != r["mention"].lower()]
        already_canonical = [r for r in rows if r["best_score"] >= thr and r["best_kb_label"] == r["mention"].lower()]
        rewritten_correct = [r for r in rewrites if r["is_correct"]]
        n_rewrites = len(rewrites)
        n_correct = len(rewritten_correct)
        rewrite_rate = n_rewrites / n_total
        rewrite_acc = n_correct / n_rewrites if n_rewrites else 0.0
        effective = n_correct / n_total
        summary.append({
            "threshold": thr,
            "n_total_mentions": n_total,
            "n_rewrites": n_rewrites,
            "n_already_canonical_at_thr": len(already_canonical),
            "n_rewrites_with_correct_mesh": n_correct,
            "rewrite_rate": round(rewrite_rate, 4),
            "rewrite_accuracy": round(rewrite_acc, 4),
            "effective_correctness": round(effective, 4),
        })

    # ─── Console summary ───
    print()
    print(f"{'threshold':>10} {'rewrite_rate':>14} {'rewrite_acc':>13} {'effective':>11}")
    print("-" * 52)
    for s in summary:
        print(f"{s['threshold']:>10.2f} {s['rewrite_rate']:>14.3f} {s['rewrite_accuracy']:>13.3f} {s['effective_correctness']:>11.3f}")

    archive = {
        "kb_size": len(kb),
        "kb_by_type": dict(by_type),
        "n_test_mentions": n_total,
        "thresholds": summary,
        "rows_sample": rows[:50],   # keep first 50 for inspection
    }
    (OUT / "boundary_summary.json").write_text(json.dumps(archive, indent=2, ensure_ascii=False))
    (OUT / "boundary_rows.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    print(f"\nSaved {OUT / 'boundary_summary.json'} and boundary_rows.json")


if __name__ == "__main__":
    main()
