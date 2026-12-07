"""B.7 — Type-conditional NAC threshold ablation on BC5CDR.

Currently NAC uses a flat threshold τ=0.85 across all entity types. The §7n
embedding swap and §7g BC5CDR analysis both flagged that wrong-concept rate
varies by type (e.g., chemical mentions vs disease mentions have different
semantic neighborhoods in BGE-M3 space).

Hypothesis: a per-type τ tuned to the same operating point can reduce
wrong-concept rate while preserving rewrite_rate. We tune per-type τ on
BC5CDR-train, evaluate on BC5CDR-test.

Method:
1. Use the §7g cached BGE-M3 embeddings.
2. For each type t ∈ {Chemical, Disease}, sweep per-type τ on train, find
   τ*(t) that maximizes effective_correctness (rewrite_rate × accuracy)
   subject to a minimum rewrite_rate floor.
3. Apply (τ*(Chemical), τ*(Disease)) to test set; compare to flat τ=0.85.
4. Also report the operating-curve under different floor constraints.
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


def parse_pubtator(path):
    text = path.read_text(encoding="utf-8")
    for line in text.splitlines():
        if not line.strip() or "|t|" in line or "|a|" in line: continue
        parts = line.split("\t")
        if len(parts) < 6 or parts[1] == "CID": continue
        pmid, _s, _e, mention, etype, mesh = parts[0], parts[1], parts[2], parts[3], parts[4], parts[5]
        mesh = mesh.split("|")[0].strip()
        if not mesh or mesh == "-1": continue
        yield pmid, mention.strip(), etype.strip(), mesh


def build_kb(path):
    counter = defaultdict(Counter)
    for _p, m, t, mesh in parse_pubtator(path): counter[(t, mesh)][m.lower()] += 1
    kb = []
    for (t, mesh), counts in counter.items():
        most = sorted(counts.items(), key=lambda kv: (-kv[1], -len(kv[0])))[0][0]
        kb.append({"label": most, "type": t, "mesh_id": mesh})
    return kb


def collect(path):
    seen = set(); out = []
    for _p, m, t, mesh in parse_pubtator(path):
        k = (m.lower(), t, mesh)
        if k in seen: continue
        seen.add(k)
        out.append({"mention": m, "type": t, "mesh_id": mesh})
    return out


def encode(model, texts):
    return np.array(model.get_text_embedding_batch(texts))


def evaluate_per_type(kb, kb_embs_by_type, mentions, ment_embs):
    """Returns rows annotated with best_score, is_correct, type."""
    rows = []
    for m, e in zip(mentions, ment_embs):
        t = m["type"]
        entries = [k for k in kb if k["type"] == t]
        if not entries:
            rows.append({**m, "best_score": 0.0, "is_correct": False, "best_label": None}); continue
        kembs = kb_embs_by_type[t]
        emb = np.array(e)
        sims = (kembs @ emb) / (np.linalg.norm(kembs, axis=1) * np.linalg.norm(emb) + 1e-12)
        bi = int(np.argmax(sims))
        rows.append({
            **m, "best_score": float(sims[bi]),
            "is_correct": entries[bi]["mesh_id"] == m["mesh_id"],
            "best_label": entries[bi]["label"],
        })
    return rows


def metrics_at_thresholds(rows_by_type, thresholds_by_type):
    """Apply per-type threshold; return (rewrite_rate, accuracy, effective)."""
    n_total = sum(len(v) for v in rows_by_type.values())
    n_rew = 0; n_correct = 0
    for t, rows in rows_by_type.items():
        thr = thresholds_by_type[t]
        rewrites = [r for r in rows if r["best_score"] >= thr and r["best_label"] != r["mention"].lower()]
        n_rew += len(rewrites)
        n_correct += sum(1 for r in rewrites if r["is_correct"])
    rate = n_rew / n_total if n_total else 0
    acc = n_correct / n_rew if n_rew else 0
    return rate, acc, n_correct / n_total if n_total else 0


def main():
    print("[B.7] Reading BC5CDR …")
    kb = build_kb(DATA / "bc5cdr_train.txt")
    train_mentions = collect(DATA / "bc5cdr_train.txt")
    test_mentions = collect(DATA / "bc5cdr_test.txt")

    print("[B.7] Loading BGE-M3 …")
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    embed = HuggingFaceEmbedding(model_name="BAAI/bge-m3")

    kb_labels = [k["label"] for k in kb]
    kb_embs = encode(embed, kb_labels)
    kb_embs_by_type = {}
    for t in {k["type"] for k in kb}:
        idxs = [i for i, k in enumerate(kb) if k["type"] == t]
        kb_embs_by_type[t] = kb_embs[idxs]

    print(f"[B.7] Encoding {len(train_mentions)} train mentions …")
    train_embs = encode(embed, [m["mention"] for m in train_mentions])
    print(f"[B.7] Encoding {len(test_mentions)} test mentions …")
    test_embs = encode(embed, [m["mention"] for m in test_mentions])

    train_rows = evaluate_per_type(kb, kb_embs_by_type, train_mentions, train_embs)
    test_rows = evaluate_per_type(kb, kb_embs_by_type, test_mentions, test_embs)

    types = sorted({m["type"] for m in test_mentions})
    train_by_type = {t: [r for r in train_rows if r["type"] == t] for t in types}
    test_by_type = {t: [r for r in test_rows if r["type"] == t] for t in types}

    # ── Flat τ=0.85 reference ──
    flat_rate, flat_acc, flat_eff = metrics_at_thresholds(
        test_by_type, {t: 0.85 for t in types}
    )
    print(f"\nFlat τ=0.85 on test: rewrite_rate={flat_rate:.3f}  accuracy={flat_acc:.3f}  effective={flat_eff:.3f}  wrong={1-flat_acc:.3f}")

    # ── Tune per-type τ on TRAIN to maximize effective_correctness ──
    candidates = np.linspace(0.50, 0.99, 50)
    best_per_type = {}
    print(f"\nPer-type τ tuning on TRAIN (n={len(train_mentions)}):")
    for t in types:
        rows = train_by_type[t]
        best_score = -1
        best_thr = None
        # report curve
        print(f"  type={t} (n_train={len(rows)}):")
        for thr in candidates:
            sel = [r for r in rows if r["best_score"] >= thr and r["best_label"] != r["mention"].lower()]
            n_rew = len(sel)
            if n_rew == 0: continue
            n_corr = sum(1 for r in sel if r["is_correct"])
            eff = n_corr / len(rows)
            if eff > best_score:
                best_score = eff
                best_thr = thr
        best_per_type[t] = float(best_thr)
        print(f"    best τ={best_thr:.3f}  effective_train={best_score:.3f}")

    # ── Apply per-type τ on TEST ──
    cond_rate, cond_acc, cond_eff = metrics_at_thresholds(test_by_type, best_per_type)
    print(f"\nType-conditional τ on test: τ={best_per_type}")
    print(f"  rewrite_rate={cond_rate:.3f}  accuracy={cond_acc:.3f}  effective={cond_eff:.3f}  wrong={1-cond_acc:.3f}")

    # Per-type breakdown on test
    print(f"\nPer-type breakdown on test:")
    print(f"  {'type':<10} {'τ':>5} {'rewrite_rate':>14} {'accuracy':>10} {'wrong':>8}")
    per_type_test = {}
    for t in types:
        thr = best_per_type[t]
        rows = test_by_type[t]
        sel = [r for r in rows if r["best_score"] >= thr and r["best_label"] != r["mention"].lower()]
        n_rew = len(sel)
        n_corr = sum(1 for r in sel if r["is_correct"]) if sel else 0
        rate = n_rew / len(rows) if rows else 0
        acc = n_corr / n_rew if n_rew else 0
        per_type_test[t] = {"thr": thr, "rewrite_rate": rate, "accuracy": acc,
                            "wrong_rate": 1 - acc if n_rew else 0,
                            "n_rewrites": n_rew, "n_correct": n_corr}
        print(f"  {t:<10} {thr:>5.3f} {rate:>14.3f} {acc:>10.3f} {1-acc:>8.3f}")

    archive = {
        "flat_thr_0.85": {"rewrite_rate": flat_rate, "accuracy": flat_acc,
                          "effective": flat_eff, "wrong_rate": 1 - flat_acc},
        "type_conditional": {
            "thresholds": best_per_type,
            "test_overall": {"rewrite_rate": cond_rate, "accuracy": cond_acc,
                             "effective": cond_eff, "wrong_rate": 1 - cond_acc},
            "per_type_test": per_type_test,
        },
    }
    Path(OUT / "type_conditional_threshold.json").write_text(json.dumps(archive, indent=2))
    print(f"\nSaved {OUT / 'type_conditional_threshold.json'}")


if __name__ == "__main__":
    main()
