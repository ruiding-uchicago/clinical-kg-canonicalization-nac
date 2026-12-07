"""Reviewer-#3 (round 5/7) — Abstention-aware baselines on BC5CDR.

We compute three deployment-ready abstention strategies on top of the BGE-M3
cosine canonicalize pipeline (same KB, same test set, same embedder) and ask
whether they reduce the τ=0.85 wrong-concept rate to near-zero — i.e. whether
NAC's text_original / polarity layer is fully replaceable by a simple
abstention guardrail.

Strategies (all post-processing on top-3 cosine similarity per mention):

  (1) No abstention                 — baseline, matches §3.1 numbers.
  (2) Top1−Top2 margin              — reject if top1 - top2 < δ (vary δ).
  (3) Jaccard-overlap guardrail     — reject if Jaccard(mention, top1_label)
                                       < j (token-level, vary j).
  (4) Margin + Jaccard combined     — require both margin > δ AND Jaccard > j.

Output: results/bc5cdr/abstention_baselines.json
"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from tqdm import tqdm

DATA = Path("/home/ruiding/Hackathon2026/nac_paper/data")
OUT = Path("/home/ruiding/Hackathon2026/nac_paper/results/bc5cdr")
OUT.mkdir(parents=True, exist_ok=True)

TRAIN = DATA / "bc5cdr_train.txt"
TEST = DATA / "bc5cdr_test.txt"


def parse_pubtator(path):
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or "|t|" in line or "|a|" in line:
            continue
        parts = line.split("\t")
        if len(parts) < 6 or parts[1] == "CID":
            continue
        pmid, _, _, mention, ent_type, mesh = parts[:6]
        mesh = mesh.split("|")[0].strip()
        if not mesh or mesh == "-1":
            continue
        yield pmid, mention.strip(), ent_type.strip(), mesh


def build_kb(train_path):
    counter = defaultdict(Counter)
    for _, mention, ent_type, mesh in parse_pubtator(train_path):
        counter[(ent_type, mesh)][mention.lower()] += 1
    kb = []
    for (ent_type, mesh), counts in counter.items():
        most = sorted(counts.items(), key=lambda kv: (-kv[1], -len(kv[0])))[0][0]
        kb.append({"label": most, "type": ent_type, "mesh_id": mesh})
    return kb


def collect_test_mentions(test_path):
    seen, out = set(), []
    for _, mention, ent_type, mesh in parse_pubtator(test_path):
        key = (mention.lower(), ent_type, mesh)
        if key in seen:
            continue
        seen.add(key)
        out.append({"mention": mention, "type": ent_type, "mesh_id": mesh})
    return out


def jaccard_tokens(a: str, b: str) -> float:
    """Whole-word Jaccard on lowercased tokens."""
    ta = set(re.findall(r"\w+", a.lower()))
    tb = set(re.findall(r"\w+", b.lower()))
    if not ta and not tb:
        return 1.0
    return len(ta & tb) / max(1, len(ta | tb))


def main():
    print("[abst] loading data")
    kb = build_kb(TRAIN)
    test = collect_test_mentions(TEST)
    print(f"[abst] KB: {len(kb)} labels  test: {len(test)} mentions")

    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    embed = HuggingFaceEmbedding(model_name="BAAI/bge-m3", device="cuda")

    kb_by_type = defaultdict(list)
    for e in kb:
        kb_by_type[e["type"]].append(e)
    kb_embs_by_type = {}
    for t, entries in kb_by_type.items():
        labels = [e["label"] for e in entries]
        print(f"[abst] embedding {len(labels)} {t} KB labels ...")
        kb_embs_by_type[t] = np.array(embed.get_text_embedding_batch(labels))

    print(f"[abst] embedding {len(test)} test mentions ...")
    test_texts = [m["mention"] for m in test]
    test_embs = np.array(embed.get_text_embedding_batch(test_texts))

    # For each mention compute top-3 candidates within same type.
    rows = []
    for m, e in tqdm(list(zip(test, test_embs)), desc="cosine"):
        entries = kb_by_type.get(m["type"])
        if not entries:
            rows.append({**m, "top": []})
            continue
        kembs = kb_embs_by_type[m["type"]]
        sims = (kembs @ e) / (np.linalg.norm(kembs, axis=1) * np.linalg.norm(e) + 1e-12)
        topk_idx = np.argsort(-sims)[:3].tolist()
        top = []
        for idx in topk_idx:
            cand = entries[idx]
            top.append({
                "label": cand["label"],
                "mesh": cand["mesh_id"],
                "cos": round(float(sims[idx]), 4),
                "jacc": round(jaccard_tokens(m["mention"], cand["label"]), 3),
                "is_correct": cand["mesh_id"] == m["mesh_id"],
            })
        rows.append({**m, "top": top})

    # Persist raw top-3 per mention
    raw_out = OUT / "abstention_topk_rows.json"
    raw_out.write_text(json.dumps(rows, indent=1))
    print(f"[abst] wrote {raw_out}")

    # ---- evaluate abstention strategies at tau=0.85 ----
    tau = 0.85
    n_total = len(rows)
    n_with_top = sum(1 for r in rows if r["top"])

    def eval_strategy(accept_fn, label):
        """For each mention with a top candidate accepted by accept_fn,
        count: accepted (= rewrite committed), of those wrong (mesh mismatch)."""
        accepted = 0
        wrong = 0
        for r in rows:
            if not r["top"]:
                continue
            t0 = r["top"][0]
            if t0["cos"] < tau:
                continue
            if t0["label"] == r["mention"].lower():
                continue  # already canonical surface form — no rewrite
            if not accept_fn(r):
                continue  # abstained
            accepted += 1
            if not t0["is_correct"]:
                wrong += 1
        coverage = accepted / n_total
        wrong_rate = wrong / accepted if accepted else 0.0
        pop_wrong = wrong / n_total
        return {
            "strategy": label,
            "accepted": accepted,
            "wrong_among_accepted": wrong,
            "coverage": round(coverage, 4),
            "wrong_rate_among_accepted": round(wrong_rate, 4),
            "population_false_rewrite_rate": round(pop_wrong, 4),
        }

    results = []

    # baseline
    results.append(eval_strategy(lambda r: True, "baseline (no abstention)"))

    # margin abstention
    for delta in [0.005, 0.01, 0.02, 0.03, 0.05, 0.08]:
        def f(r, d=delta):
            top = r["top"]
            if len(top) < 2:
                return True
            return (top[0]["cos"] - top[1]["cos"]) >= d
        results.append(eval_strategy(f, f"margin >= {delta}"))

    # jaccard guardrail
    for j in [0.1, 0.2, 0.3, 0.5]:
        def f(r, jj=j):
            return r["top"][0]["jacc"] >= jj
        results.append(eval_strategy(f, f"jaccard >= {j}"))

    # combined
    for delta, j in [(0.02, 0.2), (0.03, 0.3), (0.05, 0.3)]:
        def f(r, d=delta, jj=j):
            top = r["top"]
            margin_ok = len(top) < 2 or (top[0]["cos"] - top[1]["cos"]) >= d
            return margin_ok and top[0]["jacc"] >= jj
        results.append(eval_strategy(f, f"margin>={delta} AND jaccard>={j}"))

    summary = {
        "threshold": tau,
        "n_test_mentions": n_total,
        "strategies": results,
        "notes": [
            "All strategies evaluated at fixed tau=0.85 on BC5CDR-test (n=2318), in-type cosine.",
            "wrong_rate_among_accepted = (#wrong rewrites) / (#accepted rewrites).",
            "population_false_rewrite_rate = (#wrong rewrites) / (#all test mentions).",
            "Compare against §3.1 headline: baseline = 25.7% wrong-among-accepted / 2.9% population.",
        ],
    }

    out_path = OUT / "abstention_baselines.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"[abst] wrote {out_path}")

    # Human-readable summary
    print("\n=== Abstention baselines at tau=0.85 ===")
    print(f"{'strategy':45s} {'accepted':>9s} {'cov':>6s} {'wrong%':>7s} {'pop%':>6s}")
    for r in results:
        print(f"{r['strategy']:45s} {r['accepted']:>9d} {r['coverage']*100:>5.1f}% {r['wrong_rate_among_accepted']*100:>6.1f}% {r['population_false_rewrite_rate']*100:>5.2f}%")


if __name__ == "__main__":
    main()
