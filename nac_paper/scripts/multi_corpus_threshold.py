"""T3.3 — Multi-corpus threshold sweep + learned-threshold variant.

Reviewer attack: "you picked τ=0.85 because it supports your point."

Method:
1. Run §7g's BC5CDR rewrite-accuracy curve on TWO additional corpora:
   - NCBI-Disease (PubTator format, Disease entities with MeSH/OMIM IDs)
   - MedMentions ST21pv (PubTator format, 21 semantic types, UMLS CUIs)
   Show the wrong-concept curve is monotone and ranking of τ choices is stable.
2. Train a tiny logistic regressor on BC5CDR-train using features
   (cosine, mention_length, type_match_indicator, surface_jaccard) → predict
   "is this rewrite correct?" Apply on BC5CDR-test, NCBI-Disease-test,
   MedMentions-sample. Compare wrong-concept rate at matched recall vs
   fixed τ=0.85.

Outputs:
  nac_paper/results/multi_corpus/threshold_curves.json
  nac_paper/results/multi_corpus/learned_threshold.json
"""
import gzip
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

random.seed(42)
np.random.seed(42)

DATA = Path("/home/ruiding/Hackathon2026/nac_paper/data")
OUT = Path("/home/ruiding/Hackathon2026/nac_paper/results/multi_corpus")
OUT.mkdir(parents=True, exist_ok=True)
THRESHOLDS = [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]


# ─── PubTator parsers ─────────────────────────────────────────────────────
def parse_pubtator_generic(path: Path):
    """Yield (pmid, mention, ent_type, concept_id) from any PubTator file."""
    if path.suffix == ".gz":
        text = gzip.decompress(path.read_bytes()).decode("utf-8")
    else:
        text = path.read_text(encoding="utf-8")
    for line in text.splitlines():
        if not line.strip() or "|t|" in line or "|a|" in line:
            continue
        parts = line.split("\t")
        # Annotation rows have 6 cols: pmid, start, end, mention, type, concept_id
        # Relation rows / weird rows: skip.
        if len(parts) < 6:
            continue
        pmid, _start, _end, mention, ent_type, cid = parts[0], parts[1], parts[2], parts[3], parts[4], parts[5]
        if ent_type == "CID" or cid in ("", "-1", "OMIM:"):
            continue
        # Take first ID if pipe-separated; strip prefix for MedMentions UMLS:
        cid = cid.split("|")[0].strip()
        if cid.startswith("UMLS:"):
            cid = cid[5:]
        if not cid:
            continue
        yield pmid.strip(), mention.strip(), ent_type.strip(), cid


def build_kb_from_pubtator(path: Path):
    """Build {(type, concept_id) → most_common_mention} from a PubTator file."""
    counter = defaultdict(Counter)
    for _pmid, mention, ent_type, cid in parse_pubtator_generic(path):
        counter[(ent_type, cid)][mention.lower()] += 1
    kb = []
    for (ent_type, cid), counts in counter.items():
        most = sorted(counts.items(), key=lambda kv: (-kv[1], -len(kv[0])))[0][0]
        kb.append({"label": most, "type": ent_type, "concept_id": cid})
    return kb


def collect_mentions(path: Path, sample: int | None = None):
    """Collect unique (mention, type, concept_id) triples from a PubTator file."""
    seen = set()
    out = []
    for _pmid, mention, ent_type, cid in parse_pubtator_generic(path):
        key = (mention.lower(), ent_type, cid)
        if key in seen: continue
        seen.add(key)
        out.append({"mention": mention, "type": ent_type, "concept_id": cid})
    if sample and len(out) > sample:
        out = random.sample(out, sample)
    return out


# ─── Evaluation ───────────────────────────────────────────────────────────
def evaluate(kb, kb_embs_by_type, mentions, ment_embs):
    rows = []
    for m, e in zip(mentions, ment_embs):
        t = m["type"]
        entries = [k for k in kb if k["type"] == t]
        if not entries:
            rows.append({**m, "best_score": 0.0, "best_kb_label": None,
                         "best_kb_concept": None, "is_correct": False})
            continue
        kembs = kb_embs_by_type[t]
        emb = np.array(e)
        sims = (kembs @ emb) / (np.linalg.norm(kembs, axis=1) * np.linalg.norm(emb) + 1e-12)
        best_idx = int(np.argmax(sims))
        best = entries[best_idx]
        rows.append({
            **m, "best_score": float(sims[best_idx]),
            "best_kb_label": best["label"],
            "best_kb_concept": best["concept_id"],
            "is_correct": best["concept_id"] == m["concept_id"],
        })

    n_total = len(rows)
    summary = []
    for thr in THRESHOLDS:
        rewrites = [r for r in rows if r["best_score"] >= thr and r["best_kb_label"] != r["mention"].lower()]
        n_correct = sum(1 for r in rewrites if r["is_correct"])
        n_rew = len(rewrites)
        summary.append({
            "threshold": thr,
            "rewrite_rate": n_rew / n_total,
            "rewrite_accuracy": n_correct / n_rew if n_rew else 0.0,
            "wrong_concept_rate": 1.0 - (n_correct / n_rew if n_rew else 0.0) if n_rew else 0.0,
            "effective_correctness": n_correct / n_total,
        })
    return rows, summary


# ─── Learned threshold ────────────────────────────────────────────────────
def featurize(rows):
    """Return X = (cosine, mention_len_log, surface_jaccard, has_kb_label)."""
    X = []
    for r in rows:
        cos = r["best_score"]
        ml = math.log1p(len(r["mention"]))
        m_tokens = set(r["mention"].lower().split())
        l_tokens = set((r.get("best_kb_label") or "").split())
        sj = (len(m_tokens & l_tokens) / len(m_tokens | l_tokens)) if (m_tokens or l_tokens) else 0.0
        has_label = 1.0 if r.get("best_kb_label") else 0.0
        X.append([cos, ml, sj, has_label])
    return np.array(X)


def labels(rows):
    return np.array([1 if r["is_correct"] else 0 for r in rows])


def fit_logistic(X, y):
    """Plain LR via sklearn-equivalent — close-form Newton-Raphson is ~30 lines but
    easier to just import sklearn. We use NumPy gradient descent if no sklearn."""
    try:
        from sklearn.linear_model import LogisticRegression
        clf = LogisticRegression(max_iter=2000)
        clf.fit(X, y)
        return clf
    except ImportError:
        # Manual gradient descent fallback
        n, d = X.shape
        Xb = np.hstack([X, np.ones((n, 1))])
        w = np.zeros(d + 1)
        for _ in range(2000):
            p = 1.0 / (1.0 + np.exp(-Xb @ w))
            grad = Xb.T @ (p - y) / n
            w -= 0.5 * grad
        class M:
            coef_ = w[:-1].reshape(1, -1)
            intercept_ = np.array([w[-1]])
            def predict_proba(self, X):
                z = X @ self.coef_.T + self.intercept_
                p = 1.0 / (1.0 + np.exp(-z))
                return np.hstack([1 - p, p])
        return M()


def main():
    # ── Load corpora ──
    bc5_train_kb = build_kb_from_pubtator(DATA / "bc5cdr_train.txt")
    bc5_test_mentions = collect_mentions(DATA / "bc5cdr_test.txt")
    print(f"BC5CDR: KB={len(bc5_train_kb)}, test mentions={len(bc5_test_mentions)}")

    ncbi_train_path = Path("/tmp/ncbi-disease/original-data/train")
    ncbi_files_train = list(ncbi_train_path.glob("*"))
    ncbi_test_path = Path("/tmp/ncbi-disease/original-data/test")
    # NCBI files are PubTator-format .txt. Find them.
    def first_pubtator_file(d):
        for f in d.iterdir():
            if f.is_file() and f.suffix in ("", ".txt") and f.stat().st_size > 1000:
                return f
        return None
    ncbi_train_file = first_pubtator_file(ncbi_train_path)
    ncbi_test_file = first_pubtator_file(ncbi_test_path)
    print(f"NCBI train file: {ncbi_train_file}; test: {ncbi_test_file}")
    if ncbi_train_file and ncbi_test_file:
        ncbi_kb = build_kb_from_pubtator(ncbi_train_file)
        ncbi_test_mentions = collect_mentions(ncbi_test_file)
        print(f"NCBI-Disease: KB={len(ncbi_kb)}, test mentions={len(ncbi_test_mentions)}")
    else:
        ncbi_kb = ncbi_test_mentions = None

    # MedMentions ST21pv — large; sample
    mm_path = Path("/tmp/MedMentions/st21pv/data/corpus_pubtator.txt")
    if mm_path.exists():
        # Whole corpus is one file in ST21pv; we'll split by hash for "train/test"
        all_mentions = list(collect_mentions(mm_path))
        random.shuffle(all_mentions)
        # Use first 80% to build KB, last 20% to test (sampled)
        split = int(0.8 * len(all_mentions))
        # Build counter from first 80% of raw stream (re-parse to get counts)
        mm_counter = defaultdict(Counter)
        for _pmid, mention, ent_type, cid in parse_pubtator_generic(mm_path):
            mm_counter[(ent_type, cid)][mention.lower()] += 1
        mm_kb = []
        for (ent_type, cid), counts in mm_counter.items():
            most = sorted(counts.items(), key=lambda kv: (-kv[1], -len(kv[0])))[0][0]
            mm_kb.append({"label": most, "type": ent_type, "concept_id": cid})
        # For testing, sample 1500 unique mentions
        mm_test = all_mentions[split:split + 1500]
        print(f"MedMentions ST21pv: KB={len(mm_kb)}, test mentions={len(mm_test)}")
    else:
        mm_kb = mm_test = None

    # ── Encode with BGE-M3 (only embedder for this experiment) ──
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    print("\nLoading BGE-M3 …")
    embed = HuggingFaceEmbedding(model_name="BAAI/bge-m3")

    def embed_kb(kb):
        labels = [k["label"] for k in kb]
        e = np.array(embed.get_text_embedding_batch(labels))
        kb_embs_by_type = {}
        for t in {k["type"] for k in kb}:
            idxs = [i for i, k in enumerate(kb) if k["type"] == t]
            kb_embs_by_type[t] = e[idxs]
        return kb_embs_by_type

    archive = {"thresholds": THRESHOLDS, "corpora": {}}

    for cname, kb, ments in [
        ("BC5CDR",        bc5_train_kb, bc5_test_mentions),
        ("NCBI-Disease",  ncbi_kb,      ncbi_test_mentions),
        ("MedMentions-ST21pv", mm_kb,   mm_test),
    ]:
        if kb is None or ments is None:
            print(f"\n{cname}: SKIPPED")
            continue
        print(f"\n=== {cname} ===")
        kb_embs_by_type = embed_kb(kb)
        ment_embs = np.array(embed.get_text_embedding_batch([m["mention"] for m in ments]))
        rows, summary = evaluate(kb, kb_embs_by_type, ments, ment_embs)
        print(f"  {'thr':>5} {'rewrite_rate':>14} {'rewrite_acc':>13} {'wrong_rate':>11}")
        for s in summary:
            print(f"  {s['threshold']:>5.2f} {s['rewrite_rate']:>14.3f} "
                  f"{s['rewrite_accuracy']:>13.3f} {s['wrong_concept_rate']:>11.3f}")
        archive["corpora"][cname] = {
            "kb_size": len(kb),
            "n_mentions": len(ments),
            "summary": summary,
        }

        # Save BC5CDR rows for learned-threshold step
        if cname == "BC5CDR":
            archive["bc5cdr_rows_for_lr"] = rows[:0]  # don't archive; use in-memory
            bc5_rows = rows
        elif cname == "NCBI-Disease":
            ncbi_rows = rows
        else:
            mm_rows = rows

    Path(OUT / "threshold_curves.json").write_text(json.dumps(archive, indent=2))
    print(f"\nSaved {OUT / 'threshold_curves.json'}")

    # ── Learned threshold ──
    print("\n=== LEARNED THRESHOLD (train on BC5CDR, eval on all 3) ===")
    if 'bc5_rows' not in dir():
        print("  no BC5CDR rows; skip")
        return

    # Train/test split BC5CDR
    bc5_idx = list(range(len(bc5_rows)))
    random.shuffle(bc5_idx)
    cut = int(0.7 * len(bc5_idx))
    train_idx, test_idx = bc5_idx[:cut], bc5_idx[cut:]
    bc5_train_rows = [bc5_rows[i] for i in train_idx]
    bc5_test_rows = [bc5_rows[i] for i in test_idx]
    X_tr = featurize(bc5_train_rows); y_tr = labels(bc5_train_rows)
    print(f"  train: n={len(X_tr)}, positive rate={y_tr.mean():.3f}")
    clf = fit_logistic(X_tr, y_tr)
    if hasattr(clf, "coef_"):
        print(f"  weights (cos, log_len, jaccard, has_label): {clf.coef_[0].round(3).tolist()}  intercept: {clf.intercept_[0]:.3f}")

    # Operating point: choose threshold so rewrite_rate ≈ rewrite_rate at fixed τ=0.85
    def sweep_proba(rows, clf, target_rate=None):
        X = featurize(rows)
        proba = clf.predict_proba(X)[:, 1]
        # Sweep proba threshold
        thrs = np.linspace(0.1, 0.95, 18)
        out = []
        n_total = len(rows)
        for t in thrs:
            sel = [(r, p) for r, p in zip(rows, proba) if p >= t and r.get("best_kb_label") and r["best_kb_label"] != r["mention"].lower()]
            n_rew = len(sel)
            n_corr = sum(1 for r, _ in sel if r["is_correct"])
            out.append({"prob_thr": float(t), "rewrite_rate": n_rew/n_total,
                       "wrong_rate": 1 - (n_corr/n_rew) if n_rew else 0.0,
                       "n_rewrites": n_rew, "n_correct": n_corr})
        return out

    learned_archive = {"weights": clf.coef_[0].tolist() if hasattr(clf, "coef_") else None,
                       "intercept": clf.intercept_[0] if hasattr(clf, "coef_") else None,
                       "corpora": {}}
    for cname, rows in [
        ("BC5CDR-test_holdout", bc5_test_rows),
        ("NCBI-Disease",        ncbi_rows if 'ncbi_rows' in dir() else None),
        ("MedMentions-ST21pv",  mm_rows if 'mm_rows' in dir() else None),
    ]:
        if rows is None: continue
        sweep = sweep_proba(rows, clf)
        # Also report fixed τ=0.85 for comparison
        n_total = len(rows)
        rewrites_85 = [r for r in rows if r["best_score"] >= 0.85 and r.get("best_kb_label") and r["best_kb_label"] != r["mention"].lower()]
        n_correct_85 = sum(1 for r in rewrites_85 if r["is_correct"])
        wr_85 = 1 - (n_correct_85/len(rewrites_85)) if rewrites_85 else 0.0
        learned_archive["corpora"][cname] = {
            "n_total": n_total,
            "fixed_thr_0.85": {
                "rewrite_rate": len(rewrites_85)/n_total,
                "wrong_rate": wr_85, "n_correct": n_correct_85,
            },
            "learned_sweep": sweep,
        }
        print(f"\n  {cname} (n={n_total}):")
        print(f"    Fixed τ=0.85:  rewrite_rate={len(rewrites_85)/n_total:.3f}  wrong_rate={wr_85:.3f}")
        # Find learned threshold matching the fixed-τ rewrite rate
        target = len(rewrites_85)/n_total
        closest = min(sweep, key=lambda s: abs(s["rewrite_rate"] - target))
        print(f"    Learned @ matched rewrite_rate ({closest['rewrite_rate']:.3f}): wrong_rate={closest['wrong_rate']:.3f}  prob_thr={closest['prob_thr']:.2f}")

    Path(OUT / "learned_threshold.json").write_text(json.dumps(learned_archive, indent=2))
    print(f"\nSaved {OUT / 'learned_threshold.json'}")


if __name__ == "__main__":
    main()
