"""Commercial embedder arm on the BC5CDR canonicalization benchmark.

Pre-registered in ../PREREGISTRATION.md (written before the first API call).

Context: the paper claims "no embedder Pareto-dominates," but only three
open-weight embedders were ever run — scripts/bc5cdr_embedding_swap.py's
encode_openai() returns None without OPENAI_API_KEY and the caller silently
continues. This adds the commercial arms and, at the same time, replaces the
tau-grid np.interp coverage matching (which silently CLAMPS outside the measured
range) with a score-sorted continuous coverage curve.

Protocol (fixed in advance):
  PRIMARY   wrong-among-accepted at matched coverage {5,10,15,20}%, paired
            bootstrap 95% CI on each arm minus BGE-M3.
  SECONDARY closed (gold-in-KB) / open (gold-out-of-KB) split at matched coverage.
  REPORTED  fixed tau=0.85 for continuity, plus the tau each arm needs per coverage.

Baseline gate: BGE-M3 must reproduce 25.7% @0.85 and 64.2% @0.70 or the run aborts.

Usage:  python run_commercial_embedders.py [--kb bc5cdr|mesh]
"""
import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("/home/ruiding/Hackathon2026/nac_paper")
OUT_DIR = ROOT / "2026aug07_newexp_commercial_embedders"
EMB_CACHE = OUT_DIR / "embeddings"
EMB_CACHE.mkdir(parents=True, exist_ok=True)
KEYS = json.load(open("/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/api_keys.json"))

THRESHOLDS = [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
COVERAGES = [0.05, 0.10, 0.15, 0.20]
N_BOOT = 2000
SEED = 42


# ─── data ────────────────────────────────────────────────────────────────────
def parse_pubtator(path):
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip() or "|t|" in line or "|a|" in line:
            continue
        p = line.split("\t")
        if len(p) < 6 or p[1] == "CID":
            continue
        mesh = p[5].split("|")[0].strip()
        if not mesh or mesh == "-1":
            continue
        yield p[0], p[3].strip(), p[4].strip(), mesh


def build_train_kb():
    """Exactly the paper's KB: most common train surface form per (type, MeSH)."""
    counter = defaultdict(Counter)
    for _pmid, mention, etype, mesh in parse_pubtator(ROOT / "data/bc5cdr_train.txt"):
        counter[(etype, mesh)][mention.lower()] += 1
    kb = []
    for (etype, mesh), counts in counter.items():
        best = sorted(counts.items(), key=lambda kv: (-kv[1], -len(kv[0])))[0][0]
        kb.append({"label": best, "type": etype, "mesh_id": mesh})
    return kb


def build_mesh_kb():
    import xml.etree.ElementTree as ET
    xml = ROOT / "2026jul24_newexp_round4/data/desc2026.xml"
    kb = []
    ctx = ET.iterparse(str(xml), events=("end",))
    for _ev, el in ctx:
        if el.tag != "DescriptorRecord":
            continue
        ui = el.findtext("DescriptorUI")
        trees = [t.text for t in el.findall("TreeNumberList/TreeNumber") if t.text]
        terms = sorted({s.text for s in el.findall("ConceptList/Concept/TermList/Term/String") if s.text})
        is_dis = any(t.startswith("C") or t.startswith("F03") for t in trees)
        is_chem = any(t.startswith("D") for t in trees)
        for term in terms:
            if is_dis:
                kb.append({"label": term, "type": "Disease", "mesh_id": ui})
            if is_chem:
                kb.append({"label": term, "type": "Chemical", "mesh_id": ui})
        el.clear()
    return kb


def load_test():
    seen, out = set(), []
    for _pmid, mention, etype, mesh in parse_pubtator(ROOT / "data/bc5cdr_test.txt"):
        k = (mention.lower(), etype, mesh)
        if k in seen:
            continue
        seen.add(k)
        out.append({"mention": mention, "type": etype, "mesh_id": mesh})
    return out


# ─── encoders ────────────────────────────────────────────────────────────────
_ST = {}


def _st_encode(model_name, texts, batch=256):
    from sentence_transformers import SentenceTransformer
    if model_name not in _ST:
        _ST[model_name] = SentenceTransformer(model_name, device="cuda")
    return _ST[model_name].encode(texts, batch_size=batch, convert_to_numpy=True,
                                  normalize_embeddings=True, show_progress_bar=False).astype(np.float32)


def enc_bge(texts):
    return _st_encode("BAAI/bge-m3", texts)


def _hf_pooled(model_name, texts, batch=64):
    """Matches scripts/bc5cdr_embedding_swap.py exactly (pooler_output else CLS)."""
    import torch
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModel.from_pretrained(model_name).to("cuda").eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            b = tok(texts[i:i + batch], padding=True, truncation=True, max_length=64,
                    return_tensors="pt").to("cuda")
            o = mdl(**b)
            e = o.pooler_output if getattr(o, "pooler_output", None) is not None else o.last_hidden_state[:, 0]
            out.append(e.cpu().numpy())
    del mdl
    torch.cuda.empty_cache()
    return np.concatenate(out, axis=0).astype(np.float32)


def enc_sapbert(texts):
    return _hf_pooled("cambridgeltl/SapBERT-from-PubMedBERT-fulltext", texts)


def enc_medcpt(texts):
    return _hf_pooled("ncbi/MedCPT-Query-Encoder", texts)


def enc_openai(texts, batch=1024):
    import openai
    c = openai.OpenAI(api_key=KEYS["openai"])
    out = []
    for i in range(0, len(texts), batch):
        chunk = [t if t.strip() else " " for t in texts[i:i + batch]]
        for attempt in range(5):
            try:
                r = c.embeddings.create(model="text-embedding-3-large", input=chunk)
                out.extend([d.embedding for d in r.data])
                break
            except Exception as e:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
        if (i // batch) % 20 == 0:
            print(f"      openai {i}/{len(texts)}", flush=True)
    return np.array(out, dtype=np.float32)


def enc_gemini(texts, batch=100):
    import google.generativeai as g
    g.configure(api_key=KEYS["gemini"])
    out = []
    for i in range(0, len(texts), batch):
        chunk = [t if t.strip() else " " for t in texts[i:i + batch]]
        for attempt in range(5):
            try:
                r = g.embed_content(model="models/gemini-embedding-001", content=chunk,
                                    task_type="SEMANTIC_SIMILARITY")
                out.extend(r["embedding"])
                break
            except Exception as e:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
        if (i // batch) % 50 == 0:
            print(f"      gemini {i}/{len(texts)}", flush=True)
    return np.array(out, dtype=np.float32)


def l2norm(a):
    return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)


# ─── scoring ─────────────────────────────────────────────────────────────────
def retrieve(kb, kb_emb, test, test_emb):
    """Type-conditional nearest neighbour, matching the paper's protocol."""
    kb_emb = l2norm(kb_emb)
    test_emb = l2norm(test_emb)
    idx_by_type = defaultdict(list)
    for i, e in enumerate(kb):
        idx_by_type[e["type"]].append(i)
    rows = []
    for m, q in zip(test, test_emb):
        idxs = idx_by_type.get(m["type"], [])
        if not idxs:
            rows.append({**m, "best_score": 0.0, "best_label": None,
                         "best_mesh": None, "is_correct": False})
            continue
        sub = kb_emb[idxs]
        sims = sub @ q
        j = int(np.argmax(sims))
        e = kb[idxs[j]]
        rows.append({"mention": m["mention"], "type": m["type"], "mesh_id": m["mesh_id"],
                     "best_score": float(sims[j]), "best_label": e["label"],
                     "best_mesh": e["mesh_id"], "is_correct": e["mesh_id"] == m["mesh_id"]})
    return rows


def tau_sweep(rows):
    n = len(rows)
    out = []
    for t in THRESHOLDS:
        rew = [r for r in rows if r["best_score"] >= t and
               (r["best_label"] or "").lower() != r["mention"].lower()]
        nc = sum(1 for r in rew if r["is_correct"])
        out.append({"threshold": t, "n_rewrites": len(rew),
                    "rewrite_rate": round(len(rew) / n, 4),
                    "wrong_rate": round(1 - nc / len(rew), 4) if rew else 0.0})
    return out


def coverage_curve(rows):
    """Score-sorted continuous coverage curve. Replaces the np.interp-over-tau-grid
    approach, which CLAMPS outside each arm's measured coverage range."""
    n = len(rows)
    cand = [r for r in rows if (r["best_label"] or "").lower() != r["mention"].lower()]
    cand.sort(key=lambda r: -r["best_score"])
    correct = np.array([r["is_correct"] for r in cand], dtype=float)
    cum_correct = np.cumsum(correct)
    k = np.arange(1, len(cand) + 1)
    return {"n_total": n, "n_candidates": len(cand),
            "coverage": (k / n), "wrong": 1 - cum_correct / k,
            "score_at_k": np.array([r["best_score"] for r in cand])}


def wrong_at_coverage(curve, cov):
    """Wrong-rate at a target coverage; None if the arm cannot reach it."""
    k = int(round(cov * curve["n_total"]))
    if k < 1 or k > curve["n_candidates"]:
        return None, None
    return float(curve["wrong"][k - 1]), float(curve["score_at_k"][k - 1])


def paired_bootstrap(rows_a, rows_b, cov, n_boot=N_BOOT, seed=SEED):
    """Paired bootstrap over mentions for (arm_a - arm_b) wrong-rate at matched coverage."""
    rng = np.random.default_rng(seed)
    n = len(rows_a)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        ra = [rows_a[i] for i in idx]
        rb = [rows_b[i] for i in idx]
        wa, _ = wrong_at_coverage(coverage_curve(ra), cov)
        wb, _ = wrong_at_coverage(coverage_curve(rb), cov)
        if wa is not None and wb is not None:
            diffs.append(wa - wb)
    if not diffs:
        return None
    d = np.array(diffs)
    return {"mean_diff": round(float(d.mean()), 4),
            "ci_low": round(float(np.percentile(d, 2.5)), 4),
            "ci_high": round(float(np.percentile(d, 97.5)), 4),
            "frac_negative": round(float((d < 0).mean()), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kb", default="bc5cdr", choices=["bc5cdr", "mesh"])
    ap.add_argument("--arms", default="all")
    args = ap.parse_args()

    test = load_test()
    kb = build_train_kb() if args.kb == "bc5cdr" else build_mesh_kb()
    kb_in = {e["mesh_id"] for e in kb}
    print(f"KB={args.kb}: {len(kb):,} labels | test mentions: {len(test):,}")
    print(f"gold-in-KB: {sum(1 for m in test if m['mesh_id'] in kb_in)} / {len(test)}")

    ARMS = {
        "BGE-M3": enc_bge,
        "SapBERT": enc_sapbert,
        "MedCPT": enc_medcpt,
        "OpenAI-3L-3072": enc_openai,
        "OpenAI-3L-1024": None,      # derived from 3072 by truncation
        "Gemini-embed-001": enc_gemini,
    }
    if args.arms != "all":
        want = set(args.arms.split(","))
        ARMS = {k: v for k, v in ARMS.items() if k in want}

    kb_labels = [e["label"] for e in kb]
    mentions = [m["mention"] for m in test]
    all_rows, results = {}, {}
    raw_cache = {}

    for name, fn in ARMS.items():
        t0 = time.time()
        ck, cm = EMB_CACHE / f"{args.kb}_{name}_kb.npy", EMB_CACHE / f"{args.kb}_{name}_mentions.npy"
        if ck.exists() and cm.exists():
            kb_e, m_e = np.load(ck), np.load(cm)
            print(f"[{name}] cached")
        elif name == "OpenAI-3L-1024":
            if "OpenAI-3L-3072" not in raw_cache:
                print(f"[{name}] skipped (needs OpenAI-3L-3072 in the same run)")
                continue
            kb_e, m_e = (l2norm(raw_cache["OpenAI-3L-3072"][0][:, :1024]),
                         l2norm(raw_cache["OpenAI-3L-3072"][1][:, :1024]))
            np.save(ck, kb_e); np.save(cm, m_e)
            print(f"[{name}] derived by Matryoshka truncation of the 3072-d vectors")
        else:
            print(f"[{name}] embedding {len(kb_labels):,} KB + {len(mentions):,} mentions …", flush=True)
            kb_e, m_e = fn(kb_labels), fn(mentions)
            np.save(ck, kb_e); np.save(cm, m_e)
        raw_cache[name] = (kb_e, m_e)

        rows = retrieve(kb, kb_e, test, m_e)
        all_rows[name] = rows
        sweep = tau_sweep(rows)
        curve = coverage_curve(rows)

        cov_tbl = {}
        for c in COVERAGES:
            w, s = wrong_at_coverage(curve, c)
            cov_tbl[f"{int(c*100)}%"] = ({"wrong_rate": round(w, 4), "score_at_coverage": round(s, 4)}
                                         if w is not None else
                                         {"wrong_rate": None, "note": "arm cannot reach this coverage"})
        closed = [r for r in rows if r["mesh_id"] in kb_in]
        open_ = [r for r in rows if r["mesh_id"] not in kb_in]
        cc, oc = coverage_curve(closed), coverage_curve(open_)
        split = {}
        for c in COVERAGES:
            wc, _ = wrong_at_coverage(cc, c)
            wo, _ = wrong_at_coverage(oc, c)
            split[f"{int(c*100)}%"] = {"gold_in_kb_wrong": round(wc, 4) if wc is not None else None,
                                       "gold_out_of_kb_wrong": round(wo, 4) if wo is not None else None}

        results[name] = {"tau_sweep": sweep, "matched_coverage": cov_tbl,
                         "closed_open_split_at_coverage": split,
                         "max_coverage_reachable": round(curve["n_candidates"] / curve["n_total"], 4),
                         "runtime_sec": round(time.time() - t0, 1)}
        at85 = next(s for s in sweep if s["threshold"] == 0.85)
        print(f"  τ=0.85: cov {at85['rewrite_rate']*100:.1f}%  wrong {at85['wrong_rate']*100:.1f}%"
              f"   | matched-cov wrong: " +
              "  ".join(f"{k}={v['wrong_rate']*100:.1f}%" if v["wrong_rate"] is not None else f"{k}=n/a"
                        for k, v in cov_tbl.items()))

        # ── baseline gate ──
        if name == "BGE-M3" and args.kb == "bc5cdr":
            w85 = at85["wrong_rate"]
            w70 = next(s for s in sweep if s["threshold"] == 0.70)["wrong_rate"]
            ok = abs(w85 - 0.2567) < 0.005 and abs(w70 - 0.6417) < 0.005
            print(f"  [baseline gate] 0.85={w85:.4f} (exp .2567), 0.70={w70:.4f} (exp .6417) -> "
                  f"{'PASS' if ok else 'FAIL'}")
            if not ok:
                sys.exit("ABORT: BGE-M3 baseline did not reproduce the published curve.")

    # ── paired bootstrap vs BGE-M3 ──
    if "BGE-M3" in all_rows:
        for name in all_rows:
            if name == "BGE-M3":
                continue
            results[name]["paired_bootstrap_vs_BGE"] = {
                f"{int(c*100)}%": paired_bootstrap(all_rows[name], all_rows["BGE-M3"], c)
                for c in COVERAGES}

    out = OUT_DIR / "results" / f"commercial_embedders_{args.kb}.json"
    out.write_text(json.dumps({"kb": args.kb, "n_kb_labels": len(kb), "n_test": len(test),
                               "coverages": COVERAGES, "n_boot": N_BOOT,
                               "arms": results}, indent=2))
    for name, rows in all_rows.items():
        (OUT_DIR / "results" / f"rows_{args.kb}_{name}.json").write_text(json.dumps(rows))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
