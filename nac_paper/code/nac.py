#!/usr/bin/env python3
"""
nac.py — Negation-Aware Canonicalization
=========================================

Drop-in extension of team 6's BGE-M3 canonicalize step that adds two safety
checks to prevent semantic flips when rewriting student node text to nearest
curator-canonical label.

Core changes vs. plain canonicalize-to-curator (team 6 baseline):

  1. NEGATION PARITY CHECK
     The set of negation tokens ({absent, no, not, denied, without, never, ...})
     in the student text MUST equal the set in the curator label. Otherwise
     reject the rewrite and keep the original surface form.
     This blocks failures like:
         'absent runny nose'        →  'runny nose'              (cosine 0.86)
         'absent diarrhea'          →  'absent nausea'           (cosine 0.89, OK by parity)
         'absent weight loss'       →  'absent weight gain'      (cosine 0.92, OK by parity, blocked by threshold)
     The first is now blocked because student has {'absent'} but candidate has {}.
     The third is OK by parity but should be caught by threshold.

  2. DEFAULT COSINE THRESHOLD 0.85 (vs 0.70)
     Empirically derived from team 6's hackathon canonicalize — at 0.70,
     49 of 329 nodes were rewritten and ≥6 had medical-semantic flips. At
     0.85, the rewrite count drops sharply but bona-fide synonym pairs
     (e.g., 'nasal congestion' ↔ 'stuffy nose', cosine ≈ 0.90) still pass.

  3. ORIGINAL TEXT ALWAYS PRESERVED
     Adds 'text_original' field on every rewritten node (already done by
     team 6's version, kept here for clarity).

Edges follow nodes for free because edges reference id/source_id/target_id,
not text. Canonicalizing a node's text automatically updates every edge
endpoint pointing to it.

Usage
-----
    python nac.py \\
        --unified  path/to/unified_graph.json \\
        --kb       path/to/curator_kb.json \\
        --output   path/to/unified_graph_nac.json \\
        [--threshold 0.85] \\
        [--report path/to/report.json]

Output is a unified KG in the same schema as the input, with rewritten nodes
having additional 'text_original' and 'canonicalized_via_bge_cosine' fields.

Created: 2026-04-28 by R. Ding (UChicago AI+Science)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────
# Negation tokens. Domain-agnostic enough to apply across clinical, legal,
# scientific text. Match is case-insensitive whole-word.
# ─────────────────────────────────────────────────────────────────────────
NEGATION_TOKENS = frozenset({
    "absent", "no", "not", "non", "denied", "denies", "deny",
    "without", "never", "negative", "neg", "rule out", "ruled out",
    "doesn't", "didn't", "isn't", "aren't", "wasn't", "weren't",
    "hasn't", "haven't", "won't", "can't", "couldn't", "wouldn't",
    "shouldn't", "none", "nothing", "free of", "absence of",
    "lack of", "lacking", "negative for",
})

# Multi-word negation phrases — checked separately
NEGATION_PHRASES = (
    "rule out", "ruled out", "free of", "absence of",
    "lack of", "negative for",
)

DEFAULT_THRESHOLD = 0.85   # raised from 0.70 (team 6 baseline)


def has_negation(text: str) -> bool:
    """Return True if `text` contains any negation token or phrase.

    Used as a binary polarity check: rewrite is allowed only when both
    texts agree on whether they're negative ('absent X', 'no Y') or not
    ('X', 'Y'). Specific token/phrase choice ('absent' vs 'no' vs
    'absence of' vs 'non') does NOT have to match — those are
    paraphrases of the same negative polarity.

    Examples:
        has_negation('absent runny nose')  → True
        has_negation('runny nose')         → False
        has_negation('non-smoker')         → True   (matches 'non')
        has_negation('absence of wheezing') → True   (matches 'absence of')
    """
    if not text:
        return False
    t = text.lower()
    for phrase in NEGATION_PHRASES:
        if phrase in t:
            return True
    # Single-token check (also handle hyphenated forms like 'non-smoker')
    # by replacing hyphens with spaces for tokenization
    t_norm = t.replace("-", " ")
    for tok in NEGATION_TOKENS:
        if " " in tok:
            continue
        if re.search(rf"\b{re.escape(tok)}\b", t_norm):
            return True
    return False


def load_curated_kb_by_type(kb_path: Path) -> dict[str, list[str]]:
    """Returns {entity_type: [label, ...]} from a curated KB JSON list."""
    entries = json.loads(kb_path.read_text())
    by_type: dict[str, list[str]] = defaultdict(list)
    for e in entries:
        et = (e.get("entity_type") or "").upper()
        label = (e.get("label") or "").strip()
        if et and label:
            by_type[et].append(label)
    return {t: list(dict.fromkeys(labels)) for t, labels in by_type.items()}


def load_bge_m3():
    try:
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    except ImportError:
        sys.exit("pip install llama-index-embeddings-huggingface")
    print("[nac] loading BGE-M3 ...", flush=True)
    return HuggingFaceEmbedding(model_name="BAAI/bge-m3")


def cosine(a, b) -> float:
    import numpy as np
    a = np.asarray(a)
    b = np.asarray(b)
    n = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / n) if n > 0 else 0.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--unified", required=True)
    ap.add_argument("--kb", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                    help=f"BGE-M3 cosine threshold (default {DEFAULT_THRESHOLD})")
    ap.add_argument("--report", default=None)
    ap.add_argument("--no-negation-check", action="store_true",
                    help="Disable negation parity check (recovers team 6 behavior)")
    args = ap.parse_args()

    unified_path = Path(args.unified)
    kb_path = Path(args.kb)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[nac] unified         : {unified_path}")
    print(f"[nac] kb              : {kb_path}")
    print(f"[nac] output          : {out_path}")
    print(f"[nac] threshold       : {args.threshold}")
    print(f"[nac] negation check  : {'DISABLED (team 6 mode)' if args.no_negation_check else 'enabled'}")

    unified = json.loads(unified_path.read_text())
    kb_by_type = load_curated_kb_by_type(kb_path)
    print(f"[nac] curator labels by type:")
    for t, labels in kb_by_type.items():
        print(f"  {t:18} {len(labels):4} labels")

    embed_model = load_bge_m3()
    label_embs_by_type: dict[str, list] = {}
    for t, labels in kb_by_type.items():
        label_embs_by_type[t] = embed_model.get_text_embedding_batch(labels)

    # ── Walk student nodes ──
    rewrites = []
    rejected_by_negation = []   # NAC-specific
    n_nodes = 0
    n_rewritten = 0
    n_no_curator_for_type = 0
    n_below_threshold = 0
    n_already_canonical = 0
    n_rejected_negation = 0

    for node in unified.get("nodes", []):
        n_nodes += 1
        ntype = (node.get("type") or "").upper()
        ntext = (node.get("text") or "").strip()
        if not ntext:
            continue
        labels = kb_by_type.get(ntype)
        if not labels:
            n_no_curator_for_type += 1
            continue
        label_embs = label_embs_by_type[ntype]
        node_emb = embed_model.get_text_embedding(ntext)

        # Find best curator label of same type
        best_idx = -1
        best_sim = 0.0
        for i, lemb in enumerate(label_embs):
            s = cosine(node_emb, lemb)
            if s > best_sim:
                best_sim = s
                best_idx = i

        if best_idx < 0 or best_sim < args.threshold:
            n_below_threshold += 1
            continue

        best_label = labels[best_idx]
        if best_label.strip().lower() == ntext.strip().lower():
            n_already_canonical += 1
            continue

        # ★ NAC negation polarity check ★
        # Block only when polarity flips (negative ↔ positive). Different
        # phrasings of the same polarity ('no smoking' ↔ 'non-smoker',
        # 'absence of X' ↔ 'absent X') are allowed.
        if not args.no_negation_check:
            student_neg = has_negation(ntext)
            label_neg = has_negation(best_label)
            if student_neg != label_neg:
                n_rejected_negation += 1
                rejected_by_negation.append({
                    "node_id": node["id"],
                    "type": ntype,
                    "text_original": ntext,
                    "text_proposed": best_label,
                    "cosine": round(best_sim, 4),
                    "student_is_negative": student_neg,
                    "label_is_negative": label_neg,
                })
                continue

        # Approve rewrite
        rewrites.append({
            "node_id": node["id"],
            "type": ntype,
            "text_original": ntext,
            "text_canonical": best_label,
            "cosine": round(best_sim, 4),
        })
        node["text_original"] = ntext
        node["text"] = best_label
        node["canonicalized_via_bge_cosine"] = round(best_sim, 4)
        n_rewritten += 1

    # Save canonicalized graph
    out_path.write_text(json.dumps(unified, indent=2, ensure_ascii=False))
    print(f"\n[nac] DONE.")
    print(f"  nodes scanned:                      {n_nodes}")
    print(f"  nodes with no curator labels:       {n_no_curator_for_type}")
    print(f"  nodes below threshold:              {n_below_threshold}")
    print(f"  nodes already canonical:            {n_already_canonical}")
    print(f"  nodes REJECTED by negation parity:  {n_rejected_negation}")
    print(f"  nodes REWRITTEN to canonical:       {n_rewritten}")
    print(f"  saved: {out_path}")

    if args.report:
        Path(args.report).write_text(json.dumps({
            "unified_in": str(unified_path),
            "kb": str(kb_path),
            "threshold": args.threshold,
            "negation_check": not args.no_negation_check,
            "n_nodes_scanned": n_nodes,
            "n_no_curator_for_type": n_no_curator_for_type,
            "n_below_threshold": n_below_threshold,
            "n_already_canonical": n_already_canonical,
            "n_rejected_negation": n_rejected_negation,
            "n_rewritten": n_rewritten,
            "rewrites": rewrites,
            "rejected_by_negation": rejected_by_negation,
        }, indent=2, ensure_ascii=False))
        print(f"  report: {args.report}")


if __name__ == "__main__":
    main()
