#!/usr/bin/env python3
"""
Apply canon@0.85 (no polarity check) and NAC@0.85 (with polarity check) to
each ACI student KG, producing 3 versions per transcript:

  data/aci_kgs/student_original/ACI*.json   (input, untouched)
  data/aci_kgs/canon085/ACI*.json           (canon@0.85, polarity OFF)
  data/aci_kgs/nac085pol/ACI*.json          (canon@0.85, polarity ON = NAC@0.85)

We reuse the negation logic from nac_paper/code/nac.py via direct import.
A combined report records per-transcript rewrites and polarity catches.
"""
from __future__ import annotations
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NAC_CODE = Path("/home/ruiding/Hackathon2026/nac_paper/code")
sys.path.insert(0, str(NAC_CODE))
import nac  # noqa: E402

KB_PATH = NAC_CODE / "curator_kb.json"
STUDENT_DIR = ROOT / "data" / "aci_kgs" / "student_original"
CANON_DIR = ROOT / "data" / "aci_kgs" / "canon085"
NAC_DIR = ROOT / "data" / "aci_kgs" / "nac085pol"
CANON_DIR.mkdir(parents=True, exist_ok=True)
NAC_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR = ROOT / "results" / "step4_nac_reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLD = 0.85


def cosine(a, b):
    import numpy as np
    a = np.asarray(a); b = np.asarray(b)
    n = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / n) if n > 0 else 0.0


def apply_rewrites(unified: dict, kb_by_type: dict, label_embs_by_type: dict,
                   embed_model, polarity_check: bool) -> tuple[dict, dict]:
    """Returns (modified_kg_deepcopy, report)."""
    import copy
    out = copy.deepcopy(unified)
    rewrites = []
    rejected_by_negation = []
    n_nodes = 0
    n_rewritten = 0
    n_no_curator = 0
    n_below = 0
    n_already_canon = 0
    n_rejected_neg = 0

    for node in out.get("nodes", []):
        n_nodes += 1
        ntype = (node.get("type") or "").upper()
        ntext = (node.get("text") or "").strip()
        if not ntext:
            continue
        labels = kb_by_type.get(ntype)
        if not labels:
            n_no_curator += 1
            continue
        label_embs = label_embs_by_type[ntype]
        node_emb = embed_model.get_text_embedding(ntext)
        best_idx, best_sim = -1, 0.0
        for i, lemb in enumerate(label_embs):
            s = cosine(node_emb, lemb)
            if s > best_sim:
                best_sim = s; best_idx = i
        if best_idx < 0 or best_sim < THRESHOLD:
            n_below += 1
            continue
        best_label = labels[best_idx]
        if best_label.strip().lower() == ntext.strip().lower():
            n_already_canon += 1
            continue
        if polarity_check:
            sn = nac.has_negation(ntext); ln = nac.has_negation(best_label)
            if sn != ln:
                n_rejected_neg += 1
                rejected_by_negation.append({
                    "node_id": node["id"], "type": ntype,
                    "text_original": ntext, "text_proposed": best_label,
                    "cosine": round(best_sim, 4),
                    "student_is_negative": sn, "label_is_negative": ln,
                })
                continue
        # accept
        rewrites.append({
            "node_id": node["id"], "type": ntype,
            "text_original": ntext, "text_canonical": best_label,
            "cosine": round(best_sim, 4),
        })
        node["text_original"] = ntext
        node["text"] = best_label
        node["canonicalized_via_bge_cosine"] = round(best_sim, 4)
        n_rewritten += 1

    report = {
        "threshold": THRESHOLD,
        "polarity_check": polarity_check,
        "n_nodes": n_nodes,
        "n_no_curator_for_type": n_no_curator,
        "n_below_threshold": n_below,
        "n_already_canonical": n_already_canon,
        "n_rejected_negation": n_rejected_neg,
        "n_rewritten": n_rewritten,
        "rewrites": rewrites,
        "rejected_by_negation": rejected_by_negation,
    }
    return out, report


def main():
    print("[step4] loading curator KB ...", flush=True)
    kb_by_type = nac.load_curated_kb_by_type(KB_PATH)
    for t, labels in kb_by_type.items():
        print(f"  {t:18} {len(labels):4} labels")

    print("[step4] loading BGE-M3 ...", flush=True)
    embed_model = nac.load_bge_m3()

    label_embs_by_type = {}
    for t, labels in kb_by_type.items():
        label_embs_by_type[t] = embed_model.get_text_embedding_batch(labels)

    student_files = sorted(STUDENT_DIR.glob("ACI*.json"))
    print(f"[step4] processing {len(student_files)} student KGs ...", flush=True)

    aggregate = {
        "canon085": {"total_rewrites": 0, "total_nodes": 0, "per_transcript": {}},
        "nac085pol": {"total_rewrites": 0, "total_rejected_neg": 0,
                      "total_nodes": 0, "per_transcript": {},
                      "all_polarity_catches": []},
    }

    for sf in student_files:
        aci_id = sf.stem
        unified = json.loads(sf.read_text())

        canon_kg, canon_report = apply_rewrites(unified, kb_by_type, label_embs_by_type,
                                                embed_model, polarity_check=False)
        nac_kg, nac_report = apply_rewrites(unified, kb_by_type, label_embs_by_type,
                                            embed_model, polarity_check=True)

        (CANON_DIR / f"{aci_id}.json").write_text(json.dumps(canon_kg, indent=2, ensure_ascii=False))
        (NAC_DIR / f"{aci_id}.json").write_text(json.dumps(nac_kg, indent=2, ensure_ascii=False))
        (REPORTS_DIR / f"{aci_id}_canon085.json").write_text(json.dumps(canon_report, indent=2, ensure_ascii=False))
        (REPORTS_DIR / f"{aci_id}_nac085pol.json").write_text(json.dumps(nac_report, indent=2, ensure_ascii=False))

        aggregate["canon085"]["total_rewrites"] += canon_report["n_rewritten"]
        aggregate["canon085"]["total_nodes"] += canon_report["n_nodes"]
        aggregate["canon085"]["per_transcript"][aci_id] = {
            "n_nodes": canon_report["n_nodes"],
            "n_rewritten": canon_report["n_rewritten"],
        }
        aggregate["nac085pol"]["total_rewrites"] += nac_report["n_rewritten"]
        aggregate["nac085pol"]["total_rejected_neg"] += nac_report["n_rejected_negation"]
        aggregate["nac085pol"]["total_nodes"] += nac_report["n_nodes"]
        aggregate["nac085pol"]["per_transcript"][aci_id] = {
            "n_nodes": nac_report["n_nodes"],
            "n_rewritten": nac_report["n_rewritten"],
            "n_rejected_neg": nac_report["n_rejected_negation"],
        }
        for catch in nac_report["rejected_by_negation"]:
            catch_record = dict(catch)
            catch_record["source_aci_id"] = aci_id
            aggregate["nac085pol"]["all_polarity_catches"].append(catch_record)

        print(f"  {aci_id}: nodes={canon_report['n_nodes']:3}  "
              f"canon085_rw={canon_report['n_rewritten']:3}  "
              f"nac085_rw={nac_report['n_rewritten']:3}  "
              f"nac085_negblocks={nac_report['n_rejected_negation']:2}",
              flush=True)

    (REPORTS_DIR / "_aggregate.json").write_text(json.dumps(aggregate, indent=2, ensure_ascii=False))
    print(f"\n[step4] DONE.")
    print(f"  canon085  total rewrites: {aggregate['canon085']['total_rewrites']} / "
          f"{aggregate['canon085']['total_nodes']} nodes")
    print(f"  nac085pol total rewrites: {aggregate['nac085pol']['total_rewrites']}, "
          f"polarity-blocked: {aggregate['nac085pol']['total_rejected_neg']}")
    print(f"  Polarity catch count: {len(aggregate['nac085pol']['all_polarity_catches'])}")


if __name__ == "__main__":
    main()
