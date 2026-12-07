"""Experiment Gb (0724 round 4, REPLACES G's forced-linking headline) —
correctly-scoped abstention analysis on CADEC.

Why this exists. G reported "19.4% of expert-CONCEPT_LESS mentions are
force-linked at τ=0.85" as an abstention-failure measurement. An independent
review showed the premise was wrong in two ways:

  1. CADEC's `.sct` (SNOMED) layer annotates *clinical findings* (ADR / Symptom /
     Disease / Finding spans). CONCEPT_LESS therefore marks "outside this
     annotation layer's scope", NOT "no SNOMED concept exists". The most common
     CONCEPT_LESS surfaces are drug names (niacin, vioxx, lovastatin, mevacor)
     and anatomy/procedures — all of which DO have perfectly good SNOMED
     concepts. Linking them is correct behaviour, not an abstention failure.
  2. No comparison was made against the link rate for *valid* mentions, so
     "cosine links without hesitation" was unsupported. It links CONCEPT_LESS
     spans at less than half the rate of valid mentions.

This script (a) restricts the CONCEPT_LESS pool to clinical-finding-typed spans
using the `cadec/original` type layer, excluding Drug spans, and (b) always
reports the valid-mention link rate alongside, so the discriminative power of
the confidence signal is stated as a ratio rather than asserted to be absent.

Output: results/Gb_cadec_rescope.json
"""
import json
import pickle
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("/home/ruiding/Hackathon2026/nac_paper")
R4 = ROOT / "2026jul24_newexp_round4"
DATA = R4 / "data"
EMB = DATA / "embeddings"
OUT = R4 / "results" / "Gb_cadec_rescope.json"

THRESHOLDS = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
FINDING_TYPES = {"ADR", "Symptom", "Disease", "Finding"}   # the .sct layer's scope
NONFINDING_TYPES = {"Drug"}


def load_original_types():
    """(file, surface_lower) -> set of span types, from cadec/original."""
    types = defaultdict(set)
    for f in (DATA / "cadec" / "original").glob("*.ann"):
        for line in f.read_text(errors="ignore").splitlines():
            parts = line.split("\t")
            if len(parts) < 3 or not parts[0].startswith("T"):
                continue
            spec = parts[1].split()
            if not spec:
                continue
            types[(f.stem, parts[-1].strip().lower())].add(spec[0])
    return types


def load_conceptless():
    """(file, surface_lower) for every CONCEPT_LESS span in the .sct layer."""
    out = []
    for f in (DATA / "cadec" / "sct").glob("*.ann"):
        for line in f.read_text(errors="ignore").splitlines():
            if "CONCEPT_LESS" in line:
                parts = line.split("\t")
                if len(parts) >= 3:
                    out.append((f.stem, parts[-1].strip().lower()))
    return out


def main():
    types = load_original_types()
    cl = load_conceptless()
    print(f"CONCEPT_LESS spans: {len(cl)} ({len(set(s for _, s in cl))} unique surfaces)")

    # classify each CONCEPT_LESS span by its type in the original layer
    buckets = defaultdict(set)
    unmatched = set()
    for key in cl:
        t = types.get(key)
        if not t:
            unmatched.add(key[1])
            continue
        if t & FINDING_TYPES:
            buckets["finding"].add(key[1])
        elif t & NONFINDING_TYPES:
            buckets["drug"].add(key[1])
        else:
            buckets["other"].add(key[1])
    print("CONCEPT_LESS by original-layer type:",
          {k: len(v) for k, v in buckets.items()}, f"unmatched={len(unmatched)}")
    print("  drug examples:", sorted(buckets['drug'])[:10])
    print("  finding examples:", sorted(buckets['finding'])[:10])

    # ── retrieval over the SNOMED KB (deterministic, digest-validated cache) ──
    code2terms = pickle.load(open(DATA / "snomed_code2terms.pkl", "rb"))
    labels, codes = [], []
    for code in sorted(code2terms):
        for t in sorted(code2terms[code]):
            labels.append(t); codes.append(code)
    kb = np.load(EMB / "snomed_full_kb.npy")
    assert len(labels) == kb.shape[0], "KB/label mismatch — rebuild cache"

    from sentence_transformers import SentenceTransformer
    import torch
    model = SentenceTransformer("BAAI/bge-m3", device="cuda")
    kbt = torch.from_numpy(kb).cuda()

    def max_scores(surfaces):
        if not surfaces:
            return np.array([])
        q = model.encode(list(surfaces), batch_size=256, convert_to_numpy=True,
                         normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        qt = torch.from_numpy(q).cuda()
        out = np.empty(len(q), dtype=np.float32)
        for i in range(0, len(q), 512):
            out[i:i+512] = torch.max(qt[i:i+512] @ kbt.T, 1).values.cpu().numpy()
        return out

    finding_cl = sorted(buckets["finding"])
    drug_cl = sorted(buckets["drug"])
    all_cl = sorted(set(s for _, s in cl))

    # valid (concept-mapped) mentions, for the comparison rate
    mentions = json.load(open(DATA / "cadec_mentions.json"))
    valid = sorted({s for s, _ in mentions})

    sc_find = max_scores(finding_cl)
    sc_drug = max_scores(drug_cl)
    sc_all = max_scores(all_cl)
    sc_valid = max_scores(valid)

    def rate(sc, thr):
        return round(float(np.mean(sc >= thr)), 4) if len(sc) else None

    table = []
    for thr in THRESHOLDS:
        table.append({
            "threshold": thr,
            "conceptless_finding_only": rate(sc_find, thr),
            "conceptless_drug_only": rate(sc_drug, thr),
            "conceptless_all_ORIGINAL": rate(sc_all, thr),
            "valid_mentions": rate(sc_valid, thr),
            "ratio_valid_over_finding": (round(rate(sc_valid, thr) / rate(sc_find, thr), 2)
                                         if rate(sc_find, thr) else None),
        })

    result = {
        "experiment": "Gb_cadec_rescope",
        "correction": "CONCEPT_LESS marks spans outside the .sct layer's clinical-finding scope, not spans SNOMED lacks; drug/anatomy spans excluded. Valid-mention link rate now reported alongside.",
        "n_conceptless_spans": len(cl),
        "conceptless_unique_by_type": {k: len(v) for k, v in buckets.items()},
        "n_unmatched_to_type_layer": len(unmatched),
        "n_valid_unique_surfaces": len(valid),
        "link_rates": table,
        "drug_examples_excluded": sorted(buckets["drug"])[:15],
        "finding_examples_retained": sorted(buckets["finding"])[:15],
    }
    OUT.write_text(json.dumps(result, indent=2))

    print(f"\nτ     CL-finding  CL-drug  CL-all(orig)  valid   ratio(valid/finding)")
    for r in table:
        f_ = r["conceptless_finding_only"]; d_ = r["conceptless_drug_only"]
        a_ = r["conceptless_all_ORIGINAL"]; v_ = r["valid_mentions"]
        print(f"{r['threshold']:.2f}   {f_*100:6.1f}%  {d_*100:6.1f}%  {a_*100:7.1f}%  {v_*100:6.1f}%   {r['ratio_valid_over_finding']}")
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()
