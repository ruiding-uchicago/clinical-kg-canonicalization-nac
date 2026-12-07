"""Reviewer #2 §16.1 — BC5CDR closed-set vs open-set breakdown.

The strongest reviewer attack on §3: "you say cosine is wrong, but if the
gold MeSH ID isn't in your KB at all, the canonicalizer can't possibly find
it. That's an open-set / KB coverage failure, not a cosine disambiguation
failure."

This script splits BC5CDR test into 3 disjoint cohorts and recomputes
wrong-concept rate per cohort:
  (1) gold-in-KB closed-set: gold MeSH ID is in the BC5CDR-train-derived KB.
      Wrong rewrite here = pure cosine disambiguation failure.
  (2) gold-out-of-KB open-set: gold MeSH ID is NOT in the KB.
      Wrong rewrite here = forced false-link (system should have abstained).
  (3) Exact-string covered: the test mention itself appears verbatim in the
      KB (rewrite = no-op).

Plus: "overall false-rewrite rate" = (n_wrong_rewrites + n_open_set_falsely_linked) / n_total
This is the population-level metric reviewer 2 demanded.
"""
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import random

DATA = Path("/home/ruiding/Hackathon2026/nac_paper/data")
OUT = Path("/home/ruiding/Hackathon2026/nac_paper/results/bc5cdr")
THRESHOLDS = [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]


def parse_pubtator(path):
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or "|t|" in line or "|a|" in line:
            continue
        parts = line.split("\t")
        if len(parts) < 6 or parts[1] == "CID":
            continue
        pmid, _s, _e, mention, etype, mesh = parts[:6]
        mesh = mesh.split("|")[0].strip()
        if not mesh or mesh == "-1":
            continue
        yield pmid, mention.strip(), etype.strip(), mesh


def main():
    # Build train KB: which (type, mesh_id) pairs exist?
    train_keys = set()
    train_label_counter = defaultdict(Counter)
    for _p, m, t, mesh in parse_pubtator(DATA / "bc5cdr_train.txt"):
        train_keys.add((t, mesh))
        train_label_counter[(t, mesh)][m.lower()] += 1
    # KB labels per type (the per-MeSH-ID canonical surface form)
    kb_label_strings = set()
    for (t, mesh), counts in train_label_counter.items():
        most = sorted(counts.items(), key=lambda kv: (-kv[1], -len(kv[0])))[0][0]
        kb_label_strings.add(most.lower())

    # Test mentions with cohort labels
    seen = set()
    test_rows = []
    for _p, mention, ent_type, mesh in parse_pubtator(DATA / "bc5cdr_test.txt"):
        key = (mention.lower(), ent_type, mesh)
        if key in seen:
            continue
        seen.add(key)
        cohort = "gold_in_kb" if (ent_type, mesh) in train_keys else "gold_out_of_kb"
        # exact-string-covered subset (a finer split of gold_in_kb): mention matches
        # the canonical KB label that maps to this MeSH ID
        gold_label_for_this_mesh = None
        if (ent_type, mesh) in train_label_counter:
            counts = train_label_counter[(ent_type, mesh)]
            gold_label_for_this_mesh = sorted(counts.items(), key=lambda kv: (-kv[1], -len(kv[0])))[0][0]
        exact_match = (cohort == "gold_in_kb"
                       and mention.lower() == gold_label_for_this_mesh)
        test_rows.append({
            "mention": mention, "type": ent_type, "mesh_id": mesh,
            "cohort": cohort, "exact_match": exact_match,
        })

    n_total = len(test_rows)
    n_in_kb = sum(1 for r in test_rows if r["cohort"] == "gold_in_kb")
    n_out_kb = n_total - n_in_kb
    n_exact = sum(1 for r in test_rows if r["exact_match"])

    print(f"BC5CDR test n={n_total}")
    print(f"  gold-in-KB:    {n_in_kb} ({n_in_kb/n_total*100:.1f}%)")
    print(f"    exact-match: {n_exact} ({n_exact/n_total*100:.1f}%)")
    print(f"    fuzzy-only:  {n_in_kb - n_exact} ({(n_in_kb-n_exact)/n_total*100:.1f}%)")
    print(f"  gold-out-of-KB: {n_out_kb} ({n_out_kb/n_total*100:.1f}%)")

    # Now load the existing per-row evaluation from boundary_rows.json
    # (computed in §7g with BGE-M3 cosine on the same train-KB)
    rows_existing = json.load(open(OUT / "boundary_rows.json"))
    # Index by (mention.lower(), type, mesh_id)
    existing_idx = {(r["mention"].lower(), r["type"], r["mesh_id"]): r
                    for r in rows_existing}

    # Merge cohort labels into the existing evaluation rows
    merged = []
    n_orphan = 0
    for r in test_rows:
        k = (r["mention"].lower(), r["type"], r["mesh_id"])
        if k not in existing_idx:
            n_orphan += 1; continue
        e = existing_idx[k]
        merged.append({
            **r,
            "best_score": e["best_score"],
            "best_kb_mesh": e["best_kb_mesh"],
            "best_kb_label": e["best_kb_label"],
            "is_correct": e["is_correct"],
        })

    if n_orphan: print(f"  (orphan rows not matched: {n_orphan})")

    # Per-threshold breakdown
    print()
    print("Per-cohort wrong-concept rate by threshold:")
    print(f"{'τ':>5}  {'cohort':<22} {'rewrite_rate':>14} {'wrong (cond.)':>14} {'overall_false_rewrite':>22}")
    print("-" * 90)
    archive = {"cohort_sizes": {"total": n_total, "gold_in_kb": n_in_kb,
                                "gold_out_of_kb": n_out_kb, "exact_match": n_exact},
               "per_threshold": {}}

    for thr in THRESHOLDS:
        # All accepted rewrites at this τ (best_score ≥ thr AND best_label ≠ mention)
        accepted_all = [r for r in merged
                        if r["best_score"] >= thr
                        and r["best_kb_label"] != r["mention"].lower()]
        # Rewrites by cohort
        accepted_in_kb = [r for r in accepted_all if r["cohort"] == "gold_in_kb"]
        accepted_out_kb = [r for r in accepted_all if r["cohort"] == "gold_out_of_kb"]

        # Wrong rewrites by cohort (gold_in_kb wrong = pure disambiguation failure;
        # gold_out_of_kb wrong = forced false link, system should have abstained)
        wrong_in_kb = [r for r in accepted_in_kb if not r["is_correct"]]
        # For gold_out_of_kb, "wrong" is structurally guaranteed: gold MeSH not in KB
        # so any link is by definition wrong. The right behavior is abstention.
        wrong_out_kb = accepted_out_kb  # all are wrong

        # Population-level "overall false rewrite rate" = wrongs / total
        n_wrong_total = len(wrong_in_kb) + len(wrong_out_kb)
        overall_false_rate = n_wrong_total / n_total

        # Conditional wrong rates
        cond_in_kb = len(wrong_in_kb) / len(accepted_in_kb) if accepted_in_kb else 0
        cond_out_kb = len(wrong_out_kb) / len(accepted_out_kb) if accepted_out_kb else 0
        rewrite_rate_in_kb = len(accepted_in_kb) / max(1, n_in_kb)
        rewrite_rate_out_kb = len(accepted_out_kb) / max(1, n_out_kb)
        rewrite_rate_overall = len(accepted_all) / n_total

        print(f"{thr:>5.2f}  {'all':<22} {rewrite_rate_overall:>14.3f} "
              f"{(len(wrong_in_kb)+len(wrong_out_kb))/max(1,len(accepted_all)):>14.3f} "
              f"{overall_false_rate:>22.3f}")
        print(f"{thr:>5.2f}  {'    gold-in-KB':<22} {rewrite_rate_in_kb:>14.3f} "
              f"{cond_in_kb:>14.3f} {len(wrong_in_kb)/n_total:>22.3f}")
        print(f"{thr:>5.2f}  {'    gold-out-of-KB':<22} {rewrite_rate_out_kb:>14.3f} "
              f"{cond_out_kb:>14.3f} {len(wrong_out_kb)/n_total:>22.3f}")

        archive["per_threshold"][f"{thr:.2f}"] = {
            "all": {
                "rewrite_rate": rewrite_rate_overall,
                "wrong_among_accepted": (len(wrong_in_kb)+len(wrong_out_kb))/max(1,len(accepted_all)),
                "overall_false_rewrite_rate": overall_false_rate,
                "n_accepted": len(accepted_all),
                "n_wrong": n_wrong_total,
            },
            "gold_in_kb": {
                "rewrite_rate": rewrite_rate_in_kb,
                "wrong_among_accepted": cond_in_kb,
                "false_rewrite_rate_over_total": len(wrong_in_kb)/n_total,
                "n_accepted": len(accepted_in_kb), "n_wrong": len(wrong_in_kb),
            },
            "gold_out_of_kb": {
                "rewrite_rate": rewrite_rate_out_kb,
                "wrong_among_accepted": cond_out_kb,  # always 1.0 by construction
                "false_rewrite_rate_over_total": len(wrong_out_kb)/n_total,
                "n_accepted": len(accepted_out_kb), "n_wrong": len(wrong_out_kb),
            },
        }

    Path(OUT / "closed_open_split.json").write_text(json.dumps(archive, indent=2))
    print(f"\nSaved {OUT / 'closed_open_split.json'}")

    # Headline summary table
    print()
    print("HEADLINE — for the paper:")
    print(f"  BC5CDR test: {n_total} mentions = {n_in_kb} ({n_in_kb/n_total*100:.1f}%) gold-in-KB + {n_out_kb} ({n_out_kb/n_total*100:.1f}%) gold-out-of-KB")
    print()
    print(f"{'τ':>5}  {'overall_false_rewrite':>22}  {'wrong_among_in_kb':>18}  {'forced_link_out_kb':>20}")
    for thr in THRESHOLDS:
        a = archive["per_threshold"][f"{thr:.2f}"]
        print(f"{thr:>5.2f}  {a['all']['overall_false_rewrite_rate']:>22.4f}  "
              f"{a['gold_in_kb']['wrong_among_accepted']:>18.4f}  "
              f"{a['gold_out_of_kb']['false_rewrite_rate_over_total']:>20.4f}")


if __name__ == "__main__":
    main()
