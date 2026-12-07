"""Experiment NEW-P (0724 round 4) — validate NAC's lexical polarity check
against the n2c2 2010 assertion gold standard.

The paper's polarity guard is `nac.has_negation(text)`: a lexical check that
fires if the *node text* contains a negation cue. In the KG pipeline the
extractor writes polarity into the node ("absent cough"), so the cue is
span-internal. n2c2 2010 gives expert assertion labels
(present/absent/possible/hypothetical/conditional/associated_with_someone_else)
on clinical-note problem concepts, where negation is typically expressed in the
surrounding sentence ("... in no acute distress"), not the concept span.

This lets us answer, on gold clinical data:
  1. Is NAC's negation LEXICON sound? → sentence-scoped precision/recall.
  2. What is NAC's coverage as it actually runs (span-internal)? → span-scoped
     recall = fraction of gold-negated concepts whose cue is inside the span.
  3. Does lexical negation conflate negation with uncertainty? → how it labels
     the "possible"/"hypothetical" categories.

Honest framing: NAC is not a sentence-level negation detector (that's ConText/
medspaCy, a paper baseline). This experiment bounds where NAC's guard applies
and confirms the lexicon is correct when the cue is in scope.

Data: n2c2 concept_assertion_relation_training_data (beth + partners), 170 docs.
Output: results/NEWP_n2c2_assertion.json
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, "/home/ruiding/Hackathon2026/nac_paper/code")
from nac import has_negation   # exact paper implementation

ROOT = Path("/home/ruiding/Hackathon2026/nac_paper")
R4 = ROOT / "2026jul24_newexp_round4"
DATA = R4 / "data" / "concept_assertion_relation_training_data"
OUT = R4 / "results" / "NEWP_n2c2_assertion.json"

AST_RE = re.compile(r'c="(.+?)" (\d+):(\d+) (\d+):(\d+)\|\|t="(.+?)"\|\|a="(.+?)"')


def iter_assertions():
    """Yield (concept_text, sentence_text, window_text, atype) for each
    problem-concept assertion across beth + partners."""
    for sub in ("beth", "partners"):
        ast_dir = DATA / sub / "ast"
        txt_dir = DATA / sub / "txt"
        if not ast_dir.exists():
            continue
        for ast_path in sorted(ast_dir.glob("*.ast")):
            txt_path = txt_dir / (ast_path.stem + ".txt")
            if not txt_path.exists():
                continue
            lines = txt_path.read_text(errors="ignore").splitlines()
            for raw in ast_path.read_text(errors="ignore").splitlines():
                m = AST_RE.match(raw.strip())
                if not m:
                    continue
                concept, ls, ts, le, te, ctype, atype = m.groups()
                ls, ts, le, te = int(ls), int(ts), int(le), int(te)
                # containing sentence = the line(s) the concept spans
                sent = " ".join(lines[i] for i in range(ls - 1, le) if 0 <= i < len(lines))
                # window = 5 tokens before span start .. end of span, same line
                toks = lines[ls - 1].split() if 0 <= ls - 1 < len(lines) else []
                w0 = max(0, ts - 5)
                window = " ".join(toks[w0:te + 1]) if toks else concept
                yield {"concept": concept, "type": ctype, "assertion": atype,
                       "sentence": sent, "window": window}


def prf(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4),
            "tp": tp, "fp": fp, "fn": fn}


def main():
    items = [x for x in iter_assertions() if x["type"] == "problem"]
    dist = Counter(x["assertion"] for x in items)
    print(f"problem-concept assertions: {len(items)}")
    print("gold assertion distribution:", dict(dist.most_common()))

    # gold_negated = assertion == 'absent'
    scopes = {"span": "concept", "window": "window", "sentence": "sentence"}
    metrics = {}
    for scope, field in scopes.items():
        tp = fp = fn = tn = 0
        for x in items:
            gold_neg = (x["assertion"] == "absent")
            fired = has_negation(x[field])
            if gold_neg and fired: tp += 1
            elif gold_neg and not fired: fn += 1
            elif (not gold_neg) and fired: fp += 1
            else: tn += 1
        metrics[scope] = {**prf(tp, fp, fn), "tn": tn,
                          "accuracy": round((tp + tn) / len(items), 4)}

    # span-internal cue rate among gold-negated (NAC's ceiling recall in KG-node mode)
    neg_items = [x for x in items if x["assertion"] == "absent"]
    span_internal = sum(1 for x in neg_items if has_negation(x["concept"]))

    # how lexical negation labels the uncertainty categories (sentence scope)
    by_cat_fire = defaultdict(lambda: [0, 0])  # cat -> [fired, total]
    for x in items:
        c = by_cat_fire[x["assertion"]]
        c[1] += 1
        if has_negation(x["sentence"]):
            c[0] += 1
    cat_fire = {k: {"fired": v[0], "total": v[1], "fire_rate": round(v[0] / v[1], 3)}
                for k, v in sorted(by_cat_fire.items(), key=lambda kv: -kv[1][1])}

    result = {
        "experiment": "NEWP_n2c2_2010_assertion",
        "nac_function": "code/nac.py has_negation() (exact paper implementation)",
        "n_problem_assertions": len(items),
        "gold_distribution": dict(dist.most_common()),
        "binary_task": "detect gold 'absent' (negated) vs all other assertions",
        "metrics_by_scope": metrics,
        "span_internal_cue_rate_among_negated": {
            "n_negated": len(neg_items),
            "cue_in_span": span_internal,
            "rate": round(span_internal / len(neg_items), 4) if neg_items else 0.0,
            "note": "NAC as deployed reads node text; this is its ceiling recall when negation is not written into the node span",
        },
        "sentence_fire_rate_by_gold_category": cat_fire,
    }
    OUT.write_text(json.dumps(result, indent=2))

    print("\n=== NAC has_negation() vs n2c2 gold (detect 'absent') ===")
    print(f"{'scope':10s} {'prec':>6s} {'recall':>7s} {'f1':>6s} {'acc':>6s}")
    for s in ("span", "window", "sentence"):
        m = metrics[s]
        print(f"{s:10s} {m['precision']:6.3f} {m['recall']:7.3f} {m['f1']:6.3f} {m['accuracy']:6.3f}")
    print(f"\nspan-internal cue among {len(neg_items)} negated: "
          f"{span_internal} ({span_internal/len(neg_items)*100:.1f}%)")
    print("\nsentence fire-rate by gold category (lexical negation vs true label):")
    for k, v in cat_fire.items():
        print(f"  {k:30s} {v['fired']:4d}/{v['total']:4d} = {v['fire_rate']*100:5.1f}%")
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()
