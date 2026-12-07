"""Experiment NEW-P2 (0724 round 4, added after independent review) — medspaCy
ConText baseline on the same n2c2 2010 assertions used in NEW-P.

The manuscript claimed NAC's lexicon is "competitive with rule-based
NegEx/ConText-style detectors" with no baseline run. Published NegEx/ConText
negation F1 on i2b2-2010 is typically >=0.90, so 0.827 may well be *below*
competitive. We settle it by running the real thing on the identical task.

Fair-comparison protocol: ConText is a sentence-scope modifier system, so we
give it the sentence AND tell it exactly which span is the target concept
(using the gold n2c2 character/token offsets as the entity). That is the
configuration ConText is designed for — it is *not* handicapped the way the
span-internal protocol in §6.2 handicaps it. NAC's `has_negation` is scored on
the same sentences at its three scopes (from NEW-P) for direct comparison.

Output: results/NEWP2_medspacy_baseline.json
"""
import json
import re
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/ruiding/Hackathon2026/nac_paper/code")
from nac import has_negation

ROOT = Path("/home/ruiding/Hackathon2026/nac_paper")
R4 = ROOT / "2026jul24_newexp_round4"
DATA = R4 / "data" / "concept_assertion_relation_training_data"
OUT = R4 / "results" / "NEWP2_medspacy_baseline.json"

AST_RE = re.compile(r'c="(.+?)" (\d+):(\d+) (\d+):(\d+)\|\|t="(.+?)"\|\|a="(.+?)"')


def iter_assertions():
    for sub in ("beth", "partners"):
        ast_dir, txt_dir = DATA / sub / "ast", DATA / sub / "txt"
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
                if ctype != "problem":
                    continue
                if not (0 <= ls - 1 < len(lines)):
                    continue
                toks = lines[ls - 1].split()
                if te >= len(toks):
                    continue
                # character offsets of the concept span within its line
                start = len(" ".join(toks[:ts])) + (1 if ts > 0 else 0)
                end = start + len(" ".join(toks[ts:te + 1]))
                sent = " ".join(lines[i] for i in range(ls - 1, le) if 0 <= i < len(lines))
                yield {"concept": concept, "assertion": atype, "line": lines[ls - 1],
                       "start": start, "end": end, "sentence": sent}


def prf(tp, fp, fn, tn):
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4),
            "f1": round(2 * p * r / (p + r), 4) if (p + r) else 0.0,
            "accuracy": round((tp + tn) / max(tp + fp + fn + tn, 1), 4),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def main():
    items = list(iter_assertions())
    print(f"scoreable problem assertions: {len(items)}")

    import spacy
    from spacy.tokens import Span
    import medspacy

    # Blank English pipeline + ConText only: we supply gold entity spans, so no
    # NER is needed and none of ConText's performance is attributable to ours.
    nlp = spacy.blank("en")
    nlp.add_pipe("medspacy_pyrush")
    nlp.add_pipe("medspacy_context")
    print("medspaCy ConText pipeline ready (gold spans supplied)")

    tp = fp = fn = tn = 0
    errs = 0
    for i, it in enumerate(items):
        gold_neg = it["assertion"] == "absent"
        try:
            doc = nlp(it["line"])
            span = doc.char_span(it["start"], it["end"], label="PROBLEM",
                                 alignment_mode="expand")
            if span is None:
                errs += 1
                pred = False
            else:
                doc.ents = [span]
                doc = nlp.get_pipe("medspacy_context")(doc)
                pred = bool(doc.ents[0]._.is_negated) if doc.ents else False
        except Exception:
            errs += 1
            pred = False
        if gold_neg and pred: tp += 1
        elif gold_neg: fn += 1
        elif pred: fp += 1
        else: tn += 1
        if (i + 1) % 2000 == 0:
            print(f"  {i+1}/{len(items)}")

    context = prf(tp, fp, fn, tn)

    # NAC at its three scopes on the SAME item set, for an apples-to-apples row
    def nac_scope(field_fn):
        a = b = c = d = 0
        for it in items:
            g = it["assertion"] == "absent"
            p = has_negation(field_fn(it))
            if g and p: a += 1
            elif g: b += 1
            elif p: c += 1
            else: d += 1
        return prf(a, c, b, d)

    def window(it):
        toks = it["line"].split()
        pre = " ".join(toks[:5])  # approximate left context by chars
        seg = it["line"][:it["end"]]
        return seg[-(len(it["concept"]) + 40):]

    nac_span = nac_scope(lambda it: it["concept"])
    nac_window = nac_scope(window)
    nac_sent = nac_scope(lambda it: it["sentence"])

    result = {
        "experiment": "NEWP2_medspacy_context_baseline",
        "task": "detect gold n2c2 'absent' assertion on problem concepts",
        "n_items": len(items), "n_span_align_failures": errs,
        "protocol": "ConText given the sentence + gold entity span (its designed configuration); no NER involved",
        "medspacy_context": context,
        "nac_has_negation_span": nac_span,
        "nac_has_negation_window_chars": nac_window,
        "nac_has_negation_sentence": nac_sent,
    }
    OUT.write_text(json.dumps(result, indent=2))

    print(f"\n{'system':34s} {'prec':>6s} {'rec':>6s} {'F1':>6s} {'acc':>6s}")
    for name, m in (("medspaCy ConText (gold spans)", context),
                    ("NAC has_negation (span)", nac_span),
                    ("NAC has_negation (window)", nac_window),
                    ("NAC has_negation (sentence)", nac_sent)):
        print(f"{name:34s} {m['precision']:6.3f} {m['recall']:6.3f} {m['f1']:6.3f} {m['accuracy']:6.3f}")
    print(f"\nspan-align failures: {errs}")
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
