"""Experiment R2-3 (0724 round 4, added after independent review) — does a
purely lexical rule detect wrong-concept (W) rewrites?

Expert round-2 item 3, initially skipped. This matters because §6.5 and §8.2
currently *assert* "W is not lexically detectable" — an untested negative that
this experiment directly tests. Asserting it without testing is the one place
the paper's caveat discipline breaks down.

The expert's proposed rule, from inspecting the 27 wrong hackathon cases:
  - useful canonicalization ("stuffy nose" -> "nasal congestion") has ZERO token
    overlap: a complete re-wording. Allow it.
  - the wrong ones partially overlap AND the target introduces a content word
    the source never had: `absent pain -> absent joint pain` (+joint),
    `left knee -> behind left knee` (+behind), `absent cough -> absent nausea`
    (cough swapped for nausea). Block those.

Variants tested:
  V1 literal    — raw lowercase tokens, stopword-filtered
  V2 lemmatized — V1 + morphological normalization, so `absent wheeze ->
                  absent wheezing` and `cream -> creams` are NOT treated as
                  added content (the reviewer's hypothesis for why V1 over-blocks)
  V3 lemmatized + require the added token to be a *clinical* content word
                  (not a laterality/qualifier-only change) — reported for context

Evaluated on the 151 adjudicated rewrites (120 hackathon human-labelled +
31 ACI 3-LLM-labelled). Reported BOTH duplicate-weighted (n=151, deployment
frequency) and unique-pattern (n=103 pairs), since the corpus contains repeats.

Output: results/R23_content_word_rule.json
"""
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path("/home/ruiding/Hackathon2026/nac_paper")
R4 = ROOT / "2026jul24_newexp_round4"
OUT = R4 / "results" / "R23_content_word_rule.json"

STOP = {"of", "the", "a", "an", "in", "on", "at", "to", "for", "with", "and",
        "or", "my", "his", "her", "their", "is", "are", "was", "were", "be"}
# polarity markers are handled by NAC's own check; keep them out of the
# content-word comparison so this rule is evaluated on concept drift alone.
POLARITY = {"absent", "no", "not", "non", "denied", "denies", "without",
            "never", "negative", "none", "free", "lack", "lacking", "absence"}
QUALIFIER = {"left", "right", "bilateral", "behind", "upper", "lower", "front",
             "back", "mild", "moderate", "severe", "chronic", "acute",
             "persistent", "worsening", "intermittent", "occasional"}


def toks(s):
    return [t for t in re.sub(r"[^a-z0-9\s]", " ", s.lower()).split()
            if t and t not in STOP]


def lemma(t):
    """Light morphological normalizer — no external dependency, deterministic.
    Collapses the plural / participle / gerund variation that makes
    `wheeze`~`wheezing`, `cream`~`creams`, `gargle`~`gargling` look like
    different content words to a raw-token rule."""
    for suf, repl in (("ies", "y"), ("sses", "ss"), ("ches", "ch"),
                      ("shes", "sh"), ("xes", "x")):
        if t.endswith(suf) and len(t) > len(suf) + 1:
            return t[: -len(suf)] + repl
    if t.endswith("ing") and len(t) > 5:
        base = t[:-3]
        if len(base) > 2 and base[-1] == base[-2]:   # swelling -> swell
            base = base[:-1]
        return base + ("e" if base.endswith(("z", "v")) else "")
    if t.endswith("ed") and len(t) > 4:
        return t[:-2]
    if t.endswith("s") and not t.endswith("ss") and len(t) > 3:
        return t[:-1]
    return t


def rule_blocks(orig, canon, lemmatize, clinical_only=False):
    """True = rule BLOCKS the rewrite (predicts wrong)."""
    o = toks(orig)
    c = toks(canon)
    if lemmatize:
        o = [lemma(t) for t in o]
        c = [lemma(t) for t in c]
    o_set = {t for t in o if t not in POLARITY}
    c_set = {t for t in c if t not in POLARITY}
    if not o_set or not c_set:
        return False
    overlap = o_set & c_set
    if not overlap:
        return False                      # zero overlap = legitimate re-wording
    added = c_set - o_set                 # target introduces new content
    if clinical_only:
        added = {t for t in added if t not in QUALIFIER}
    return len(added) > 0


def load_cases():
    hk = json.load(open(ROOT / "results/spotcheck/hackathon_rewrite_audit/hackathon_audit_results.json"))["cases"]
    aci = json.load(open(ROOT / "2026may17_newexp_aci_bench_replication/results/step7_adjudication/per_rewrite.json"))
    cases = []
    for c in hk:
        cases.append({"orig": c["text_original"], "canon": c["text_canonical"],
                      "wrong": c["category"] in {"W", "P", "D"},
                      "cat": c["category"], "src": "hackathon"})
    for r in aci:
        maj = Counter(r["votes"].values()).most_common(1)[0][0]
        cases.append({"orig": r["text_original"], "canon": r["text_canonical"],
                      "wrong": maj in {"A", "B"}, "cat": maj, "src": "aci"})
    return cases


def score(cases, lemmatize, clinical_only=False):
    tp = fp = fn = tn = 0
    fp_examples, fn_examples = [], []
    for c in cases:
        blocked = rule_blocks(c["orig"], c["canon"], lemmatize, clinical_only)
        if c["wrong"] and blocked: tp += 1
        elif c["wrong"] and not blocked:
            fn += 1
            fn_examples.append(f"{c['orig']} -> {c['canon']} [{c['cat']}]")
        elif (not c["wrong"]) and blocked:
            fp += 1
            fp_examples.append(f"{c['orig']} -> {c['canon']}")
        else: tn += 1
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    return {"recall_on_wrong": round(rec, 4), "precision": round(prec, 4),
            "f1": round(2 * prec * rec / (prec + rec), 4) if (prec + rec) else 0.0,
            "false_block_rate": round(fp / (fp + tn), 4) if (fp + tn) else 0.0,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "false_block_examples": fp_examples[:12],
            "missed_examples": fn_examples[:12]}


def main():
    cases = load_cases()
    uniq = list({(c["orig"], c["canon"]): c for c in cases}.values())
    print(f"cases: {len(cases)} (unique pairs: {len(uniq)})")
    print(f"wrong: {sum(c['wrong'] for c in cases)} (unique: {sum(c['wrong'] for c in uniq)})")

    result = {
        "experiment": "R23_lexical_content_word_rule",
        "rule": "zero token overlap -> allow; partial overlap AND target adds a content word -> block (polarity tokens excluded)",
        "n_cases_weighted": len(cases), "n_cases_unique": len(uniq),
        "n_wrong_weighted": sum(c["wrong"] for c in cases),
        "n_wrong_unique": sum(c["wrong"] for c in uniq),
        "V1_literal": {"weighted": score(cases, False), "unique": score(uniq, False)},
        "V2_lemmatized": {"weighted": score(cases, True), "unique": score(uniq, True)},
        "V3_lemmatized_clinical_only": {"weighted": score(cases, True, True),
                                        "unique": score(uniq, True, True)},
    }
    # per-category recall for the best variant (do the W cases specifically get caught?)
    for vname, lem, clin in (("V1_literal", False, False), ("V2_lemmatized", True, False),
                             ("V3_lemmatized_clinical_only", True, True)):
        bycat = {}
        for cat in ("W", "P", "D", "A", "B"):
            sub = [c for c in cases if c["cat"] == cat and c["wrong"]]
            if sub:
                bycat[cat] = {"n": len(sub),
                              "caught": sum(1 for c in sub if rule_blocks(c["orig"], c["canon"], lem, clin))}
        result[vname]["by_category_weighted"] = bycat

    OUT.write_text(json.dumps(result, indent=2))
    print(f"\n{'variant':32s} {'recall':>7s} {'prec':>6s} {'F1':>6s} {'FBR':>6s}   (unique-pattern)")
    for v in ("V1_literal", "V2_lemmatized", "V3_lemmatized_clinical_only"):
        u = result[v]["unique"]
        print(f"{v:32s} {u['recall_on_wrong']:7.3f} {u['precision']:6.3f} {u['f1']:6.3f} {u['false_block_rate']:6.3f}")
    print(f"\nW-category catch (weighted): " +
          ", ".join(f"{v}={result[v]['by_category_weighted'].get('W', {})}" for v in ("V1_literal", "V2_lemmatized")))
    print(f"\nV2 false-block examples: {result['V2_lemmatized']['unique']['false_block_examples'][:8]}")
    print(f"V2 missed: {result['V2_lemmatized']['unique']['missed_examples'][:8]}")
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()
