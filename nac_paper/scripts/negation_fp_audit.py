"""NAC negation list false-positive audit.

Reviewer concern: the 33-trigger negation list in nac.py is ad-hoc. Some
triggers (`no`, `not`, `non`) appear non-negationally inside ordinary
clinical phrases. Risk: NAC inappropriately blocks legitimate canonicalize
rewrites because a node text *happens* to contain "no" or "not".

Concrete risks to audit:
- `no improvement after treatment X` — "no" but the entity is "improvement"
- `non-Hodgkin lymphoma` — "non" but it's a disease name
- `not otherwise specified` — clinical qualifier, doesn't negate
- `none documented` — meta-comment

Method: scan ALL hackathon team KG node texts (across 6 teams' final KGs
*after* NAC was applied), classify each `has_negation()` trigger as
true-positive (genuinely negated medical concept) or false-positive
(negation token used compositionally / non-negationally).

The 5 hackathon-blocked rewrites from §5 are already known true positives.
This script audits the *full population* of `has_negation`-triggered nodes
for false positives.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, "/home/ruiding/Hackathon2026/nac_paper/code")
from nac import has_negation, NEGATION_TOKENS, NEGATION_PHRASES

# Walk every input KG that NAC was applied to (i.e., raw teams pre-NAC + medspacy)
KG_PATHS = []
# 6 hackathon teams' raw KGs (the input NAC saw, so node texts as students wrote them)
KG_PATHS += [
    ("team1", "/home/ruiding/Hackathon2026/participant_submissions/team1_extracted/LLM_team1/Clinical_KG_OS_LLM/unified_graph.json"),
    ("team2", "/home/ruiding/Hackathon2026/participant_submissions/team2_extracted/LLM_team2/Clinical_KG_OS_LLM/unified_graph.json"),
    ("team3", "/home/ruiding/Hackathon2026/participant_submissions/team3_extracted/LLM_team3/Clinical_KG_OS_LLM/unified_graph.json"),
    ("team4", "/home/ruiding/Hackathon2026/participant_submissions/team4_extracted/LLM_team4/Clinical_KG_OS_LLM/unified_graph.json"),
    ("team5_v3", "/home/ruiding/Hackathon2026/participant_submissions/team5_extracted/LLM_team5/my_kg_FINAL/unified_graph.json"),
    ("team6_raw", "/home/ruiding/Hackathon2026/participant_submissions/team6_extracted/LLM_team6/Clinical_KG_OS_LLM/EIR_260426/eir_results/v10_for_organizer/260427_082723/unified_graph_v10_260427_082723.json"),
    ("medspacy", "/home/ruiding/Hackathon2026/nac_paper/results/baselines/medspacy/unified_graph_per_patient_kgs.json"),
    ("lcgt", "/home/ruiding/Hackathon2026/nac_paper/results/baselines/lcgt/unified_graph_per_patient_kgs.json"),
]


def classify(text: str):
    """Heuristic classifier: returns 'tp' / 'fp' / 'ambig'.

    True positive (genuinely negated medical concept):
      - Starts with 'absent', 'no', 'not', 'denied', 'denies', 'without', 'never'
        AND the rest is a clinical concept
      - 'rule out', 'free of', 'absence of', 'lack of', 'negative for' as prefix

    False positive candidates (compositional / lexical):
      - 'non-Hodgkin', 'non-allergic', 'non-XYZ' as compounds (the 'non' is
        morphological, not a negation operator)
      - 'no further', 'no longer', 'no specific' (qualifier, not negation of an entity)
      - 'not otherwise specified', 'not applicable' (meta-clinical phrases)
      - 'none' standing alone or 'none reported' (administrative)

    Ambiguous: text with negation token but unclear pattern.
    """
    t = text.lower().strip()
    if not t:
        return "fp"

    # Compositional 'non' (non-Hodgkin, non-allergic, non-smoker, non-X)
    if re.match(r"^non[- ]\w", t) and not re.match(r"^non(e|specific)", t):
        return "fp_compositional_non"

    # 'not otherwise specified', 'not applicable'
    if "not otherwise specified" in t or "not applicable" in t:
        return "fp_clinical_qualifier"

    # 'no further', 'no longer', 'no specific', 'no significant', 'no specific findings'
    if re.match(r"^no (further|longer|specific|significant|specific )", t):
        return "fp_qualifier"

    # 'none', 'none documented', 'none reported'
    if re.match(r"^none(\s|$)", t):
        return "fp_administrative"

    # Standard negation pattern: starts with negation token followed by clinical concept
    for tok in ("absent", "no", "not", "denied", "denies", "without", "never", "neg"):
        if re.match(rf"^{tok}\s+\w", t):
            return "tp"

    # Multi-word phrase prefixes
    for phrase in ("rule out", "ruled out", "free of", "absence of", "lack of", "negative for"):
        if t.startswith(phrase):
            return "tp"

    # Embedded negation that isn't clearly compositional or qualifier
    return "ambig"


def main():
    all_triggered = []
    for name, path in KG_PATHS:
        p = Path(path)
        if not p.exists():
            print(f"  {name}: NO KG at {path}")
            continue
        kg = json.loads(p.read_text())
        nodes = kg.get("nodes", [])
        triggered = []
        for n in nodes:
            t = (n.get("text") or "").strip()
            if not t:
                continue
            if has_negation(t):
                triggered.append(t)
        all_triggered.append((name, len(nodes), triggered))
        print(f"  {name}: {len(nodes)} nodes total, {len(triggered)} triggered has_negation()")

    print()
    print("=" * 72)
    print("Aggregate analysis across all KGs")
    print("=" * 72)
    flat = [t for _, _, ts in all_triggered for t in ts]
    print(f"\nTotal `has_negation` hits across all KGs: {len(flat)}")
    print(f"Unique trigger texts:                    {len(set(flat))}")

    # Classify
    from collections import Counter
    cls_counter = Counter()
    fp_examples = {"fp_compositional_non": [], "fp_clinical_qualifier": [],
                   "fp_qualifier": [], "fp_administrative": [], "ambig": []}
    tp_examples = []
    for t in flat:
        c = classify(t)
        cls_counter[c] += 1
        if c == "tp":
            tp_examples.append(t)
        else:
            if t not in fp_examples.get(c, []):
                fp_examples.setdefault(c, []).append(t)

    print("\nClassification:")
    for cls, n in cls_counter.most_common():
        print(f"  {cls:<28} {n}  ({n/len(flat)*100:.1f}%)")

    print("\nTrue positives (genuine negation, sample):")
    for t in sorted(set(tp_examples))[:25]:
        print(f"  {t}")

    print("\nFalse-positive candidates by category:")
    for cat, exs in fp_examples.items():
        if not exs: continue
        print(f"\n  [{cat}] ({len(set(exs))} unique)")
        for t in sorted(set(exs))[:15]:
            print(f"    {t}")

    out = {
        "total_triggered": len(flat),
        "unique_triggered": len(set(flat)),
        "by_class": dict(cls_counter),
        "tp_unique_count": len(set(tp_examples)),
        "fp_examples_unique": {k: sorted(set(v)) for k, v in fp_examples.items()},
        "tp_examples_sample": sorted(set(tp_examples))[:50],
        "per_kg_summary": [
            {"kg": name, "n_nodes": n_nodes, "n_triggered": len(ts)}
            for name, n_nodes, ts in all_triggered
        ],
    }
    Path("/home/ruiding/Hackathon2026/nac_paper/results/negation_fp_audit.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False)
    )
    print("\nSaved nac_paper/results/negation_fp_audit.json")


if __name__ == "__main__":
    main()
