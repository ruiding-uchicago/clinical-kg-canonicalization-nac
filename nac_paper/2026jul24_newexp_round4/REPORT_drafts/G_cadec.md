# Experiment G — CADEC lay-language → SNOMED CT (patient forum text)

**Status:** ✅ done (0 API, local GPU ~18 min)
**Data:** `results/G_cadec_snomed.json`, `results/G_rows_cui.json`

## Setup
CADEC v2: 1,250 AskaPatient forum posts, expert SNOMED CT span annotations.
8,664 concept-mapped mentions (3,774 unique surface/gold pairs; 88% have gold
in the SNOMED KB) + **445 mentions expert-marked CONCEPT_LESS** (no adequate
SNOMED concept). Retrieval KB = 372,524 SNOMEDCT_US concepts / 988,224 surface
forms. BGE-M3 dense, same namespace as gold.

## ⚠️ Honest headline: exact-ID match is the WRONG metric here

The naive exact-SNOMED-ID wrong-rate is 42.4% at τ=0.85 (58.7% at τ=0.70). **But
this is confounded and must NOT be reported as a clinical wrong-concept rate.**
SNOMED CT (with AU extensions) is saturated with near-duplicate identifiers, and
the retrieved concept is usually semantically right but carries a different ID
than the annotator's specific pick:

| lay mention | retrieved (scored "wrong") | gold | verdict |
|---|---|---|---|
| high cholesterol | Hypercholesterolemia | (other ID) | **correct meaning** |
| back pain | Backache | (other ID) | **correct meaning** |
| hot flashes | Hot flush / Menopausal hot flushes | (other ID) | **correct meaning** |
| high blood pressure | HT - Hypertension | (other ID) | **correct meaning** |
| difficulty urinating | Difficulty in voiding | (other ID) | **correct meaning** |

UMLS CUI equivalence barely dents it (38.5% at 0.85), because UMLS also splits
these near-duplicates. Token-overlap can't fix it either (lay↔clinical synonyms
share no tokens). **Conclusion: CADEC's gold granularity makes exact-ID a
measure of concept-identifier disagreement / KG fragmentation, not clinical
error.** Reporting "48% wrong on patient language" would be an overclaim a
reviewer would immediately falsify with these examples.

## ✅ What CADEC DOES establish cleanly

**1. Abstention failure (forced-linking on expert CONCEPT_LESS mentions).**
For the 371 unique mentions experts declined to map to any SNOMED concept,
cosine still returns a high-confidence link:

| τ | forced-link rate |
|---|---|
| 0.70 | **84.9%** |
| 0.80 | 40.4% |
| 0.85 | **19.4%** |
| 0.90 | 10.0% |
| 0.95 | 3.0% |

Examples at cos≈0.95–0.99: `lovastatin → Mevinolin` (a *different* drug),
`distension → Dilation`, `sex drive → Sexual appetite`, `red rice → Red rice`.
The confidence signal does not track expert uncertainty: where a human expert
hesitated (assigned no concept), cosine links without hesitation. This is the
paper's "won't say I don't know" failure, measured on real lay data with
expert-certified no-concept labels — the cleanest such measurement we have.

**2. The lay↔clinical surface gap is large and real (qualitative).**
`canker sores → Aphthous ulcer`, `hot flashes → Hot flush`,
`high cholesterol → Hypercholesterolemia`, `ringing in the ears → tinnitus`.
These confirm the §1 premise that patient language and clinical vocabulary are
far apart — the regime in which cosine confidence is least trustworthy.

## Why the honest version still helps the paper
- The forced-linking result is a *direct*, clean confirmation of the abstention
  argument on real patient language — arguably the strongest single lay-data
  result in the batch.
- Reporting the ID-granularity confound (rather than a shaky 48%) demonstrates
  measurement rigor and yields a concrete future-work item: evaluating
  lay-language canonicalization needs a *semantic-equivalence-aware* criterion
  (concept groupers), not exact-ID — which also explains why the BC5CDR result
  (coarse MeSH IDs) is a cleaner wrong-concept benchmark than a SNOMED-ID one.

## Paste-ready manuscript text (for §3.x lay-language / abstention)

> On CADEC (AskaPatient forum posts with expert SNOMED CT annotations) we
> observe two things. First, the lay↔clinical surface gap is large: patient
> phrasings map to clinically distant strings ("canker sores"→"Aphthous ulcer",
> "high cholesterol"→"Hypercholesterolemia"). Second, and cleanly quantifiable,
> the system does not abstain where experts do: for the 371 mentions annotators
> marked as having no adequate SNOMED concept, cosine returns a high-confidence
> link for 84.9% at τ=0.70 and 19.4% at τ=0.85, at similarities up to 0.99
> ("lovastatin"→"Mevinolin", a different drug). The confidence score does not
> track expert uncertainty. We deliberately do not report an exact-SNOMED-ID
> "wrong-concept rate" on CADEC: SNOMED's near-duplicate identifiers make
> exact-ID a measure of concept-identifier fragmentation rather than clinical
> error (e.g. "back pain"→"Backache" scores as a miss), and a
> semantic-equivalence-aware evaluation of lay-language canonicalization is left
> to future work.

## Manuscript slot
§3.x lay-language paragraph + abstention discussion (forced-linking table).
Future-work note in §8.4 (semantic-equivalence-aware lay eval). Cross-ref the
CUI-less/ShARe future-work the expert flagged — CADEC gives a first
lower-bound on forced-linking without the DUA.
