# Experiment D1 — MeSH 2026 as the BC5CDR canonicalization target

**Status:** ✅ done (0 API, local GPU ~3 min)
**Data:** `results/D1_mesh_bc5cdr.json` (synonym-expanded),
`results/D1_mesh_bc5cdr_nameonly.json` (name-only)

## Setup
BC5CDR gold IDs *are* MeSH descriptor UIs, so MeSH 2026 is the native target
ontology — the strongest possible answer to "222 curator labels is a strawman."
Two KB variants, both type-conditional (Disease tree C/F03; Chemical tree D):
- **name-only:** 15,882 descriptors, 1 canonical name each (matches the paper's
  1-label-per-concept KB design → isolates *vocabulary size*).
- **synonym-expanded:** 153,544 entry-term surface forms (matches real
  deployment; the expert's "带同义词展开").

Embedder: BGE-M3 dense, verified bit-identical to the paper's llama_index path.
Closed-set = gold is a D-prefix descriptor (n=2096); open-set = gold is a
Supplementary Concept Record (C-prefix, n=222, not a descriptor → unhittable).

## Headline: wrong-concept rate among accepted rewrites (identical metric)

| τ | Paper train-KB (1 label) | MeSH name-only (31k) | MeSH synonym-expanded (154k forms) |
|---|---|---|---|
| 0.70 | **64.2%** | 49.8% (closed 45.6%) | **51.6%** (closed 44.0%) |
| 0.80 | 40.6% | 26.7% | 28.7% |
| 0.85 | **25.7%** | 16.1% (closed 10.8%) | **18.1%** (closed 11.3%) |
| 0.90 | 12.6% | 23.1% | 8.3% |

(Paper baseline recomputed under D1's exact sweep = 25.7% @0.85, 64.2% @0.70 —
reproduces the published 26% / 64% figures.)

## What it means (honest reading)

1. **The phenomenon is NOT a strawman artifact.** Swapping in MeSH — the real,
   large, native gold ontology, fully synonym-expanded — leaves the
   wrong-concept rate at **18% at the standard τ=0.85 operating point and 52% at
   τ=0.70.** Roughly 1-in-5 accepted rewrites still lands on the wrong concept
   even with the industry vocabulary that BC5CDR's own gold is drawn from.
2. **The real ontology is only *modestly* better than the toy KB, not a fix.**
   MeSH lowers wrong-rate vs the train-derived KB (cleaner canonical names, and
   many mentions exact-match an entry term so they aren't rewritten at all —
   note the lower rewrite_rate), but the reduction is within the same order of
   magnitude and the same steep threshold curve.
3. **Vocabulary size alone is not the driver.** Name-only vs synonym-expanded
   MeSH are close (16.1% vs 18.1% @0.85); expanding to 154k surface forms does
   not blow up the error rate here — because BC5CDR's literature language
   already matches MeSH surface forms.

## Reconciliation with App B.3 (MedMentions 25k → wrong-rate 49%→60%)

These are consistent, and together they are the real story: wrong-rate is driven
by the **surface gap between the mention language and the target vocabulary**,
not by vocabulary size. On BC5CDR (literature language, gold *is* MeSH) a bigger
real ontology *helps* modestly because exact matches abound. On the hackathon
lay-language transcripts (App B.3) a bigger vocabulary *hurts* (49%→60%) because
lay phrasings have no exact ontology match, so extra concepts only add
high-cosine distractors. The strawman charge is refuted from both directions:
give cosine canonicalization the real industry ontology and, at any threshold
that fires a non-trivial number of rewrites, it still mislabels a material
fraction — and it degrades further exactly when the input is lay speech (§3.x, G).

## Paste-ready manuscript text (for §3 vocabulary-robustness subsection)

> To test whether the wrong-concept rate is an artifact of a small curated KB,
> we re-ran the BC5CDR canonicalization against MeSH 2026 — the ontology
> BC5CDR's own gold IDs are drawn from — with full entry-term synonym expansion
> (153,544 surface forms across 15,882 Disease/Chemical descriptors). The
> wrong-concept rate among accepted rewrites remains 18.1% at τ=0.85 and 51.6%
> at τ=0.70 (closed-set 11.3% / 44.0%), versus 25.7% / 64.2% for the
> train-derived KB. A real, large, native ontology therefore reduces the error
> only modestly and does not remove it: at deployment thresholds roughly one in
> five accepted rewrites still selects the wrong concept. Consistent with this,
> the earlier MedMentions swap (§3.4(a) (MedMentions swap)) *raises* the in-domain error from 49%
> to 60% — a larger vocabulary helps only when the corpus language already
> matches the ontology's surface forms (BC5CDR literature text) and hurts when
> it does not (lay-language transcripts). The failure is a property of surface
> cosine matching against a large concept space, not of any one KB's size.

## Manuscript slot
§3 new subsection "Vocabulary robustness" (or extend §3.1 headline table to a
4-vocab comparison: 222 curator → train-KB → MeSH name-only → MeSH syn-expanded,
with the MedMentions App B.3 point cross-referenced). Feeds the D-comparison figure.
