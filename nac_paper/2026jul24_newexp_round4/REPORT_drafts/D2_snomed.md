# Experiment D2 — SNOMED CT US as the BC5CDR canonicalization target

**Status:** ✅ done (0 API, local GPU ~6.5 min)
**Data:** `results/D2_snomed_bc5cdr.json`
**Figure:** `figures/figD_vocab_comparison.{pdf,png}` (combined with D1)

## Setup
SNOMED CT US Edition — the clinical terminology industry actually deploys — as
the canonicalization target. SNOMED is **not** BC5CDR's gold namespace, so this
is the true "use the real ontology" test. Built from the UMLS MRCONSO parquet
(6 shards): 223,603 Disease surface forms (127,373 concepts) + 103,088 Chemical
surface forms (48,734 concepts). Typing via SNOMED FSN semantic tags
(disorder/finding → Disease; substance/product → Chemical). Correctness via the
UMLS CUI bridge: a retrieved SNOMED concept is correct iff its CUI also carries
the gold MeSH descriptor (SAB=MSH atom). BGE-M3 dense, identical sweep metric.

## Headline: wrong-concept rate among accepted rewrites

| τ | train-KB | MeSH syn-exp | **SNOMED CT (raw / closed)** |
|---|---|---|---|
| 0.70 | 64.2% | 51.6% | **63.8% / 58.7%** |
| 0.80 | 40.6% | 28.7% | **56.8% / 52.8%** |
| 0.85 | 25.7% | 18.1% | **47.0% / 43.7%** |
| 0.90 | 12.6% | 8.3% | **31.7% / 30.1%** (n=167) |
| 0.95 | 9.1% | (n=4, noise) | **30.6% / 28.6%** (n=36) |

## What it means

**The strongest refutation of the strawman charge.** Given SNOMED CT — the
actual clinical standard, at industry scale (176k concepts) — cosine
canonicalization picks the wrong concept **47% of the time at the standard
τ=0.85 operating point, and still 31% at τ=0.95.** Unlike the noisy small-n
tails of the smaller KBs, SNOMED's high-threshold errors rest on real volume
(n=167 at 0.90, n=36 at 0.95), so "just raise the threshold" does not rescue it:
you cannot buy your way below ~30% wrong at any threshold that rewrites anything.

**Why SNOMED is worse than MeSH (18%) despite both being "real ontologies":**
SNOMED is far more fine-grained (176k vs 16k concepts) and cross-namespace to
the gold. Its dense high-cosine neighborhood is packed with near-duplicate
sibling concepts, and cosine routinely selects a plausible neighbor that is a
*different* UMLS concept than the gold. This is precisely the failure mode that
scales with ontology richness — exactly the ontology practitioners are told to
adopt.

## Honest caveats (in the manuscript)
- The CUI bridge can undercount correctness: if UMLS splits a
  SNOMED concept and the gold MeSH concept into sibling CUIs (granularity
  difference), a semantically-adjacent retrieval is scored wrong. We therefore
  also report the closed-set number (gold reachable in SNOMED): 43.7% at τ=0.85 —
  still far above the toy-KB baseline. The 47% is best read as "wrong or
  concept-identity-ambiguous," which for a downstream KG that keys on concept
  identity is the operationally relevant quantity.
- MeSH's τ=0.95 point (n=2–4) is noise; SNOMED's (n=36) is not.

## Unified vocabulary story (D1 + D2 + §3.4(a) (MedMentions swap))
Wrong-rate is governed by the **surface/identity gap between mention language
and the target concept space**, not by KB size per se:
- MeSH on BC5CDR (native namespace, literature language): 18% — the artificial
  best case, and still material.
- SNOMED on BC5CDR (real industry ontology, cross-namespace): 47% — worse.
- MedMentions on lay-language hackathon (§3.4(a) (MedMentions swap)): 49%→60% — worse.
Swapping the curator KB for the real industry ontology does **not** fix cosine
canonicalization; it usually makes it worse. This closes the "222 labels is a
strawman" line of attack from every direction.

## Paste-ready manuscript text (for §3 vocabulary-robustness subsection)

> We repeated the BC5CDR experiment against SNOMED CT US — the clinical
> terminology deployed in practice — at full scale (176k concepts, 327k surface
> forms), resolving correctness through the UMLS CUI bridge to the gold MeSH
> descriptors. The wrong-concept rate among accepted rewrites is 47.0% at
> τ=0.85 and does not fall below ~31% even at τ=0.95 (n=36 rewrites), versus
> 25.7% for the curator-scale KB. A richer, real ontology packs the
> high-cosine neighborhood with near-duplicate sibling concepts, so cosine
> selects a plausible but distinct concept more often, not less. Together with
> the MeSH result (§3.x) and the MedMentions swap (§3.4(a) (MedMentions swap)), this establishes
> that the wrong-concept rate is a property of surface-similarity matching
> against a large concept space, not an artifact of a small curated KB.

## Manuscript slot
§3 "Vocabulary robustness" subsection + Figure D (4-curve comparison). Cross-ref
from §3.1 headline and the §3.4(a) (MedMentions swap) MedMentions result.
