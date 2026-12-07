# Experiment D2b — SNOMED CT rescored (REPLACES D2's 47% headline)

**Status:** ✅ done (~$2 API for the 4-LLM adjudication, local GPU ~17 min)
**Data:** `results/D2b_snomed_rescore.json` · **Supersedes:** `D2_snomed_bc5cdr.json`

## Why this exists
D2 reported **47.0% wrong @τ=0.85** and the manuscript explained it as "a richer
ontology packs the high-cosine neighborhood with near-duplicate sibling
concepts." An independent review showed that explanation is not what the data
says. Diagnostics confirmed on our own UMLS extract:

- **89.1% of SNOMED CUIs carry no MeSH atom at all** → unscoreable under the
  bridge, counted wrong by construction.
- A uniform random sample of the "wrong" cases is ~2/3 orthographic or
  morphological variants of the *same* concept:
  `ischemic stroke → Ischaemic stroke`, `kidney lesions → Kidney lesion`,
  `artesunate → Product containing artesunate`, `LV hypertrophy → LVH - Left
  ventricular hypertrophy`.

So 47% measured **cross-namespace identifier disagreement**, not concept
selection error — and the caveat that was in the D2 report draft did not make it
into the manuscript, while the *same* concern was used to withhold the CADEC
exact-ID number. That double standard is now removed.

## Layered criteria (all on the identical retrieval run)

| τ | C1 strict bridge (original) | C2 scoreable only | C3 + normalized identity |
|---|---:|---:|---:|
| 0.70 | 63.7% (n=1044) | 45.5% (n=695) | **44.0%** |
| 0.80 | 56.6% (n=680) | 34.7% (n=452) | **32.7%** |
| 0.85 | **47.0%** (n=381) | 23.8% (n=265) | **21.9%** |
| 0.90 | 31.7% (n=167) | 10.2% (n=127) | **7.9%** |
| 0.95 | 30.6% (n=36) | 10.7% (n=28) | 3.6% (n=28) |

- **C2** drops the retrievals that cannot be scored at all (no MeSH atom).
- **C3** additionally counts a retrieval correct when its surface form
  normalizes to any UMLS surface form of the gold MeSH concept (British/American
  spelling, plurals, semantic-tag stripping, "Product containing X", word order).

## C4 — is C3 too forgiving? A 4-LLM panel says no.
All 58 cases still counted wrong at τ=0.85 under C3 were adjudicated by
gpt-5.2 + claude-sonnet-4-5 + gemini-3-flash + grok-4-1 ("same clinical concept,
treating spelling/plural/formulation variants as the same?").
**53/58 = 91.4% confirmed genuinely different concepts** (Wilson 95% [81.4, 96.3]).

→ **Adjudicated genuine wrong-concept rate at τ=0.85 ≈ 20.0%.**

## The corrected conclusion (weaker, and true)

The claim "SNOMED is worse at every threshold" was **false** on two counts: the
number was inflated by the criterion, and even the inflated curve had SNOMED
*better* than the train-KB at τ ≤ 0.70. The defensible finding:

> At the standard operating point, roughly **one accepted rewrite in five still
> selects the wrong concept** when the target vocabulary is a real industry
> ontology — MeSH 18.1%, SNOMED ≈20% (LLM-adjudicated), versus 25.7% for the
> curator-scale KB. Real ontologies help modestly; they do not solve the problem.

And the size hypothesis is dead: MeSH name-only (15.9k concepts) 16.1% vs MeSH
synonym-expanded (153.5k forms) 18.1% vs SNOMED (176k concepts) ≈20% — all in
the same band across a 10× range of ontology size.

## Does this still answer the "222 is a strawman" attack?
Yes, and more credibly than before. The attack says the error is an artifact of
a toy vocabulary. Two real ontologies at 16k–176k concepts, one of them the
native gold namespace and one the deployed clinical standard, both leave ~1-in-5
accepted rewrites wrong. The phenomenon is not a vocabulary artifact. What we can
no longer claim is that industry ontologies make it *worse*.

## Manuscript slot
§3.4(a′) rewritten; Figure D regenerated (SNOMED semantic curve solid, strict-ID
curve faded for transparency, hollow markers for n<30); App. K.1 updated.
