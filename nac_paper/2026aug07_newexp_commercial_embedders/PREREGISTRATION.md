# Pre-registration — commercial embedder arm (written BEFORE seeing any result)

**Date**: 2026-08-07. **Written before the first API call.**

## Why this is pre-registered
The collaborator asked whether commercial models would do better. We are about to
spend $0.32 to find out. Running this and then not reporting an unfavourable
result would be worse than never running it — the question is already on record.
**We commit here, in advance, to reporting the outcome whatever it is.**

## Motivation
The paper's abstract and §3.2 claim *"no embedder Pareto-dominates."* Verified
2026-08-06: only three **open-weight** embedders were ever run (BGE-M3, SapBERT,
MedCPT). `scripts/bc5cdr_embedding_swap.py:110` has an `encode_openai` path that
returns `None` without `OPENAI_API_KEY` and the caller silently `continue`s, so
the commercial arm was skipped. **As written, the claim is an over-claim.**

## Hypothesis
H0 (what we expect): a frontier commercial embedder lands inside the existing
12–30% matched-coverage band, i.e. does not Pareto-dominate.

## Arms
| arm | model | note |
|---|---|---|
| baseline | BGE-M3 | must reproduce 25.7% @τ=0.85 / 64.2% @τ=0.70 **exactly** or the run is void |
| open | SapBERT (`cambridgeltl/SapBERT-from-PubMedBERT-fulltext`) | re-run for row dumps |
| open | MedCPT-Query (`ncbi/MedCPT-Query-Encoder`) | re-run for row dumps |
| **commercial** | **OpenAI `text-embedding-3-large`** (3072-d) | primary new arm |
| **commercial** | same, truncated to 1024-d + renormalized | dimension-matched to BGE-M3 |
| **commercial** | **Gemini `gemini-embedding-001`**, `task_type=SEMANTIC_SIMILARITY` | task_type fixed in advance; it changes results |

KBs: (1) BC5CDR-train, 1316 labels — identical to §3.1/§3.2. (2) MeSH 2026
synonym-expanded, 153,544 forms — the reviewer-proof setting.

## Endpoints, fixed in advance
- **PRIMARY**: wrong-among-accepted at **matched coverage {5, 10, 15, 20}%**,
  with paired-bootstrap 95% CI on each arm's difference vs BGE-M3.
  Coverage-matched because the arms' cosine scales differ materially — measured
  on `nasal congestion`/`stuffy nose`: OpenAI 0.716 vs Gemini 0.975. A fixed τ is
  not comparable across arms.
- **SECONDARY**: closed/open decomposition (gold-in-KB 1480 vs out-of-KB 838) at
  matched coverage — localizes any commercial win to *better disambiguation* vs
  *implicit abstention*.
- **REPORTED, NOT HEADLINE**: fixed τ=0.85 (continuity with §3.1) and the τ each
  arm needs to reach each coverage level.

**We will not promote a favourable fixed-τ number to the headline.** The existing
SapBERT/MedCPT reversal (worse at fixed τ, better at matched coverage) is proof
of how misleading fixed-τ rankings are.

## Methodological fix bundled in
`scripts/embedder_pareto.py:74` uses `np.interp` over an 8-point τ grid, which
**clamps** rather than errors outside the measured range. SapBERT's minimum
measured coverage is 5.74% and MedCPT's is 8.63%, so §3.2's *"at 5% coverage all
three are within 1.5 percentage points"* is not measurement-backed for two of
three arms (MedCPT's "5%" value is really its 8.63% value). This run replaces the
τ-grid interpolation with a **score-sorted continuous coverage curve**, which
fixes the existing defect regardless of what the commercial arms show.

## Decision rules, fixed in advance
| outcome at 10% matched coverage | action |
|---|---|
| commercial inside 12–30% band | Upgrade claim to "no embedder — open-weight **or frontier commercial** — Pareto-dominates." Strictly stronger paper. |
| commercial 5–12 pp better, still ≥10% wrong | Reframe §3.2 as "better embedders shift the Pareto curve but do not leave the silent-mismatch regime." Qualify the abstract. |
| commercial <10% wrong on **both** KBs | **Claims change.** Narrow §3's generalization from "the paradigm" to "the open-weight instantiation." Report it plainly. Check the closed/open split: if the gain is abstention-flavoured it *supports* §8.2's abstention argument; if it is gold-in-KB disambiguation, §3.2 needs a rewrite. |

## Standing frame (also fixed in advance)
The paper's claim is about **the residual error of no-abstention dense
normalization and its invisibility to aggregate metrics** — not about BGE-M3's
inferiority to any particular alternative. §3.1/§3.6/§3.7 describe pipelines that
were actually deployed; a commercial win does not retract any of those
measurements. §8.4 already argues that whichever method a deployment adopts
"will still produce non-zero error at deployment time," which is what makes
provenance (NAC Pattern (a)) invariant to the outcome here.
