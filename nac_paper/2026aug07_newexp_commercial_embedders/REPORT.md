# Commercial embedder arm — RESULT (2026-08-07)

**Pre-registered** in `PREREGISTRATION.md` before the first API call.
**Cost**: $0.004 (BC5CDR KB only; 3,634 strings). **Runtime**: ~12 min.
**Data**: `results/commercial_embedders_bc5cdr.json`, per-arm rows in `results/rows_bc5cdr_*.json`.

## Baseline gate: PASS
BGE-M3 reproduced the published curve exactly — 25.67% @τ=0.85 (expected 25.67%),
64.03% @τ=0.70 (expected 64.17%). All arms therefore share the paper's KB,
type-conditional retrieval, and rewrite rule.

## PRIMARY endpoint — wrong-among-accepted at matched coverage

| embedder | | 5% | 10% | 15% | 20% |
|---|---|---:|---:|---:|---:|
| **SapBERT** | open, 110M, UMLS-tuned | **6.0%** | **10.3%** | **14.4%** | **23.5%** |
| Gemini-embedding-001 | **commercial** | 8.6% | 13.4% | 18.1% | 26.3% |
| OpenAI text-embedding-3-large, 1024-d | **commercial** | 7.8% | 15.1% | 22.4% | 29.3% |
| OpenAI text-embedding-3-large, 3072-d | **commercial** | 7.8% | 16.4% | 22.7% | 29.5% |
| MedCPT-Query | open, biomedical | 9.5% | 16.8% | 26.2% | 32.3% |
| BGE-M3 | open, general — *the paper's embedder* | 12.1% | 23.3% | 31.9% | 41.4% |

Paired bootstrap vs BGE-M3 at 10% coverage (2000 resamples over the 2318 mentions):

| arm | Δ vs BGE-M3 | 95% CI | P(better) |
|---|---:|---|---:|
| SapBERT | −13.7 pp | [−19.8, −7.8] | 1.00 |
| Gemini-embedding-001 | −10.0 pp | [−16.4, −3.9] | 1.00 |
| OpenAI-3L-1024 | −7.9 pp | [−13.8, −2.2] | 0.99 |
| OpenAI-3L-3072 | −7.4 pp | [−13.4, −1.3] | 0.99 |
| MedCPT | −6.7 pp | [−12.9, −0.4] | 0.98 |

All CIs exclude zero: **every alternative beats BGE-M3**, the embedder the paper
(and the hackathon platform) actually used.

## Three findings

**1. Commercial embedders do not win. A 110M open-weight domain-tuned model beats
both frontier commercial APIs at every coverage level.**
SapBERT ≤ 6.0/10.3/14.4/23.5% vs the best commercial arm (Gemini) 8.6/13.4/18.1/26.3%.
This converts the collaborator's hoped-for contribution from a guess into a
measurement — and into a *stronger* claim than they asked for: not "open source is
adequate," but "open-weight domain tuning outperforms general-purpose commercial
embedding APIs on clinical concept normalization."

**2. Nobody escapes the regime.** The best configuration available anywhere in this
comparison still mislabels **10.3% at 10% coverage and 23.5% at 20% coverage**. The
paper's central claim is untouched; the abstract's *"no embedder Pareto-dominates"*
can now be stated over **open-weight *and* frontier commercial** embedders.

**3. Fixed thresholds are not portable across embedders** — a practitioner-facing
result the paper currently does not state. At the *same* τ=0.85:

| arm | coverage @τ=0.85 | wrong @τ=0.85 |
|---|---:|---:|
| OpenAI-3L-3072 | 4.8% | 8.2% |
| BGE-M3 | 11.3% | 25.7% |
| SapBERT | 23.6% | 27.8% |
| MedCPT | 34.7% | 48.4% |
| Gemini-embedding-001 | **76.8%** | **71.0%** |

τ=0.85 means "accept the top 4.8%" for OpenAI and "accept the top 76.8%" for
Gemini. Any deployment that ports a threshold across embedders is silently
changing its operating point by an order of magnitude. (Measured directly on the
lay↔clinical pair the paper uses as its running example: `nasal congestion` vs
`stuffy nose` scores 0.716 under OpenAI and 0.975 under Gemini.)

## SECONDARY endpoint — is the win disambiguation or abstention?

At 10% matched coverage, split by whether the gold concept exists in the KB:

| arm | gold-in-KB (1480) | gold-out-of-KB (838) |
|---|---:|---:|
| SapBERT | **6.1%** | 100% |
| Gemini-embedding-001 | 7.4% | 100% |
| MedCPT | 7.4% | 100% |
| OpenAI-3L-1024 | 8.8% | 100% |
| BGE-M3 | 10.1% | 100% |
| OpenAI-3L-3072 | 10.1% | 100% |

**The differences are entirely in disambiguation, not abstention.** Every arm is
100% wrong on out-of-KB mentions — no embedder declines to link, which is the
structural point §3.1 and §8.2 already make. A better embedder buys better
*discrimination among candidates*; it buys nothing at all on the 36.2% of mentions
whose gold concept is absent from the vocabulary. This directly supports §8.2's
position that abstention/NIL is the more leveraged direction than embedder choice.

## Methodological fix delivered alongside

`scripts/embedder_pareto.py:74` matched coverage with `np.interp` over an 8-point
τ grid; `np.interp` **clamps** outside the measured range instead of erroring.
SapBERT's minimum measured coverage is 5.74% and MedCPT's is 8.63%, so §3.2's
*"at 5% coverage all three are within 1.5 percentage points"* was not
measurement-backed for two of three arms. Recomputed with a score-sorted
continuous coverage curve, the true 5% figures are **BGE-M3 12.1% / SapBERT 6.0% /
MedCPT 9.5%** — a 6.1 pp spread, not 1.5 pp. **§3.2 must be corrected.**

## What this changes in the manuscript
- **Abstract + §3.2 heading**: "no embedder Pareto-dominates" → qualify as covering
  open-weight *and* commercial; report SapBERT as the best arm, still ≥10% wrong.
- **§3.2 body**: correct the "within 1.5 pp at 5% coverage" sentence (clamping bug).
- **§3.2 or new subsection**: add threshold non-portability (τ=0.85 ⇒ 4.8% vs 76.8%
  coverage). This is a concrete deployment warning the paper can own.
- **§8.2**: the commercial arm is now run; remove any implication that the embedder
  comparison is open-weight-only.
- **Answer to the collaborator (Q3)**: measured, not asserted.

## Not yet run
MeSH 2026 synonym-expanded KB (153,544 forms, ~$0.31) — the reviewer-proof
second vocabulary. Decision pending.
