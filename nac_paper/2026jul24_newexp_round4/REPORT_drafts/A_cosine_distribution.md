# Experiment A — Cosine distribution of correct vs wrong rewrites

**Status:** ✅ done (0 API, local)
**Figure:** `figures/figA_cosine_distribution.{pdf,png}`
**Data:** `results/A_cosine_distribution.json`

## What it shows

Two-panel overlay of cosine similarity for **correct** vs **wrong** rewrites,
across the three adjudicated corpora.

| Corpus | n correct | n wrong | mean cos (correct) | mean cos (wrong) | overlap coef. |
|---|---|---|---|---|---|
| BC5CDR (top-1) | 910 | 1408 | 0.919 | 0.694 | **0.27** |
| in-domain (hackathon+ACI, τ≥0.85) | 113 | 38 | 0.920 | 0.877 | **0.38** |

Correct/wrong labels:
- BC5CDR: `is_correct` = best-KB MeSH matches gold MeSH.
- Hackathon: human W/P/D/H/S → correct={S,H} (93), wrong={W,P,D} (27).
- ACI-Bench: 3-LLM majority → correct=D (20), wrong=A+B (11).

## The killer number: no threshold separates the classes

Best single threshold (maximizing balanced accuracy):
- **BC5CDR:** τ*=0.811 → balanced acc 0.865, but still **147 wrong accepted**
  (10.4% of wrong) *and* **151 correct rejected** (16.6% of correct).
- **In-domain band:** τ*=0.891 → balanced acc 0.793; to catch 32/38 wrong you
  must **reject 29/113 correct** rewrites. In the τ≥0.85 region the classes are
  essentially inseparable (overlap 0.38; wrong mean 0.877 vs correct 0.920).

Panel (b) is the visual punchline: the wrong-rewrite mass piles up at
cos 0.86–0.89 — *inside* the band a practitioner would trust — directly under
the correct mass. Even pushing τ to 0.95 leaves wrong rewrites above the line.

## Paste-ready manuscript text (for §3.4 / new figure)

> Figure A overlays the cosine similarity of correct and wrong rewrites. On
> BC5CDR the wrong-rewrite distribution has a heavy tail that crosses into the
> high-confidence region: the single threshold that best separates the two
> classes (τ*=0.81) still admits 10.4% of wrong rewrites while discarding 16.6%
> of correct ones. The effect is starker in-domain (panel b): among rewrites
> already accepted at τ≥0.85, the correct and wrong cosine distributions overlap
> with coefficient 0.38 (means 0.92 vs 0.88), and no threshold up to 0.95
> cleanly separates them. High cosine similarity is therefore not a usable proxy
> for correctness — which is why a confidence cutoff alone cannot make dense
> canonicalization safe, and motivates a categorically different check (NAC).

## Manuscript slot
§3.4 (threshold/abstention discussion) — replace or supplement the 0.70/0.85/0.95
table with this figure. Candidate new figure number in body.
