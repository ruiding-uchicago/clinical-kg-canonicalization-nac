# Experiment B — Minimum Detectable Effect for the τ=0.85 null

**Status:** ✅ done (0 API, local)
**Data:** `results/B_mde.json`

## What it shows

The τ=0.85 cross-team paired test (canon@0.85 − orig) reports a null:
mean ΔB=+0.010, p=0.68, n=5 teams. We characterize what that null can and
cannot rule out.

| Quantity | Value |
|---|---|
| Observed mean ΔB | +0.010 (matches §7w) |
| Observed SD (n=5 teams) | 0.050 |
| Observed p-value | 0.683 (matches reported 0.68) |
| **MDE (α=0.05, 80% power, noncentral-t)** | **0.084 B-points** |
| MDE (closed-form approx) | 0.083 (agrees) |
| Observed null vs MDE | null is **9× smaller** than MDE |
| τ=0.70 harm magnitude (0.168) vs MDE | **2.0× the MDE** (would not have been missed) |

## The reframe

At n=5 with the observed team-level variance, the study is powered (80%) only
for true degradations of **≥0.084 B-points**. The observed +0.010 sits 9× below
that floor, so the null is **uninformative about effects in the (−0.08, +0.08)
band** — it neither establishes safety at that resolution nor should be read as
one. Crucially, a harm the *magnitude* of the τ=0.70 effect we **do** detect
(−0.168) is 2× the MDE, so the τ=0.85 test would not have missed a harm of that
size: the null genuinely means "if there is degradation at τ=0.85, it is smaller
than half the τ=0.70 harm," not "there is no degradation."

This turns the reviewer's reflex ("n=5 is under-powered") into the paper's own
point: at deployment-relevant sample sizes you cannot certify small canon
regressions by a downstream QA null — which is exactly why a *mechanism-level*
safety check (NAC's polarity guard) is the right instrument, not a
downstream-B significance test.

## Caveats (built into the JSON)
- MDE uses this test's own team-level SD (0.050). We deliberately do **not**
  reuse it to compute power for the NAC@0.70 recovery test, whose paired
  variance is much tighter (CI half-width 0.025) — that would understate its power.
- The question-level design (n=700) has a far smaller MDE (~0.005); we report
  the team-clustered n=5 MDE because that is the paper's primary (conservative)
  test and the one the reviewer would flag.

## Paste-ready manuscript text (for §5.1 / §8.2)

> The τ=0.85 cross-team comparison is a null (ΔB=+0.010, p=0.68), but a null at
> n=5 must be read against what it could detect. With the observed team-level
> variance, this test has 80% power only for true degradations ≥0.084 B-points
> (noncentral-t; closed-form 0.083). The observed effect is 9× below that floor,
> so the result does not certify safety at fine resolution — it bounds any
> τ=0.85 degradation to less than half the magnitude of the τ=0.70 harm we do
> detect (−0.168, itself 2× the MDE). This is why we treat NAC's polarity guard
> as a mechanism-level safety instrument rather than resting the safety claim on
> a downstream-QA significance test, which at deployment-relevant sample sizes
> cannot resolve small canonicalization regressions.

## Manuscript slot
§5.1 (interpreting the null) and/or §8.2 (limitations — power). Two-three sentences.
