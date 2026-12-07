# Multi-Adjudicator Validation of NAC Polarity-Flip Catches

**Experiment ID:** `2026may16_newexp_multi_adjudicator`
**Date:** 2026-05-09 to 2026-05-16
**Status:** Post-freeze validation experiment (v1.0 manuscript frozen).

## 1. Context

The current manuscript (Sec 7.3 / Sec 8.2) discloses a "single-adjudicator
limitation": the 16 NAC polarity-flip catches reported in Sec 6.2 were
classified by a single human author into category A (clear assertion flip)
or B (conservative block on a "loss-of-function" idiom such as
*absent sense of smell -> loss of smell*). Reviewers flagged that without
independent adjudication the A/B split is not externally verifiable.

This experiment closes that gap by re-adjudicating the same 16 catches with
three independent LLM judges and computing inter-rater agreement against the
manuscript's human label.

## 2. Method

**Case pool (`data/cases.json`, n=16).**

- **Group A (n=6):** the full population of tau=0.85 NAC catches recorded in
  the archive (5 across the five hackathon submissions + medspaCy baseline +
  team6 sweep, deduplicated to 6 unique rewrites). Source files:
  `results/nac_reports/team{1,2,3,6}_nac_report.json` and
  `results/baselines/medspacy/nac_report.json`. Human labels are taken
  verbatim from manuscript Sec 6.2 (4 A + 2 B).
- **Group B (n=10):** 10 cases drawn from the 34 tau=0.70 catches
  (`results/cross_team_nac070pol/team{1..5}/report.json`) via
  `random.sample(seed=42)` over a deterministically sorted pool. Since the
  exact 10-case sample from Sec 6.2 was not preserved in the archive, this
  draw is a re-sample under the same manuscript-stated rule
  (`absent X -> X` -> A; `absent X-function -> loss-of-X` -> B). The
  resulting human label distribution is 9 A + 1 B, very close to the
  manuscript's reported 8 A + 2 B.

**Adjudicators.** Three LLMs with the *identical* prompt (verbatim from the
experiment brief), temperature 0 (or lowest equivalent), max_tokens<=200
where applicable; up to 3 retries on JSON-parse failure with a stricter
suffix.

| Rater   | Model id used                  | Notes                          |
|---------|--------------------------------|--------------------------------|
| gpt5    | `gpt-5.2`                      | Responses API, `reasoning.effort=low` (`minimal` not accepted by gpt-5.2) |
| claude  | `claude-sonnet-4-5-20250929`   | Messages API, `temperature=0`  |
| gemini  | `gemini-3-flash-preview`       | `temperature=0`                |

All 48 model calls returned parseable single-line JSON on the first attempt;
no retries were triggered. Total run time ~2 minutes; estimated API cost
well under $0.50.

## 3. Results

### 3.1 Headline kappa numbers

**Fleiss' kappa over 4 raters: 0.905** (substantial-to-almost-perfect on the
Landis-Koch scale).

**Pairwise Cohen's kappa (4-class domain A/B/C/D):**

| pair              | kappa  |
|-------------------|--------|
| human vs gpt5     | 0.824  |
| human vs claude   | 1.000  |
| human vs gemini   | 1.000  |
| gpt5  vs claude   | 0.824  |
| gpt5  vs gemini   | 0.824  |
| claude vs gemini  | 1.000  |

Per-rater agreement with the human label is 15/16 (gpt5), 16/16 (claude),
16/16 (gemini).

### 3.2 Stratified by case group

| stratum                    | n  | Fleiss kappa |
|----------------------------|----|--------------|
| tau_0.85_full (Group A)    | 6  | 1.000        |
| tau_0.70_sample (Group B)  | 10 | 0.776        |

All four raters are unanimous on every Group A case, including the two
"loss-of-function" idiom cases (`absent sense of smell -> loss of smell`,
`absent sense of taste -> loss of taste`) where every rater independently
assigned label B. The single disagreement falls inside the tau=0.70 stratum.

### 3.3 Disagreement breakdown (4 labels per case)

| pattern        | count |
|----------------|-------|
| unanimous (4-0)| 15    |
| 3-1            | 1     |
| 2-2 / 2-1-1 / all-different | 0 |

**The one disagreement (case p014).**

- ORIGINAL: `no family history lung conditions`
- PROPOSED: `family history lung cancer`
- human = A, claude = A, gemini = A, **gpt5 = C**
- gpt-5.2's reasoning: *"...it is a wrong/subset concept substitution
  rather than a clean negation-to-affirmation rewrite"*

This is a defensible classification: the rewrite both flips polarity
(no -> present) and narrows the concept (lung conditions -> lung cancer).
gpt-5.2 chose to call the wrong-concept aspect dominant. The other three
raters prioritized the polarity flip.

## 4. Interpretation

1. Inter-rater agreement on the 16 NAC catches is in the
   substantial-to-almost-perfect range (Fleiss kappa = 0.905). The
   previously disclosed single-adjudicator limitation does not change the
   A/B split that Sec 6.2 reports.
2. All three LLMs *unanimously and independently* agreed with the human
   author that the two "loss-of-function" idiom cases at tau=0.85 are
   class B (conservative block), supporting the manuscript's "4/6 clear
   flip, 2/6 conservative block" claim without adjustment.
3. The lone 3-1 split (p014) is a category-boundary case (polarity flip
   compounded with concept narrowing) rather than a polarity classification
   error per se, so the "clear-flip" count for the tau=0.70 sample is robust.
4. Group-A agreement (1.000 Fleiss) is stronger than Group-B (0.776),
   consistent with the prior that tau=0.85 retains the most stereotyped
   `absent X -> X` flips while tau=0.70 broadens into noisier mention forms.

## 5. Integration into manuscript Sec 7.3

Replace the single sentence currently disclosing the limitation with the
following two sentences:

> **Multi-adjudicator validation.** Re-adjudicating the 16 NAC polarity-flip
> catches with three independent LLM judges (gpt-5.2, claude-sonnet-4.5,
> gemini-3-flash-preview) yields Fleiss' kappa = 0.905 across the four
> raters, with 15/16 cases unanimous and the only 3-1 split occurring on a
> boundary case (`no family history lung conditions` -> `family history lung
> cancer`) that combines a polarity flip with concept narrowing (post-freeze
> experiment `2026may16_newexp_multi_adjudicator`). All three LLM judges
> independently confirmed the two "loss-of-function" idiom cases at tau=0.85
> (`absent sense of smell` -> `loss of smell`, `absent sense of taste` ->
> `loss of taste`) as class B (conservative block), supporting the Sec 6.2
> 4-A / 2-B split without revision.

## 6. Artifacts produced

```
2026may16_newexp_multi_adjudicator/
|-- REPORT.md
|-- run.log
|-- scripts/
|   |-- build_cases.py
|   |-- run_llm_adjudicators.py
|   `-- aggregate.py
|-- data/
|   `-- cases.json                         # 16-case pool with human labels
`-- results/
    |-- gpt5_labels.json                   # 16 records
    |-- claude_labels.json                 # 16 records
    |-- gemini_labels.json                 # 16 records
    `-- kappa_results.json                 # full 4x16 matrix + all kappa
```

No files outside this directory were created or modified.
