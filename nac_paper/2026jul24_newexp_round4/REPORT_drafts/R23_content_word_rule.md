# Experiment R2-3 — is wrong-concept (W) drift lexically detectable?

**Status:** ✅ done (0 API, local). Added after independent review flagged that
§6.5 / §8.2 *assert* "W is not lexically detectable" without testing it.
**Data:** `results/R23_content_word_rule.json`

## The rule under test (expert's round-2 item 3)
- zero token overlap between mention and target → **allow** (that's a legitimate
  re-wording, e.g. "stuffy nose" → "nasal congestion")
- partial overlap **and** the target introduces a content word the source lacks
  → **block** (`absent pain → absent joint pain`, `left knee → behind left knee`)

Polarity tokens are excluded from the comparison (NAC's own check owns those),
so this measures concept drift alone. Evaluated on the 151 adjudicated rewrites;
we report unique-pattern (103 pairs / 19 unique wrong) as primary because the
corpus repeats (`headaches → headache` appears 9×).

## Result: the rule does not work at a usable operating point

| variant | recall on wrong | precision | F1 | false-block rate |
|---|---:|---:|---:|---:|
| V1 literal tokens | 0.737 | 0.264 | 0.389 | **0.464** |
| V2 + lemmatization | 0.737 | 0.292 | 0.418 | **0.405** |
| V3 + clinical-content-only | 0.526 | 0.227 | 0.318 | 0.405 |

Lemmatization helps (it stops `absent wheeze → absent wheezing` and
`salt water gargling → salt water gargle` from counting as added content), but
**it does not rescue the rule: 40% of correct rewrites are still blocked.**
Unique-pattern confusion for V2: tp=14, fp=34, fn=5, tn=50.

Representative false blocks (all clinically fine, all blocked):
`cholesterol → high cholesterol`, `laborious breathing → difficulty breathing`,
`reduced sense of taste → loss of taste`, `sick contact → sick contact exposure`.

Representative misses (wrong, not blocked — because the target adds nothing,
it *substitutes*): `absent cough → absent nausea`, `absent diarrhea → absent
nausea`, `absent nausea or vomiting → absent vomiting`.

## Per-category catch (duplicate-weighted)
V2: **W 13/19**, P 2/5, D 3/3, A 3/6, B 3/5.

## What this changes in the paper

The blanket assertion **"W is not lexically detectable" is too strong and must
be corrected.** The measured statement is:

> A purely lexical content-word rule detects **13 of 19** wrong-concept rewrites,
> but only by blocking **40%** of correct ones — a precision of 0.29 that is
> unusable as a deployment gate. Its failure mode is structural: the rule keys on
> the target *adding* material, so it systematically misses same-length concept
> *substitutions* (`absent cough → absent nausea`), which are the single largest
> wrong-rewrite pattern in both corpora (§3.7).

This is a strictly better claim than the untested negative: it is measured, it
explains *why* the lexical approach fails (substitution ≠ addition), and it
motivates the LLM gate (§6.6), which catches exactly the substitution cases at
100% recall.

## Manuscript slot
§6.5 (replace the "W is not lexically detectable" assertion), §8.2 (limitation
now evidenced), cross-ref §6.6. New App. K.7.
