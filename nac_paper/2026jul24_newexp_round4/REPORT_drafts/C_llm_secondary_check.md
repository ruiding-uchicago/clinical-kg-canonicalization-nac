# Experiment C — 4-LLM secondary check on the 151 adjudicated rewrites

**Status:** ✅ done (API ~$3, 412 unique calls, 0 errors)
**Data:** `results/C_llm_secondary_check.json`

## Setup
Answers "why not just ask an LLM whether the two strings mean the same thing?"
For all 151 adjudicated in-domain rewrites (120 hackathon + 31 ACI-Bench), ask
each of 4 frontier LLMs (gpt-5.2, claude-sonnet-4-5, gemini-3-flash-preview,
grok-4-1-fast-reasoning) "do ORIGINAL and REWRITTEN denote the same clinical
concept AND polarity?" Score as a *wrong-rewrite detector* vs the existing gold
(hackathon {W,P,D}=wrong; ACI majority {A,B}=wrong; 38 wrong / 113 correct).
Verdict DIFFERENT = would block.

## Results

| judge | recall (catch wrong) | precision | F1 | false-block rate |
|---|---|---|---|---|
| gpt-5.2 | 1.000 | 0.559 | 0.717 | 0.266 |
| claude-sonnet-4-5 | 1.000 | 0.603 | 0.752 | 0.221 |
| gemini-3-flash | 1.000 | 0.585 | 0.738 | 0.239 |
| grok-4-1 | 1.000 | 0.633 | 0.775 | 0.195 |
| **ensemble (majority)** | **1.000** | 0.633 | 0.775 | **0.195** |
| ensemble (unanimous) | 1.000 | 0.691 | 0.817 | 0.150 |

- **Fleiss κ (4 LLMs) = 0.855** (strong agreement, consistent with the paper's main judge ensemble).
- Catch-by-subcategory (majority): W 19/19, P 5/5, D 3/3, A 6/6, B 5/5 — **all 38 wrong rewrites caught, including all 19 wrong-concept (W) cases NAC's lexical polarity check cannot detect.**
- Cost: ~$3 (412 content-deduped calls); every judge individually achieves recall 1.0.

## What it means

1. **An LLM secondary check works — on recall.** All four LLMs independently
   flag every wrong rewrite, crucially including the wrong-concept (W) flips that
   are NAC's known blind spot (`absent cough → absent nausea`,
   `left knee → behind left knee`). This is the missing complement to NAC's
   precision-1.0 but recall-limited lexical guard.
2. **It is not free: ~1-in-5 correct rewrites are over-blocked.** False-block
   rate is 15–27% per model, 19.5% for majority vote, 15.0% for unanimous. Plus
   one LLM call per rewrite. So it is a *gate with a cost*, not a drop-in fix.
3. **The recommendation upgrades to defense-in-depth.** NAC (cheap, 0-FP,
   catches polarity flips, no API) as the always-on filter; an optional LLM
   adjudicator as a higher-recall second stage that catches wrong-concept errors
   at the cost of ~20% over-block and a per-rewrite call. Deployments trade
   coverage for safety by choosing the unanimous (15% FBR) vs majority (20% FBR)
   rule.

## Note on data integrity
A first run keyed the cache by ACI `node_id`, which is not unique (distinct
rewrites share ids); this mislabeled ~9 ACI cases. Fixed by content-addressed
caching (hash of orig|canon|model); results above are the corrected run
(recall rose from 0.947 to 1.000 once the 2 mislabeled misses were resolved).

## Paste-ready manuscript text (for §6.6)

> A natural question is whether an LLM secondary check could catch the
> wrong-concept errors NAC's lexical guard cannot. We posed exactly that
> question — "do ORIGINAL and REWRITTEN denote the same clinical concept and
> polarity?" — to four frontier LLMs for all 151 adjudicated rewrites. As a
> wrong-rewrite detector against the existing gold, every model individually
> achieves 100% recall on the 38 wrong rewrites, including all 19 wrong-concept
> (W) flips that are NAC's blind spot (Fleiss κ=0.855). This is not free: the
> false-block rate on the 113 correct rewrites is 15–27% per model (19.5%
> majority vote, 15.0% unanimous), plus one call per rewrite. The LLM check is
> therefore a high-recall but over-blocking, per-rewrite-cost complement — not a
> replacement — for NAC's cheap, zero-false-positive lexical guard. We recommend
> defense-in-depth: NAC as the always-on filter, with an optional LLM
> adjudicator as a second stage where the wrong-concept rate (§3) justifies the
> over-block and API cost.

## Manuscript slot
New §6.6 "An LLM secondary check: complement, not replacement." Cross-ref §6.5
(W is not lexically detectable) and §8.4 (future work).
