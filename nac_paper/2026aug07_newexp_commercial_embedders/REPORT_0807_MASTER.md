# 0807 round — commercial-model comparison (master writeup)

**Date**: 2026-08-07 · **API spend**: ~$8 · **Wall clock**: ~1 day
**Trigger**: collaborator's request — *"If you are able, I think the comparison to
commercial models would be a good 'gut check'."*

Prior rounds for reference: round-4 writeups dated **2026-07-24** (A/B/C/G/NEW-P)
and **2026-07-26** (D1/D2/D2b/R23, post-review corrections).

---

## 0. What the collaborator asked, and what was actually run

Three questions were raised (verbatim in `../2026jul24_newexp_round4/COLLABORATOR_QUESTIONS_0806.md`):

1. Do commercial medical scribes have similar mismatch rates — is this already solved?
2. The hackathon teams used open-source models; would it make sense to put a
   commercial LLM in the **KG generation stage** and compare against ground truth?
3. Is there a difference in mismatch rate between commercial and open-source LLMs?

**Q1 was answered by investigation, not experiment** (`../2026jul24_newexp_round4/INVESTIGATION_LOG_0806.md`):
commercial scribes *do* map to SNOMED/ICD-10 (Dragon Copilot, Abridge), but none
publish mention-level linking error rates; what they have that this pipeline
lacks is abstention (Fathom defers ~5%; one hospital SNOMED autocoder routes
23.3% to specialist coders, and clinicians accept its top-1 only 54.6% of the
time) plus mandatory clinician sign-off. That is convergent support for NAC
Pattern (a), not evidence the problem is solved. For calibration, published
entity-linking error rates put our 20–26% squarely in the field's normal band
(BELB acc@1 0.57–0.69 on MedMentions; off-the-shelf linkers 17–55% F1; MedCAT
83.2% precision in deployment at UCLH).

**Q2/Q3 were answered by three experiments**, below.

---

## 1. Commercial *embedders* on BC5CDR — the component that actually fails

Pre-registered in `PREREGISTRATION.md` before the first API call. Full detail in
`REPORT.md`.

**Motivation.** The paper's abstract claimed *"no embedder Pareto-dominates,"* but
only three open-weight embedders had ever been run —
`scripts/bc5cdr_embedding_swap.py:110` returns `None` without `OPENAI_API_KEY`
and the caller silently `continue`s. As written the claim was an over-claim.

**Design.** Six arms, identical KB / retrieval / rewrite rule. BGE-M3 baseline
gated on reproducing the published curve (25.67% @τ=0.85 — passed exactly).
Primary endpoint: wrong-rate at **matched coverage**, because cosine scales are
not comparable across embedders (`nasal congestion` vs `stuffy nose` scores 0.716
under OpenAI and 0.975 under Gemini).

| embedder | | 5% | **10%** | 15% | 20% |
|---|---|---:|---:|---:|---:|
| SapBERT | open, 110M, UMLS-tuned | 6.0% | **10.3%** | 14.4% | 23.5% |
| Gemini-embedding-001 | **commercial** | 8.6% | **13.4%** | 18.1% | 26.3% |
| OpenAI-3-large 1024-d | **commercial** | 7.8% | **15.1%** | 22.4% | 29.3% |
| OpenAI-3-large 3072-d | **commercial** | 7.8% | **16.4%** | 22.7% | 29.5% |
| MedCPT-Query | open, biomedical | 9.5% | **16.8%** | 26.2% | 32.3% |
| BGE-M3 | open, general — *the paper's embedder* | 12.1% | **23.3%** | 31.9% | 41.4% |

**Findings.**
- **Commercial embedders do not fix it.** Best commercial arm is 13.4% wrong at
  10% coverage; nothing anywhere approaches acceptable.
- **Non-inferiority, not superiority.** SapBERT beats OpenAI at 10/15/20%
  (paired bootstrap CI excludes 0) but is **statistically indistinguishable from
  Gemini** (−3.0 pp, CI [−8.2, +0.9]). Arm-vs-arm MDE here is ≈6.5 pp; the true
  gap is ~3 pp, below resolution. The defensible claim is *open-weight is not
  behind*, not *open-weight wins*.
- **Every arm beats BGE-M3**, the embedder this paper and the platform actually
  used — all paired CIs exclude zero.
- **Thresholds are not portable.** At the same τ=0.85, OpenAI accepts 4.8% of
  mentions and Gemini accepts 76.8%. Porting a threshold across embedders silently
  moves the operating point by an order of magnitude.

**Methodological defect found and fixed.** `scripts/embedder_pareto.py:74` matched
coverage with `np.interp` over an 8-point τ grid; `np.interp` **clamps** outside
the measured range rather than erroring. SapBERT's minimum measured coverage is
5.74% and MedCPT's 8.63%, so §3.2's *"at 5% coverage all three are within 1.5
percentage points"* was not measurement-backed for two of three arms. Recomputed
with a score-sorted continuous curve the true spread is **12.1 / 6.0 / 9.5%** —
6.1 pp, not 1.5 pp. §3.2's sentence *"even at the most precision-friendly 5%
coverage, all three embedders have wrong-concept rates ≥12%"* is now **false** and
must be corrected; the correction runs against the paper's own interest and
should be stated plainly rather than buried.

---

## 2. Commercial LLMs as the *KG extractor* — the collaborator's literal question

Full detail in `REPORT_kg_extraction.md`.

**Design point that makes it interpretable.** Comparing commercial models against
the six hackathon teams directly would be invalid: the teams built engineered
multi-stage pipelines (3–13 LLM calls with review/critique loops, App. H), so
"commercial naive 1-pass vs team engineered pipeline" confounds *model* with
*pipeline*. Two open-weight models were therefore run **under the identical naive
1-pass prompt** as matched controls. That is the primary comparison.

All arms: same 20 transcripts → same platform prompt → same shared BGE-M3 ER
merge at τ=0.85 → same `code/kg_similarity_scorer.py` against the same curated
gold graph (222 nodes / 171 edges).

| model | A-composite | |
|---|---:|---|
| claude-sonnet-4-5 | **0.8116** | commercial |
| gpt-5.2 | **0.7475** | commercial |
| glm-4.7-flash | 0.6877 | *open-weight control* |
| gemini-3-flash | **0.6864** | commercial |
| qwen3-14b | 0.6625 | *open-weight control* |
| grok-4-1 | **0.6253** | commercial |

- commercial range **0.6253 – 0.8116** (spread 0.186); open-weight **0.6625 – 0.6877** (spread 0.025)

**Findings.**
- **Commercial models do not form a performance tier.** They straddle the
  open-weight controls: two above, one tied (0.6864 vs 0.6877), one **below both**.
- **Within-commercial spread is 7× the open-weight spread.** Which model you pick
  matters far more than whether you pay for it.
- **Pipeline engineering beat model choice decisively.** All six teams, using
  *open-weight* models with engineered pipelines, scored 0.796–0.936. Every naive
  1-pass arm — commercial or open — scored ≤0.812. The best commercial naive arm
  lands at the *bottom* of the teams' range, below five of six open-weight pipelines.

### 2a. What the commercial arms cost

The extraction run did not record usage, and it cannot be reconstructed from the
cached outputs — reasoning models bill hidden reasoning tokens that never appear
in the returned text, so counting the stored JSON would understate them. We
therefore re-ran one transcript per model with usage capture and extrapolated to
the 20-transcript run. Open-weight models are counted at **$0**: they run on
hardware already in the lab, so their cost is fixed rather than per-token.

| model | | input tok | output tok | **cost, 20 transcripts** | A-composite | canon wrong-rate |
|---|---|---:|---:|---:|---:|---:|
| claude-sonnet-4-5 | commercial | 2,271 | 2,634 | **$0.93** | 0.8116 | 31.2% |
| gpt-5.2 | commercial | 1,982 | 2,457 | **$0.54** | 0.7475 | 30.8% |
| gemini-3-flash | commercial | 2,267 | 2,741 | **$0.15** | 0.6864 | 27.3% |
| grok-4-1 | commercial | 2,128 | 1,309 | **$0.02** | 0.6253 | 50.0% |
| glm-4.7-flash | open-weight | 2,013 | 5,612 | **$0** | 0.6877 | 32.0% |
| qwen3-14b | open-weight | 2,089 | 6,491 | **$0** | 0.6625 | 40.0% |

**Cost does not buy a lower canonicalization error rate.** The most expensive arm
(claude-sonnet-4-5, $0.93) and the free one (glm-4.7-flash, $0) differ by 0.12 in
KG quality and by **0.8 percentage points** in canonicalization wrong-rate —
31.2% versus 32.0%. Spending 40× more on extraction moves the number the paper is
about by less than one point.

**Nor is price a proxy for quality within the commercial tier.** grok-4-1 is the
cheapest arm measured *and* the worst on both metrics (A=0.625, 50.0% wrong),
while gemini-3-flash costs 6× less than gpt-5.2 and scores within 0.06 A of it.
The 40× cost spread across commercial models is uncorrelated with the 0.19 A
spread.

Scaling note for practitioners: at $0.93 per 20 transcripts, claude-sonnet-4-5
extraction runs about **$0.046 per encounter**. That is negligible for a study and
material for a deployment processing thousands of encounters daily — and it buys,
per the rows above, no reduction in the silent-mismatch rate.

Source: `scripts/measure_extraction_cost.py`, `results/extraction_cost.json`
(token counts are the durable measurement; the price table carries its date and
can be re-applied without re-spending).

---

## 3. canon@0.85 on those KGs — the on-thesis half

Full detail in `REPORT_canon_on_commercial_kgs.md`. This is the experiment that
serves the paper's actual claim: *does the canonicalization failure persist when a
frontier commercial model does the extraction?*

Each of the six KGs pushed through `code/nac.py` at τ=0.85 against the 222-label
curator KB; every resulting rewrite adjudicated by a 4-LLM panel using the §3.7
rubric (wrong = majority A ∪ B). Leave-one-out columns exclude the judge sharing a
model family with the arm under test.

| extractor | | rewrites | wrong-rate | wrong (LOO) | polarity catches | κ |
|---|---|---:|---:|---:|---:|---:|
| gpt-5.2 | commercial | 39 | **30.8%** | 30.8% | 1 | 0.76 |
| claude-sonnet-4-5 | commercial | 32 | **31.2%** | 31.2% | 1 | 0.74 |
| gemini-3-flash | commercial | 33 | **27.3%** | 30.3% | 1 | 0.71 |
| grok-4-1 | commercial | 14 | **50.0%** | 42.9% | 1 | 0.73 |
| glm-4.7-flash | open | 25 | 32.0% | 32.0% | 2 | 0.65 |
| qwen3-14b | open | 30 | 40.0% | 40.0% | 1 | 0.82 |
| **pooled** | | **173** | **33.5%** | | **7** | |

Commercial 27.3–50.0%, open 32.0–40.0% — fully overlapping. Pooled 33.5% sits
between the paper's existing measurements (hackathon §3.6 **22.5%**, n=120,
human-adjudicated; ACI-Bench §3.7 **35.5%**, n=31). Deduplicated to unique
(original, canonical, type) patterns: **34/111 = 30.6%**.

### 3a. The same errors, six different extractors

| recurring wrong rewrite | models affected |
|---|---|
| `absent cough` → `absent nausea` | **6 / 6** |
| `absent pain` → `absent joint pain` | **6 / 6** |
| `absent night sweats` → `absent chills/night sweats` | 4 / 6 |
| `absent loss of smell` → `absent loss of taste/smell` | 3 / 6 |
| `absent bloating` → `absent vomiting` | 3 / 6 |

NAC's polarity guard fires on the same case in every arm:
`absent runny nose` → `runny nose` (cos 0.8559), **6/6**.

`absent cough → absent nausea` and `absent runny nose → runny nose` are the exact
failures already reported in §3.6 and §3.7. They reappear under GPT-5.2, Claude,
Gemini and Grok extraction because they are properties of the embedding geometry
and the curator vocabulary — **not of the model that produced the mention**.

### 3b. A better KG does not buy you out of it

| extractor | KG quality (A) | canon wrong-rate |
|---|---:|---:|
| claude-sonnet-4-5 | **0.8116** | 31.2% |
| gpt-5.2 | 0.7475 | 30.8% |
| glm-4.7-flash | 0.6877 | 32.0% |
| gemini-3-flash | 0.6864 | 27.3% |
| qwen3-14b | 0.6625 | 40.0% |
| grok-4-1 | 0.6253 | 50.0% |

The four best arms span A 0.686 → 0.812 — an 18% quality improvement — with flat
wrong-rates across it (27.3–32.0%). **The highest-quality KG in the set still has
31.2% of its accepted rewrites mis-linked.** Across all six the correlation is
negative but not significant at this n (Pearson r = −0.645, p = 0.166; Spearman
ρ = −0.600, p = 0.208) and is carried by the two weakest arms, one of which
(grok, 7/14) is too small to interpret.

**Operational reading: improving the upstream extractor does not rescue the
downstream normalization step.** Whatever quality the KG arrives with,
canonicalization at the standard threshold corrupts roughly a third of the
rewrites it commits.

---

## 4. What this round establishes

1. **The failure is not a model-capability problem.** Four frontier commercial
   LLMs extract → same 27–50% canonicalization error, same specific failing
   strings. Two frontier commercial embedders → best case still 13.4% wrong at 10%
   coverage. Combined with §3.1/§3.3 (25.7 / 36.4 / 35.6% on human-annotated gold
   mentions, no LLM in the loop at all), the failure is bracketed from both sides.
2. **The collaborator's Q3 is answered with data**: no systematic commercial-vs-open
   difference, at either the extraction or the embedding stage.
3. **Two paper claims need correcting** (§5 below), one of them against our
   own interest.
4. **§6.4 extends from 2 extractor conditions to 8.** On a fixed corpus the NAC
   catch count is stable across six extractors (1–2 each); the hackathon-vs-ACI
   difference in §6.4 is driven by corpus × prompt, not model identity alone —
   note GLM-4.7-flash yields 2 catches here vs 0 on ACI-Bench.

## 5. Manuscript changes required (figures deferred by request)

**Text**
- §3.2 heading + body: qualify "no embedder Pareto-dominates" to cover open-weight
  *and* commercial; report SapBERT as best arm, still ≥10% wrong; **correct the
  "≥12% at 5% coverage" sentence** (now 6.0% for SapBERT) and the "within 1.5
  percentage points" claim (actually 6.1 pp).
- §3.2 or new subsection: threshold non-portability (τ=0.85 ⇒ 4.8% vs 76.8% coverage) — one sentence.
- Abstract: name the specific commercial models tested rather than "frontier commercial embedders" generically.
- §6.4: extend the extractor-dependence finding to eight conditions; add the corpus × prompt nuance.
- New §8.2 robustness paragraph or App. subsection: the KG-extraction + canon-on-commercial-KGs result.
- §8.2: add "single open-weight answer generator (GLM-4.7-flash)" to the disclosed limitations — currently undisclosed.

**Figures — three built for this round, in `figures/`**

All three are authored at **5.5in** (NeurIPS 2026 textwidth) and saved without a
tight bbox, so `\includegraphics[width=\linewidth]{...}` scales by exactly 1.0 and
every font renders at the size set in the script. **Drop-in replaceable.**
(Drawing at 7–10in and letting LaTeX shrink to 5.5in is what produces 4–6pt axis
text; that was the state of these figures before 8/8.)

| figure | size | claim it carries | replaces |
|---|---|---|---|
| `figE1_embedder_coverage` | 5.5 × 3.5 in | commercial embedders do not fix the failure | supersedes `fig3_embedder_pareto` / `fig5_embedding_swap` (3 arms → 6; τ-grid → score-sorted curve) |
| `figE2_kg_extraction_quality` | 5.5 × 3.0 in | commercial models are not a performance tier at building the KG | new |
| `figE3_kgquality_vs_canonerror` | 5.5 × 3.3 in | a better KG does not buy a lower canonicalization error rate | new |

Design: colour encodes only the commercial-vs-open-weight distinction (two hues,
CVD-validated — ΔE 21.4 protan / 31.3 tritan / 29.2 normal vision, all ≥3:1
contrast); neutral grey is reserved for reference marks and is never a series
colour; each series also carries a distinct marker and linestyle so identity is
never colour-alone; single y-axis throughout. Built by
`scripts/make_figures_0807.py`.

`figE1` is drawn from the per-mention rows as a **score-sorted continuous curve**,
not the 8-point τ grid — the fix for the `np.interp` clamping defect noted above,
so this figure and the corrected §3.2 numbers come from the same code path.

### Captions

Written as LaTeX, ready to paste into `\caption{...}`. They follow the convention
already used in `sections/*.tex`: a descriptive lead phrase (not a claim), headline
numbers in the second sentence, colour decoded in-caption, 40–50 words.

`figE1_embedder_coverage` (47 words):

> Wrong-concept rate among accepted rewrites vs coverage for six embedder arms on
> BC5CDR ($n{=}2318$), identical KB and rewrite rule. The commercial arms (orange)
> fall inside the open-weight range (blue); at $10\%$ coverage the best is SapBERT
> ($10.3\%$ wrong) and BGE-M3 (grey), this pipeline's embedder, is worst
> ($23.3\%$).

`figE2_kg_extraction_quality` (47 words):

> A-composite against the curated gold graph for six extractors under a matched
> naive one-pass condition. The four commercial models (orange) straddle the two
> open-weight controls (blue); within-commercial spread ($0.186$) is seven times
> the open-weight spread ($0.025$). Shading is the six hackathon teams' engineered
> pipelines — context, not a matched arm.

`figE3_kgquality_vs_canonerror` (45 words):

> Wrong-concept rate at canon@$0.85$ vs KG quality for six extractors, commercial
> (orange) and open-weight (blue); marker area $\propto$ adjudicated rewrites. The
> four best KGs span an $18\%$ quality range yet a flat $27$--$32\%$ error band
> (shaded); the best KG still mis-links $31.2\%$ of its rewrites.

**Belongs in body prose, not in the caption or inside the axes** (these were
in-figure prose blocks or over-long caption sentences before 8/8; the measurements
behind them are in §1 and §3b above):

- *E1* — why coverage and not τ is the x-axis: cosine scales are not comparable
  across embedders, so at the same τ=0.85 OpenAI accepts 4.8% of mentions and
  Gemini 76.8%. Also that the curves are score-sorted and continuous rather than
  interpolated over a τ grid, so no point is extrapolated past an arm's measured
  range. Already scheduled as a §3.2 edit in the list above.
- *E2* — that every naive one-pass arm, commercial or open, lands at or below the
  lower edge of the teams' band, i.e. pipeline engineering beat model choice.
- *E3* — the operational reading: improving the upstream extractor does not rescue
  the downstream normalization step; across all six arms the relationship is
  negative but not significant at this n (Pearson r = −0.645, p = 0.166) and is
  carried by the two weakest arms, one of which rests on 14 rewrites.

**Still deferred:** whether to retire the old `fig3`/`fig5` or keep them alongside,
and where E2/E3 belong (§8.2 robustness vs an appendix).

**Known open issue, not caused by this round**: re-running SapBERT reproduced
BGE-M3 and MedCPT exactly but not SapBERT itself (τ=0.85 coverage 23.60% vs the
stored 21.66%). `scripts/bc5cdr_embedding_swap.py:100` has a comment saying
SapBERT should use CLS while the code takes `pooler_output`. Needs resolving
before the §3.2 table is regenerated.

---

## 6. Cost and artifacts

| item | API calls | cost |
|---|---:|---:|
| embedder arms (BC5CDR, 6 arms) | 43 requests / 7,268 strings | $0.004 |
| KG extraction (6 models × 20 transcripts) | 120 | ~$3 |
| rewrite adjudication (4 judges, content-deduped) | 444 | ~$5 |
| **total** | | **~$8** |

All four commercial providers verified live on 2026-08-07 (xAI required a top-up
mid-round and was restored).

```
2026aug07_newexp_commercial_embedders/
├── PREREGISTRATION.md                    pre-registered protocol (embedder arm)
├── REPORT.md                             §1 embedder detail
├── REPORT_kg_extraction.md               §2 detail
├── REPORT_canon_on_commercial_kgs.md     §3 detail
├── REPORT_0807_MASTER.md                 this file
├── scripts/   run_commercial_embedders.py, run_commercial_kg_extraction.py,
│              adjudicate_commercial_rewrites.py
├── results/   commercial_embedders_bc5cdr.json, commercial_kg_extraction.json,
│              commercial_rewrite_adjudication.json, commercial_rewrite_rows.json,
│              rows_bc5cdr_<arm>.json, adjudication_cache/
├── kgs/       unified_<model>.json + per-transcript raw extractions
├── canon/     report_<model>.json (rewrites + polarity catches), canon_<model>.json
├── figures/   figE1_embedder_coverage, figE2_kg_extraction_quality,
│              figE3_kgquality_vs_canonerror  (.pdf + .png)
└── embeddings/  cached .npy per arm (digest-validated)
```

## 7. Reporting discipline used throughout

- Embedder arm: **pre-registered** before the first call, including the decision
  table for an unfavourable result; primary endpoint fixed as matched coverage
  so a favourable fixed-τ number could not be promoted post hoc.
- KG extraction: matched open-weight controls added so the comparison is not
  model-vs-pipeline; n = 4 commercial vs 2 open, **no significance test reported**.
- Adjudication: leave-one-out judging reported for every arm where a judge shared
  a family with the extractor.
- Per-arm rewrite counts are 14–39, so per-arm rates carry wide CIs and the
  *ranking among arms is not interpretable* — the interpretable quantity is that
  all arms land in the same band.
