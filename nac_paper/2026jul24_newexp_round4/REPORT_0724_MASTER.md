# 0724 round — external-data experiments (master writeup)

**Dates**: experiments and writeups **2026-07-24**; post-review corrections and
two added experiments **2026-07-26**.
**API spend**: ~$5 · **Trigger**: two rounds of written feedback from an outside
expert (`EXPERT_FEEDBACK_0723.md`) plus the `medical0724.zip` data drop, which
unlocked datasets previously gated behind DUA/UTS approval.

**Self-contained package.** Nothing here is integrated into the manuscript by
this document; §6 lists the edits that were applied on 7/26 and §7 lists what
remains open.

---

## 0. What the expert asked for, and what was run

| expert item | priority they assigned | ran? | as |
|---|---|---|---|
| R1-1 UMLS/SNOMED vocabulary swap | "必做" (must) | ✅ | **D1** (MeSH 2026) + **D2/D2b** (SNOMED CT US) |
| R1-2 CADEC lay-language corpus | "强烈建议" (strongly advised) | ✅ | **G / Gb** |
| R1-3 ShARe CUI-less | "写进 future work" | partial | §8.4 + CADEC CONCEPT_LESS attempted as a substitute (failed — §3) |
| R1-4 n2c2 assertion gold | "DUA, future work" | ✅ (data was in the drop) | **NEW-P**, plus **NEWP2** baseline |
| R2-1 cheap LLM secondary check | top pick | ✅ | **C** (4 LLMs) |
| R2-2 cosine distribution plot | top pick | ✅ | **A** |
| R2-3 "target gains a content word" rule | "值得花半天" | ✅ (added 7/26) | **R2-3** |
| R2-4 minimum detectable effect | "几乎不花时间" | ✅ | **B** |
| R2-5 margin Pareto curve to body | lowest | ❌ skipped | §3.4(c) already carries the numbers and the conclusion is negative |

---

## 1. The experiments

| # | question | headline |
|---|---|---|
| **A** | can any cosine threshold separate correct from wrong rewrites? | no — KDE overlap **0.43** on 1,785 BC5CDR rewrites, 0.49 in-domain |
| **B** | what could the τ=0.85 null have detected? | MDE **0.084** B-points; the observed +0.010 null is 9× below it |
| **C** | why not just ask an LLM? | 4-LLM panel catches **every** wrong rewrite (19/19 unique patterns) at a **15–21%** false-block cost |
| **D1** | does the native gold ontology fix it? | MeSH 2026, synonym-expanded to 154k forms → **18.1%** wrong @τ=0.85 |
| **D2b** | does the industry standard fix it? | SNOMED CT US → **≈20.0%** (LLM-adjudicated); the strict-identifier 47.0% was a bridge artefact |
| **G / Gb** | does it hold on real patient language? | lay↔clinical gap demonstrated; confidence separates mappable from unmappable spans by only **2.16×** |
| **NEW-P** | is the negation lexicon sound? | P=0.89 / R=0.77 / **F1=0.83** vs n2c2 gold at local scope; **1.1%** recall in NAC's deployed span scope |
| **NEWP2** | is "competitive with ConText" true? | medspaCy ConText **F1=0.844** vs NAC local-scope 0.839 — yes, measured |
| **R2-3** | is wrong-concept drift lexically detectable? | partly — **13/19** caught at a **40.5%** false-block rate; not deployable |

---

## 2. Post-review corrections (2026-07-26)

The 7/24 batch was audited by an independent clean-context reviewer, which found
five blocking problems. All were fixed; **the 7/24 versions of these numbers
should not be cited.**

| # | problem | resolution |
|---|---|---|
| B1 | **SNOMED 47.0% conflated bridge lossiness with concept error.** 89.1% of SNOMED CUIs carry no MeSH atom (unscoreable → counted wrong); ~2/3 of sampled errors were orthographic variants (`ischemic stroke → Ischaemic stroke`) | rescored in **D2b** via layered criteria + 4-LLM adjudication of all 58 residual cases (91.4% confirmed genuine, Wilson [81.4, 96.3]) → **≈20.0%**; the "richer ontology packs sibling concepts" mechanism claim dropped |
| B2 | **"SNOMED worse at every threshold" was false** — it is better at τ≤0.70 | corrected to "real ontologies reduce the rate modestly" |
| B3 | **CADEC forced-linking retracted** as an abstention measurement — CONCEPT_LESS marks annotation scope, not concept non-existence; high-confidence "force-links" are mostly correct retrievals. The `lovastatin → Mevinolin, a different drug` example was a **medical error** (same CUI, C0024027) | claim withdrawn, example deleted, **Gb** added to rescope |
| B4 | "confidence does not track expert uncertainty" contradicted by our own data | replaced with the measured **2.16×** discrimination ratio |
| B5 | "zero-false-positive lexical guard" contradicted §6.2's own 2/6 and 12/289 | reworded |

Plus: Figure A's panel (a) had pooled 533 exact-string self-matches (521 correct)
with genuine rewrites, and compared overlap coefficients computed at incomparable
bin widths — repopulated to genuine rewrites only with a bin-free KDE estimator;
experiment C re-reported on **unique patterns** (151 cases → 103 unique pairs,
38 wrong → 19 unique) with Wilson CIs and disclosure that 31/151 cases share
their gold source with 3 of the 4 judges; a nondeterministic `set` iteration made
the 4 GB SNOMED/CADEC embedding caches unregenerable (fixed with `sorted()` +
digest validation; G now reproduces to ±0.2 pp).

---

## 3. What did not work, stated plainly

**CADEC cannot yield a forced-linking rate.** Its SNOMED layer annotates clinical
findings, so `CONCEPT_LESS` marks spans outside that layer's scope rather than
concepts SNOMED lacks — 90 of 371 unique surfaces are Drug spans, and the
high-confidence links to the remaining finding-typed spans are overwhelmingly
correct retrievals of concepts SNOMED does have (`sex drive → Sex drive`,
`back of neck → Back of neck`). Measuring how often a linker fabricates a concept
where none exists needs gold NIL/CUI-less annotations (ShARe/CLEF, SemEval-2014
T7), which remain DUA-gated.

**The paper still has no lay-language wrong-concept rate.** CADEC's exact-ID
metric is confounded by SNOMED's near-duplicate identifiers (`back pain →
Backache` scores as a miss), and UMLS CUI equivalence does not merge them. This
is the single largest measurement gap and is disclosed in §8.2.

---

## 4. Figures

Both authored at **5.5in** (NeurIPS 2026 textwidth) and saved without a tight
bbox, so `\includegraphics[width=\linewidth]{...}` scales by exactly 1.0 and the
fonts render at the sizes set in the script. Drop-in replaceable.

### Figure A — `figures/figA_cosine_distribution.{pdf,png}` (5.5 × 2.7 in)

> **Figure A: cosine similarity does not separate correct from wrong rewrites.**
> Distribution of cosine similarity for correct (blue) versus wrong (orange)
> rewrites. **(a)** the 1,785 genuine rewrites on BC5CDR — that is, the retrievals
> where the chosen KB label differs from the mention, which is the same population
> the wrong-among-accepted rate is computed over; the 533 exact-string
> self-matches are excluded as they are trivially separable and are not rewrites.
> The distributions overlap with a bin-free KDE coefficient of 0.43, and the
> threshold that best separates them (τ*=0.74) still admits 400 of 1,396 wrong
> rewrites. **(b)** the in-domain adjudicated rewrites, deduplicated to 103 unique
> patterns; overlap rises to 0.49. Panel (b) is conditioned on τ≥0.85 by
> construction and should be read as "the residual signal above the operating
> threshold is exhausted", not as an independent claim. Dashed lines mark the
> τ=0.85 and τ=0.95 operating points.

### Figure D — `figures/figD_vocab_comparison.{pdf,png}` (5.5 × 3.5 in)

> **Figure D: real industry ontologies reduce the wrong-concept rate but do not
> remove it.** Wrong-concept rate among accepted rewrites versus the cosine
> acceptance threshold, on BC5CDR with BGE-M3 under an identical sweep rule; the
> recomputed curator/train-KB baseline reproduces the published curve at all eight
> thresholds. Swapping in MeSH 2026 — the ontology BC5CDR's own gold IDs are drawn
> from, expanded to 153,544 entry-term surface forms — leaves 18.1% wrong at
> τ=0.85, and SNOMED CT US leaves ≈20% under a semantic criterion validated by a
> 4-LLM panel at 91.4% precision, against 25.7% for the curator-scale KB. The
> faded dotted curve shows SNOMED scored by strict cross-namespace identifier
> match (47.0% at τ=0.85); we report it for transparency but not as a
> concept-selection error rate, because 89.1% of SNOMED CUIs carry no MeSH atom
> and are unscoreable under that criterion. Hollow markers denote points computed
> on fewer than 30 rewrites. Ontology size does not drive the rate: MeSH name-only
> (15.9k concepts), MeSH synonym-expanded (154k forms) and SNOMED (176k concepts)
> all land within a few points of one another.

---

## 5. Reporting discipline

- **Every number re-verified against its source JSON** after the corrections: 25/25 headline figures matched.
- Per-arm and per-corpus n's are small in places (C: 19 unique wrong patterns; D2b C4: 58 adjudicated cases); Wilson CIs are reported and no significance test is run on a 6-model or 6-team sample.
- Leave-one-out judging is reported wherever a judge shares a model family with the arm under test.
- Corrections that run **against** the paper's interest are stated in the body, not buried in a methods note — specifically that §3.2's "≥12% at 5% coverage" claim became false once the `np.interp` clamping defect was fixed.

---

## 6. Manuscript edits already applied (2026-07-26)

§1 abstract + contributions 1/3 · §3.4a′ (vocabulary robustness) · §3.4c (cosine
overlap) · §3.8 (CADEC) · §4.6 (MDE) · §6.2 (n2c2 + ConText baseline) · §6.5
(R2-3 replaces the untested "W is not lexically detectable" assertion) · §6.6
(LLM secondary check) · §8.2 (five round-specific limitations) · §8.4 (three next
steps) · App. K.1–K.7. `key_numbers.json` gained 8 `*_0724` sections;
`n_experiments` → 51. `RESULTS.md` and `PAPER_STATUS.md` carry the changelog.

## 7. Open

- The two figures above are **regenerated at 5.5in as of 2026-08-08** and have not
  yet replaced the copies sitting in `manuscript/figures_paper/` (which are the
  older, wider renders). Swap when convenient — the content is identical.
- Known, not caused by this round: re-running SapBERT reproduces BGE-M3 and MedCPT
  exactly but not SapBERT itself (τ=0.85 coverage 23.60% vs the stored 21.66%).
  `scripts/bc5cdr_embedding_swap.py:100` comments that SapBERT should use CLS
  while the code takes `pooler_output`. Resolve before regenerating the §3.2 table.

## 8. Artifacts

```
2026jul24_newexp_round4/
├── REPORT_0724_MASTER.md          this file
├── PLAN.md                        original plan + status
├── EXPERT_FEEDBACK_0723.md        the brief, verbatim, + what was/wasn't run
├── COLLABORATOR_QUESTIONS_0806.md later collaborator questions (0807 round)
├── INVESTIGATION_LOG_0806.md      scribe-literature investigation
├── REPORT_drafts/                 A, B, C, D1, D2, D2b, G, NEWP, R23  (9 writeups)
├── scripts/                       12 experiment + figure scripts
├── results/                       per-experiment JSON + adjudication caches
├── figures/                       figA, figD  (5.5in, drop-in)
└── data/                          desc2026.xml, CADEC, n2c2, embeddings/
```
