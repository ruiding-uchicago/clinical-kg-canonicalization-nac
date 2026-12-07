# canon@0.85 on commercially-extracted KGs — RESULT (2026-08-07)

The on-thesis half of the commercial gut check. The KG-extraction comparison
(`REPORT_kg_extraction.md`) asked *"do commercial models build better KGs?"*
This asks the question the paper is actually about: **does the canonicalization
failure persist when a frontier commercial model does the extraction?**

Six KGs — 4 commercial + 2 open-weight controls, all built from the same 20
transcripts with the same naive 1-pass prompt — pushed through `code/nac.py` at
τ=0.85 against the same 222-label curator KB. Every resulting rewrite adjudicated
by a 4-LLM panel (gpt-5.2, claude-sonnet-4-5, gemini-3-flash-preview,
grok-4-1-fast-reasoning) using the §3.7 rubric; wrong = majority A ∪ B.

## Result

| extractor | | rewrites | wrong-rate | wrong (leave-one-out) | polarity catches | Fleiss κ |
|---|---|---:|---:|---:|---:|---:|
| gpt-5.2 | commercial | 39 | **30.8%** | 30.8% | 1 | 0.76 |
| claude-sonnet-4-5 | commercial | 32 | **31.2%** | 31.2% | 1 | 0.74 |
| gemini-3-flash | commercial | 33 | **27.3%** | 30.3% | 1 | 0.71 |
| grok-4-1 | commercial | 14 | **50.0%** | 42.9% | 1 | 0.73 |
| glm-4.7-flash | open | 25 | 32.0% | 32.0% | 2 | 0.65 |
| qwen3-14b | open | 30 | 40.0% | 40.0% | 1 | 0.82 |
| **pooled** | | **173** | **33.5%** | | **7** | |

- commercial range **27.3 – 50.0%**; open-weight range **32.0 – 40.0%** — fully overlapping
- pooled 33.5% sits between the paper's two existing measurements: hackathon §3.6 **22.5%** (n=120, human-adjudicated) and ACI-Bench §3.7 **35.5%** (n=31, LLM panel)
- *Leave-one-out* columns exclude the judge sharing a model family with the arm under test; the shift is ≤7 pp and never changes the conclusion

## The finding: identical errors, six different extractors

The same wrong rewrites recur across models that share nothing but the
canonicalization step:

| recurring wrong rewrite | models affected |
|---|---|
| `absent cough` → `absent nausea` | **6 / 6** |
| `absent pain` → `absent joint pain` | **6 / 6** |
| `absent night sweats` → `absent chills/night sweats` | 4 / 6 |
| `absent loss of smell` → `absent loss of taste/smell` | 3 / 6 |
| `absent bloating` → `absent vomiting` | 3 / 6 |

And NAC's polarity guard fires on the *same* case in every arm:

| polarity catch | models |
|---|---|
| `absent runny nose` → `runny nose` (cos 0.8559) | **6 / 6** |
| `absent sense of smell` → `loss of smell` (cos 0.8727) | 1 (glm) |

`absent cough → absent nausea` and `absent runny nose → runny nose` are the exact
failures already reported in §3.6 and §3.7. They reappear under GPT-5.2, Claude,
Gemini and Grok extraction because they are **properties of the embedding
geometry and the curator vocabulary, not of the model that produced the mention**.

## A better KG does not buy you out of it

Pairing each arm's KG quality (A-composite vs the curated gold graph) against its
canonicalization wrong-rate:

| extractor | KG quality (A) | canon wrong-rate |
|---|---:|---:|
| claude-sonnet-4-5 | **0.8116** | 31.2% |
| gpt-5.2 | 0.7475 | 30.8% |
| glm-4.7-flash | 0.6877 | 32.0% |
| gemini-3-flash | 0.6864 | 27.3% |
| qwen3-14b | 0.6625 | 40.0% |
| grok-4-1 | 0.6253 | 50.0% |

The four best-scoring arms span an A-range of 0.686 → 0.812 — an 18% improvement
in KG quality — and their wrong-rates are flat across it (27.3–32.0%). **The
highest-quality KG in the set still has 31.2% of its accepted rewrites
mis-linked.** Over all six arms the correlation is negative but not significant
at this n (Pearson r = −0.645, p = 0.166; Spearman ρ = −0.600, p = 0.208) and is
carried entirely by the two weakest arms, one of which (grok, 7/14) rests on too
few rewrites to interpret.

The operational reading: **improving the upstream extractor does not rescue the
downstream normalization step.** Whatever quality the KG arrives with,
canonicalization at the standard threshold corrupts roughly a third of the
rewrites it commits — which is why the paper's response is a guard and a
provenance discipline at the canonicalization step (§6), not a better extractor.

## Why this matters for the paper

This is the cleanest available evidence for §3's framing — *"the component at
issue is not a language model"*. The paper already shows the failure on
human-annotated gold mentions with no LLM in the loop (§3.1/§3.3: 25.7 / 36.4 /
35.6%). This closes the other side: with four frontier commercial LLMs doing the
extraction, the canonicalization wrong-rate is 27–50%, statistically
indistinguishable from the open-weight controls, and the *individual failures are
literally the same strings*.

It also extends §6.4. That section currently rests on two extractor conditions
(hackathon teams: 6 catches; ACI-Bench/GLM: 0) to argue NAC's catch count is
extractor-dependent. Six more conditions on a fixed corpus give 1–2 catches each,
which refines the claim: on a **fixed corpus** the catch count is stable across
extractors (1–2), and the hackathon-vs-ACI difference reported in §6.4 is driven
by the **corpus × extraction-prompt** interaction rather than by model identity
alone. Note GLM-4.7-flash yields 2 catches here versus 0 on ACI-Bench — same
model, different corpus and prompt.

## Reporting discipline

Descriptive. Per-arm n is 14–39 rewrites, so per-arm rates carry wide CIs
(Grok's 50% rests on 14 rewrites) and the ranking among arms is not interpretable.
The interpretable quantity is that **all six arms land in the same band**, and
that specific failures recur across all of them. No significance test is reported
on a 6-model sample.

## Artifacts
- `results/commercial_rewrite_adjudication.json` — per-arm summary
- `results/commercial_rewrite_rows.json` — all 173 rewrites with per-judge votes
- `canon/report_<model>.json` — NAC reports (rewrites + polarity catches)
- `canon/canon_<model>.json` — canonicalized graphs
- `scripts/adjudicate_commercial_rewrites.py`
