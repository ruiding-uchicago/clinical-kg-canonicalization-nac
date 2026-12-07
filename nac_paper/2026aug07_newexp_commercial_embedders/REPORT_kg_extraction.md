# Commercial LLMs as the KG-extraction stage — RESULT (2026-08-07)

Answers the collaborator's Q2/Q3 directly: *"would it make sense to incorporate
one of the LLMs in the KG generation stage and compare the results? If the
commercial and open source models are comparable in terms of the comparison to
the ground truth..."*

- **"KG generation stage"** → building the KG from the 20 hackathon transcripts
- **"comparison to the ground truth"** → A-composite against the curated gold
  graph (222 nodes / 171 edges), scored with the same `code/kg_similarity_scorer.py`
  the six teams were scored with
- Same shared entity-resolution merge every team got (BGE-M3 cosine, τ=0.85)

## The design point that makes this interpretable

Running commercial models against the six teams' scores directly would have been
**invalid**: the teams built engineered multi-stage pipelines (3–13 LLM calls with
review/critique loops, App. H), so "commercial naive 1-pass vs team engineered
pipeline" confounds *model* with *pipeline*. We therefore added **two open-weight
models under the identical naive 1-pass condition** as matched controls. That
comparison — and not the comparison to the teams — is the primary result.

## PRIMARY: matched condition (identical prompt, merge, scorer)

| model | A-composite | |
|---|---:|---|
| **claude-sonnet-4-5** | **0.8116** | commercial |
| **gpt-5.2** | **0.7475** | commercial |
| glm-4.7-flash | 0.6877 | *open-weight control* |
| **gemini-3-flash** | **0.6864** | commercial |
| qwen3-14b | 0.6625 | *open-weight control* |
| **grok-4-1** | **0.6253** | commercial |

- commercial range **0.6253 – 0.8116** (spread 0.186)
- open-weight range **0.6625 – 0.6877** (spread 0.025)

## Three findings

**1. Commercial models do not systematically beat open-weight ones at building the KG.**
The four commercial models *straddle* the open-weight controls: two above
(Claude, GPT-5.2), one effectively tied (Gemini 0.6864 vs GLM 0.6877), and one
**below both** (Grok 0.6253). "Commercial" is not a performance tier here.

**2. Within-commercial variation dwarfs the commercial-vs-open gap.**
The spread across the four commercial models (0.186) is **7× larger** than the
spread across the two open models (0.025). Which specific model you pick matters
far more than whether you pay for it.

**3. Pipeline engineering beat model choice, decisively.**
All six teams — using **open-weight** models — scored 0.7961–0.9356 with
engineered multi-stage pipelines. Every naive 1-pass arm, commercial or open,
scored below 0.812. The best commercial naive arm (Claude, 0.8116) lands at the
*bottom* of the teams' range, below five of the six open-weight pipelines.

## Context only — not a matched comparison

| team (open-weight, engineered) | A |
|---|---:|
| team6 | 0.9356 |
| team2 | 0.8843 |
| team3 | 0.8729 |
| team1 | 0.8281 |
| team5 | 0.8160 |
| team4 | 0.7961 |

## Reporting discipline

**Descriptive only.** n = 4 commercial vs 2 open-weight models; we report where
the arms land relative to one another and do **not** run a significance test on a
6-model sample. The claim supported is *"commercial models do not form a distinct
performance tier for this task under matched conditions,"* not *"open models are
as good as commercial ones"* (which would need a model grid we did not run).

## How this connects to the paper's thesis

It reinforces §3's framing from a second direction. The paper argues the
silent-mismatch failure is a property of the **canonicalization step**, not of the
model doing extraction. Consistent with that: swapping in frontier commercial
extractors moves the KG-construction score around unsystematically and does not
approach what pipeline engineering achieves — while the canonicalization error
rate (§3.1) is measured on human-annotated gold mentions with no extractor in the
loop at all.

## Artifacts
- `results/commercial_kg_extraction.json` — all scores + full scorer detail
- `kgs/unified_<model>.json` — the six unified graphs
- `kgs/<model>/RES*.json` — per-transcript raw extractions (cached)
- `scripts/run_commercial_kg_extraction.py`
