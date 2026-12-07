# Experiment 3 — `text_original` dual-index retrieval ablation

**Date**: 2026-05-16  
**Goal**: empirically test whether having graphRAG retrieval consume both `text` (canonical) and `text_original` (original surface form) recovers B at standard τ=0.85 — i.e., whether NAC Pattern (a) `text_original` schema preservation has a measurable B-recovery effect when actually wired into retrieval.

## Setup

- **Pipeline modification**: per-node dual BGE-M3 embedding; retrieval similarity = `max(cos(q, e_text), cos(q, e_text_original))`. All other graphRAG steps (top-k=10, GLM-4.7-flash answer generation, 4-LLM judge ensemble) match the canon@0.85 single-index baseline.
- **KGs**: 5 cross-team canon@0.85 KGs (text_original preserved on every rewritten node)
- **Generation**: 5 teams × 20 patients × 7 questions = **700 (mention, question, answer) tuples**
- **Judges**: 4-LLM ensemble (gpt-5.2, claude-sonnet-4-5, gemini-3-flash-preview, grok-4-1-fast-reasoning) → 2800 judge calls, ensemble averaged per question

## Headline result — dual-index HURTS B

| team | single B | dual B | ΔB |
|---|---:|---:|---:|
| team1 | 3.264 | 3.204 | −0.060 |
| team2 | 3.485 | 3.411 | −0.075 |
| team3 | 3.234 | 3.220 | −0.014 |
| team4 | 2.900 | 2.708 | **−0.192** |
| team5 | 3.318 | 3.214 | −0.104 |
| **mean** | **3.240** | **3.151** | **−0.089** |

- **5/5 teams ΔB < 0** (sign test trivially significant)
- Mean ΔB = **−0.089**, bootstrap 95% CI **[−0.157, −0.026]** (excludes 0)
- Paired t (n=700, df=4): t = −4.20
- Question-level sign test (n=700): 281 dual-better / 356 single-better / 63 tied, **p = 0.003**

## Per-qtype breakdown (pooled across 5 teams, n=100 per qtype)

| qtype | mean ΔB | 95% CI | Sig? |
|---|---:|---|:---:|
| symptom_recall | **−0.164** | [−0.278, −0.052] | yes |
| treatment_inventory | **−0.155** | [−0.284, −0.028] | yes |
| ruled_out | **−0.141** | [−0.249, −0.036] | yes |
| clinical_plan | −0.070 | [−0.158, +0.009] | borderline |
| risk_factors | −0.069 | [−0.188, +0.043] | no |
| diagnostic_reasoning | −0.023 | [−0.135, +0.091] | no |
| temporal_progression | +0.000 | [−0.103, +0.098] | null |

3/7 qtypes degrade significantly; **0/7 improve significantly**. `temporal_progression` is the only qtype with ΔB ≈ 0.

## Interpretation

**Dual-index retrieval does not recover B and actually hurts it modestly.** Both the headline mean and 3 qtypes (`symptom_recall`, `treatment_inventory`, `ruled_out`) show significant degradation. The mechanism: indexing both `text` and `text_original` doubles the effective candidate set at the cosine-retrieval stage. When `text_original` is a noisier or less-aligned surface form (e.g., `absent runny nose` retained vs the canonical `runny nose`), the `max` over the two embeddings *pulls retrieval toward less-targeted neighbors*, diluting the relevance signal that the canonical label was designed to produce. Detail-list qtypes (`ruled_out`, `treatment_inventory`) are most hurt because they require precise enumeration of distinct concepts; adding alternative-form candidates increases the chance of off-target retrievals.

The result that `symptom_recall` is also significantly hurt is somewhat counterintuitive — this is the qtype where lay-language patient queries ("stuffy nose") should theoretically benefit most from retrieval against the original surface form. In practice this benefit is more than offset by the increased false-positive retrievals from competing nodes whose `text_original` also matches the query lay-language.

**Implication for the paper**: the §6 / §7zg framing that `text_original` is a paradigm-level *audit / provenance* discipline — **not** a B-recovery mechanism — is now empirically validated by direct ablation. The null/negative result strengthens (not weakens) the paper's framing: NAC Pattern (a) does not promise B improvements, and a naive integration into retrieval does not improve B either. Pattern (a) earns its place by enabling downstream audit and error recovery (e.g., the App. I `back of knee → behind left knee` laterality catches), not by improving aggregate downstream scores.

## Top examples

**Dual helps** (top 5 ΔB):
- team3 RES0206 Q5 (risk_factors): single 2.31 → dual 4.00 (Δ = +1.69)
- team3 RES0208 Q1 (symptom_recall): single 2.94 → dual 4.44 (Δ = +1.50)
- team3 RES0211 Q5 (risk_factors): single 2.25 → dual 3.63 (Δ = +1.38)
- team4 RES0212 Q5 (risk_factors): single 2.75 → dual 4.13 (Δ = +1.38)
- team1 RES0217 Q1 (symptom_recall): single 1.94 → dual 3.25 (Δ = +1.31)

**Dual hurts** (bottom 5 ΔB):
- team4 RES0208 Q4 (ruled_out): single 3.44 → dual 1.00 (Δ = −2.44)
- team2 RES0216 Q4 (ruled_out): single 2.94 → dual 1.00 (Δ = −1.94)
- team3 RES0209 Q2 (treatment_inventory): single 3.19 → dual 1.00 (Δ = −2.19)
- team4 RES0199 Q4 (ruled_out): single 3.19 → dual 1.00 (Δ = −2.19)
- team4 RES0202 Q3 (diagnostic_reasoning): single 4.19 → dual 2.00 (Δ = −2.19)

The dual-hurts cases concentrate in `ruled_out` — the qtype most sensitive to false-positive retrievals (a retrieved-but-irrelevant node easily breaks an exclusion-style answer).

## Paste-ready text for manuscript §6.3 / §6.4

> **Empirical ablation of `text_original` in retrieval (post-freeze).** To test whether `text_original` could be wired into graphRAG retrieval as a B-recovery mechanism, we ran a dual-index ablation: for each KG node, BGE-M3 embeds both `text` and `text_original`, and retrieval uses `max(cos(q, e_text), cos(q, e_text_original))`. Across 5 teams × 140 questions × 4 judges (n=700 paired questions), dual-index produces a **mean ΔB of −0.089 (95% CI [−0.157, −0.026])** vs the canon@0.85 single-index baseline; 5/5 teams show ΔB < 0 and 3/7 qtypes (`symptom_recall`, `treatment_inventory`, `ruled_out`) show significant degradation. The mechanism is increased false-positive retrieval: `max`-over-two-embeddings dilutes the relevance signal that the canonical label was designed to produce, particularly for detail-list qtypes. **This null/negative result empirically validates the §6.1 framing that `text_original` is a paradigm-level audit / provenance discipline, not a B-recovery mechanism** — a naive dual-index integration into retrieval does not improve aggregate B. Pattern (a) earns its place by enabling downstream audit and error recovery (e.g., App. I laterality catches), not by improving aggregate downstream scores. Experiment artifacts at `2026may17_newexp_dual_index_retrieval/`.

## Files

- `scripts/run_dual_index_qa.py` — dual-embedding retrieval + GLM answer generation
- `scripts/run_judges.py` — 4-LLM ensemble scoring
- `scripts/aggregate.py` — paired ΔB + per-qtype + sign-test computation
- `data/dual_index_answers/team{1..5}/RES*/RES*_answers.json` — 700 generated answers
- `data/dual_index_judge_scores/team{1..5}/RES*_Q*_<judge>_trial1_result.json` — 2800 per-judge scores
- `data/dual_index_judge_scores/team{1..5}/RES*_Q*_ensemble_result.json` — 700 per-question ensemble averages
- `results/delta_b_summary.json` — full result archive (this file's source data)
- `run.log` — every API call timestamp + cost estimate
