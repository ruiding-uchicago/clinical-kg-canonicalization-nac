"""Consolidate every numerical result + figure data into a single JSON
at `manuscript/key_numbers.json` for handoff to the .tex / collaborator.

Pulls from existing archives where possible; embeds hard-coded numbers
that are computed inline in the paper / scripts.
"""
import json
from pathlib import Path

ROOT = Path("/home/ruiding/Hackathon2026/nac_paper")
RES = ROOT / "results"
OUT = ROOT / "manuscript" / "key_numbers.json"


def load(p):
    p = Path(p)
    return json.load(open(p)) if p.exists() else None


def main():
    bc_boundary = load(RES / "bc5cdr/boundary_summary.json")
    bc_closed_open = load(RES / "bc5cdr/closed_open_split.json")
    bc_pareto = load(RES / "bc5cdr/embedder_pareto.json")
    bc_swap = load(RES / "bc5cdr/embedding_swap.json")
    bc_abstain = load(RES / "bc5cdr/abstention_baselines.json")
    qtype_ci = load(RES / "qtype_with_ci.json")
    qtype_b = load(RES / "b_by_qtype.json")
    causal = load(RES / "spotcheck/causal_trace/causal_trace_results.json")
    hack_audit = load(RES / "spotcheck/hackathon_rewrite_audit/hackathon_audit_results.json")
    taxonomy = load(RES / "spotcheck/taxonomy/taxonomy_results.json")
    agreement = load(RES / "spotcheck/agreement.json")

    summary = {
        "meta": {
            "paper": "1 in 34 Entity Links Are Silently Wrong: When Aggregate Metrics Hide Mention-Level Failures in Dense-Embedding Canonicalization",
            "venue_target": "NeurIPS 2026 ML4H Workshop",
            "last_updated": "2026-05-15",
            "n_experiments": 38,
            "n_reviewer_audits": 7,
        },

        "section_3_1_bc5cdr_headline": {
            "n_test_mentions": 2318,
            "kb_size": 1316,
            "embedder": "BGE-M3",
            "criterion": "MeSH ID match within in-type cosine search",
            "headline_threshold": 0.85,
            "by_threshold": {
                "0.70": {"rewrite_rate": 0.437, "rewrite_accuracy": 0.358, "wrong_among_accepted": 0.642},
                "0.85": {"rewrite_rate": 0.113, "rewrite_accuracy": 0.743, "wrong_among_accepted": 0.257},
                "0.95": {"rewrite_rate": 0.014, "rewrite_accuracy": 0.909, "wrong_among_accepted": 0.091},
            },
            "closed_open_split": {
                "n_gold_in_kb": 1480,
                "n_gold_out_of_kb": 838,
                "frac_gold_in_kb": 0.638,
                "frac_gold_out_of_kb": 0.362,
                "wrong_in_kb_at_0_85": 0.157,
                "wrong_in_kb_at_0_70": 0.467,
                "wrong_in_kb_at_0_95": 0.063,
                "population_false_rewrite_rate_at_0_85": 0.029,
                "population_false_rewrite_rate_at_0_70": 0.280,
                "population_false_rewrite_rate_at_0_95": 0.0013,
            },
            "interpretation": "headline 25.7% = (15.7% pure cosine disambiguation failure) + (10pp force-link on out-of-KB); population exposure 2.9% ~= 1 in 34 mentions",
        },

        "section_3_2_embedder_pareto": {
            "embedders": ["BGE-M3", "SapBERT", "MedCPT-Query"],
            "wrong_rate_at_matched_coverage": {
                "0.05": {"BGE-M3": 0.125, "SapBERT": 0.128, "MedCPT-Query": 0.140},
                "0.10": {"BGE-M3": 0.230, "SapBERT": 0.159, "MedCPT-Query": 0.162},
                "0.15": {"BGE-M3": 0.326, "SapBERT": 0.210, "MedCPT-Query": 0.242},
                "0.20": {"BGE-M3": 0.412, "SapBERT": 0.290, "MedCPT-Query": 0.320},
            },
            "headline": "No embedder Pareto-dominates within no-abstention paradigm; matched-coverage rankings flip with τ.",
        },

        "section_3_3_multi_corpus": {
            "BGE-M3_wrong_at_0_85_by_corpus": {
                "BC5CDR": 0.257,
                "NCBI-Disease": 0.364,
                "MedMentions_ST21pv": 0.356,
            },
            "n_test_mentions_by_corpus": {
                "BC5CDR": 2318,
                "NCBI-Disease": 466,
                "MedMentions_ST21pv": 1500,
            },
        },

        "section_3_4_abstention_baselines": {
            "threshold": 0.85,
            "strategies": [],
            "headline": "Simple abstention cuts population exposure ~40-70% (2.89% to 0.78-1.73%) but leaves wrong-among-accepted in 19.6-29.9% band — disambiguation failure does not vanish under simple post-filtering.",
        },

        "section_3_6_in_domain_hackathon_adjudication": {
            "n_rewrites": 120,
            "n_teams": 6,
            "threshold": 0.85,
            "distribution": {
                "S_correct_synonym": 85,
                "H_acceptable_hypernym": 8,
                "W_wrong_concept": 19,
                "P_polarity_flip": 5,
                "D_clinically_dangerous": 3,
                "U_unclear": 0,
            },
            "percentages": {
                "S": 0.708, "H": 0.067, "W": 0.158, "P": 0.042, "D": 0.025, "U": 0.0,
            },
            "wrong_among_accepted_W_P_D": 0.225,
            "bc5cdr_comparison": {
                "bc5cdr_headline_pct": 0.257,
                "in_domain_hackathon_pct": 0.225,
                "gap_pp": -3.2,
                "interpretation": "BC5CDR proxy validated; slightly conservative upper bound (in-domain is lower by 3.2pp)",
            },
            "per_team": {
                "team1": {"n": 15, "S": 7, "H": 3, "W": 3, "P": 2, "D": 0, "wrong_pct": 0.333},
                "team2": {"n": 25, "S": 16, "H": 2, "W": 6, "P": 1, "D": 0, "wrong_pct": 0.280},
                "team3": {"n": 25, "S": 17, "H": 1, "W": 4, "P": 2, "D": 1, "wrong_pct": 0.280},
                "team4": {"n": 25, "S": 21, "H": 1, "W": 2, "P": 0, "D": 1, "wrong_pct": 0.120},
                "team5": {"n": 19, "S": 18, "H": 0, "W": 1, "P": 0, "D": 0, "wrong_pct": 0.053},
                "team6": {"n": 11, "S": 6, "H": 1, "W": 3, "P": 0, "D": 1, "wrong_pct": 0.364},
            },
            "danger_subtype_all_laterality": [
                {"original": "back of knee", "canonical": "behind left knee", "cosine": 0.8517, "team": "team3"},
                {"original": "back of the knee", "canonical": "behind left knee", "cosine": 0.8593, "team": "team4"},
                {"original": "behind my knee", "canonical": "behind left knee", "cosine": 0.9412, "team": "team6"},
            ],
            "polarity_subtype": [
                {"original": "absent runny nose", "canonical": "runny nose", "cosine": 0.8559, "n_instances": 3},
                {"original": "cat allergy", "canonical": "possible cat allergy", "cosine": 0.8783, "n_instances": 2},
            ],
        },

        "section_4_2_cross_team_canon_0_70": {
            "n_teams": 5,
            "df": 4,
            "per_team_delta_b": {
                "team1": -0.078,
                "team2": -0.201,
                "team3": -0.142,
                "team4": -0.303,
                "team5": -0.115,
            },
            "mean_delta_b": -0.168,
            "bootstrap_95_CI": [-0.242, -0.105],
            "paired_t_p": 0.013,
            "sign_test_one_sided_p": 0.031,
            "sign_test_two_sided_p": 0.0625,
            "direction": "5/5 paired drops",
        },

        "section_4_3_cross_team_canon_0_85": {
            "per_team_delta_b": {
                "team1": -0.037,
                "team2": -0.012,
                "team3": -0.017,
                "team4": 0.090,
                "team5": 0.025,
            },
            "mean_delta_b": 0.010,
            "bootstrap_95_CI": [-0.024, 0.052],
            "paired_t_p": 0.682,
            "sign_test_three_of_five_negative": True,
        },

        "section_4_4_calibration": {
            "implied_wrong_rewrites_per_team": {
                "tau_0_70": [39, 77],
                "tau_0_85": [4, 7],
            },
            "framing": "BC5CDR-calibrated estimate; likely lower bound for lay-dialogue domain",
        },

        "section_4_5_stratified_mechanism_review": {
            "n_cases": 80,
            "strata": {
                "large_drop": {"n": 30, "delta_b_band": "< -1.4"},
                "moderate_drop": {"n": 20, "delta_b_band": "[-1.0, -0.5]"},
                "neutral": {"n": 20, "delta_b_band": "|d| < 0.3"},
                "improved": {"n": 10, "delta_b_band": "> +0.5"},
            },
            "per_stratum_counts": {
                "large_drop":    {"L": 7, "O": 1, "P": 1, "R": 15, "W": 6, "X": 0},
                "moderate_drop": {"L": 3, "O": 3, "P": 2, "R": 6,  "W": 3, "X": 3},
                "neutral":       {"L": 1, "O": 6, "P": 2, "R": 4,  "W": 0, "X": 7},
                "improved":      {"L": 2, "O": 3, "P": 0, "R": 5,  "W": 0, "X": 0},
            },
            "W_dose_response_pct": {
                "large_drop": 0.200, "moderate_drop": 0.150,
                "neutral": 0.000, "improved": 0.000,
            },
            "fisher_exact_large_vs_neutral_W_one_sided_p": 0.037,
            "within_sample_overall_pct": {
                "R": 0.375, "L": 0.162, "O": 0.162, "X": 0.125, "W": 0.112, "P": 0.062,
            },
            "caveat": "Within-sample frequencies (stratified by ΔB), NOT population prevalence",
        },

        "section_5_1_per_qtype": {
            "n_paired_obs_per_qtype": 100,
            "bonferroni_alpha_within_condition": 0.00714,
            "canon_0_70_vs_orig": {
                "temporal_progression":   {"mean_delta_b": -0.274, "n_neg": 66, "bonferroni_sig": True,  "p_bootstrap": 0.0},
                "risk_factors":           {"mean_delta_b": -0.241, "n_neg": 61, "bonferroni_sig": True,  "p_bootstrap": 0.0},
                "symptom_recall":         {"mean_delta_b": -0.227, "n_neg": 62, "bonferroni_sig": True,  "p_bootstrap": 0.0002},
                "diagnostic_reasoning":   {"mean_delta_b": -0.223, "n_neg": 58, "bonferroni_sig": True,  "p_bootstrap": 0.0},
                "ruled_out":              {"mean_delta_b": -0.089, "n_neg": 48, "bonferroni_sig": False, "p_bootstrap": 0.1668},
                "treatment_inventory":    {"mean_delta_b": -0.080, "n_neg": 47, "bonferroni_sig": False, "p_bootstrap": 0.2456},
                "clinical_plan":          {"mean_delta_b": -0.040, "n_neg": 46, "bonferroni_sig": False, "p_bootstrap": 0.3382},
            },
            "canon_0_85_vs_orig_bonferroni_survivors": "0/7",
            "diagnostic_reasoning_at_0_85_directional_drop": -0.10,
        },

        "section_6_2_nac_polarity_catches": {
            "tau_0_85_catches": 6,
            "tau_0_85_kgs": 7,
            "tau_0_70_catches": 34,
            "tau_0_70_kgs": 5,
            "tau_0_85_per_kg": {
                "team1": 1, "team2": 2, "team3": 1, "team4": 0, "team5": 0, "team6": 1, "medspaCy": 1,
            },
            "tau_0_70_per_team": {
                "team1": 5, "team2": 15, "team3": 5, "team4": 7, "team5": 2,
            },
            "adjudication_tau_0_85": {
                "clear_assertion_flip": 4,
                "conservative_block_loss_of_function_idiom": 2,
            },
            "adjudication_tau_0_70_sampled_10": {
                "clear_assertion_flip": 8,
                "conservative_block_idiom": 2,
            },
            "unique_lexical_patterns_at_tau_0_85": 3,
            "clinically_confirmed_unique_flip_patterns": 1,
            "lexical_trigger_audit": {
                "n_trigger_hits_across_8_kgs": 289,
                "true_negations": 277,
                "compositional_non_smoker": 1,
                "conversational_fillers": 11,
                "audit_error_rate": 0.003,
                "note": "Not a classical FP rate; denominator is triggered spans not all non-negated candidates",
            },
        },

        "section_6_3_nac_at_0_70_recovery": {
            "n_teams": 5,
            "per_team_delta_b": {
                "team1": 0.003, "team2": 0.094, "team3": 0.051, "team4": 0.026, "team5": 0.052,
            },
            "mean_recovery_b": 0.045,
            "bootstrap_95_CI": [0.021, 0.072],
            "paired_t_p": 0.041,
            "sign_test_one_sided_p": 0.031,
            "sign_test_two_sided_p": 0.0625,
            "recovery_fraction_of_canon_0_70_drop": 0.27,
        },

        "section_6_3_nac_at_0_85_b_effect": {
            "delta_b_range": [-0.074, 0.078],
            "headline": "All 6 hackathon teams + medspaCy at NAC+pol vs NAC-pol: B differences within bootstrap noise; aggregate-B effect null",
            "medspaCy_paired_delta_b": 0.017,
            "medspaCy_95_CI": [-0.059, 0.094],
        },

        "section_7_1_inter_judge_agreement": {
            "n_aligned_questions": 837,
            "n_possible_pairs": 840,
            "excluded_for_missing_judge_json": 3,
            "restricted_to_hackathon_teams": True,
            "n_hackathon_teams": 6,
            "pairwise_spearman_rho_range": [0.867, 0.920],
            "quadratic_weighted_kappa_range": [0.755, 0.861],
            "icc_3_k_4": 0.886,
            "per_dim_pair_spearman": {
                "correctness": 0.79,
                "relevance": 0.62,
                "completeness": None,
                "faithfulness": None,
            },
        },

        "section_7_2_human_anchor": {
            "n_spot_check_questions": 100,
            "icc_3_k_2_human_vs_ensemble": 0.804,
            "spearman_rho_human_vs_ensemble": 0.768,
            "n_hard_disagreements": 13,
            "n_mid_disagreements": 30,
            "mean_absolute_diff_5pt_likert": 0.56,
            "per_dim_human_vs_ensemble_rho_lowest": {"completeness": 0.52, "relevance": 0.54},
        },

        "section_7_3_disagreement_taxonomy": {
            "n_classified": 43,
            "categories": {
                "A_LLM_over_credits_structure": 17,
                "B_LLM_under_credits_unconventional_form": 9,
                "C_LLM_hallucinates_faithfulness": 3,
                "D_human_misses_transcript": 0,
                "E_question_ambiguous": 3,
                "F_gold_answer_wrong": 0,
                "G_other": 11,
            },
            "llm_side_pct_A_plus_B_plus_C": 0.67,
            "over_credits_structure_pct_A_only": 0.395,
            "self_grading_limitation": "same expert as grader; multi-adjudicator validation future work",
        },

        "appendix_H_team_architectures": {
            "team1": {"llms": ["GLM-4.7-flash", "DeepSeek-R1-distill-Qwen-32b", "Qwen3-14b"], "pipeline": "3 specialized agents",
                      "nodes": 268, "edges": 212, "extraction_canon": "dict + curator-mined synonyms"},
            "team2": {"llms": ["GLM-4.7-flash"], "pipeline": "8 sequential stages (extract/review/refine/booster × 2)",
                      "nodes": 370, "edges": 407, "extraction_canon": "80-entry canonical-text map"},
            "team3": {"llms": ["GLM-4.7-flash", "gpt-oss-20b"], "pipeline": "3 passes (entity/enrich/relations)",
                      "nodes": 316, "edges": 252, "extraction_canon": "light prompt-level normalization"},
            "team4": {"llms": ["DeepSeek-R1-distill-Qwen-32b"], "pipeline": "5 calls in 3 stages (KARMA-style)",
                      "nodes": 237, "edges": 257, "extraction_canon": "none"},
            "team5": {"llms": ["Qwen3-14b", "DeepSeek-R1-distill-Qwen-32b"], "pipeline": "extractor + critic + refiner",
                      "nodes": 249, "edges": 261, "extraction_canon": "none"},
            "team6": {"llms": ["GLM-4.7-flash", "DeepSeek-R1-distill-Qwen-32b"], "pipeline": "13 parallel per-type agents",
                      "nodes": 329, "edges": 388, "extraction_canon": "BGE-M3 snap to 522-entry curator KB at τ=0.70"},
            "shared_platform_step": "dump_graph.py BGE-M3 cosine entity resolution at τ=0.85 (every team)",
        },

        "figure_data_sources": {
            "fig1_cross_team_4bar": {
                "panels": "orig | canon@0.85 | canon@0.70 | NAC@0.70+pol",
                "data_source": "results/cross_team_{canon,canon085,nac070pol}/team*/eval/B.json",
                "script": "scripts/make_paper_figures.py::fig1_canon_harmful_xteam",
            },
            "fig2_bc5cdr_curve_multi_corpus": {
                "panels": "embedder swap (left) | multi-corpus BGE (right)",
                "data_source": "results/bc5cdr/embedding_swap.json + results/multi_corpus/*.json",
                "script": "scripts/make_paper_figures.py::fig2_bc5cdr_threshold_curve",
            },
            "fig3_embedder_pareto": {
                "data_source": "results/bc5cdr/embedder_pareto.json",
                "script": "scripts/embedder_pareto.py",
            },
            "fig4_causal_trace_dose_response": {
                "data_source": "results/spotcheck/causal_trace/causal_trace_results.json",
                "script": "scripts/make_fig4_causal_trace.py",
            },
            "fig5_qtype_forest": {
                "data_source": "results/qtype_with_ci.json",
                "script": "scripts/make_fig5_qtype_forest.py",
            },
            "fig6_judge_agreement": {
                "data_source": "results/spotcheck/agreement.json",
                "script": "scripts/make_paper_figures.py::fig4_judge_agreement",
            },
            "table1_main_comparison": {"source": "figures_paper/table1.tex"},
            "table2_failure_examples": {"source": "figures_paper/table2.tex"},
            "table3_polarity_catches": {"source": "figures_paper/table3_polarity_catches.tex"},
        },

        "headline_one_liners": [
            "Population-level false-rewrite rate at τ=0.85 = 2.9% (~1 in 34 mentions)",
            "BC5CDR proxy validated: in-domain hackathon wrong-rate 22.5% vs BC5CDR 25.7%",
            "Cross-team paired canon@0.70: 5/5 directional B drops (exploratory n=5)",
            "Cross-team paired canon@0.85: aggregate null, p=0.68",
            "Stratified mechanism review: wrong-concept dose-response p=0.037 (Fisher's exact)",
            "NAC pattern (a) text_original = paradigm-level schema discipline (no aggregate B effect)",
            "NAC pattern (b) lexical polarity filter: 4.2% in-domain coverage",
            "Simple abstention does not eliminate disambiguation failure (wrong stays 20-30%)",
            "LLM-judge ensemble vs single expert: ICC(3,k=2) = 0.804",
            "67% of judge-expert disagreements = LLM-side categories (A+B+C); A alone = 39.5%",
        ],
    }

    # Pull abstention strategies if available
    if bc_abstain and "strategies" in bc_abstain:
        summary["section_3_4_abstention_baselines"]["strategies"] = [
            {
                "strategy": s["strategy"],
                "coverage": s["coverage"],
                "wrong_among_accepted": s["wrong_rate_among_accepted"],
                "population_false_rewrite": s["population_false_rewrite_rate"],
            }
            for s in bc_abstain["strategies"]
        ]

    OUT.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {OUT}")
    print(f"Sections: {len([k for k in summary if k.startswith(('section', 'appendix'))])}")
    print(f"Headline one-liners: {len(summary['headline_one_liners'])}")


if __name__ == "__main__":
    main()
