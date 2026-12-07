"""Table 3 — Polarity-check catches across thresholds + ConText baseline + FP rate.

Sources:
  - τ=0.85 catches (6 total): hard-coded from §6.2 (manuscript)
  - τ=0.70 catches (34 total): results/cross_team_nac070pol/{team1..team5}/report.json
                               rejected_by_negation field (lengths: 5+15+5+7+2 = 34)
  - ConText baseline (catches 0/6): §6.2
  - FP rate 0.3% (1/289): §6.2

Output: figures/table3_polarity_catches.tex (matching table1/table2 LaTeX style)
        and a mirrored copy to manuscript/figures_paper/.
"""
import json
from pathlib import Path

FIG_DIR = Path("/home/ruiding/Hackathon2026/nac_paper/figures")
MIRROR = Path("/home/ruiding/Hackathon2026/nac_paper/manuscript/figures_paper")


def main():
    # τ=0.70 catches across 5 cross-team KGs
    teams_070 = ["team1", "team2", "team3", "team4", "team5"]
    counts_070 = {}
    examples_070 = []
    for t in teams_070:
        rep = json.load(open(
            f"/home/ruiding/Hackathon2026/nac_paper/results/cross_team_nac070pol/{t}/report.json"))
        rb = rep.get("rejected_by_negation", [])
        counts_070[t] = len(rb)
        examples_070.extend([(t, x) for x in rb])

    total_070 = sum(counts_070.values())
    assert total_070 == 34, f"expected 34 catches at τ=0.70, got {total_070}"

    # τ=0.85 catches: per §6.2 of manuscript (6 across 7 KGs)
    catches_085 = {"team1": 1, "team2": 2, "team3": 1, "team6": 1, "medspaCy": 1}
    total_085 = sum(catches_085.values())
    assert total_085 == 6

    # Build LaTeX
    per_team_str_070 = ", ".join(
        f"{t}:\\,{counts_070[t]}" for t in teams_070
    )

    lines = [
        r"\begin{table}[h]",
        r"\centering\small",
        r"\begin{tabular}{lll}",
        r"\toprule",
        r"Condition / metric & Catches & Notes \\",
        r"\midrule",
        # τ=0.85 row
        f"NAC@0.85 polarity check, 7 KGs & 6 / 7 KGs & "
        f"per-KG: team1:\\,1, team2:\\,2, team3:\\,1, team6:\\,1, medspaCy:\\,1 \\\\",
        # τ=0.70 row
        f"NAC@0.70 polarity check, 5 KGs & {total_070} / 5 KGs & "
        f"per-KG: {per_team_str_070} \\\\",
        r"\midrule",
        # ConText comparison row — applied to the 5 NAC@0.85 polarity-block strings
        r"medspaCy ConText baseline & 0 / 6 & "
        r"\textit{absent} / \textit{denied} / \textit{denies} / \textit{without} / "
        r"\textit{never} / \textit{non-} not in trigger list \\",
        r"\midrule",
        # FP rate row
        r"Empirical FP rate (8 KGs) & 1 / 289 (0.3\%) & "
        r"289 lexical-trigger hits: 277 TN, 11 conversational-filler (extractor-side), 1 \textit{non-} \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Polarity-check empirical performance. At standard $\tau=0.85$, the 33-trigger "
        r"lexical check blocks 6 medically-incorrect rewrites across 7 KGs (all \texttt{absent X $\to$ X} "
        r"anti-pattern). At aggressive $\tau=0.70$, the check fires 34 times across 5 cross-team KGs; "
        r"all inspected catches are correct rejections. Off-the-shelf medspaCy ConText "
        r"\texttt{NEGATED\_EXISTENCE} catches 0/6 of the $\tau=0.85$ flips because its trigger list "
        r"omits the span-internal negation lexicon used here. Empirical FP rate is 0.3\% "
        r"(1/289 hits across 8 KGs).}",
        r"\label{tab:polarity}",
        r"\end{table}",
    ]
    out = "\n".join(lines)
    (FIG_DIR / "table3_polarity_catches.tex").write_text(out)
    (MIRROR / "table3_polarity_catches.tex").write_text(out)
    print(f"Wrote {FIG_DIR / 'table3_polarity_catches.tex'}")
    print(f"Wrote {MIRROR / 'table3_polarity_catches.tex'}")
    print(f"\nτ=0.85 catches: {total_085}/7 KGs")
    print(f"τ=0.70 catches: {total_070}/5 KGs  (per-team: {counts_070})")


if __name__ == "__main__":
    main()
