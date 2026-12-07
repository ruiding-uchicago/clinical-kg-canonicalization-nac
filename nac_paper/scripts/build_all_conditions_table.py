"""Build a unified all-conditions comparison table (CSV + Markdown).

Aggregates A scores (composite + entity F1 + CIs) and B scores (mean + i.i.d.
CI + clustered CI) for every condition we've evaluated. One row per condition.

Output:
  nac_paper/figures/all_conditions.csv
  nac_paper/figures/all_conditions.md
"""
import json
from pathlib import Path

OUT = Path("/home/ruiding/Hackathon2026/nac_paper/figures")
OUT.mkdir(exist_ok=True)


def load_a_score(path):
    if not Path(path).exists(): return None, None
    d = json.load(open(path))
    f1 = d.get("node_overlap", {}).get("f1", 0.0)
    return d["composite_score"], f1


def main():
    a_boot = json.load(open("/home/ruiding/Hackathon2026/nac_paper/results/bootstrap_a_scores.json"))
    iid = json.load(open("/home/ruiding/Hackathon2026/nac_paper/results/bootstrap_cis.json"))
    clu = json.load(open("/home/ruiding/Hackathon2026/nac_paper/results/bootstrap_cis_clustered.json"))

    a_lookup = {r["condition"]: r for r in a_boot["conditions"]}

    def find_b(arch, cond, team):
        for r in arch["conditions"]:
            if r["condition"] == cond and r["team"] == team: return r

    rows = []
    # Spec: (display_name, a_lookup_key, b_cond, b_team, group)
    SPEC = [
        # Original hackathon teams
        ("Team 1 orig",            "team1 orig",       "orig", "team1",      "hackathon"),
        ("Team 2 orig",            "team2 orig",       "orig", "team2",      "hackathon"),
        ("Team 3 orig",            "team3 orig",       "orig", "team3",      "hackathon"),
        ("Team 4 orig",            "team4 orig",       "orig", "team4",      "hackathon"),
        ("Team 5 (v3) orig",       "team5_v3 orig",    "orig", "team5_v3",   "hackathon"),
        ("Team 6 orig (canon@0.70)","team6 orig",      "orig", "team6",      "hackathon"),
        # Baselines
        ("LCGT (LangChain default)","LCGT",            "baseline_LCGT",     "lcgt",     "baseline"),
        ("medspaCy (non-LLM)",      "medspaCy",        "baseline_medspacy", "medspacy", "baseline"),
        # NAC variants on each team @ 0.85 +pol
        ("Team 1 NAC@0.85+pol",     "NAC+pol team1",   "NAC_+pol", "team1",  "nac_85"),
        ("Team 2 NAC@0.85+pol",     "NAC+pol team2",   "NAC_+pol", "team2",  "nac_85"),
        ("Team 3 NAC@0.85+pol",     "NAC+pol team3",   "NAC_+pol", "team3",  "nac_85"),
        ("Team 4 NAC@0.85+pol",     "NAC+pol team4",   "NAC_+pol", "team4",  "nac_85"),
        ("Team 5 NAC@0.85+pol",     "NAC+pol team5",   "NAC_+pol", "team5",  "nac_85"),
        ("Team 6 NAC@0.85+pol",     "NAC+pol team6",   "NAC_+pol", "team6",  "nac_85"),
        # NAC ablation -pol
        (None, None, "NAC_-pol", "team1", "nac_85_minus"),
        (None, None, "NAC_-pol", "team2", "nac_85_minus"),
        (None, None, "NAC_-pol", "team3", "nac_85_minus"),
        (None, None, "NAC_-pol", "team4", "nac_85_minus"),
        (None, None, "NAC_-pol", "team5", "nac_85_minus"),
        (None, None, "NAC_-pol", "team6", "nac_85_minus"),
        # Threshold sweep team6
        (None, None, "sweep_t0.70", "team6_raw", "sweep"),
        (None, None, "sweep_t0.80", "team6_raw", "sweep"),
        (None, None, "sweep_t0.85", "team6_raw", "sweep"),
        (None, None, "sweep_t0.90", "team6_raw", "sweep"),
        (None, None, "sweep_t0.95", "team6_raw", "sweep"),
        # Cross-team canon@0.70
        ("Team 1 canon@0.70 (xteam)", None, "canon070_xteam", "team1", "xteam"),
        ("Team 2 canon@0.70 (xteam)", None, "canon070_xteam", "team2", "xteam"),
        ("Team 3 canon@0.70 (xteam)", None, "canon070_xteam", "team3", "xteam"),
        ("Team 4 canon@0.70 (xteam)", None, "canon070_xteam", "team4", "xteam"),
        ("Team 5 canon@0.70 (xteam)", None, "canon070_xteam", "team5", "xteam"),
        # Cross-team NAC@0.70 +polarity
        ("Team 1 NAC@0.70 +pol (xteam)", None, "nac070pol_xteam", "team1", "xteam_nac"),
        ("Team 2 NAC@0.70 +pol (xteam)", None, "nac070pol_xteam", "team2", "xteam_nac"),
        ("Team 3 NAC@0.70 +pol (xteam)", None, "nac070pol_xteam", "team3", "xteam_nac"),
        ("Team 4 NAC@0.70 +pol (xteam)", None, "nac070pol_xteam", "team4", "xteam_nac"),
        ("Team 5 NAC@0.70 +pol (xteam)", None, "nac070pol_xteam", "team5", "xteam_nac"),
        # Cross-team canon@0.85 (reviewer #4 τ-seam closer)
        ("Team 1 canon@0.85 (xteam)", None, "canon085_xteam", "team1", "xteam_85"),
        ("Team 2 canon@0.85 (xteam)", None, "canon085_xteam", "team2", "xteam_85"),
        ("Team 3 canon@0.85 (xteam)", None, "canon085_xteam", "team3", "xteam_85"),
        ("Team 4 canon@0.85 (xteam)", None, "canon085_xteam", "team4", "xteam_85"),
        ("Team 5 canon@0.85 (xteam)", None, "canon085_xteam", "team5", "xteam_85"),
    ]

    for entry in SPEC:
        display, a_key, b_cond, b_team, group = entry
        a_comp, a_f1 = (None, None)
        a_ci_low = a_ci_high = None
        if a_key:
            ar = a_lookup.get(a_key)
            if ar:
                a_comp = ar["composite"]
                a_f1 = ar["f1"]
                a_ci_low, a_ci_high = ar["f1_ci_low"], ar["f1_ci_high"]

        b_iid = find_b(iid, b_cond, b_team)
        b_clu = find_b(clu, b_cond, b_team)
        if not b_iid: continue

        # Build display name if missing
        if not display:
            if "team5" in b_team or "team5_v3" in b_team:
                tname = "Team 5"
            else:
                tname = b_team.replace("team", "Team ").replace("_raw", "").title()
            disp_map = {
                "NAC_-pol": " NAC@0.85 −pol",
                "NAC_+pol": " NAC@0.85 +pol",
                "sweep_t0.70": " sweep τ=0.70",
                "sweep_t0.80": " sweep τ=0.80",
                "sweep_t0.85": " sweep τ=0.85",
                "sweep_t0.90": " sweep τ=0.90",
                "sweep_t0.95": " sweep τ=0.95 (raw)",
            }
            display = tname + disp_map.get(b_cond, "")

        rows.append({
            "condition": display,
            "group": group,
            "A_composite": a_comp,
            "A_F1": a_f1,
            "A_F1_ci_low": a_ci_low,
            "A_F1_ci_high": a_ci_high,
            "B_mean": b_iid["mean"],
            "B_iid_ci_low": b_iid["ci_low"],
            "B_iid_ci_high": b_iid["ci_high"],
            "B_clustered_ci_low": b_clu["clustered_ci"][0] if b_clu else None,
            "B_clustered_ci_high": b_clu["clustered_ci"][1] if b_clu else None,
            "n_questions": b_iid.get("n_questions"),
        })

    # CSV
    import csv
    csv_path = OUT / "all_conditions.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {csv_path} ({len(rows)} rows)")

    # Markdown table grouped
    groups_order = ["hackathon", "baseline", "nac_85", "nac_85_minus", "sweep",
                    "xteam_85", "xteam", "xteam_nac"]
    group_titles = {
        "hackathon":     "## Hackathon teams (original KGs)",
        "baseline":      "## External baselines",
        "nac_85":        "## NAC@0.85 +polarity (applied to each team's KG)",
        "nac_85_minus":  "## NAC@0.85 −polarity (canonicalize-only ablation)",
        "sweep":         "## Threshold sweep on team 6 raw KG",
        "xteam_85":      "## Cross-team canon@0.85 (standard threshold) — mean ΔB +0.010, p=0.68 (no harm)",
        "xteam":         "## Cross-team canon@0.70 (aggressive) — mean ΔB −0.168, p=0.013 (5/5 hurt)",
        "xteam_nac":     "## Cross-team NAC@0.70 +polarity — recovers +0.045 B vs canon@0.70 (p=0.041)",
    }
    md_path = OUT / "all_conditions.md"
    with open(md_path, "w") as f:
        f.write("# All conditions — A and B with bootstrap CIs\n\n")
        f.write("Compiled from `bootstrap_a_scores.json`, `bootstrap_cis.json`, "
                "`bootstrap_cis_clustered.json`. Generated by "
                "`scripts/build_all_conditions_table.py`.\n\n")
        for g in groups_order:
            grows = [r for r in rows if r["group"] == g]
            if not grows: continue
            f.write(f"\n{group_titles[g]}\n\n")
            f.write("| Condition | A composite | Entity F1 [95% CI] | B mean [i.i.d. CI] | B [clustered CI] |\n")
            f.write("|---|---:|---:|---:|---:|\n")
            for r in grows:
                a_comp = f"{r['A_composite']:.3f}" if r['A_composite'] is not None else "—"
                if r['A_F1'] is not None:
                    f1 = f"{r['A_F1']:.3f} [{r['A_F1_ci_low']:.3f}, {r['A_F1_ci_high']:.3f}]"
                else:
                    f1 = "—"
                b_iid_str = f"{r['B_mean']:.3f} [{r['B_iid_ci_low']:.3f}, {r['B_iid_ci_high']:.3f}]"
                b_clu_str = (f"[{r['B_clustered_ci_low']:.3f}, {r['B_clustered_ci_high']:.3f}]"
                             if r['B_clustered_ci_low'] is not None else "—")
                f.write(f"| {r['condition']} | {a_comp} | {f1} | {b_iid_str} | {b_clu_str} |\n")
        f.write("\n---\n\n")
        f.write(f"Total rows: {len(rows)}\n")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
