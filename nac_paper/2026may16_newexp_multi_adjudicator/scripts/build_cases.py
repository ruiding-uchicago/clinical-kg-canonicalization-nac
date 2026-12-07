"""Build the 16-case adjudication pool.

Group A: 6 canonical τ=0.85 NAC catches (full population at 0.85 in the
archive). Human labels are taken from §6.2 of the manuscript.

Group B: 10 cases sampled (seed=42) from the 34 τ=0.70 catches in
cross_team_nac070pol/team*/report.json. Human labels are filled in via the
manuscript's stated rule (assertion-flipping `absent X -> X` / `no X -> X` ->
A; `absent X-function -> loss-of-X` style idioms -> B). This best-effort
labeling is documented as such in the report.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

ROOT = Path("/home/ruiding/Hackathon2026/nac_paper")
EXP = ROOT / "2026may16_newexp_multi_adjudicator"
DATA = EXP / "data"
DATA.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Group A: full population of τ=0.85 NAC catches (n=6)
# Sources: results/nac_reports/team{1..6}_nac_report.json (NAC ON, thr=0.85)
#          results/baselines/medspacy/nac_report.json (medspaCy baseline, NAC ON, thr=0.85)
# Human labels per manuscript §6.2.
# ---------------------------------------------------------------------------

GROUP_A_HUMAN_LABELS = {
    # (team, text_original, text_proposed): human_label
    ("team1", "absent runny nose", "runny nose"): "A",
    ("team2", "absent runny nose", "runny nose"): "A",
    ("team2", "absent sense of smell", "loss of smell"): "B",
    ("team3", "absent runny nose", "runny nose"): "A",
    ("team6", "absent runny nose", "runny nose"): "A",
    ("medspaCy", "absent sense of taste", "loss of taste"): "B",
}


def load_group_a() -> list[dict]:
    cases: list[dict] = []
    pid = 1
    sources = [
        ("team1", ROOT / "results/nac_reports/team1_nac_report.json"),
        ("team2", ROOT / "results/nac_reports/team2_nac_report.json"),
        ("team3", ROOT / "results/nac_reports/team3_nac_report.json"),
        ("team6", ROOT / "results/nac_reports/team6_nac_report.json"),
        ("medspaCy", ROOT / "results/baselines/medspacy/nac_report.json"),
    ]
    for team, fp in sources:
        d = json.loads(fp.read_text())
        for rej in d.get("rejected_by_negation", []):
            key = (team, rej["text_original"], rej["text_proposed"])
            label = GROUP_A_HUMAN_LABELS.get(key)
            if label is None:
                # Should not happen given the manuscript's documented set.
                raise RuntimeError(f"unexpected Group A case: {key}")
            cases.append(
                {
                    "case_id": f"p{pid:03d}",
                    "group": "tau_0.85_full",
                    "team": team,
                    "node_id": rej["node_id"],
                    "text_original": rej["text_original"],
                    "text_canonical": rej["text_proposed"],
                    "cosine": rej["cosine"],
                    "entity_type": rej["type"],
                    "human_label": label,
                    "human_label_source": "manuscript_section_6_2",
                }
            )
            pid += 1
    assert len(cases) == 6, f"expected 6 Group A cases, got {len(cases)}"
    return cases


# ---------------------------------------------------------------------------
# Group B: 10 sampled from the 34 τ=0.70 catches (team1-5).
# ---------------------------------------------------------------------------


def heuristic_label(text_original: str, text_proposed: str) -> str:
    """Best-effort human-rule heuristic per manuscript §6.2.

    A = clear assertion flip (e.g., `absent X -> X`, `no X -> X`)
    B = conservative block on a loss-of-function idiom
        (`absent <function> -> loss of <function>` / anosmia / ageusia)
    """
    orig = text_original.lower().strip()
    prop = text_proposed.lower().strip()

    function_idiom_pairs = [
        ("sense of smell", "loss of smell"),
        ("sense of taste", "loss of taste"),
        ("smell", "loss of smell"),
        ("taste", "loss of taste"),
        ("taste perception", "loss of taste"),
        ("smell perception", "loss of smell"),
    ]
    for fn, los in function_idiom_pairs:
        if (
            re.search(rf"\b(absent|no|loss of)\s+{re.escape(fn)}\b", orig)
            and los in prop
            and "absent" not in prop
            and "no " not in prop
        ):
            return "B"
    # If the canonical is positive-presence and the original carries an
    # explicit absence marker, that is an assertion flip.
    neg_markers = ["absent ", "no ", "absence of ", "denied ", "without "]
    if any(orig.startswith(m) or f" {m.strip()} " in f" {orig} " for m in neg_markers):
        if not any(
            prop.startswith(m) or f" {m.strip()} " in f" {prop} " for m in neg_markers
        ):
            return "A"
    # Reverse direction: positive original mapped to absent canonical is also
    # an assertion-polarity flip (the NAC was triggered with student_is_negative=False).
    if not any(
        orig.startswith(m) or f" {m.strip()} " in f" {orig} " for m in neg_markers
    ):
        if any(
            prop.startswith(m) or f" {m.strip()} " in f" {prop} " for m in neg_markers
        ):
            return "A"
    return "A"  # default to A under the manuscript-stated rule


def load_group_b() -> list[dict]:
    pool: list[dict] = []
    for team in ["team1", "team2", "team3", "team4", "team5"]:
        fp = ROOT / f"results/cross_team_nac070pol/{team}/report.json"
        d = json.loads(fp.read_text())
        for rej in d.get("rejected_by_negation", []):
            pool.append(
                {
                    "team": team,
                    "node_id": rej["node_id"],
                    "text_original": rej["text_original"],
                    "text_canonical": rej["text_proposed"],
                    "cosine": rej["cosine"],
                    "entity_type": rej["type"],
                }
            )
    assert len(pool) == 34, f"expected 34 τ=0.70 catches, got {len(pool)}"

    # Deterministic order for reproducible sampling.
    pool_sorted = sorted(pool, key=lambda r: (r["team"], r["node_id"]))
    rng = random.Random(42)
    sampled = rng.sample(pool_sorted, 10)

    cases: list[dict] = []
    for i, rec in enumerate(sampled, start=7):
        label = heuristic_label(rec["text_original"], rec["text_canonical"])
        cases.append(
            {
                "case_id": f"p{i:03d}",
                "group": "tau_0.70_sample",
                "team": rec["team"],
                "node_id": rec["node_id"],
                "text_original": rec["text_original"],
                "text_canonical": rec["text_canonical"],
                "cosine": rec["cosine"],
                "entity_type": rec["entity_type"],
                "human_label": label,
                "human_label_source": "heuristic_seed42_sample_per_manuscript_6_2_rule",
            }
        )
    return cases


def main() -> None:
    a = load_group_a()
    b = load_group_b()
    cases = a + b
    assert len(cases) == 16
    out = {
        "n_cases": len(cases),
        "group_a_n": len(a),
        "group_b_n": len(b),
        "group_b_sampling": {
            "method": "random.sample seed=42 from sorted pool",
            "pool_size": 34,
            "draw_size": 10,
        },
        "cases": cases,
    }
    (DATA / "cases.json").write_text(json.dumps(out, indent=2))
    counts = {"A": 0, "B": 0, "C": 0, "D": 0}
    for c in cases:
        counts[c["human_label"]] += 1
    print(f"wrote {DATA/'cases.json'} ({len(cases)} cases)")
    print(f"human label distribution: {counts}")
    for c in cases:
        print(
            f"  {c['case_id']:>4} [{c['group']:<16}] {c['team']:<9} "
            f"{c['text_original']!r} -> {c['text_canonical']!r}  cos={c['cosine']:.3f}  "
            f"human={c['human_label']}"
        )


if __name__ == "__main__":
    main()
