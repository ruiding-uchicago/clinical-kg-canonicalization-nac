"""Bootstrap CIs on the A score (kg_similarity).

A is a composite of entity_f1 + population + relation + schema completeness,
computed against a single curated baseline KG. There's no per-question
breakdown of A — A is a single scalar per condition. To get a CI we need to
bootstrap at the entity level: resample the matched/unmatched entity decisions
from `score_A.json -> node_overlap`.

This is a simpler bootstrap than B because the A composite is mostly governed
by entity_f1; population/relation/schema completeness are 1.0 for most
conditions (they're "did you have anything in this category" booleans).

Method: bootstrap the per-entity match decisions to get a CI on entity F1
and on the composite. Resample N=#student entities + #baseline entities
matches with replacement.
"""
import json
import random
import statistics
from pathlib import Path

random.seed(42)
N_BOOT = 1000


def bootstrap_f1(matched: int, student_total: int, baseline_total: int):
    """Bootstrap F1 by resampling per-entity match decisions.

    We treat each student entity as an independent Bernoulli for "did this
    match a baseline entity" (precision side), and each baseline entity as
    independent for "did this get matched by a student" (recall side).
    """
    # Build bernoulli arrays: student of length S with `matched` ones (precision)
    # baseline of length B with `matched` ones (recall)
    precs = [1] * matched + [0] * (student_total - matched)
    recs = [1] * matched + [0] * (baseline_total - matched)

    means = []
    for _ in range(N_BOOT):
        p_sample = sum(random.choices(precs, k=student_total)) / student_total
        r_sample = sum(random.choices(recs, k=baseline_total)) / baseline_total
        f1 = 2 * p_sample * r_sample / (p_sample + r_sample) if (p_sample + r_sample) > 0 else 0.0
        means.append(f1)
    means.sort()
    return means[25], means[975]


CONDITIONS = [
    ("team1 orig",     "/tmp/phase1_scores/team1.json"),
    ("team2 orig",     "/tmp/phase1_scores/team2.json"),
    ("team3 orig",     "/tmp/phase1_scores/team3.json"),
    ("team4 orig",     "/tmp/phase1_scores/team4.json"),
    ("team5_v3 orig",  "/tmp/phase1_scores/team5_v3_complete.json"),
    ("team6 orig",     "/tmp/phase1_scores/team6_canon.json"),
    ("LCGT",           "/home/ruiding/Hackathon2026/nac_paper/results/baselines/lcgt/score_A.json"),
    ("medspaCy",       "/home/ruiding/Hackathon2026/nac_paper/results/baselines/medspacy/score_A.json"),
]
# NAC variants
for t in ["team1","team2","team3","team4","team5","team6"]:
    CONDITIONS.append((f"NAC+pol {t}", f"/home/ruiding/Hackathon2026/nac_paper/results/nac_scores/{t}_nac_score.json"))


print(f"Bootstrap A scores (entity F1), N_BOOT={N_BOOT}, seed=42\n")
print(f"{'condition':<20} {'F1':>6} {'F1 95% CI':>22}  {'composite':>10}")
print("-" * 70)

results = []
for name, path in CONDITIONS:
    p = Path(path)
    if not p.exists():
        # Try alternate locations for NAC scores (some teams use _v3 etc)
        alt = path.replace("team5_v3", "team5_v3").replace("team5", "team5_v3")
        p = Path(alt)
        if not p.exists():
            print(f"{name:<20} NO DATA at {path}")
            continue
    d = json.load(open(p))
    no = d.get("node_overlap", {})
    f1 = no.get("f1", 0.0)
    matched = no.get("matched_count", 0)
    s = no.get("student_total", 1)
    b = no.get("baseline_total", 1)
    composite = d.get("composite_score", 0.0)
    random.seed(42)
    lo, hi = bootstrap_f1(matched, s, b)
    print(f"{name:<20} {f1:>6.3f} [{lo:.3f}, {hi:.3f}]    {composite:>10.4f}")
    results.append({
        "condition": name, "f1": f1, "matched": matched,
        "student_total": s, "baseline_total": b,
        "f1_ci_low": lo, "f1_ci_high": hi,
        "composite": composite,
    })

Path("/home/ruiding/Hackathon2026/nac_paper/results/bootstrap_a_scores.json").write_text(
    json.dumps({"n_boot": N_BOOT, "seed": 42, "conditions": results}, indent=2)
)
print(f"\nSaved nac_paper/results/bootstrap_a_scores.json")

# Pair-wise CI overlap matrix on F1
def overlap(a, b): return a[0] <= b[1] and b[0] <= a[1]
print("\nPair-wise F1 CI overlap (key comparisons):")
def find(name):
    for r in results:
        if r["condition"] == name: return r
    return None
m = find("medspaCy")
l = find("LCGT")
t4 = find("team4 orig")
if m and l:
    o = overlap((m["f1_ci_low"], m["f1_ci_high"]), (l["f1_ci_low"], l["f1_ci_high"]))
    print(f"  medspaCy F1 [{m['f1_ci_low']:.3f}, {m['f1_ci_high']:.3f}] vs LCGT [{l['f1_ci_low']:.3f}, {l['f1_ci_high']:.3f}] — overlap: {o}")
if m and t4:
    o = overlap((m["f1_ci_low"], m["f1_ci_high"]), (t4["f1_ci_low"], t4["f1_ci_high"]))
    print(f"  medspaCy F1 [{m['f1_ci_low']:.3f}, {m['f1_ci_high']:.3f}] vs team4 [{t4['f1_ci_low']:.3f}, {t4['f1_ci_high']:.3f}] — overlap: {o}")

# NAC vs orig per team
print("\nNAC+pol vs orig per team (entity F1 CI overlap):")
for t in ["team1","team2","team3","team4","team5","team6"]:
    teamname = "team5_v3 orig" if t == "team5" else f"{t} orig"
    rorig = find(teamname)
    rnac = find(f"NAC+pol {t}")
    if rorig and rnac:
        o = overlap((rorig["f1_ci_low"], rorig["f1_ci_high"]), (rnac["f1_ci_low"], rnac["f1_ci_high"]))
        print(f"  {t}: orig F1={rorig['f1']:.3f} CI[{rorig['f1_ci_low']:.3f},{rorig['f1_ci_high']:.3f}] vs NAC F1={rnac['f1']:.3f} CI[{rnac['f1_ci_low']:.3f},{rnac['f1_ci_high']:.3f}]  overlap={o}")
