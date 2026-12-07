"""Reviewer #3 (round 5/7) #1 — Manual adjudication worksheet for
hackathon-KG canonicalization rewrites at τ=0.85.

We collect every rewrite that the τ=0.85 canon layer commits across the
6 hackathon teams (5 cross-team-transfer KGs + team6's own canon application)
and emit a one-file-per-case worksheet, identical in format to the 80-case
stratified mechanism review used in §4.5 / App. F.

The author / annotator labels each rewrite into a 6-way adjudication schema
(correct synonym / acceptable hypernym / wrong concept / assertion flip /
clinically dangerous mismatch / unclear). An aggregator then computes the
hackathon-domain wrong-concept rate — the direct in-domain analog of the
BC5CDR 25.7% / 15.7% / 2.9% numbers reported in §3.1.

This is the experiment Reviewer #3 listed as highest-ROI: it answers
"BC5CDR is out-of-domain; what does the actual hackathon-KG wrong-rate look
like?" without requiring new model training or graphRAG re-runs.

Outputs (under results/spotcheck/hackathon_rewrite_audit/):
  README.txt
  SCHEMA.txt
  manifest.json
  h001.txt  ...  hNNN.txt    case files (you read these)
  r001.txt  ...  rNNN.txt    your answers (you create these; one JSON per file)
"""
import glob
import json
from pathlib import Path

NAC_ROOT = Path("/home/ruiding/Hackathon2026/nac_paper")
OUT = NAC_ROOT / "results" / "spotcheck" / "hackathon_rewrite_audit"
OUT.mkdir(parents=True, exist_ok=True)


def collect_rewrites():
    """Return list of (team_label, rewrite_dict). Source roster:
      - cross_team_canon085/{team1..team5}/report.json
            (team6's canon@0.85 applied to other 5 teams)
      - threshold_sweep/team6_t0.85/report.json
            (team6's canon@0.85 applied to team6's own raw KG)
    """
    pool = []
    # cross-team canon@0.85 on the 5 other teams
    for f in sorted(glob.glob(str(NAC_ROOT / "results/cross_team_canon085/team*/report.json"))):
        team = f.split("/")[-2]
        d = json.load(open(f))
        for r in d.get("rewrites", []):
            pool.append({"team": team, "source": "cross_team_canon085", **r})

    # team6's own canon at τ=0.85
    f6 = NAC_ROOT / "results/threshold_sweep/team6_t0.85/report.json"
    if f6.exists():
        d = json.load(open(f6))
        for r in d.get("rewrites", []):
            pool.append({"team": "team6", "source": "threshold_sweep/team6_t0.85", **r})

    return pool


def build():
    pool = collect_rewrites()
    print(f"Collected {len(pool)} rewrites across {len({p['team'] for p in pool})} teams.")
    by_team = {}
    for p in pool:
        by_team.setdefault(p["team"], 0)
        by_team[p["team"]] += 1
    for t in sorted(by_team):
        print(f"  {t}: {by_team[t]}")

    manifest = []
    for idx, r in enumerate(pool, start=1):
        manifest.append({
            "case_idx": idx,
            "team": r["team"],
            "source": r["source"],
            "node_id": r.get("node_id"),
            "node_type": r.get("type"),
            "text_original": r.get("text_original"),
            "text_canonical": r.get("text_canonical"),
            "cosine": r.get("cosine"),
        })

    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))

    schema = """\
=========================================================================
HACKATHON-KG CANONICALIZATION REWRITE ADJUDICATION SCHEMA
=========================================================================

For every accepted rewrite committed by the τ=0.85 canon layer on a
hackathon-team KG, classify it into ONE of the 6 categories below.

Categories (mutually exclusive; pick the single best fit):

  S  Correct synonym
     The canonical label denotes the SAME clinical concept as the
     original mention. Examples: "stuffy nose → nasal congestion",
     "high BP → hypertension", "tummy ache → abdominal pain".

  H  Acceptable hypernym (granularity shift, semantically valid)
     The canonical label is a broader version of the original concept
     and is clinically acceptable in this context. Example:
     "bipolar disorder → mood disorder" (broader but not wrong; clinical
     plan may differ but concept family is preserved).

  W  Wrong concept (organ shift, cross-disease, conceptually distinct)
     The canonical label denotes a DIFFERENT clinical concept.
     Examples: "hepatic injury → hippocampal injury" (organ shift),
     "edema → pulmonary edema" (anatomic specification not supported
     by the original mention), "systemic sclerosis → systemic lupus
     erythematosus" (two distinct connective-tissue diseases).

  P  Polarity / assertion flip
     The original mention is negated ("absent X", "no Y", "denied Z")
     and the canonical label is non-negated, or vice versa. Example:
     "absent runny nose → runny nose".

  D  Clinically dangerous mismatch
     A wrong concept that would change diagnosis, treatment, or risk
     stratification in a deployment scenario. NOT every W is D; mark D
     only when the consequence of the silent mismatch could realistically
     change care. Examples: hepatic-vs-hippocampal injury could
     misdirect imaging; antibiotic class swaps; left-vs-right organ.

  U  Unclear / cannot judge from this information
     Insufficient context to classify (e.g., extremely short mention
     with no transcript anchor, or borderline synonym requiring
     additional clinical adjudication).

Notes on the labeling:
  - D is a SUBSET of W (always check W first, then escalate to D
    if dangerous). Mark only D in the answer; W is implied.
  - P is for assertion / negation polarity disagreement specifically;
    if BOTH polarity and concept are wrong, mark P (the assertion
    error is the primary clinical concern).
  - H is acceptable hypernym; if the hypernym is broad enough to be
    clinically wrong in context, mark W instead.

Aggregation:
  - "Wrong-concept rate" = (W + D + P) / total accepted rewrites.
    Comparable to BC5CDR §3.1 "wrong among accepted" (25.7%).
  - "Clinically dangerous rate" = D / total. Reports the high-risk
    subset for §3.5 framing.
  - "Polarity rate" = P / total. Tells us how many NAC catches at
    τ=0.85 the polarity check would have addressed.
"""
    (OUT / "SCHEMA.txt").write_text(schema, encoding="utf-8")

    readme = f"""\
=========================================================================
HACKATHON-KG CANONICALIZATION REWRITE ADJUDICATION — {len(pool)} cases
=========================================================================

WHY
----
The BC5CDR 25.7% wrong-among-accepted / 2.9% population-level numbers in
§3.1 are measured on biomedical-literature mentions, not on the hackathon
doctor-patient transcripts. Reviewer #3 of round 5 asked for the direct
hackathon-domain measurement: of the actual rewrites the τ=0.85 canon
layer commits on the hackathon KGs, what fraction are wrong-concept?

This worksheet enables that measurement by manual expert adjudication.
The {len(pool)} rewrites here are ALL committed accepted rewrites at
τ=0.85 across:
  - team1, team2, team3, team4, team5: team6's canon@0.85 applied to
    each team's submitted KG (cross-team transfer)
  - team6: team6's canon@0.85 applied to its own raw KG (within-team)

Total: {len(pool)} cases.

WORKFLOW
--------
1. Read SCHEMA.txt once (6 categories: S / H / W / P / D / U).
2. For each h{{NNN}}.txt (NNN = 001..{len(pool):03d}):
   - Read the rewrite (text_original, text_canonical, cosine, node type)
   - Decide which category best classifies it
   - Create r{{NNN}}.txt with a single-line JSON:
       {{ "category": "S|H|W|P|D|U", "note": "<one sentence>" }}
3. After all done, run:
     python scripts/aggregate_hackathon_audit.py

ESTIMATED TIME
--------------
~30-60 sec per case (no full transcript needed for most cases; the
text_original → text_canonical pair plus the entity type is usually
enough to decide). Total ~1-2 hours for {len(pool)} cases.

If a case is genuinely ambiguous without transcript context, mark U
and add a note. The aggregator handles U separately.

FILES
-----
  SCHEMA.txt              — category definitions
  README.txt              — this file
  manifest.json           — {len(pool)} cases with team / source / cosine
  h001.txt … h{len(pool):03d}.txt   — case prompts (read these)
  r001.txt … r{len(pool):03d}.txt   — your answers (you create these)
"""
    (OUT / "README.txt").write_text(readme, encoding="utf-8")

    for entry in manifest:
        idx = entry["case_idx"]
        body = f"""=========================================================================
HACKATHON REWRITE h{idx:03d} / {len(pool)}
=========================================================================
team             = {entry['team']}
source           = {entry['source']}
node_id          = {entry['node_id']}
entity type      = {entry['node_type']}
cosine           = {entry['cosine']}

original mention (text_original)
-------------------------------------------------------------------------
{entry['text_original']}

proposed rewrite (text_canonical)
-------------------------------------------------------------------------
{entry['text_canonical']}

=========================================================================
YOUR TASK
=========================================================================
Per SCHEMA.txt, classify this rewrite into ONE of:
  S = correct synonym         H = acceptable hypernym
  W = wrong concept           P = polarity / assertion flip
  D = clinically dangerous    U = unclear

Write your response in **r{idx:03d}.txt** as a single-line JSON:

  {{ "category": "<S|H|W|P|D|U>",
     "note":     "<one short sentence>" }}
"""
        (OUT / f"h{idx:03d}.txt").write_text(body, encoding="utf-8")

    print(f"Wrote {len(pool)} case files + README + SCHEMA + manifest.json to {OUT}")
    print(f"Adjudicate by creating r001.txt .. r{len(pool):03d}.txt; then run aggregator.")


if __name__ == "__main__":
    build()
