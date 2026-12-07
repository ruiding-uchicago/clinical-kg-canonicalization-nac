"""Rebuild all 80 causal-trace case files with cleaner terminology.

Changes:
  1. "harm" / "hurt" → "B-score drop" / "regression"
  2. Strata renamed:  worst_harm → large_drop
                       mid_harm → moderate_drop
                       benign_control → neutral
                       canon_helped → improved
  3. Header / README / SCHEMA dataset-scoped: "in our internal hackathon
     dataset" (n=20 patients × 7 questions × 5 teams), not framed as a
     general claim about cosine canonicalization.
  4. Categories renamed slightly for neutrality:
       W → wrong-concept rewrite (no change)
       O → over-generalization (no change)
       L → lay/clinical lexical mismatch (no change)
       P → polarity flip (no change — well-established term)
       R → unrelated retrieval / generation variance
       X → cannot attribute
"""
import glob
import json
import random
import re
from pathlib import Path

random.seed(42)

INTERNAL = "/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal"
RESULTS = "/home/ruiding/Hackathon2026/nac_paper/results"
OUT = Path(f"{RESULTS}/spotcheck/causal_trace")
teams = ["team1","team2","team3","team4","team5"]


def load_per_question(d):
    out = {}
    for f in glob.glob(f"{d}/*_ensemble_*.json"):
        x = json.load(open(f))
        rid = x.get("res_id") or re.search(r"(RES\d+)", Path(f).name).group(1)
        qid = x.get("qid") or re.search(r"_(Q\d+)_", Path(f).name).group(1)
        out[(rid, qid)] = x["ensemble"]["average"]
    return out


def load_answers(d):
    out = {}
    for pdir in sorted(Path(d).iterdir()):
        if not pdir.is_dir(): continue
        rid = pdir.name
        af = pdir / f"{rid}_answers.json"
        if not af.exists(): continue
        for a in json.load(open(af)):
            out[(rid, a["id"])] = {"question": a["question"], "answer": a["answer"]}
    return out


def load_transcript_gold(rid):
    bundle = Path(f"{INTERNAL}/src/Clinical_KG_OS_LLM/transcripts/{rid}")
    transcript = ""
    if (bundle / f"{rid}.txt").exists():
        transcript = (bundle / f"{rid}.txt").read_text(encoding="utf-8")
    gold = {}
    if (bundle / f"{rid}_standard_answer.json").exists():
        for q in json.load(open(bundle / f"{rid}_standard_answer.json")):
            gold[q["id"]] = q.get("gold_answer", "")
    return transcript, gold


# Read existing manifest (already has renamed strata)
manifest = json.load(open(OUT / "manifest.json"))
existing_keys = {(m["team"], m["res_id"], m["qid"]): m for m in manifest}

# Re-load per-question scores so we have the data to render
team_data = {}
team_reports = {}
for t in teams:
    teamname = "team5_v3" if t == "team5" else t
    team_data[t] = {
        "orig": load_per_question(f"{INTERNAL}/eval_runs/{teamname}/judge_scores"),
        "canon": load_per_question(f"{RESULTS}/cross_team_canon/{t}/judge_scores"),
        "orig_ans": load_answers(f"{INTERNAL}/eval_runs/{teamname}/qa_results"),
        "canon_ans": load_answers(f"{RESULTS}/cross_team_canon/{t}/qa_results"),
    }
    rp = f"{RESULTS}/cross_team_canon/{t}/report.json"
    if Path(rp).exists():
        team_reports[t] = json.load(open(rp))


SCHEMA_TEXT = """\
=========================================================================
CAUSAL-TRACE CATEGORY SCHEMA
=========================================================================

For each case, decide why applying canon@0.70 to this team's KG produced
the observed change in B score (orig → canon@0.70). Pick ONE letter.

  W   WRONG-CONCEPT REWRITE
      A rewrite landed on a semantically different concept and that
      change propagated into the answer. Examples in the BC5CDR analysis
      include `hepatic injury → hippocampal injury`, `edema → pulmonary
      edema`, `systemic sclerosis → systemic lupus erythematosus`.

  O   OVER-GENERALIZATION
      A rewrite kept roughly the same topic but lost specificity:
      `bipolar disorder → mood disorder`, `type 1 diabetes → diabetes`,
      `viral pneumonia → infection`. The answer becomes vaguer / less
      informative.

  L   LAY/CLINICAL LEXICAL MISMATCH
      The rewrite is technically correct (same concept), but the
      canonical clinical phrasing no longer matches the lay language used
      in the question or transcript, so BGE-M3 retrieval cannot fetch the
      supporting turn. Examples: `stuffy nose → nasal congestion`,
      `absent taste → loss of taste`. Rewrite OK; retrieval breaks.

  P   POLARITY FLIP
      A rewrite stripped or added a negation: `absent runny nose →
      runny nose`, `no chest pain → chest pain`. Medically meaningful
      inversion; would have been blocked by NAC's polarity check.

  R   UNRELATED RETRIEVAL / GENERATION VARIANCE
      The rewrites in this team's KG appear benign for this question.
      The B difference comes from elsewhere — different retrieval pool
      ranking, generator stochasticity, or judge idiosyncrasy on this
      specific question.

  X   CANNOT ATTRIBUTE
      You cannot localize the B difference to a specific mechanism. The
      original-KG and canon-KG answers look similar in quality but
      received different scores.

=========================================================================
DECISION ORDER (apply top-down, stop at first match)
=========================================================================

1. Was a polarity (negation token) lost or added in any rewrite that
   the answer depended on?  →  P
2. Did a rewrite change the underlying clinical concept (different
   MeSH-level meaning)?  →  W
3. Did a rewrite generalize to a broader concept?  →  O
4. Are the rewrites correct, but the answer dropped because the canonical
   clinical phrasing fails to retrieve a relevant transcript turn?  →  L
5. Are the rewrites benign and the B difference apparently random / not
   tied to any specific change?  →  R
6. Otherwise  →  X

For BENEGIN-stratum (|ΔB| < 0.3) and IMPROVED-stratum (ΔB > +0.5) cases,
the dominant categories will usually be R or L (canon was applied but
didn't move the answer in either direction much), or W/O on rare cases
where canon happened to align the surface form with the question phrasing.

=========================================================================
RESPONSE FORMAT (write in r{NNN}.txt)
=========================================================================

A single JSON object:

  {
    "category": "W",
    "note":     "<one short sentence pinpointing the offending rewrite, or
                  noting that no rewrite explains the change>"
  }

=========================================================================
"""

# Read renamed manifest entries to render new case files
ordered_entries = sorted(manifest, key=lambda m: m["case_idx"])

stratum_label_for_case = {
    "large_drop":     "large drop  (ΔB < ~-1.4)",
    "moderate_drop":  "moderate drop  (-1.0 ≤ ΔB ≤ -0.5)",
    "neutral":        "neutral  (|ΔB| < 0.3)",
    "improved":       "improved  (ΔB > +0.5)",
}

for entry in ordered_entries:
    idx = entry["case_idx"]
    stratum = entry.get("stratum", "large_drop")
    t = entry["team"]
    rid = entry["res_id"]; qid = entry["qid"]

    orig_b = team_data[t]["orig"].get((rid, qid))
    canon_b = team_data[t]["canon"].get((rid, qid))
    orig_ans = team_data[t]["orig_ans"].get((rid, qid), {})
    canon_ans = team_data[t]["canon_ans"].get((rid, qid), {})
    delta = (canon_b or 0) - (orig_b or 0)

    transcript, gold = load_transcript_gold(rid)
    gold_ans = gold.get(qid, "")
    rep = team_reports.get(t, {})
    rewrites = rep.get("rewrites", [])
    blocks = rep.get("rejected_by_negation", [])

    body = f"""=========================================================================
CASE c{idx:03d} / {len(ordered_entries)}     [stratum: {stratum_label_for_case.get(stratum, stratum)}]
=========================================================================
team        = {t}
patient     = {rid}
question    = {qid}
orig B      = {orig_b:.2f}
canon@0.70 B = {canon_b:.2f}
ΔB          = {delta:+.2f}    (negative = canon decreased B; positive = canon increased B)

=========================================================================
QUESTION
=========================================================================
{orig_ans.get('question', '')}

=========================================================================
GOLD ANSWER
=========================================================================
{gold_ans}

=========================================================================
ORIGINAL-KG ANSWER  (B = {orig_b:.2f})
=========================================================================
{orig_ans.get('answer', '')}

=========================================================================
canon@0.70 KG ANSWER  (B = {canon_b:.2f})
=========================================================================
{canon_ans.get('answer', '')}

=========================================================================
REWRITES MADE BY canon@0.70 ON team {t}'s KG (full team, all 20 patients)
Total rewrites: {len(rewrites)}    polarity-blocked: {len(blocks)}
=========================================================================
"""
    for r in rewrites[:25]:
        body += f"  {r.get('text_original',''):<35} → {r.get('text_canonical',''):<35}  cos={r.get('cosine','?')}\n"
    if len(rewrites) > 25:
        body += f"  ... ({len(rewrites)-25} more rewrites in cross_team_canon/{t}/report.json)\n"

    body += f"""
=========================================================================
SOURCE TRANSCRIPT
=========================================================================
{transcript}

=========================================================================
YOUR TASK
=========================================================================
This case is from the {stratum_label_for_case.get(stratum, stratum)} stratum
of an internal stratified case-control review. Per SCHEMA.txt, classify
which mechanism best explains the observed ΔB on this single question
in our internal hackathon dataset.

Write your response in **r{idx:03d}.txt** as a single JSON object:

  {{ "category": "<W|O|L|P|R|X>",
     "note":     "<one short sentence>" }}

Note this is a single-question observation, not a population-level
generalization. The aggregator will combine your 80 classifications into
per-stratum distributions for the paper appendix.
"""
    (OUT / f"c{idx:03d}.txt").write_text(body, encoding="utf-8")

# Schema + README
(OUT / "SCHEMA.txt").write_text(SCHEMA_TEXT, encoding="utf-8")

(OUT / "README.txt").write_text(f"""\
=========================================================================
CAUSAL-TRACE WORKSHEET — internal stratified case-control review (n=80)
=========================================================================

SCOPE AND DISCLAIMER
--------------------
This is an internal review of question-level B-score differences observed
when applying canon@0.70 to 5 hackathon teams' raw KGs in our 20-patient
simulated benchmark dataset. The 80 cases are sampled from the 700
question-condition pairs (5 teams × 20 patients × 7 questions). All
observations are scoped to this dataset and to the BGE-M3 / GLM-4.7-flash /
4-LLM-judge pipeline used in this paper. Findings should not be read as
general claims about cosine canonicalization in clinical NLP at large.

STRATIFIED DESIGN
-----------------
  c001-c030 (n=30)  large drop      ΔB < ~-1.4
  c031-c050 (n=20)  moderate drop   -1.0 ≤ ΔB ≤ -0.5
  c051-c070 (n=20)  neutral         |ΔB| < 0.3
  c071-c080 (n=10)  improved        ΔB > +0.5

The neutral and improved strata are case-control comparators against the
two drop strata. Sampling within each stratum is random with seed=42 from
the eligible pool, deduplicated by (team, patient, question_id).

WORKFLOW
--------
1. Read SCHEMA.txt once.
2. For each case file c{{NNN}}.txt:
   - Read the case header (note its stratum)
   - Read the original-KG answer and the canon@0.70 answer
   - Skim the rewrite list (top 25 shown in case file; full list in
     `cross_team_canon/{{team}}/report.json`)
   - Search the transcript for D-/P- turn IDs as needed
   - Decide which category (W/O/L/P/R/X) best explains the ΔB
3. Create a response file r{{NNN}}.txt containing a single JSON object:
       {{ "category": "<W|O|L|P|R|X>", "note": "<one sentence>" }}
4. Once all 80 r files exist, run:
     python /home/ruiding/Hackathon2026/nac_paper/scripts/aggregate_causal_trace.py

ESTIMATED TIME
--------------
~5 min/case × 80 = ~6.5 hours, splittable.

OUTPUT
------
The aggregator produces a per-stratum category distribution and a
Fisher's exact test on the wrong-concept-rewrite (W) frequency between
the large-drop stratum and the neutral stratum. This serves as descriptive
case-control evidence inside the paper appendix; it is not a population
inference about cosine canonicalization beyond our dataset.

FILES
-----
  SCHEMA.txt              category definitions + decision rules
  README.txt              this file
  manifest.json           80 cases with stratum labels and ΔB
  c001.txt … c080.txt     case prompts (read these)
  r001.txt … r080.txt     your answers (you create these)
""", encoding="utf-8")

print(f"Rebuilt {len(ordered_entries)} case files + SCHEMA.txt + README.txt")
print("Strata in manifest:")
from collections import Counter
strata = Counter(m.get("stratum") for m in ordered_entries)
for s, n in strata.most_common():
    print(f"  {s}: {n}")
