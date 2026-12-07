"""Improved causal-trace worksheet — clearer SCHEMA, per-category decision
rules with examples, structured response template at the end of each case.

Mirrors the spotcheck/taxonomy q-vs-r convention so the user's mental model
is consistent across all human-annotation tasks.
"""
import glob
import json
import re
from pathlib import Path

INTERNAL = "/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal"
RESULTS = "/home/ruiding/Hackathon2026/nac_paper/results"
OUT = Path(f"{RESULTS}/spotcheck/causal_trace")
OUT.mkdir(parents=True, exist_ok=True)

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


# Build candidates
candidates = []
for t in teams:
    teamname = "team5_v3" if t == "team5" else t
    orig = load_per_question(f"{INTERNAL}/eval_runs/{teamname}/judge_scores")
    canon = load_per_question(f"{RESULTS}/cross_team_canon/{t}/judge_scores")
    orig_ans = load_answers(f"{INTERNAL}/eval_runs/{teamname}/qa_results")
    canon_ans = load_answers(f"{RESULTS}/cross_team_canon/{t}/qa_results")
    for k, c in canon.items():
        if k not in orig: continue
        delta = c - orig[k]
        candidates.append({
            "team": t, "res_id": k[0], "qid": k[1],
            "delta": delta, "orig_avg": orig[k], "canon_avg": c,
            "question": orig_ans.get(k, {}).get("question", ""),
            "orig_answer": orig_ans.get(k, {}).get("answer", ""),
            "canon_answer": canon_ans.get(k, {}).get("answer", ""),
        })

candidates.sort(key=lambda c: c["delta"])
selected = candidates[:30]

# Per-team NAC reports
team_reports = {}
for t in teams:
    rp = f"{RESULTS}/cross_team_canon/{t}/report.json"
    if Path(rp).exists():
        team_reports[t] = json.load(open(rp))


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


SCHEMA = """\
=========================================================================
CAUSAL TRACE — category schema
=========================================================================

For each case, decide WHY the canon@0.70 answer scored worse than the
original answer. Pick ONE letter that best identifies the dominant cause.

  W   WRONG-CONCEPT REWRITE — canon rewrote a node to a semantically
      different concept. Like the BC5CDR examples in §3:
      e.g.,  "hepatic injury" → "hippocampal injury"
             "edema" → "pulmonary edema"
             "systemic sclerosis" → "systemic lupus erythematosus"
      The rewrite landed on a wrong concept, then propagated to the answer.

  O   OVER-GENERALIZATION — canon rewrote a specific concept to a broader
      umbrella concept, losing clinical specificity. e.g.,
             "bipolar disorder" → "mood disorder"
             "type 1 diabetes" → "diabetes"
             "viral pneumonia" → "infection"
      The answer becomes generic / less informative.

  L   LAY-CLINICAL LEXICAL MISMATCH — canon's rewrite is technically correct
      (same concept) but the canonical clinical-term version doesn't match
      the lay-language phrasing in the question or the transcript, so
      BGE-M3 retrieval can't find supporting turns. e.g.,
             "stuffy nose" → "nasal congestion"
             "absent taste" → "loss of taste"
      Rewrite OK; retrieval breaks. Answer falls back to "no information."

  P   POLARITY FLIP — canon stripped a negation (or added one).
             "absent runny nose" → "runny nose"
             "no chest pain" → "chest pain"
      Medically dangerous — would have been blocked by NAC's polarity check.

  R   RETRIEVAL FAILURE UNRELATED TO CANON — the canon rewrites are mostly
      benign in this case. The B drop comes from elsewhere (e.g., random
      retrieval-pool variance, generator stochastic differences, judge
      idiosyncrasy on this question).

  X   CANNOT ATTRIBUTE — you cannot localize the B drop to any specific
      mechanism. The orig and canon answers look similar in quality but
      the judges scored them very differently.

=========================================================================
DECISION RULES (apply in order)
=========================================================================

1. If polarity (negation) was lost or flipped in any rewrite that the
   answer depended on → P.
2. Else, if a rewrite changed the meaning to a different MeSH-level
   concept → W.
3. Else, if a rewrite kept the concept but generalized → O.
4. Else, if rewrite is correct but the answer dropped because of
   retrieval / phrasing → L.
5. Else, if rewrites are benign and the B drop seems unrelated → R.
6. Else → X.

When uncertain between adjacent categories (e.g., O vs L), pick the one
that better matches what a clinician would call the dominant problem.

=========================================================================
RESPONSE FORMAT — what to write in r{NNN}.txt
=========================================================================

A single JSON object:

  {
    "category": "W",
    "note": "<one short sentence pinpointing the offending rewrite or absence>"
  }

Examples of good notes:
  - "Rewrite 'hepatic injury' → 'hippocampal injury' propagated into the
    answer's stated organ — clearly wrong concept."
  - "All rewrites are correct (e.g., 'stuffy nose' → 'nasal congestion'),
    but BGE-M3 retrieval missed the lay 'stuffy nose' turn so answer
    floor-scored."
  - "No specific rewrite explains the drop; both answers cite the same
    turn-IDs but judges scored them very differently."

=========================================================================
"""


# Write SCHEMA + README
(OUT / "SCHEMA.txt").write_text(SCHEMA, encoding="utf-8")

(OUT / "README.txt").write_text(f"""\
=========================================================================
CAUSAL TRACE WORKSHEET — 30 worst canon@0.70 B drops
=========================================================================

WORKFLOW
--------
1. Read SCHEMA.txt once.
2. For each case file c{{NNN}}.txt (NNN = 001..030, sorted ΔB ascending —
   worst drops first):
   - Read the case (question, gold answer, original-KG answer, canon@0.70
     answer, list of rewrites that team made, transcript).
   - Decide which category (W/O/L/P/R/X) best explains the B drop.
   - Create a response file r{{NNN}}.txt containing a single JSON object
     with fields category and note.
3. Once all 30 r files exist, run:
     python /home/ruiding/Hackathon2026/nac_paper/scripts/aggregate_causal_trace.py
   It will tally the W/O/L/P/R/X distribution, dump
   causal_trace_results.json, and surface examples per category for the
   paper appendix.

ESTIMATED TIME
--------------
~5 min per case × 30 = ~2.5 hours.

OUTPUT
------
The W/O/L/P/R/X distribution becomes paper appendix evidence that the §4
cross-team B drops trace to specific rewrite mechanisms in §3. It directly
addresses reviewer #2's §16.5 demand for causal validation between the
upstream and downstream layers of the paper's argument.

This is **strongly recommended** by reviewer #2 but not blocking for
submission — the paper's headline numbers stand without it.

FILES
-----
  SCHEMA.txt              — category definitions + decision rules + examples
  README.txt              — this file
  manifest.json           — case metadata
  c001.txt … c030.txt     — case prompts (read these)
  r001.txt … r030.txt     — your answers (you create these)
""", encoding="utf-8")

# Per-case files
manifest = []
for i, c in enumerate(selected, 1):
    transcript, gold = load_transcript_gold(c["res_id"])
    gold_ans = gold.get(c["qid"], "")
    rep = team_reports.get(c["team"], {})
    rewrites = rep.get("rewrites", [])
    blocks = rep.get("rejected_by_negation", [])

    # Truncate transcript to the surrounding context only — full transcript at end
    body = f"""=========================================================================
CASE c{i:03d} / 30
=========================================================================
team        = {c['team']}
patient     = {c['res_id']}
question    = {c['qid']}
orig B      = {c['orig_avg']:.2f}
canon@0.70 B = {c['canon_avg']:.2f}
ΔB          = {c['delta']:+.2f}    (more negative = canon hurt more)

=========================================================================
Q (the question being scored)
=========================================================================
{c['question']}

=========================================================================
GOLD ANSWER (what the LLM was supposed to produce)
=========================================================================
{gold_ans}

=========================================================================
ORIGINAL-KG ANSWER  (B = {c['orig_avg']:.2f})
=========================================================================
{c['orig_answer']}

=========================================================================
canon@0.70 KG ANSWER  (B = {c['canon_avg']:.2f})
=========================================================================
{c['canon_answer']}

=========================================================================
REWRITES MADE BY canon@0.70 ON team {c['team']}'s KG (full team — 20 patients)
Total rewrites: {len(rewrites)}    polarity-blocked: {len(blocks)}
=========================================================================
"""
    for r in rewrites[:25]:
        body += f"  {r.get('text_original', ''):<35} → {r.get('text_canonical', ''):<35}  cos={r.get('cosine', '?')}\n"
    if len(rewrites) > 25:
        body += f"  ... ({len(rewrites)-25} more rewrites in cross_team_canon/{c['team']}/report.json)\n"

    body += f"""
=========================================================================
SOURCE TRANSCRIPT (search by D- and P- turn IDs as needed)
=========================================================================
{transcript}

=========================================================================
YOUR TASK
=========================================================================
Per SCHEMA.txt, classify why canon@0.70 hurt this question's B-score.
Decide which ONE category (W / O / L / P / R / X) best explains the drop.

Write your response in **r{i:03d}.txt** as a single JSON object:

  {{
    "category": "<W|O|L|P|R|X>",
    "note":     "<one short sentence pinpointing the offending rewrite>"
  }}

Tips:
  - The orig answer is your "good answer" reference. Compare to canon answer.
  - The rewrite list shows what canon changed; one specific rewrite often
    explains the drop.
  - If polarity flip (P) is involved, that's the most diagnostic — NAC's
    polarity check would have blocked it.
  - If you cannot find any single offending rewrite and both answers look
    similar but scored differently, use X.
"""

    (OUT / f"c{i:03d}.txt").write_text(body, encoding="utf-8")
    manifest.append({
        "case_idx": i, "team": c["team"], "res_id": c["res_id"], "qid": c["qid"],
        "orig_b": c["orig_avg"], "canon_b": c["canon_avg"], "delta": c["delta"],
    })

(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))

# Print headline
print(f"Wrote 30 cases + SCHEMA + README + manifest to:\n  {OUT}/")
print(f"\nWorst ΔB:  {selected[0]['delta']:+.3f}  ({selected[0]['team']} {selected[0]['res_id']} {selected[0]['qid']})")
print(f"30th-worst: {selected[29]['delta']:+.3f}")
print(f"\nWorkflow:")
print(f"  1. Open SCHEMA.txt")
print(f"  2. For each c001.txt … c030.txt, read and write r{{NNN}}.txt with JSON")
print(f"  3. Run aggregate_causal_trace.py to tally")
