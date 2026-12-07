#!/usr/bin/env bash
# Apply NAC (Negation-Aware Canonicalization) to all 6 teams' final KGs.
#
# For team 6, we apply NAC to the RAW (pre-canonicalize) version, since
# NAC is the proposed replacement for their canonicalize step.
# For other teams, we apply NAC to their final shipped KG.
#
# Output: /home/ruiding/Hackathon2026/nac_paper/results/nac_kgs/<team>_nac.json
# Reports: /home/ruiding/Hackathon2026/nac_paper/results/nac_reports/<team>_nac_report.json

set -uo pipefail

VENV="/tmp/hackathon_eval_venv"
NAC="/home/ruiding/Hackathon2026/nac_paper/code/nac.py"
KB="/home/ruiding/Hackathon2026/nac_paper/code/curator_kb.json"
OUT_KGS="/home/ruiding/Hackathon2026/nac_paper/results/nac_kgs"
OUT_REPORTS="/home/ruiding/Hackathon2026/nac_paper/results/nac_reports"
THRESHOLD=0.85

mkdir -p "$OUT_KGS" "$OUT_REPORTS"
source "$VENV/bin/activate"

declare -A KG_PATHS=(
  [team1]="/home/ruiding/Hackathon2026/participant_submissions/team1_extracted/LLM_team1/Clinical_KG_OS_LLM/team1_unified/unified_graph_team1_kg.json"
  [team2]="/home/ruiding/Hackathon2026/participant_submissions/team2_extracted/LLM_team2/Clinical_KG_OS_LLM/unified_graph_zeyujin.json"
  [team3]="/home/ruiding/Hackathon2026/participant_submissions/team3_extracted/LLM_team3/Data-Geeks-main/Clinical_KG_OS_LLM/data/submission/unified_graph_Data_Geeks.json"
  [team4]="/home/ruiding/Hackathon2026/participant_submissions/team4_extracted/LLM_team4/Complete repo (including all our files)/unified_graph.json"
  [team5]="/home/ruiding/Hackathon2026/participant_submissions/team5/my_kg_team5_v3_complete/unified_graph_my_kg_team5_v3.json"
  [team6]="/home/ruiding/Hackathon2026/participant_submissions/team6_extracted/LLM_team6/Clinical_KG_OS_LLM/EIR_260426/eir_results/v10_for_organizer/260427_082723/unified_graph_v10_260427_082723.json"
)
# Note: team6 uses RAW (no _canonicalized suffix). NAC replaces team 6's own canonicalize step.

for t in team1 team2 team3 team4 team5 team6; do
  IN_KG="${KG_PATHS[$t]}"
  OUT_KG="$OUT_KGS/${t}_nac.json"
  REPORT="$OUT_REPORTS/${t}_nac_report.json"
  echo "════════════════════════════════════════════════════"
  echo "[$t] applying NAC at threshold $THRESHOLD"
  echo "  in : $IN_KG"
  echo "  out: $OUT_KG"
  echo "════════════════════════════════════════════════════"
  python3 "$NAC" \
    --unified "$IN_KG" \
    --kb "$KB" \
    --output "$OUT_KG" \
    --threshold "$THRESHOLD" \
    --report "$REPORT"
  echo
done

echo "════════════════════════════════════════════════════"
echo "ALL DONE. NAC-canonicalized KGs in $OUT_KGS/"
echo "════════════════════════════════════════════════════"
ls -la "$OUT_KGS"
