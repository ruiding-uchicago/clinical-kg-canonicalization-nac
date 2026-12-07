#!/usr/bin/env bash
set -uo pipefail
cd /home/ruiding/Hackathon2026/nac_paper/2026may17_newexp_dual_index_retrieval
PY=/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/.venv/bin/python

log() { echo "[QUEUE $(date +%H:%M:%S)] $*" >> run.log; }

log "MASTER START pid=$$"

# Wait for any in-flight team2 QA to finish
while pgrep -f "run_dual_index_qa.py --team team2" > /dev/null; do sleep 30; done
log "team2 QA finished (or none running)"

# team3, team4, team5 QA sequentially
for t in team3 team4 team5; do
  log "STARTING $t QA"
  $PY scripts/run_dual_index_qa.py --team $t >> run.log 2>&1
  log "$t QA done (exit=$?)"
done

# Wait for any in-flight team1 judges
while pgrep -f "run_judges.py --teams team1" > /dev/null; do sleep 30; done
log "team1 judges finished (or none running)"

# Judges for team2..team5 sequentially
for t in team2 team3 team4 team5; do
  log "STARTING $t judges"
  $PY scripts/run_judges.py --teams $t >> run.log 2>&1
  log "$t judges done (exit=$?)"
done

log "MASTER ALL DONE"
