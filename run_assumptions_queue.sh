#!/usr/bin/env bash
# Queue for the adversarial-assumptions experiment (exp_assumptions.py) on every encoder with a
# cache, with wall-clock timing of every script. Waits for any running exp_* script of this user
# to finish first, so that the runs never compete for the CPU (which would distort the timings).
#
#   nohup bash run_assumptions_queue.sh > queue_assumptions.log 2>&1 < /dev/null &
#
# Timings: timings_assumptions.csv (encoder, script, script_md5, start, end, seconds).
set -u
cd "$(dirname "$0")"
T=timings_assumptions.csv
[ -f "$T" ] || echo "encoder,script,script_md5,start,end,seconds" > "$T"

while pgrep -u "$(id -un)" -f "python -u [e]xp_" > /dev/null; do sleep 15; done

run() {   # encoder-label  source-npz  outdir  script  log
  local s e md5
  mkdir -p "$3"
  md5=$(md5sum "$4" | cut -c1-8)
  s=$(date +%s)
  GEOAC_SRC="$2" GEOAC_OUTDIR="$3" .venv/bin/python -u "$4" > "$5" 2>&1
  e=$(date +%s)
  echo "$1,$4,$md5,$(date -d @"$s" +%FT%T),$(date -d @"$e" +%FT%T),$((e - s))" >> "$T"
}

run minilm_d384 data/medquad_abac.npz \
    results/sentence-transformers__all-MiniLM-L6-v2_d384 exp_assumptions.py assumptions_minilm.log
run mpnet_d768 data/embeddings_sentence-transformers__all-mpnet-base-v2_d768.npz \
    results/sentence-transformers__all-mpnet-base-v2_d768 exp_assumptions.py assumptions_mpnet.log
run gte_d1024 data/embeddings_thenlper__gte-large_d1024.npz \
    results/thenlper__gte-large_d1024 exp_assumptions.py assumptions_gte.log
echo "[DONE] $(date +%FT%T)"
