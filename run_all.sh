#!/usr/bin/env bash
# ===========================================================================
# Single entry point - the evaluation server (Linux + GPU).
#
#   bash run_all.sh                 # create a venv, install, run everything
#   bash run_all.sh --force-embeddings   # re-encode even if a cache exists
#
# Results: results/<encoder>_d<d>/ (per encoder) + results/summary_nstar_vs_d.{csv,json}.
# To collect afterwards: the whole results/ folder (see README, "Collect" section).
# ===========================================================================
set -euo pipefail
cd "$(dirname "$0")"

# 1) Isolated Python environment (reused if it already exists).
if [ ! -d ".venv" ]; then
  echo "[i] Creating the venv (.venv)..."
  python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

# 2) Dependencies.
python3 -m pip install --quiet --upgrade pip
python3 -m pip install --quiet -r requirements.txt

# 3) Quick check: is DCPE (IronCore) importable? (otherwise the DCPE line is skipped)
python3 -c "import ironcore_alloy" 2>/dev/null \
  && echo "[ok] ironcore_alloy present - DCPE included." \
  || echo "[!] ironcore_alloy missing - DCPE will be skipped (install on Linux/macOS)."

# 4) Full pipeline: embeddings -> per-encoder attacks -> aggregation -> figures.
python3 run.py "$@"

echo "[DONE] See results/ (one folder per encoder + summary_nstar_vs_d)."
