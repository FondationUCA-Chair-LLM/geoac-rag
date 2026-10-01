# -*- coding: utf-8 -*-
"""Orchestrator - multi-encoder related-work evaluation (evaluation server, Linux + GPU).

For each encoder in config.py, chains together:
  1. building the embeddings (build_embeddings);
  2. the reconstruction + forge attack (exp_frontier.py);
  3. isolation + recall (exp_isolation.py);
  4. membership / policy-hiding via clustering (exp_membership.py, ARI).
Each encoder writes to results/<encoder>_d<d>/. At the end, the n* threshold of every
encoder is aggregated into results/summary_nstar_vs_d.{csv,json}: this is the table showing
that reconstruction cost does not grow with the encoder dimension, while forgery cost does.
The (optional) figures are generated if matplotlib is available.

Usage: python run.py [--force-embeddings]
"""
import csv
import json
import os
import subprocess
import sys
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import config
from build_embeddings import build_all, _safe

RESULTS = os.path.join(HERE, "results")


def _run(script, env):
    print(f"\n$ {script}  (GEOAC_SRC={os.path.basename(env['GEOAC_SRC'])}, "
          f"out={os.path.relpath(env['GEOAC_OUTDIR'], HERE)})", flush=True)
    r = subprocess.run([sys.executable, os.path.join(HERE, script)], cwd=HERE, env=env)
    if r.returncode != 0:
        print(f"  /!\\ {script} failed (code {r.returncode}).", flush=True)
    return r.returncode == 0


def _read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def aggregate(encoders):
    """Merge the per-encoder CSVs into an n* vs d table (one row per encoder x construction)."""
    rows, nested = [], {}
    for enc in encoders:
        outdir = os.path.join(RESULTS, f"{_safe(enc['name'])}_d{enc['d']}")
        recon = {r["construction"]: r for r in _read_csv(os.path.join(outdir, "related_work_frontier.csv"))}
        forge = {r["construction"]: r for r in _read_csv(os.path.join(outdir, "related_work_forge.csv"))}
        iso = {r["transformation"]: r for r in _read_csv(os.path.join(outdir, "related_work_isolation.csv"))}
        mem = {r["transformation"]: r for r in _read_csv(os.path.join(outdir, "related_work_membership.csv"))}
        # recon has 2 rows per construction (thresholds 0.8 and 0.9): fold them together
        recon2 = {}
        for r in _read_csv(os.path.join(outdir, "related_work_frontier.csv")):
            recon2.setdefault(r["construction"], {})[r["seuil"]] = r["nstar_topk"]
        nested[enc["name"]] = {"d": enc["d"], "constructions": {}}
        for name in forge:
            D = forge[name]["D"]
            row = {
                "encoder": enc["name"], "d": enc["d"], "construction": name, "D": D,
                "recon_nstar_0.80": recon2.get(name, {}).get("0.8", ""),
                "recon_nstar_0.90": recon2.get(name, {}).get("0.9", ""),
                "forge_nstar": forge[name]["nstar_forge"], "forge_ceiling": forge[name]["ceiling"],
                "QVR": iso.get(name, {}).get("QVR_mean", ""), "UCR": iso.get(name, {}).get("UCR_mean", ""),
                "recall": iso.get(name, {}).get("recall_mean", ""),
                "ARI": mem.get(name, {}).get("ARI_mean", ""),
            }
            rows.append(row); nested[enc["name"]]["constructions"][name] = row

    os.makedirs(RESULTS, exist_ok=True)
    cols = ["encoder", "d", "construction", "D", "recon_nstar_0.80", "recon_nstar_0.90",
            "forge_nstar", "forge_ceiling", "QVR", "UCR", "recall", "ARI"]
    with open(os.path.join(RESULTS, "summary_nstar_vs_d.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    with open(os.path.join(RESULTS, "summary_nstar_vs_d.json"), "w", encoding="utf-8") as f:
        json.dump({"config": {"encoders": [e["name"] for e in encoders],
                              "max_docs_per_policy": config.MAX_DOCS_PER_POLICY,
                              "timestamp": datetime.now().isoformat(timespec="seconds")},
                   "by_encoder": nested}, f, ensure_ascii=False, indent=2)
    print(f"\n[->] results/summary_nstar_vs_d.csv  ({len(rows)} rows)")
    print("[->] results/summary_nstar_vs_d.json")


def make_figures(encoders):
    """Optional figures (if matplotlib is present): 2 panels per encoder + aggregated n* vs d."""
    try:
        import matplotlib  # noqa: F401
    except Exception:
        print("[i] matplotlib not installed: figures skipped (the CSV/JSON are enough).")
        return
    for script in ("fig_attacks.py", "fig_nstar_vs_d.py"):
        if os.path.exists(os.path.join(HERE, script)):
            subprocess.run([sys.executable, os.path.join(HERE, script)], cwd=HERE)


def main():
    force = "--force-embeddings" in sys.argv
    print("=== 1) EMBEDDINGS ===", flush=True)
    encoders = build_all(force=force)
    if not encoders:
        print("No encoder built - check config.py."); return

    print("\n=== 1b) EFFECTIVE RANK (why reconstruction cost does not grow with d) ===", flush=True)
    subprocess.run([sys.executable, os.path.join(HERE, "exp_effective_rank.py")], cwd=HERE)

    print("\n=== 2) ATTACKS per encoder ===", flush=True)
    for enc in encoders:
        outdir = os.path.join(RESULTS, f"{_safe(enc['name'])}_d{enc['d']}")
        env = {**os.environ, "GEOAC_SRC": enc["path"], "GEOAC_OUTDIR": outdir}
        print(f"\n----- {enc['name']} (d={enc['d']}) -----", flush=True)
        _run("exp_frontier.py", env)
        _run("exp_isolation.py", env)
        _run("exp_membership.py", env)

    print("\n=== 2b) RETRIEVAL UTILITY (MS MARCO + BEIR, real qrels) ===", flush=True)
    subprocess.run([sys.executable, os.path.join(HERE, "exp_utility.py")], cwd=HERE)

    print("\n=== 3) AGGREGATION ===", flush=True)
    aggregate(encoders)
    print("\n=== 4) FIGURES (optional) ===", flush=True)
    make_figures(encoders)
    print("\n[DONE] Results in results/ (one folder per encoder + summary_nstar_vs_d).")


if __name__ == "__main__":
    main()
