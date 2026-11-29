"""Multi-world robustness study (pre-registered in documentation/robustness/PREREGISTRATION.md).

24 independently generated synthetic networks (seeds 1001-1024), parameters drawn jointly by Latin hypercube (seed 2026).
Each world is an isolated copy of the code with its own data, models and results; the policy is frozen (same model classes and
hyperparameters retrained on each world's own data; no re-selection or re-tuning).
Outputs: experiments/multiworld/{design.csv, sims.csv, audit.csv}.   Run: python -m ml.experiments.multiworld [n_worlds] [reps]
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ml.common.config import EXPERIMENTS, ROOT

CONFIRM = os.environ.get("SCBB_STUDY") == "confirm"   # second, pre-registered confirmation study (new seeds, new draws)
OUT = EXPERIMENTS / ("confirmation" if CONFIRM else "multiworld")
WORK = Path(os.environ.get("SCBB_WORLDS", ROOT / ".worlds"))
SEED0, LHS_SEED = (2001, 2027) if CONFIRM else (1001, 2026)
RANGES = dict(obs_t2=(0.25, 0.65), obs_t3=(0.05, 0.30), overhead=(0, 50000), penalty=(0.05, 0.30), interruption=(25000, 150000),
              duration=(30, 90), spare_mult=(0.5, 1.5), risk_mult=(0.5, 2.0))
BASE = dict(obs_t2=0.45, obs_t3=0.15, overhead=25000, penalty=0.15, interruption=75000, duration=60, spare_mult=1.0, risk_mult=1.0)


def lhs(n, seed=None):
    seed = LHS_SEED if seed is None else seed
    rng = np.random.default_rng(seed)
    cols = {}
    for k, (lo, hi) in RANGES.items():
        u = (rng.permutation(n) + rng.random(n)) / n
        v = lo + u * (hi - lo)
        cols[k] = np.round(v).astype(int) if k in ("overhead", "interruption", "duration") else np.round(v, 4)
    d = pd.DataFrame(cols)
    d.insert(0, "seed", np.arange(SEED0, SEED0 + n))
    return d


def sh(cmd, cwd, env, log):
    with open(log, "a") as f:
        r = subprocess.run(cmd, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed in {cwd}; see {log}")


def run_world(args):
    row, reps = args
    w = WORK / f"w{int(row['seed'])}"
    done = w / "experiments" / "multiworld" / "sim_joint.csv"
    if done.exists():
        return str(w)
    shutil.rmtree(w, ignore_errors=True)
    (w / "experiments").mkdir(parents=True)
    shutil.copytree(ROOT / "ml", w / "ml", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(EXPERIMENTS / "scenario_assumptions.json", w / "experiments")
    env = dict(os.environ, PYTHONPATH=str(w), SCBB_SEED=str(int(row["seed"])), SCBB_OBS_T2=str(row["obs_t2"]), SCBB_OBS_T3=str(row["obs_t3"]),
               SCBB_FAST="1", PYTHONWARNINGS="ignore", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    log = w / "pipeline.log"
    py = sys.executable
    for m in ["ml.data_generation.generate_synthetic", "ml.data_engineering.features_supplier", "ml.experiments.exp1_supplier_risk",
              "ml.experiments.exp2a_link_prediction"]:
        sh([py, "-m", m], w, env, log)
    sh([py, "-m", "ml.experiments.multiworld_sim", "--audit"], w, env, log)
    base_econ = {k: BASE[k] for k in ("overhead", "penalty", "interruption", "duration", "spare_mult", "risk_mult")}
    joint_econ = {k: (float(row[k]) if k in ("penalty", "spare_mult", "risk_mult") else int(row[k])) for k in base_econ}
    if CONFIRM:
        sh([py, "-m", "ml.experiments.multiworld_sim", "--tag", "joint", "--confirm", "--reps", str(reps), "--econ", json.dumps(joint_econ)], w, env, log)
    else:
        sh([py, "-m", "ml.experiments.multiworld_sim", "--tag", "base", "--reps", str(reps), "--econ", json.dumps(base_econ)], w, env, log)
        sh([py, "-m", "ml.experiments.multiworld_sim", "--tag", "joint", "--reps", str(reps), "--econ", json.dumps(joint_econ)], w, env, log)
    return str(w)


def collect(design):
    sims, aud = [], []
    for _, row in design.iterrows():
        w = WORK / f"w{int(row['seed'])}" / "experiments" / "multiworld"
        for tag in ("base", "joint"):
            f = w / f"sim_{tag}.csv"
            if f.exists():
                d = pd.read_csv(f)
                d.insert(0, "econ", tag)
                d.insert(0, "seed", int(row["seed"]))
                sims.append(d)
        if (w / "audit.json").exists():
            aud.append({**json.loads((w / "audit.json").read_text()), "seed": int(row["seed"])})
    pd.concat(sims).to_csv(OUT / "sims.csv.gz", index=False, compression="gzip")
    pd.DataFrame(aud).to_csv(OUT / "audit.csv", index=False)


def main(n=24, reps=100, workers=4):
    OUT.mkdir(parents=True, exist_ok=True)
    design = lhs(n)
    design.to_csv(OUT / "design.csv", index=False)
    with ProcessPoolExecutor(workers) as ex:
        for w in ex.map(run_world, [(r, reps) for _, r in design.iterrows()]):
            print("done", w, flush=True)
    collect(design)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(n=int(a[0]) if a else 24, reps=int(a[1]) if len(a) > 1 else 100)
