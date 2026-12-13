"""Runs every experiment in the paper and writes CSV files to results/.

    python run_experiments.py            # full run (~15 min on 8 cores)
    python run_experiments.py --quick    # small smoke test
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
import ilp  # noqa: E402
from annealing import anneal  # noqa: E402
from heuristics import HEURISTICS, is_feasible, n_pms  # noqa: E402
from instances import GENERATORS  # noqa: E402

TIME_LIMIT = 60.0
SIZES = [20, 40, 60, 80, 100, 150, 200]
SEEDS = range(5)
SA_RUNS = range(3)      # independent SA runs per instance
REPEATS = range(3)      # repeated ILP solves in the warm-start check
ABL_SIZES = [20, 30, 40]
# (linking, symmetry, cardinality)
ABL_VARIANTS = {"full": (True, True, True), "no-card": (True, True, False),
                "no-sym": (True, False, True), "no-link": (False, True, True)}


def sorted_instance(cls, n, seed, return_raw=False):
    """VMs sorted by non-increasing cpu + mem (the order used by the ILP)."""
    inst = GENERATORS[cls](n, seed)
    order = np.argsort(-(inst.cpu + inst.mem), kind="stable")
    if return_raw:
        return inst.cpu[order], inst.mem[order], inst.cpu, inst.mem
    return inst.cpu[order], inst.mem[order]


def main_job(args):
    cls, n, seed, tl = args
    cpu, mem, raw_cpu, raw_mem = sorted_instance(cls, n, seed, return_raw=True)
    row = {"class": cls, "n": n, "seed": seed,
           "L1": ilp.volume_bound(cpu, mem),
           "Lcard": ilp.cardinality_bound(cpu, mem)}
    # Heuristics see the VMs in generation (arrival) order; FFD/BFD sort
    # internally, FF does not.
    for name, h in HEURISTICS.items():
        t0 = time.perf_counter()
        a = h(raw_cpu, raw_mem)
        row[f"{name}_time"] = time.perf_counter() - t0
        assert is_feasible(a, raw_cpu, raw_mem)
        row[name] = n_pms(a)
    ffd_sorted = HEURISTICS["FFD"](cpu, mem)  # same packing, sorted indices
    m = n_pms(ffd_sorted)
    assert m == row["FFD"]
    row["LP"] = ilp.lp_relaxation(cpu, mem, m)
    r = ilp.solve(cpu, mem, m, time_limit=tl, start=ffd_sorted)
    if r.assign is not None:
        assert is_feasible(r.assign, cpu, mem)
    row.update(ILP=r.n_pms, ILP_bound=r.bound, ILP_time=r.time,
               ILP_status=r.status)
    row["LB"] = max(row["L1"], row["Lcard"], int(np.ceil(r.bound - 1e-6)))
    return row


def ablation_job(args):
    cls, n, seed, variant, tl = args
    cpu, mem = sorted_instance(cls, n, seed)
    linking, symmetry, card = ABL_VARIANTS[variant]
    m = n_pms(HEURISTICS["FFD"](cpu, mem))
    r = ilp.solve(cpu, mem, m, time_limit=tl, linking=linking,
                  symmetry=symmetry, cardinality=card)
    return {"class": cls, "n": n, "seed": seed, "variant": variant,
            "ILP": r.n_pms, "bound": r.bound, "time": r.time,
            "status": r.status,
            "LP": ilp.lp_relaxation(cpu, mem, m, linking, symmetry, card)}


def sa_job(args):
    cls, n, seed, run_id, tl = args
    inst = GENERATORS[cls](n, seed)
    lb = max(ilp.volume_bound(inst.cpu, inst.mem),
             ilp.cardinality_bound(inst.cpu, inst.mem))
    a, t, t_best = anneal(inst.cpu, inst.mem, lb, tl, seed=1000 * seed + run_id)
    assert is_feasible(a, inst.cpu, inst.mem)
    return {"class": cls, "n": n, "seed": seed, "run": run_id,
            "SA": n_pms(a), "SA_time": t, "SA_best_time": t_best}


def repeat_job(args):
    """Same uniform instance solved repeatedly, with and without warm start."""
    cls, n, seed, warm, rep, tl = args
    cpu, mem = sorted_instance(cls, n, seed)
    start = HEURISTICS["FFD"](cpu, mem)
    r = ilp.solve(cpu, mem, n_pms(start), time_limit=tl,
                  start=start if warm else None)
    return {"class": cls, "n": n, "seed": seed, "warm": warm, "rep": rep,
            "ILP": r.n_pms, "bound": r.bound, "time": r.time,
            "status": r.status}


def run(jobs, fn, workers, out):
    rows = []
    with ProcessPoolExecutor(workers) as ex:
        for k, row in enumerate(ex.map(fn, jobs), 1):
            rows.append(row)
            print(f"[{out}] {k}/{len(jobs)} {row['class']} n={row['n']} "
                  f"seed={row['seed']}", flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--only", choices=["main", "ablation", "sa", "repeat"])
    a = p.parse_args()
    os.makedirs("results", exist_ok=True)
    sizes, seeds, tl = (([20, 40], range(2), 10.0) if a.quick
                        else (SIZES, SEEDS, TIME_LIMIT))
    abl_sizes = [20] if a.quick else ABL_SIZES

    experiments = {
        "main": (main_job, [(c, n, s, tl) for c in GENERATORS
                            for n in sizes for s in seeds]),
        "sa": (sa_job, [(c, n, s, r, tl) for c in GENERATORS
                        for n in sizes for s in seeds for r in SA_RUNS]),
        "ablation": (ablation_job, [(c, n, s, v, tl)
                                    for c in ("uniform", "anticorr")
                                    for n in abl_sizes for s in seeds
                                    for v in ABL_VARIANTS]),
        "repeat": (repeat_job, [("uniform", 40, s, w, r, tl) for s in seeds
                                for w in (True, False) for r in REPEATS]),
    }
    for name, (fn, jobs) in experiments.items():
        if a.only in (None, name):
            run(jobs, fn, a.workers, f"results/{name}.csv")
