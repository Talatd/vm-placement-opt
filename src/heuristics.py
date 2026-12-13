"""Greedy baselines for two-dimensional vector bin packing.

Each function returns `assign`, an int array where assign[i] is the PM index
of VM i. PMs have capacity (1, 1).
"""
import numpy as np

EPS = 1e-9


def _pack(order, cpu, mem, best_fit: bool) -> np.ndarray:
    assign = np.full(len(cpu), -1, dtype=int)
    load_c, load_m = [], []
    for i in order:
        best, best_slack = -1, np.inf
        for j in range(len(load_c)):
            if load_c[j] + cpu[i] <= 1 + EPS and load_m[j] + mem[i] <= 1 + EPS:
                if not best_fit:
                    best = j
                    break
                slack = (1 - load_c[j] - cpu[i]) + (1 - load_m[j] - mem[i])
                if slack < best_slack:
                    best, best_slack = j, slack
        if best == -1:
            load_c.append(0.0)
            load_m.append(0.0)
            best = len(load_c) - 1
        load_c[best] += cpu[i]
        load_m[best] += mem[i]
        assign[i] = best
    return assign


def first_fit(cpu, mem):
    """First Fit in arrival order (online baseline)."""
    return _pack(range(len(cpu)), cpu, mem, best_fit=False)


def ffd(cpu, mem):
    """First Fit Decreasing, VMs sorted by cpu + mem."""
    return _pack(np.argsort(-(cpu + mem), kind="stable"), cpu, mem, best_fit=False)


def bfd(cpu, mem):
    """Best Fit Decreasing: PM with least remaining (cpu + mem) slack."""
    return _pack(np.argsort(-(cpu + mem), kind="stable"), cpu, mem, best_fit=True)


HEURISTICS = {"FF": first_fit, "FFD": ffd, "BFD": bfd}


def n_pms(assign) -> int:
    return len(np.unique(assign))


def is_feasible(assign, cpu, mem) -> bool:
    if (assign < 0).any():
        return False
    for j in np.unique(assign):
        on = assign == j
        if cpu[on].sum() > 1 + 1e-6 or mem[on].sum() > 1 + 1e-6:
            return False
    return True
