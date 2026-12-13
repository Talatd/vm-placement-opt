"""Simulated annealing baseline for two-dimensional vector bin packing.

Starting from the FFD packing with K PMs, the search repeatedly tries to find
a packing with K - 1 PMs. For a fixed number of PMs, capacity violations are
allowed but penalised; the cost is the total overload

    f = sum_j max(0, cpu_load_j - 1) + max(0, ram_load_j - 1),

so f = 0 means that a feasible packing has been found. A move relocates one VM
or swaps two VMs. Each annealing cycle cools geometrically from T0 to T1; the
search restarts from T0 until the time budget is used or K reaches a lower
bound supplied by the caller.
"""
import math
import random
import time

import numpy as np

from heuristics import ffd, n_pms

T0, T1 = 0.05, 0.0005
STEPS_PER_VM = 5000  # length of one cooling cycle = STEPS_PER_VM * n
TOL = 1e-9


def _anneal(cpu, mem, assign, k, rng, deadline):
    """One cooling cycle with k PMs. Returns (success, assign)."""
    n = len(cpu)
    lc, lm = [0.0] * k, [0.0] * k
    for i, j in enumerate(assign):
        lc[j] += cpu[i]
        lm[j] += mem[i]

    def over(c, m):
        return (c - 1.0 if c > 1.0 else 0.0) + (m - 1.0 if m > 1.0 else 0.0)

    cost = sum(over(lc[j], lm[j]) for j in range(k))
    steps = STEPS_PER_VM * n
    block = 200
    alpha = (T1 / T0) ** (block / steps)
    temp = T0
    rnd, exp = rng.random, math.exp
    for s in range(steps):
        if s % block == 0:
            temp = T0 * alpha ** (s // block)
            if time.perf_counter() > deadline:
                return False, assign
        i = int(rnd() * n)
        a = assign[i]
        if rnd() < 0.5:  # relocate VM i to PM b
            b = int(rnd() * k)
            if a == b:
                continue
            h, dc, dm = -1, cpu[i], mem[i]
        else:            # swap VMs i and h
            h = int(rnd() * n)
            b = assign[h]
            if a == b:
                continue
            dc, dm = cpu[i] - cpu[h], mem[i] - mem[h]
        ca, ma, cb, mb = lc[a] - dc, lm[a] - dm, lc[b] + dc, lm[b] + dm
        delta = (over(ca, ma) + over(cb, mb)
                 - over(lc[a], lm[a]) - over(lc[b], lm[b]))
        if delta <= 0 or rnd() < exp(-delta / temp):
            lc[a], lm[a], lc[b], lm[b] = ca, ma, cb, mb
            assign[i] = b
            if h >= 0:
                assign[h] = a
            cost += delta
            if cost < TOL and sum(over(lc[j], lm[j]) for j in range(k)) < TOL:
                return True, assign
    return False, assign


def anneal(cpu, mem, lower_bound: int, time_limit=60.0, seed=0):
    """Returns (assign, seconds used, seconds until the best packing)."""
    t0 = time.perf_counter()
    deadline = t0 + time_limit
    rng = random.Random(seed)
    best = ffd(cpu, mem)
    t_best = time.perf_counter() - t0
    c, m = cpu.tolist(), mem.tolist()
    while n_pms(best) > lower_bound and time.perf_counter() < deadline:
        k = n_pms(best) - 1
        # Empty the least loaded PM and spread its VMs at random.
        load = np.bincount(best, weights=cpu + mem)
        drop = int(load.argmin())
        start = [int(j) - (j > drop) if j != drop else rng.randrange(k)
                 for j in best]
        ok = False
        while not ok and time.perf_counter() < deadline:
            ok, start = _anneal(c, m, start, k, rng, deadline)
        if ok:
            best = np.array(start)
            t_best = time.perf_counter() - t0
    return best, time.perf_counter() - t0, t_best
