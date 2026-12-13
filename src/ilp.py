"""Integer linear programming model for VM placement (2-D vector bin packing).

    min   sum_j y_j
    s.t.  sum_j x_ij = 1                      for all VMs i         (assignment)
          sum_i c_i x_ij <= y_j               for all PMs j         (CPU capacity)
          sum_i r_i x_ij <= y_j               for all PMs j         (RAM capacity)
          x_ij <= y_j                         for all i, j          (linking, optional)
          sum_i x_ij <= k_max y_j             for all PMs j         (cardinality, optional)
          y_j >= y_{j+1}                      for all j             (symmetry, optional)
          x_ij = 0                            for j > i             (symmetry, optional)
          x_ij, y_j in {0, 1}
"""
import time
from dataclasses import dataclass

import numpy as np
import pulp


class WarmHiGHS(pulp.HiGHS):
    """PuLP's HiGHS interface without warm start support: this subclass hands
    the current variable values (e.g. the FFD packing) to HiGHS as the
    starting incumbent before branch and cut begins."""

    def actualSolve(self, lp):
        import highspy
        self.createAndConfigureSolver(lp)
        self.buildSolverModel(lp)
        cols = sorted(lp.variables(), key=lambda v: v.index)
        start = highspy.HighsSolution()
        start.col_value = [float(v.varValue or 0.0) for v in cols]
        start.value_valid = True
        lp.solverModel.setSolution(start)
        self.callSolver(lp)
        status, sol_status = self.findSolutionValues(lp)
        lp.assignStatus(status, sol_status)
        return status


@dataclass
class ILPResult:
    status: str
    n_pms: float          # best integer objective found (nan if none)
    bound: float          # best proven lower bound from branch and bound
    gap: float            # relative MIP gap reported by the solver
    time: float           # wall-clock seconds
    assign: np.ndarray | None


def build(cpu, mem, m: int, linking=True, symmetry=True, cardinality=True,
          relax=False):
    n = len(cpu)
    cat = pulp.LpContinuous if relax else pulp.LpBinary
    prob = pulp.LpProblem("vm_placement", pulp.LpMinimize)
    J = range(m)
    k_max = max_items_per_pm(cpu, mem)
    x = {(i, j): pulp.LpVariable(f"x_{i}_{j}", 0, 1, cat)
         for i in range(n) for j in J if not (symmetry and j > i)}
    y = [pulp.LpVariable(f"y_{j}", 0, 1, cat) for j in J]

    prob += pulp.lpSum(y)
    for i in range(n):
        prob += pulp.lpSum(x[i, j] for j in J if (i, j) in x) == 1
    for j in J:
        col = [i for i in range(n) if (i, j) in x]
        prob += pulp.lpSum(cpu[i] * x[i, j] for i in col) <= y[j]
        prob += pulp.lpSum(mem[i] * x[i, j] for i in col) <= y[j]
        if linking:
            for i in col:
                prob += x[i, j] <= y[j]
        if cardinality:
            prob += pulp.lpSum(x[i, j] for i in col) <= k_max * y[j]
        if symmetry and j + 1 < m:
            prob += y[j] >= y[j + 1]
    return prob, x, y


def canonical(assign) -> np.ndarray:
    """Relabel PMs by the smallest VM index they host, so that a packing
    satisfies the symmetry-breaking constraints (VMs must be pre-sorted)."""
    first = {}
    for i, j in enumerate(assign):
        first.setdefault(j, len(first))
    return np.array([first[j] for j in assign])


def solve(cpu, mem, m: int, time_limit=60.0, linking=True, symmetry=True,
          cardinality=True, threads=1, start=None) -> ILPResult:
    """Solve the ILP with HiGHS. `m` is an upper bound on the number of PMs
    (we use the FFD solution, which is always feasible). `start` is an
    optional feasible assignment used as the initial incumbent."""
    prob, x, y = build(cpu, mem, m, linking, symmetry, cardinality)
    if start is not None:
        start = canonical(start)
        for (i, j), v in x.items():
            v.setInitialValue(1 if start[i] == j else 0)
        used = set(start.tolist())
        for j, v in enumerate(y):
            v.setInitialValue(1 if j in used else 0)
    cls = WarmHiGHS if start is not None else pulp.HiGHS
    solver = cls(msg=False, timeLimit=time_limit, threads=threads)
    t0 = time.perf_counter()
    prob.solve(solver)
    elapsed = time.perf_counter() - t0
    info = prob.solverModel.getInfo()
    status = prob.solverModel.modelStatusToString(prob.solverModel.getModelStatus())

    assign = None
    obj = np.nan
    if info.primal_solution_status == 2:  # feasible solution available
        obj = round(pulp.value(prob.objective))
        assign = np.full(len(cpu), -1, dtype=int)
        for (i, j), v in x.items():
            if v.value() is not None and v.value() > 0.5:
                assign[i] = j
    return ILPResult(status, obj, info.mip_dual_bound, info.mip_gap, elapsed, assign)


def lp_relaxation(cpu, mem, m: int, linking=True, symmetry=True,
                  cardinality=True) -> float:
    prob, _, _ = build(cpu, mem, m, linking, symmetry, cardinality, relax=True)
    # HiGHS keeps one thread scheduler per process, so every solve must
    # request the same thread count (1) as the MIP solves.
    prob.solve(pulp.HiGHS(msg=False, threads=1))
    return pulp.value(prob.objective)


def volume_bound(cpu, mem) -> int:
    """L1 = max(ceil(sum c), ceil(sum r)), the trivial lower bound."""
    return int(max(np.ceil(cpu.sum() - 1e-9), np.ceil(mem.sum() - 1e-9)))


def max_items_per_pm(cpu, mem) -> int:
    """k_max: no PM can host more VMs than the k smallest demands allow, in
    CPU, in RAM, and in the aggregate CPU + RAM <= 2."""
    k = len(cpu)
    for arr in (np.sort(cpu), np.sort(mem), np.sort(cpu + mem) / 2):
        k = min(k, int(np.searchsorted(np.cumsum(arr), 1 + 1e-9, side="right")))
    return max(k, 1)


def cardinality_bound(cpu, mem) -> int:
    """L_card = ceil(n / k_max)."""
    return int(np.ceil(len(cpu) / max_items_per_pm(cpu, mem)))
