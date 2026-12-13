"""Instance generators for the two-dimensional (CPU, RAM) VM placement problem.

All demands are expressed as fractions of a single physical machine (PM)
capacity, so every PM has capacity (1.0, 1.0).
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Instance:
    name: str
    cpu: np.ndarray  # shape (n,), normalised CPU demand of each VM
    mem: np.ndarray  # shape (n,), normalised RAM demand of each VM

    @property
    def n(self) -> int:
        return len(self.cpu)


# PM model used for the "catalog" class: 64 vCPU, 256 GiB RAM.
PM_VCPU, PM_GIB = 64, 256

# VM types modelled after the general-purpose / compute / memory-optimised
# families offered by public clouds: (vCPU, GiB RAM, sampling weight).
VM_CATALOG = [
    (2, 8, 0.20), (4, 16, 0.20), (8, 32, 0.12), (16, 64, 0.05),   # general
    (2, 4, 0.10), (4, 8, 0.08), (8, 16, 0.06), (16, 32, 0.03),    # compute
    (2, 16, 0.06), (4, 32, 0.05), (8, 64, 0.03), (16, 128, 0.02), # memory
]


def uniform(n: int, seed: int) -> Instance:
    """Independent CPU and RAM demands, U[0.05, 0.5]."""
    rng = np.random.default_rng(seed)
    return Instance(f"uniform-n{n}-s{seed}",
                    rng.uniform(0.05, 0.5, n), rng.uniform(0.05, 0.5, n))


def anticorrelated(n: int, seed: int) -> Instance:
    """CPU-heavy VMs are RAM-light and vice versa (hard for greedy packing)."""
    rng = np.random.default_rng(seed)
    cpu = rng.uniform(0.05, 0.5, n)
    mem = np.clip(0.55 - cpu + rng.uniform(-0.05, 0.05, n), 0.05, 0.5)
    return Instance(f"anticorr-n{n}-s{seed}", cpu, mem)


def catalog(n: int, seed: int) -> Instance:
    """VMs drawn from a discrete cloud instance-type catalogue."""
    rng = np.random.default_rng(seed)
    w = np.array([t[2] for t in VM_CATALOG])
    idx = rng.choice(len(VM_CATALOG), size=n, p=w / w.sum())
    cpu = np.array([VM_CATALOG[k][0] / PM_VCPU for k in idx])
    mem = np.array([VM_CATALOG[k][1] / PM_GIB for k in idx])
    return Instance(f"catalog-n{n}-s{seed}", cpu, mem)


GENERATORS = {"uniform": uniform, "anticorr": anticorrelated, "catalog": catalog}
