# Energy-Aware VM Placement as Two-Dimensional Vector Bin Packing

Code for the Optimization Theory term project. The project places virtual machines (VMs)
on as few physical machines (PMs) as possible without exceeding CPU or RAM
capacity. It formulates the problem as an integer linear program (ILP),
strengthens the ILP with a cardinality cut, and compares it with greedy
heuristics (FF, FFD, BFD), simulated annealing (SA) and lower bounds (volume, cardinality, LP relaxation).

## Layout

```
src/instances.py     instance generators (uniform, anti-correlated, cloud catalogue)
src/heuristics.py    First Fit, First Fit Decreasing, Best Fit Decreasing + feasibility check
src/annealing.py     simulated annealing baseline
src/ilp.py           ILP model (PuLP + HiGHS), LP relaxation, lower bounds
run_experiments.py   runs every experiment -> results/{main,sa,ablation,repeat}.csv
make_figures.py      builds every figure and table -> figures/, tables/
make_graphical_abstract.py  builds figures/graphical_abstract.{pdf,png}
```

## Reproduce

```bash
python -m venv .venv
.venv/Scripts/activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python run_experiments.py       # full run, about 15 min on 8 cores
python make_figures.py
python make_graphical_abstract.py
```

`python run_experiments.py --quick` runs a small smoke test. It overwrites `results/`,
so run it in a copy of the repository. `--only main|sa|ablation|repeat` runs one experiment.
All instances are generated from fixed seeds. ILP and SA each use one core and a
60 s limit, so runs that hit the limit can differ slightly between machines.
