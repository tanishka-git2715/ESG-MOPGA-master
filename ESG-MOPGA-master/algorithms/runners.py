import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.moo.moead import MOEAD
from pymoo.algorithms.moo.mopso_cd import MOPSO_CD
from pymoo.optimize import minimize
from pymoo.util.ref_dirs import get_reference_directions

def run_nsga2(problem, pop_size, generations, seed=1):
    """Run the NSGA-II algorithm and return the final Pareto front objective values."""
    algorithm = NSGA2(pop_size=pop_size)
    result = minimize(
        problem,
        algorithm,
        termination=('n_gen', generations),
        seed=seed,
        verbose=False,
    )
    return result.F

def run_moead(problem, pop_size, generations, seed=1):
    """Run the MOEA/D algorithm and return the final Pareto front objective values."""
    # Use pymoo's built-in reference directions getter
    # DAS-DENNIS can struggle with exact pop_size, so we need to handle that mapping if necessary
    # For 2-obj, we can just use uniform spacing.
    if problem.n_obj == 2:
        ref_dirs = get_reference_directions("das-dennis", n_dim=2, n_partitions=pop_size-1)
    else:
        # For 3-obj, pick a reasonable number of partitions that gets close to pop_size
        # Approximately Partition map: p=12 -> 91, p=13 -> 105, p=19 -> 210
        p = 12 if pop_size <= 100 else 19
        ref_dirs = get_reference_directions("das-dennis", n_dim=problem.n_obj, n_partitions=p)
        
    algorithm = MOEAD(ref_dirs, n_neighbors=min(20, len(ref_dirs)))
    result = minimize(
        problem,
        algorithm,
        termination=('n_gen', generations),
        seed=seed,
        verbose=False,
    )
    return result.F

def run_mopso(problem, pop_size, generations, seed=1):
    """Run the MOPSO-CD algorithm and return the final Pareto front objective values."""
    algorithm = MOPSO_CD(pop_size=pop_size)
    result = minimize(
        problem,
        algorithm,
        termination=('n_gen', generations),
        seed=seed,
        verbose=False,
    )
    return result.F
