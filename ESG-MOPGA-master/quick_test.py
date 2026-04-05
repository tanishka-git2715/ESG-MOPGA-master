from problems import get_problem
from algorithms.mopga import run_mopga
from metrics.performance import compute_hypervolume
import numpy as np

def quick_test():
    print("Quick Test...")
    problem = get_problem("zdt1")
    print("Running MOPGA for 5 generations...")
    pareto = run_mopga(problem, pop_size=50, generations=5, seed=1)
    print(f"Pareto shape: {pareto.shape}")
    hv = compute_hypervolume(pareto)
    print(f"Hypervolume: {hv}")

if __name__ == "__main__":
    quick_test()
