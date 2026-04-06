from problems import get_problem
from algorithms.mopga import run_mopga
from metrics.performance import compute_hypervolume, compute_igd, compute_spread
import numpy as np

def quick_test():
    print("Quick Test for CEC Benchmark...")
    prob_name = "uf1"
    problem = get_problem(prob_name, n_var=30)
    print(f"Problem: {prob_name.upper()}")
    print("Running MOPGA for 10 generations...")
    pareto = run_mopga(problem, pop_size=50, generations=10, seed=1)
    
    print(f"Pareto shape: {pareto.shape}")
    hv = compute_hypervolume(pareto)
    igd = compute_igd(pareto, problem)
    spread = compute_spread(pareto, problem)
    
    print(f"HV: {hv:.4f}")
    print(f"IGD: {igd:.4f}")
    print(f"Spread: {spread:.4f}")
    
    if np.isnan(igd):
        print("ERROR: IGD is still NaN!")
    else:
        print("SUCCESS: IGD is now valid.")

if __name__ == "__main__":
    quick_test()
