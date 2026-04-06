import warnings
import numpy as np
from problems import get_problem
from algorithms.mopga import run_mopga
from algorithms.runners import run_nsga2, run_moead, run_mopso
from metrics.performance import compute_hypervolume, compute_igd, compute_spread

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

def print_table():
    with open("table.txt", "w", encoding="utf-8") as f:
        f.write("Benchmark results\n")
        f.write("="*80 + "\n\n")

        problems = [f"uf{i}" for i in range(1, 11)]
        algorithms = {
            "MOPGA": run_mopga,
            "NSGA-II": run_nsga2,
            "MOEA/D": run_moead,
            "MOPSO": run_mopso,
        }

        pop_size = 50
        generations = 30
        seed = 42

        for p in problems:
            f.write(p.upper() + "\n")
            try:
                problem = get_problem(p, n_var=30)
                
                for alg_name, alg_fn in algorithms.items():
                    pareto = alg_fn(problem, pop_size=pop_size, generations=generations, seed=seed)
                    
                    hv = compute_hypervolume(pareto)
                    igd = compute_igd(pareto, problem)
                    sp = compute_spread(pareto, problem)
                    
                    f.write(f"{alg_name:<8} -> HV: {hv:.6f}, IGD: {igd:.6f}, SP: {sp:.6f}\n")
            except Exception as e:
                f.write(f"Error evaluating {p.upper()}: {e}\n")
            f.write("\n")
        f.write("="*80 + "\n")

if __name__ == "__main__":
    print_table()
