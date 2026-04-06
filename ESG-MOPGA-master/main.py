import os
import json
import time
import pandas as pd
import numpy as np

from problems import get_problem
from algorithms.mopga import run_mopga
from algorithms.runners import run_nsga2, run_moead, run_mopso
from metrics.performance import compute_hypervolume, compute_igd, compute_spacing, compute_spread
from utils.visualization import plot_pareto_fronts

# Experiment Configuration
PROBLEMS = ["uf1", "uf2", "uf3", "uf4", "uf5", "uf6", "uf7", "uf8", "uf9", "uf10"] 
ALGORITHMS = {
    "MOPGA": run_mopga,
    "NSGA-II": run_nsga2,
    "MOEA/D": run_moead,
    "MOPSO-CD": run_mopso,
}
POP_SIZE = 100
GENERATIONS = 150
RUNS = 2 # Reduced for demo, increase for research
SEEDS = [101, 202, 303, 404, 505][:RUNS]

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

def run_experiment(problems=PROBLEMS, algorithms=ALGORITHMS, pop_size=POP_SIZE, generations=GENERATIONS, runs=RUNS):
    summary = []
    
    for prob_name in problems:
        print(f"\n{'='*20} Problem: {prob_name.upper()} {'='*20}")
        try:
            problem = get_problem(prob_name, n_var=30)
        except Exception as e:
            print(f"Error loading problem {prob_name}: {e}")
            continue
            
        problem_results = {}
        
        for alg_name, alg_fn in algorithms.items():
            hv_list, igd_list, sp_list, spread_list, time_list = [], [], [], [], []
            best_pareto = None
            best_hv = -1.0
            
            for r in range(runs):
                seed = SEEDS[r]
                print(f"Running {alg_name} (Run {r+1}/{runs}, Seed {seed})...")
                
                start_time = time.time()
                pareto = alg_fn(problem, pop_size, generations, seed=seed)
                end_time = time.time()
                
                # Metrics
                hv = compute_hypervolume(pareto)
                igd = compute_igd(pareto, problem)
                sp = compute_spacing(pareto)
                spread = compute_spread(pareto, problem)
                exec_time = end_time - start_time
                
                hv_list.append(hv)
                igd_list.append(igd)
                sp_list.append(sp)
                spread_list.append(spread)
                time_list.append(exec_time)
                
                if hv > best_hv:
                    best_hv = hv
                    best_pareto = pareto
            
            # Aggregate stats
            avg_hv = np.mean(hv_list)
            avg_igd = np.mean(igd_list)
            avg_sp = np.mean(sp_list)
            avg_spread = np.mean(spread_list)
            avg_time = np.mean(time_list)
            
            print(f"Result {alg_name} -> HV: {avg_hv:.4f}, IGD: {avg_igd:.4f}, Spread: {avg_spread:.4f}, Time: {avg_time:.2f}s")
            
            summary.append({
                "Problem": prob_name,
                "Algorithm": alg_name,
                "Avg HV": avg_hv,
                "Avg IGD": avg_igd,
                "Avg Spacing": avg_sp,
                "Avg Spread": avg_spread,
                "Avg Time (s)": avg_time
            })
            
            problem_results[alg_name] = best_pareto
            
        # Visualization for the current problem
        plot_path = os.path.join(RESULTS_DIR, f"{prob_name}_pareto.png")
        true_front = None
        try:
            true_front = problem.pareto_front()
        except:
            pass
        plot_pareto_fronts(prob_name.upper(), problem_results, true_front=true_front, save_path=plot_path)

    # Save summary to CSV
    df = pd.DataFrame(summary)
    csv_path = os.path.join(RESULTS_DIR, "experiment_summary.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nExperiment complete. Summary saved to {csv_path}")
    
    return summary

if __name__ == "__main__":
    run_experiment()
