import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np

def plot_pareto_fronts(problem_name, algorithm_fronts, true_front=None, save_path=None, show=False):
    """
    Plot the Pareto fronts for various algorithms for a given problem.
    Supports 2D and 3D fronts.
    """
    # Check if there's any data to plot
    if not algorithm_fronts and true_front is None:
        print("No Pareto front data available to plot.")
        return

    # Check dimensionality
    if algorithm_fronts:
        first_front = next(iter(algorithm_fronts.values()))
        if first_front is None or first_front.size == 0:
            n_obj = 2 # Default fallback
        else:
            n_obj = first_front.shape[1]
    elif true_front is not None:
        n_obj = true_front.shape[1]
    else:
        return
        
    fig = plt.figure(figsize=(10, 8))
    
    if n_obj == 2:
        ax = fig.add_subplot(111)
        
        # Plot True Pareto Front if available
        if true_front is not None:
            sorted_idx = np.argsort(true_front[:, 0])
            ax.plot(true_front[sorted_idx, 0], true_front[sorted_idx, 1], 
                    'k--', label="True Pareto Front", alpha=0.5, linewidth=1.5)
        
        for alg_name, front in algorithm_fronts.items():
            if front is not None and front.size > 0:
                # Sort 2D front for cleaner plotting
                sorted_idx = np.argsort(front[:, 0])
                ax.scatter(front[sorted_idx, 0], front[sorted_idx, 1], label=alg_name, alpha=0.7, s=20)
                # Drawing a line between points to show continuity if it's a small front
                if len(front) < 100:
                    ax.plot(front[sorted_idx, 0], front[sorted_idx, 1], alpha=0.3)
        ax.set_xlabel("Objective 1 (f1)")
        ax.set_ylabel("Objective 2 (f2)")
    elif n_obj == 3:
        ax = fig.add_subplot(111, projection='3d')
        
        # Plot True Pareto Front if available
        if true_front is not None:
            ax.scatter(true_front[:, 0], true_front[:, 1], true_front[:, 2], 
                       c='grey', s=5, label="True Pareto Front", alpha=0.2)
            
        for alg_name, front in algorithm_fronts.items():
            if front is not None and front.size > 0:
                ax.scatter(front[:, 0], front[:, 1], front[:, 2], label=alg_name, alpha=0.7, s=20)
        ax.set_xlabel("f1")
        ax.set_ylabel("f2")
        ax.set_zlabel("f3")
    else:
        print(f"Visualization not supported for {n_obj} objectives.")
        plt.close(fig)
        return

    plt.title(f"Pareto Front approximation: {problem_name}")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
        
    if show:
        plt.show()
    else:
        plt.close()
