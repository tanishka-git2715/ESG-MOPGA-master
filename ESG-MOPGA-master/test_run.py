from problems import get_problem
import numpy as np

def test_cec():
    print("Testing CEC Problem Initialization...")
    for i in range(1, 11):
        name = f"uf{i}"
        try:
            problem = get_problem(name, n_var=30)
            print(f"Problem {name.upper()}: n_obj={problem.n_obj}, n_var={problem.n_var}")
            
            # Test evaluation
            x = np.random.rand(5, 30)
            # Clip x to bounds
            x = problem.xl + x * (problem.xu - problem.xl)
            out = {}
            problem._evaluate(x, out)
            f = out["F"]
            print(f"  Evaluation shape: {f.shape}")
            if np.any(np.isnan(f)):
                print(f"  WARNING: NaN detected in {name}")
        except Exception as e:
            print(f"  FAILED {name}: {e}")

if __name__ == "__main__":
    test_cec()
