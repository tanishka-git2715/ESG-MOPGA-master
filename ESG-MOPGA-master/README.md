# ESG-MOPGA: Multi-Objective Phototropic Growth Algorithm with CEC Benchmarks

This repository contains the implementation of the **Multi-Objective Phototropic Growth Algorithm (MOPGA)**, extended to support the **CEC 2009 Multi-Objective (UF1–UF10)** benchmark test suite.

## Project Structure

The project has been refactored into a modular architecture:

- `algorithms/`: Core algorithm logic and runners for comparison.
  - `mopga.py`: Multi-Objective Phototropic Growth Algorithm.
  - `runners.py`: Wrappers for NSGA-II, MOEA/D, and MOPSO-CD.
- `problems/`: Benchmark suite definitions.
  - `zdt.py`: ZDT1–ZDT4 wrapper.
  - `cec.py`: Manual implementation of CEC 2009 UF1–UF10 problems.
  - `__init__.py`: Unified `get_problem(name)` interface.
- `metrics/`: Performance evaluation metrics.
  - `performance.py`: Hypervolume (HV), Inverted Generational Distance (IGD), and Spread (Δ).
- `utils/`: Utility functions.
  - `visualization.py`: 2D and 3D Pareto front plotting.
- `main.py`: Central experiment runner.
- `results/`: Directory containing generated Pareto front plots and `experiment_summary.csv`.

## CEC Benchmarks Support

The following UF problems from the CEC 2009 suite are now supported:
- **UF1 - UF7**: 2-objective optimization problems.
- **UF8 - UF10**: 3-objective optimization problems.

Each problem is configurable with a custom number of decision variables (`n_var`), defaulting to 30 as per the standard benchmark specification.

## Usage

### Running Experiments
To run the full suite of experiments (MOPGA vs NSGA-II, MOEA/D, MOPSO-CD):
```bash
python main.py
```
This will generate Pareto front plots and a performance summary CSV in the `results/` directory.

### Getting a Single Problem
```python
from problems import get_problem
problem = get_problem("uf1", n_var=30)
```

## Metrics
The project uses `pymoo` indicators for robust evaluation:
- **Hypervolume (HV)**: Measures both convergence and diversity. Supports 2D and 3D.
- **Inverted Generational Distance (IGD)**: Measures the distance between the true Pareto front and the obtained front.
- **Spread (Δ)**: Evaluates the distribution of the obtained front.

## Visualization
Pareto fronts are automatically plotted for each problem. The tool supports:
- **2D Scatter Plots**: For ZDT and UF1–UF7.
- **3D Scatter Plots**: For UF8–UF10.
