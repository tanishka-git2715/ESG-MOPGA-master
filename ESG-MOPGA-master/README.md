# ESG-MOPGA: Multi-Objective Phototropic Growth Algorithm with CEC Benchmarks

This repository contains the implementation of the **Multi-Objective Phototropic Growth Algorithm (MOPGA)**, extended to support the **CEC 2009 Multi-Objective (UF1–UF10)** benchmark test suite. The project is designed for ESG (Environmental, Social, and Governance) portfolio optimization research, providing a modular framework for comparing evolutionary algorithms.

## 🧩 Project Structure

The project follows a modular architecture for research-level clarity and easy extension:

- `algorithms/`: Core algorithm logic and runners.
  - `mopga.py`: Implementation of the Multi-Objective Phototropic Growth Algorithm.
  - `runners.py`: Wrappers for standard benchmarks like **NSGA-II**, **MOEA/D**, and **MOPSO-CD**.
- `problems/`: Benchmark suite definitions and unified interface.
  - `zdt.py`: Support for ZDT1–ZDT4.
  - `cec.py`: Implementation of CEC 2009 UF1–UF10 problems with true Pareto fronts.
  - `__init__.py`: Abstraction layer providing a unified `get_problem(name)` interface.
- `metrics/`: Performance evaluation indicators.
  - `performance.py`: Implementation of **Hypervolume (HV)**, **Inverted Generational Distance (IGD)**, and **Spread (Δ)**.
- `utils/`: Utility functions for analysis.
  - `visualization.py`: 2D and 3D Pareto front plotting with true reference fronts.
- `main.py`: Central experiment runner for large-scale benchmarks.
- `results/`: Directory containing generated Pareto front plots and `experiment_summary.csv`.

## 🚀 CEC Benchmarks Support

The following UF problems from the CEC 2009 suite are supported with their respective true Pareto fronts for precise IGD calculation:
- **UF1 - UF7**: 2-objective optimization problems.
- **UF8 - UF10**: 3-objective optimization problems.

Each problem is configurable with a custom number of decision variables (`n_var`), defaulting to 30 as per the standard benchmark specification.

## 🛠️ Usage

### Running the Full Benchmark Suite
To run the full suite of experiments comparing MOPGA against NSGA-II, MOEA/D, and MOPSO-CD:
```bash
python main.py
```
This generates:
1. **Pareto Front Plots**: Visualization of algorithm performance vs. the true front in `results/`.
2. **Performance Summary**: A detailed CSV file (`experiment_summary.csv`) containing averaged metrics across all runs.

### Getting a Single Problem
```python
from problems import get_problem
problem = get_problem("uf1", n_var=30)
```

## 📊 Performance Metrics

The framework uses `pymoo` indicators for robust scientific evaluation:
- **Hypervolume (HV)**: Measures both convergence and diversity. Supports 2D and 3D.
- **Inverted Generational Distance (IGD)**: Measures the distance between the true Pareto front and the obtained front. (Lower is better).
- **Spread (Δ)**: Evaluates the distribution and uniformity of the obtained front. (Lower is better).

## 📈 Visualization

The visualization tool automatically handles dimensionality:
- **2D Scatter Plots**: For ZDT and UF1–UF7, with a dashed line representing the true Pareto front.
- **3D Scatter Plots**: For UF8–UF10, with grey point clouds representing the true surface.

---
*Created for Research in Multi-Objective Optimization and ESG Portfolio Management.*