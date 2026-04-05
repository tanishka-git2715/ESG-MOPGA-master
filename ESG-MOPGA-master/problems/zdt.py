import numpy as np
from pymoo.problems import get_problem


def get_zdt_problem(name):
    """Return the requested ZDT benchmark problem by name."""
    if not isinstance(name, str):
        raise ValueError("Problem name must be a string.")

    key = name.strip().lower()
    supported = {
        "zdt1": "zdt1",
        "zdt2": "zdt2",
        "zdt3": "zdt3",
        "zdt4": "zdt4",
    }

    if key not in supported:
        raise ValueError(f"Unsupported ZDT problem '{name}'. Supported names: {list(supported)}")

    problem = get_problem(supported[key])
    return problem
