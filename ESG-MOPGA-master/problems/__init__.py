from .zdt import get_zdt_problem
from .cec import get_cec_problem

def get_problem(name, **kwargs):
    """
    Unified interface to get a benchmark problem by name.
    Supported prefixes: 'zdt', 'uf'.
    Example: get_problem('zdt1'), get_problem('uf1', n_var=30)
    """
    name = name.lower().strip()
    if name.startswith("zdt"):
        return get_zdt_problem(name)
    elif name.startswith("uf"):
        return get_cec_problem(name, **kwargs)
    else:
        # Try direct pymoo get_problem if not matched
        try:
            from pymoo.problems import get_problem as pymoo_get_problem
            return pymoo_get_problem(name, **kwargs)
        except:
            raise ValueError(f"Unknown problem: {name}")
