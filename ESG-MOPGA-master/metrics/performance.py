import numpy as np
from pymoo.indicators.igd import IGD
from pymoo.indicators.hv import HV
from pymoo.indicators.spacing import SpacingIndicator

def compute_hypervolume(F, ref_point=None):
    """
    Compute hypervolume for a Pareto front approximation.
    If ref_point is None, it's automatically determined (not recommended for comparison).
    """
    if F is None or len(F) == 0:
        return 0.0

    F = np.asarray(F, dtype=float)
    if F.ndim == 1:
        F = F.reshape(1, -1)

    n_obj = F.shape[1]
    if ref_point is None:
        # Default reference point: max values + 10% buffer
        ref_point = np.max(F, axis=0) + 0.1 * (np.max(F, axis=0) - np.min(F, axis=0) + 1e-6)
    
    ref_point = np.asarray(ref_point, dtype=float)
    
    try:
        indicator = HV(ref_point=ref_point)
        return float(indicator(F))
    except Exception as e:
        print(f"Hypervolume calculation error: {e}")
        return 0.0

def compute_igd(F, problem):
    """Compute the Inverted Generational Distance using the problem's true Pareto front."""
    if F is None or len(F) == 0:
        return float('inf')

    F = np.asarray(F, dtype=float)
    try:
        # Some pymoo problems provide the true front
        true_front = problem.pareto_front()
        if true_front is None:
            return float('nan')
            
        igd_indicator = IGD(true_front)
        return float(igd_indicator(F))
    except:
        return float('nan')

def compute_spacing(F):
    """
    Compute the spacing metric (diversity) for a Pareto front approximation.
    Smaller values indicate more uniform distribution.
    """
    if F is None or len(F) == 0:
        return float('inf')

    F = np.asarray(F, dtype=float)
    if F.shape[0] < 2:
        return float("inf")
    
    try:
        spacing_indicator = SpacingIndicator()
        return float(spacing_indicator(F))
    except:
        return float('inf')

def compute_spread(F, problem=None):
    """
    Compute the spread metric (Delta).
    For 2 objectives, it's the standard Delta metric.
    For >2 objectives, it's the generalized spread.
    """
    if F is None or len(F) == 0:
        return float('inf')
        
    F = np.asarray(F, dtype=float)
    if F.shape[0] < 2:
        return float("inf")
        
    # Using Spacing as a proxy if Spread is not easily available for all dimensions
    # or implement standard Delta for 2D.
    if F.shape[1] == 2:
        # Standard Delta for 2D
        sorted_F = F[np.argsort(F[:, 0])]
        d = np.sqrt(np.sum(np.diff(sorted_F, axis=0)**2, axis=1))
        d_mean = np.mean(d)
        
        # d_f and d_l (distances to extreme points of true front if available)
        # For simplicity, we use the distances to the extremes of the approximation
        # unless problem.pareto_front() is available.
        try:
            pf = problem.pareto_front()
            if pf is not None:
                pf_sorted = pf[np.argsort(pf[:, 0])]
                df = np.sqrt(np.sum((sorted_F[0] - pf_sorted[0])**2))
                dl = np.sqrt(np.sum((sorted_F[-1] - pf_sorted[-1])**2))
            else:
                df, dl = 0.0, 0.0
        except:
            df, dl = 0.0, 0.0
            
        numerator = df + dl + np.sum(np.abs(d - d_mean))
        denominator = df + dl + (len(d)) * d_mean
        return float(numerator / denominator)
    else:
        # For >2D, fallback to spacing
        return compute_spacing(F)
