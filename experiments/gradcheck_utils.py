"""Finite-difference gradient checking. float64 only."""
import numpy as np

def numerical_gradient(f, x, eps=1e-6):
    """Central-difference gradient of a scalar function f at x.
    
    Input Shape: x is any shape, float64. f(x) returns a scalar.
    Output shape: same as x.
    x is changed during the loop and restored exactly before returning.
    """
    if x.dtype != np.float64:
        raise TypeError(f"gradcheck needs float64, got {x.dtype}")
    grad = np.zeros_like(x)
    for index in np.ndindex(x.shape):
        original = x[index]
        x[index] = original + eps
        f_plus = f(x)
        x[index] = original - eps
        f_minus = f(x)
        x[index] = original
        grad[index] = (f_plus - f_minus) / (2 * eps)
    return grad

def relative_error(analytic, numeric):
    """max over elements of |a - n| / max(1e-8, |a| + |n|)."""
    denominator = np.maximum(1e-8, np.abs(analytic) + np.abs(numeric))
    return float(np.max(np.abs(analytic - numeric) / denominator))