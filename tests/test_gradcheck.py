import numpy as np
import pytest

from experiments.gradcheck_utils import numerical_gradient, relative_error

X = np.array([[0.5, -1.2, 2.0], [1.5, -0.7, 0.9]])


def sum_of_squares(x):
    return np.sum(x**2)


def test_gradient_of_sum_of_squares():
    grad = numerical_gradient(sum_of_squares, X.copy())
    assert grad.shape == X.shape
    assert relative_error(2 * X, grad) <= 1e-6


def test_gradient_of_sum_of_sines():
    grad = numerical_gradient(lambda x: np.sum(np.sin(x)), X.copy())
    assert relative_error(np.cos(X), grad) <= 1e-6


def test_difference_is_central_not_forward():
    # For x^2, central is exact up to rounding; forward is off by eps (1e-3).
    grad = numerical_gradient(sum_of_squares, X.copy(), eps=1e-3)
    np.testing.assert_allclose(grad, 2 * X, rtol=0, atol=1e-8)


def test_input_is_restored_exactly():
    x = X.copy()
    numerical_gradient(sum_of_squares, x)
    np.testing.assert_array_equal(x, X)


def test_works_on_non_contiguous_view():
    x = X.copy().T  # shape (3, 2), not C-contiguous
    grad = numerical_gradient(sum_of_squares, x)
    assert relative_error(2 * X.T, grad) <= 1e-6


def test_rejects_float32():
    with pytest.raises(TypeError):
        numerical_gradient(sum_of_squares, X.astype(np.float32))


@pytest.mark.parametrize(
    "analytic, numeric, expected",
    [(1.0, 1.0, 0.0), (1.0, 3.0, 0.5), (0.0, 0.0, 0.0)],
)
def test_relative_error_known_values(analytic, numeric, expected):
    result = relative_error(np.array([analytic]), np.array([numeric]))
    assert result == pytest.approx(expected)


def test_relative_error_reports_the_worst_element():
    assert relative_error(np.array([1.0, 1.0]), np.array([1.0, 3.0])) == pytest.approx(0.5)