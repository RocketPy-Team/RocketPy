"""Unit tests for the Function class. Each method in tis module tests an
individual method of the Function class. The tests are made on both the
expected behaviour and the return instances."""

import warnings
import weakref

import matplotlib as plt
import numpy as np
import pytest

from rocketpy import Function
from rocketpy.mathutils._calc.polation_nd import LinearNDPolation
from rocketpy.mathutils.function import SourceType

plt.rcParams.update({"figure.max_open_warning": 0})


@pytest.mark.parametrize("a", [-1, 0, 0.5, 1, 2, 2.5, 3.5, 4, 5])
@pytest.mark.parametrize("b", [-1, 0, 0.5, 1, 2, 2.5, 3.5, 4, 5])
def test_integral_linear_interpolation(linearly_interpolated_func, a, b):
    """Test the integral method of the Function class.

    Parameters
    ----------
    linear_func : rocketpy.Function
        A Function object created from a list of values.
    """
    # Test integral
    assert isinstance(linearly_interpolated_func.integral(a, b, numerical=True), float)
    assert np.isclose(
        linearly_interpolated_func.integral(a, b, numerical=False),
        linearly_interpolated_func.integral(a, b, numerical=True),
        atol=1e-3,
    )


@pytest.mark.parametrize("func", ["linear_func", "spline_interpolated_func"])
@pytest.mark.parametrize("a", [-1, -0.5, 0, 0.5, 1, 2, 2.5, 3.5, 4, 5])
@pytest.mark.parametrize("b", [-1, -0.5, 0, 0.5, 1, 2, 2.5, 3.5, 4, 5])
def test_integral_spline_interpolation(request, func, a, b):
    """Test the integral method of the Function class.

    Parameters
    ----------
    spline_func : rocketpy.Function
        A Function object created from a list of values.
    a : float
        Lower limit of the integral.
    b : float
        Upper limit of the integral.
    """
    # Test integral
    # Get the function from the fixture
    func = request.getfixturevalue(func)
    assert np.isclose(
        func.integral(a, b, numerical=False),
        func.integral(a, b, numerical=True),
        atol=1e-3,
    )


@pytest.mark.parametrize(
    "func_input, derivative_input, expected_derivative",
    [
        (1, 0, 0),  # Test case 1: Function(1)
        (lambda x: x, 0, 1),  # Test case 2: Function(lambda x: x)
        (lambda x: x**2, 1, 2),  # Test case 3: Function(lambda x: x**2)
    ],
)
def test_differentiate(func_input, derivative_input, expected_derivative):
    """Test the differentiate method of the Function class.

    Parameters
    ----------
    func_input : function
        A function object created from a list of values.
    derivative_input : int
        Point at which to differentiate.
    expected_derivative : float
        Expected value of the derivative.
    """
    func = Function(func_input)
    assert isinstance(func.differentiate(derivative_input), float)
    assert np.isclose(func.differentiate(derivative_input), expected_derivative)


@pytest.mark.parametrize(
    "func_input, derivative_input, expected_first_derivative",
    [
        (1, 0, 0),  # Test case 1: Function(1)
        (lambda x: x, 0, 1),  # Test case 2: Function(lambda x: x)
        (lambda x: x**2, 1, 2),  # Test case 3: Function(lambda x: x**2)
        (lambda x: -(x**3), 2, -12),  # Test case 4: Function(lambda x: -x**3)
    ],
)
def test_differentiate_complex_step(
    func_input, derivative_input, expected_first_derivative
):
    """Test the differentiate_complex_step method of the Function class.

    Parameters
    ----------
    func_input : function
        A function object created from a list of values.
    derivative_input : int
        Point at which to differentiate.
    expected_derivative : float
        Expected value of the derivative.
    """
    func = Function(func_input)
    assert isinstance(func.differentiate_complex_step(x=derivative_input), float)
    assert np.isclose(
        func.differentiate_complex_step(x=derivative_input, order=1),
        expected_first_derivative,
    )


@pytest.mark.parametrize(
    "interpolation", ["linear", "polynomial", "spline", "akima", "pchip"]
)
def test_differentiate_complex_step_1d_array_source(interpolation):
    """Complex-step differentiation supports every 1-D interpolator."""
    # Arrange
    source = np.column_stack((np.arange(4.0), np.arange(4.0) ** 2))
    func = Function(source, interpolation=interpolation, extrapolation="natural")
    point = 1.5
    expected_derivative = func._evaluator.derivative(point)

    # Act
    derivative = func.differentiate_complex_step(point)

    # Assert
    assert derivative == pytest.approx(expected_derivative)


def test_differentiate_complex_step_float32_no_nan_or_warning():
    """float32 scalar results do not underflow dx to 0 and produce NaN on NumPy 2."""
    # Scalar fast paths (validate=False) normalize NumPy scalars to Python float
    for func in (Function(0.0) + np.float32(0), np.float32(0) + Function(0.0)):
        assert isinstance(func.source, float)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            assert func.differentiate_complex_step(1.0) == 0.0

    # Non-scalar Functions returning float32 (e.g. GenericMotor coast inertia)
    func_callable = Function(lambda _x: np.float32(5.0))
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert func_callable.differentiate_complex_step(1.0) == 0.0

    # Non-constant cases catch silent perturbation underflow to 0.0
    cases = [
        (Function(lambda t: t**2) + np.float32(1), 3.0, 6.0),
        (Function(lambda t: t**2) * np.float32(2), 3.0, 12.0),
        (Function(lambda t: np.float32(5) * t), 3.0, 5.0),
        (Function(lambda t: t**2), np.float32(3), 6.0),
    ]
    for func, point, expected in cases:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            assert func.differentiate_complex_step(point) == pytest.approx(
                expected, rel=1e-6
            )

    scaled = Function(lambda t: t**2) * np.float32(2)
    assert scaled.differentiate(3.0) == pytest.approx(12.0, rel=1e-3)
    assert scaled.differentiate(3.0, order=2) == pytest.approx(4.0, rel=1e-3)


def test_get_value():
    """Tests the get_value method of the Function class.
    Both with respect to return instances and expected behaviour.
    """
    func = Function(lambda x: 2 * x)
    assert isinstance(func.get_value(1), (int, float))


@pytest.mark.parametrize("vectorized_callable", [False, True])
def test_get_value_1d_callable_preserves_batched_complex_values(
    vectorized_callable,
):
    """Complex batches retain their imaginary component for 1-D callables."""
    # Arrange
    func = Function(lambda x: x**2, vectorized_callable=vectorized_callable)
    points = np.array([1 + 2j, 2 + 3j])

    # Act
    values = func.get_value(points)

    # Assert
    assert np.iscomplexobj(values)
    assert values == pytest.approx(points**2)


@pytest.mark.parametrize("vectorized_callable", [False, True])
def test_get_value_nd_callable_preserves_batched_complex_values(
    vectorized_callable,
):
    """Complex batches retain their imaginary component for N-D callables."""
    # Arrange
    func = Function(
        lambda x, y: x**2 + y,
        inputs=["x", "y"],
        vectorized_callable=vectorized_callable,
    )
    x_points = np.array([1 + 2j, 2 + 3j])
    y_points = np.array([3.0, 4.0])

    # Act
    values = func.get_value(x_points, y_points)

    # Assert
    assert np.iscomplexobj(values)
    assert values == pytest.approx(x_points**2 + y_points)


@pytest.mark.parametrize(
    "interpolation", ["linear", "polynomial", "spline", "akima", "pchip"]
)
@pytest.mark.parametrize("point_count", [2, 10])
def test_get_value_1d_array_preserves_batched_complex_step(interpolation, point_count):
    """All 1-D interpolators preserve short and vectorized complex batches."""
    # Arrange
    source = np.column_stack((np.arange(4.0), np.arange(4.0) ** 2))
    func = Function(source, interpolation=interpolation, extrapolation="natural")
    real_points = np.linspace(1.1, 1.9, point_count)
    step = 1e-100
    complex_points = real_points + step * 1j
    expected_derivatives = func._evaluator.derivative(real_points)

    # Act
    values = func.get_value(complex_points)

    # Assert
    assert np.iscomplexobj(values)
    assert np.imag(values) / step == pytest.approx(expected_derivatives)


def test_get_value_1d_array_complex_batch_uses_real_part_for_interval_lookup():
    """Scalar and vector complex queries select the same interval at a knot."""
    # Arrange
    func = Function(
        [(0.0, 0.0), (1.0, 1.0), (2.0, 4.0)],
        interpolation="linear",
        extrapolation="natural",
    )
    step = 1e-100
    points = np.full(10, 1.0 + step * 1j)

    # Act
    derivatives = np.imag(func.get_value(points)) / step

    # Assert
    assert derivatives == pytest.approx(np.ones(10))


@pytest.mark.parametrize("interpolation", ["linear", "shepard", "rbf"])
def test_get_value_scattered_nd_array_rejects_complex_coordinates(interpolation):
    """Scattered N-D interpolators reject scalar and batched complex inputs."""
    # Arrange
    source = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 2.0],
        ]
    )
    func = Function(source, interpolation=interpolation, extrapolation="natural")
    error_message = "Complex coordinates are not supported"

    # Act / Assert
    with pytest.raises(TypeError, match=error_message):
        func.get_value(0.25 + 1e-100j, 0.25)
    with pytest.raises(TypeError, match=error_message):
        func.get_value(np.array([0.25 + 1e-100j]), np.array([0.25]))


@pytest.mark.parametrize("extrapolation", ["natural", "constant", "zero"])
def test_get_value_regular_grid_rejects_complex_coordinates(extrapolation):
    """Regular-grid interpolation rejects scalar and batched complex inputs."""
    # Arrange
    axes = [np.array([0.0, 1.0]), np.array([0.0, 1.0])]
    grid_data = np.array([[0.0, 1.0], [1.0, 2.0]])
    func = Function(
        (axes, grid_data),
        interpolation="regular_grid",
        extrapolation=extrapolation,
    )
    error_message = "Complex coordinates are not supported"

    # Act / Assert
    with pytest.raises(TypeError, match=error_message):
        func.get_value(0.25 + 1e-100j, 0.25)
    with pytest.raises(TypeError, match=error_message):
        func.get_value(np.array([0.25 + 1e-100j]), np.array([0.25]))


def test_get_value_complex_constant_preserves_scalar_and_batched_values():
    """Complex constant sources construct and evaluate without losing dtype."""
    # Arrange
    func = Function(1 + 2j)
    points = np.array([0.0, 1.0])

    # Act
    scalar_value = func.get_value(0.0)
    batch_values = func.get_value(points)

    # Assert
    assert scalar_value == 1 + 2j
    assert np.iscomplexobj(batch_values)
    assert batch_values == pytest.approx(np.array([1 + 2j, 1 + 2j]))


def test_get_value_treats_zero_dimensional_numpy_arrays_as_scalars():
    """NumPy 0-D arrays expose __iter__, but Function should treat them as scalars."""
    func = Function([(0, 0), (1, 2), (2, 4)], interpolation="linear")
    scalar_arg = np.array(1.0)

    assert np.isclose(func.get_value(scalar_arg), 2.0)
    assert np.isclose(func.get_value_opt(scalar_arg), 2.0)
    assert Function(3.0).get_value(scalar_arg) == 3.0


@pytest.mark.parametrize("shape", [(2, 2), (2, 5)])
def test_get_value_1d_array_preserves_multidimensional_batch_shape(shape):
    """Sampled 1-D evaluation preserves batch shape on both threshold paths."""
    # Arrange
    func = Function([(0.0, 1.0), (1.0, 3.0), (2.0, 5.0)], interpolation="linear")
    points = np.linspace(0.0, 2.0, np.prod(shape)).reshape(shape)
    expected = 2.0 * points + 1.0

    # Act
    values = func.get_value(points)
    optimized_values = func.get_value_opt(points)

    # Assert
    assert values.shape == shape
    assert optimized_values.shape == shape
    assert values == pytest.approx(expected)
    assert optimized_values == pytest.approx(expected)


def test_get_value_1d_nonvectorized_callable_flattens_and_restores_batch_shape():
    """Plain 1-D callables receive scalar values from multidimensional batches."""

    # Arrange
    def scalar_source(x):
        assert np.ndim(x) == 0
        return 2.0 * x + 1.0

    func = Function(scalar_source)
    points = np.arange(6.0).reshape(2, 3)

    # Act
    values = func.get_value(points)

    # Assert
    assert values.shape == points.shape
    assert values == pytest.approx(2.0 * points + 1.0)


@pytest.mark.parametrize("source_type", ["callable", "scattered", "regular_grid"])
def test_get_value_nd_preserves_broadcast_shape(source_type):
    """N-D callable and sampled Functions restore the broadcast input shape."""
    # Arrange
    if source_type == "callable":
        func = Function(lambda x, y: x + 2.0 * y, inputs=["x", "y"])
    elif source_type == "scattered":
        source = np.array(
            [
                [0.0, 0.0, 0.0],
                [0.0, 1.0, 2.0],
                [1.0, 0.0, 1.0],
                [1.0, 1.0, 3.0],
            ]
        )
        func = Function(source, interpolation="linear", extrapolation="constant")
    else:
        axes = [np.array([0.0, 1.0]), np.array([0.0, 1.0])]
        grid_data = np.array([[0.0, 2.0], [1.0, 3.0]])
        func = Function((axes, grid_data), interpolation="regular_grid")

    x_points = np.array([[0.2], [0.8]])
    y_points = np.array([[0.1, 0.4, 0.7]])
    expected = x_points + 2.0 * y_points

    # Act
    values = func.get_value(x_points, y_points)
    optimized_values = func.get_value_opt(x_points, y_points)

    # Assert
    assert values.shape == expected.shape
    assert optimized_values.shape == expected.shape
    assert values == pytest.approx(expected)
    assert optimized_values == pytest.approx(expected)


def test_evaluator_exposes_cached_dispatch_closures():
    """Function construction reuses the evaluator's cached dispatch closures."""
    # Arrange
    func = Function([(0.0, 0.0), (1.0, 1.0)], interpolation="linear")

    # Act / Assert
    assert func._array_evaluate is func._evaluator.expose()
    assert func._array_evaluate_scalar is func._evaluator.expose_scalar()
    assert func._array_evaluate_vector is func._evaluator.expose_vector()


def test_get_value_opt_does_not_keep_function_alive():
    """The optimized dispatch closure does not create a Function reference cycle."""
    # Arrange
    func = Function([(0.0, 0.0), (1.0, 1.0)], interpolation="linear")
    function_reference = weakref.ref(func)

    # Act
    del func

    # Assert
    assert function_reference() is None


def test_vectorized_callable_opt_in_and_arithmetic_propagation():
    """Callable vectorization is opt-in and propagates through safe arithmetic."""
    calls = {"count": 0}

    def vectorized_source(x):
        calls["count"] += 1
        return np.asarray(x) * 2

    vectorized = Function(vectorized_source, vectorized_callable=True)
    plain = Function(lambda x: x * 2)
    points = np.array([1.0, 2.0, 3.0])

    assert np.array_equal(vectorized.get_value(points), np.array([2.0, 4.0, 6.0]))
    assert calls["count"] == 1

    calls["count"] = 0
    assert np.array_equal((vectorized + 1).get_value(points), np.array([3.0, 5.0, 7.0]))
    assert calls["count"] == 1

    calls["count"] = 0
    assert np.array_equal(
        (vectorized + plain).get_value(points), np.array([4.0, 8.0, 12.0])
    )
    assert calls["count"] == len(points)

    array_func = Function([(1, 10), (2, 20), (3, 30)], interpolation="linear")
    calls["count"] = 0
    assert np.array_equal(
        (vectorized + array_func).get_value(points), np.array([12.0, 24.0, 36.0])
    )
    assert calls["count"] == 1

    calls["count"] = 0
    assert np.array_equal(
        (vectorized + array_func).get_value(points.tolist()),
        np.array([12.0, 24.0, 36.0]),
    )
    assert calls["count"] == 1


def test_get_value_broadcasts_nd_scalar_and_vector_inputs():
    """ND evaluation should treat any vector argument as a batch."""
    func = Function(lambda x, y: x + y, inputs=["x", "y"])
    result = func.get_value(1.0, np.array([2.0, 3.0]))

    assert np.array_equal(result, np.array([3.0, 4.0]))


def test_regular_grid_get_value_opt_broadcasts_scalar_and_vector_inputs():
    """Regular-grid fast evaluation should also broadcast mixed ND inputs."""
    grid_data = np.array([[0.0, 1.0], [10.0, 11.0]])
    func = Function.from_grid(
        grid_data,
        [np.array([0.0, 1.0]), np.array([0.0, 1.0])],
        interpolation="Regular_Grid",
        extrapolation="Natural",
    )

    # The former name is read as the linear interpolation on the grid
    assert func.is_regular_grid
    assert func.get_interpolation_method() == "linear"
    assert func.get_extrapolation_method() == "natural"
    assert np.array_equal(
        func.get_value(1.0, np.array([0.0, 1.0])), np.array([10.0, 11.0])
    )
    assert np.array_equal(
        func.get_value_opt(1.0, np.array([0.0, 1.0])), np.array([10.0, 11.0])
    )


def test_interpolation_and_extrapolation_names_are_normalized():
    """Supported method names should be case-insensitive without changing behavior."""
    func = Function(
        [(0, 0), (1, 1), (2, 2)],
        interpolation="Linear",
        extrapolation="Natural",
    )

    assert func.get_interpolation_method() == "linear"
    assert func.get_extrapolation_method() == "natural"
    assert np.isclose(func.get_value(-1), -1.0)


def test_1d_array_source_internal_data_is_sorted():
    """For 1-D array sources, source, domain and image should share sorted order."""
    func = Function([(2, 4), (0, 0), (1, 1)], interpolation="linear")

    assert np.array_equal(func.source[:, 0], np.array([0.0, 1.0, 2.0]))
    assert np.array_equal(func._domain[:, 0], np.array([0.0, 1.0, 2.0]))
    assert np.array_equal(func._image, np.array([0.0, 1.0, 4.0]))


def test_nd_callable_negation_does_not_require_eval():
    """ND callable negation should preserve behavior with a normal closure."""
    func = Function(lambda x, y: x + 2 * y, inputs=["x", "y"])

    assert (-func).get_value(1.0, 2.0) == -5.0


def test_vectorized_constant_extrapolation_integrals():
    """Constant extrapolation definite integrals should accept vector bounds."""
    func = Function(
        [(0, 0), (1, 1)],
        interpolation="linear",
        extrapolation="constant",
    )

    assert np.allclose(func._evaluator.integral(np.array([-2.0, -1.0])), [0.0, 0.0])
    assert np.allclose(func._evaluator.integral(np.array([1.0, 2.0])), [0.5, 1.5])


def test_integral_function_at_dataset_points():
    """With datapoints=None the integral is evaluated at the dataset points
    that are inside the limits, and at the limits."""
    func = Function([(0, 0), (1, 2), (4, 2)], interpolation="linear")

    full = func.integral_function(datapoints=None)
    partial = func.integral_function(lower=0.5, upper=3, datapoints=None)

    assert np.allclose(full.source, [(0, 0), (1, 1), (4, 7)])
    assert np.allclose(partial.source, [(0.5, 0), (1, 0.75), (3, 4.75)])


def test_integral_function_at_dataset_points_is_linear_between_them():
    """The integral must not oscillate between unevenly spaced points."""
    func = Function([(0, 0), (1, 0), (1.01, 5), (3, 5)], interpolation="linear")

    integral = func.integral_function(datapoints=None)

    assert np.isclose(integral(0.5), 0)
    assert np.isclose(integral(2), 0.025 + 0.99 * 5)


def test_integral_function_at_dataset_points_with_a_step():
    """A repeated point is a step, and the integral has one value there."""
    func = Function([(0, 0), (1, 0), (1, 3), (3, 3)], interpolation="linear")

    integral = func.integral_function(datapoints=None)

    assert np.allclose(integral.source, [(0, 0), (1, 0), (3, 6)])


def test_identity_function():
    """Tests the identity_function method of the Function class.
    Both with respect to return instances and expected behaviour.
    """

    func = Function(lambda x: x**2)
    assert isinstance(func.identity_function(), Function)


def test_derivative_function():
    """Tests the derivative_function method of the Function class.
    Both with respect to return instances and expected behaviour.
    """
    square = Function(lambda x: x**2)
    assert isinstance(square.derivative_function(), Function)


def test_integral():
    """Tests the integral method of the Function class.
    Both with respect to return instances and expected behaviour.
    """

    zero_func = Function(0)
    assert isinstance(zero_func.integral(2, 4, numerical=True), float)
    assert zero_func.integral(2, 4, numerical=True) == 0

    square = Function(lambda x: x**2)
    assert isinstance
    assert square.integral(2, 4, numerical=True) == -square.integral(
        4, 2, numerical=True
    )
    assert square.integral(2, 4, numerical=False) == -square.integral(
        4, 2, numerical=False
    )


def test_integral_function():
    """Tests the integral_function method of the Function class.
    Both with respect to return instances and expected behaviour.
    """
    zero_func = Function(0)
    assert isinstance(zero_func, Function)


@pytest.mark.parametrize(
    "x, y, z",
    [
        (0, 0, 11.22540929),
        (1, 2, 10),
        (2, 3, 15.272727273),
        (3, 4, 20),
        (4, 5, 24.727272727),
        (5, 6, 30),
        (10, 10, 25.7201184),
    ],
)
def test_get_value_opt(x, y, z):
    """Test the get_value_opt method of the Function class. Currently only tests
    a 2D function with shepard interpolation method. The tests are made on
    points that are present or not in the source array.

    Parameters
    ----------
    x : scalar
        The x-coordinate.
    y : scalar
        The y-coordinate.
    z : float
        The expected interpolated value at (x, y).
    """
    x_data = np.array([1.0, 3.0, 5.0])
    y_data = np.array([2.0, 4.0, 6.0])
    z_data = np.array([10.0, 20.0, 30.0])
    source = np.column_stack((x_data, y_data, z_data))
    func = Function(source, interpolation="shepard", extrapolation="natural")
    assert isinstance(func.get_value_opt(x, y), float)
    assert np.isclose(func.get_value_opt(x, y), z, atol=1e-6)


@pytest.mark.parametrize("samples", [2, 50, 1000])
def test_set_discrete_mutator(samples):
    """Tests the set_discrete method of the Function class."""
    func = Function(lambda x: x**3)
    discretized_func = func.set_discrete(-10, 10, samples, mutate_self=True)

    assert isinstance(discretized_func, Function)
    assert isinstance(func, Function)
    assert discretized_func.source.shape == (samples, 2)
    assert func.source.shape == (samples, 2)


@pytest.mark.parametrize("samples", [2, 50, 1000])
def test_set_discrete_non_mutator(samples):
    """Tests the set_discrete method of the Function class.
    The mutator argument is set to False.
    """
    func = Function(lambda x: x**3)
    discretized_func = func.set_discrete(-10, 10, samples, mutate_self=False)

    assert isinstance(discretized_func, Function)
    assert isinstance(func, Function)
    assert discretized_func.source.shape == (samples, 2)
    assert callable(func.source)


def test_set_discrete_based_on_model_mutator(linear_func):
    """Tests the set_discrete_based_on_model method of the Function class.
    The mutator argument is set to True.
    """
    func = Function(lambda x: x**3)
    discretized_func = func.set_discrete_based_on_model(linear_func, mutate_self=True)

    assert isinstance(discretized_func, Function)
    assert isinstance(func, Function)
    assert discretized_func.source.shape == (4, 2)
    assert func.source.shape == (4, 2)


def test_set_discrete_based_on_model_non_mutator(linear_func):
    """Tests the set_discrete_based_on_model method of the Function class.
    The mutator argument is set to False.
    """
    func = Function(lambda x: x**3)
    discretized_func = func.set_discrete_based_on_model(linear_func, mutate_self=False)

    assert isinstance(discretized_func, Function)
    assert isinstance(func, Function)
    assert discretized_func.source.shape == (4, 2)
    assert callable(func.source)


source_array = np.array(
    [
        [-2, -4, -6],
        [-0.75, -1.5, -2.25],
        [0, 0, 0],
        [0, 1, 1],
        [0.5, 1, 1.5],
        [1.5, 1, 2.5],
        [2, 4, 6],
    ]
)
cropped_array = np.array([[-0.75, -1.5, -2.25], [0, 0, 0], [0, 1, 1], [0.5, 1, 1.5]])
clipped_array = np.array([[0, 0, 0], [0, 1, 1], [0.5, 1, 1.5]])


@pytest.mark.parametrize(
    "array3dsource, array3dcropped",
    [
        (source_array, cropped_array),
    ],
)
def test_crop_ndarray(array3dsource, array3dcropped):
    """Tests the functionality of crop method of the Function class.
    The source is initialized as a ndarray before cropping.
    """
    func = Function(array3dsource, inputs=["x1", "x2"], outputs="y")
    cropped_func = func.crop([(-1, 1), (-2, 2)])

    assert isinstance(func, Function)
    assert isinstance(cropped_func, Function)
    assert np.array_equal(cropped_func.source, array3dcropped)
    assert isinstance(cropped_func.source, type(func.source))


def test_crop_function():
    """Tests the functionality of crop method of the Function class.
    The source is initialized as a function before cropping.
    """
    func = Function(
        lambda x1, x2: np.sin(x1) * np.cos(x2), inputs=["x1", "x2"], outputs="y"
    )
    cropped_func = func.crop([(-1, 1), (-2, 2)])

    assert isinstance(func, Function)
    assert isinstance(cropped_func, Function)
    assert callable(func.source)
    assert callable(cropped_func.source)


def test_crop_constant():
    """Tests the functionality of crop method of the Function class.
    The source is initialized as a single integer constant before cropping.
    """
    func = Function(13)
    cropped_func = func.crop([(-1, 1)])

    assert isinstance(func, Function)
    assert isinstance(cropped_func, Function)
    assert func._source_type is SourceType.SCALAR
    assert func._scalar_value == 13.0
    assert cropped_func._source_type is SourceType.SCALAR
    assert cropped_func._scalar_value == 13.0


@pytest.mark.parametrize(
    "lower, upper",
    [
        (0.0, 3.0),
        (-1.0, 2.0),
    ],
)
def test_crop_1d_ndarray_values(lower, upper):
    """Test crop on a 1-D ndarray source removes out-of-range rows and
    preserves all in-range rows with correct values."""
    source = np.array([(x, x**2) for x in range(-2, 6)])
    func = Function(source)
    cropped = func.crop([(lower, upper)])

    assert isinstance(cropped, Function)
    assert np.all(cropped.source[:, 0] >= lower)
    assert np.all(cropped.source[:, 0] <= upper)
    # Check that all source rows within bounds are present
    expected = source[(source[:, 0] >= lower) & (source[:, 0] <= upper)]
    assert np.array_equal(cropped.source, expected)


@pytest.mark.parametrize(
    "x_lim, expected_dim0_bounds",
    [
        ([(-1.0, 1.0)], (-1.0, 1.0)),
        ([(0.0, 2.0)], (0.0, 2.0)),
    ],
)
def test_crop_callable_records_cropped_domain_1d(x_lim, expected_dim0_bounds):
    """Test that crop on a callable 1-D Function correctly records
    __cropped_domain__ so that subsequent set_discrete honours the bounds."""
    func = Function(lambda x: x**2)
    cropped = func.crop(x_lim)

    assert cropped.__cropped_domain__ is not None
    recorded = cropped.__cropped_domain__[0]
    assert recorded == expected_dim0_bounds


@pytest.mark.parametrize(
    "x_lim",
    [
        [(-1.0, 1.0), None],  # skip second dim
        [None, (-2.0, 2.0)],  # skip first dim
        [(-1.0, 1.0), (-2.0, 2.0)],  # both dims
    ],
)
def test_crop_callable_nd_partial(x_lim):
    """Test crop with None entries skips the corresponding dimension and
    only sets __cropped_domain__ for the non-None dims."""
    func = Function(lambda x1, x2: x1 + x2, inputs=["x1", "x2"])
    cropped = func.crop(x_lim)

    assert isinstance(cropped, Function)
    assert callable(cropped.source)
    domain = cropped.__cropped_domain__
    for i, lim in enumerate(x_lim):
        if lim is None:
            assert domain[i] is None
        else:
            assert domain[i] == lim


def test_crop_nd_ndarray_removes_out_of_range_rows():
    """Test crop on a 3-D ndarray source keeps only rows whose inputs are
    within all specified per-dimension ranges."""
    rng = np.random.default_rng(42)
    pts = rng.uniform(-3, 3, (200, 3))
    zs = pts[:, 0] + pts[:, 1] + pts[:, 2]
    source = np.column_stack([pts, zs])
    func = Function(source, inputs=["x", "y", "z"])

    x_lim = [(-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)]
    cropped = func.crop(x_lim)

    assert isinstance(cropped, Function)
    assert np.all(cropped.source[:, 0] >= -1.0)
    assert np.all(cropped.source[:, 0] <= 1.0)
    assert np.all(cropped.source[:, 1] >= -1.0)
    assert np.all(cropped.source[:, 1] <= 1.0)
    assert np.all(cropped.source[:, 2] >= -1.0)
    assert np.all(cropped.source[:, 2] <= 1.0)


@pytest.mark.parametrize(
    "bad_x_lim, exc_type",
    [
        ((-1, 1), TypeError),  # not a list
        ([(0, 1), (0, 1), (0, 1)], ValueError),  # too many dims for 2-D func
    ],
)
def test_crop_invalid_input_raises(bad_x_lim, exc_type):
    """Test that crop raises the appropriate error for invalid x_lim."""
    func = Function(lambda x, y: x + y, inputs=["x", "y"])
    with pytest.raises(exc_type):
        func.crop(bad_x_lim)


@pytest.mark.parametrize(
    "array3dsource, array3dclipped",
    [
        (source_array, clipped_array),
    ],
)
def test_clip_ndarray(array3dsource, array3dclipped):
    """Tests the functionality of clip method of the Function class.
    The source is initialized as a ndarray before clipping.
    """
    func = Function(array3dsource, inputs=["x1", "x2"], outputs="y")
    clipped_func = func.clip([(-2, 2)])

    assert isinstance(func, Function)
    assert isinstance(clipped_func, Function)
    assert np.array_equal(clipped_func.source, array3dclipped)
    assert isinstance(clipped_func.source, type(func.source))


def test_clip_function():
    """Tests the functionality of clip method of the Function class.
    The source is initialized as a function before clipping.
    """
    func = Function(lambda x: x**2, inputs="x", outputs="y")
    clipped_func = func.clip([(-1, 1)])

    assert isinstance(func, Function)
    assert isinstance(clipped_func, Function)
    assert callable(func.source)
    assert callable(clipped_func.source)


def test_clip_constant():
    """Tests the functionality of clip method of the Function class.
    The source is initialized as a single integer constant before clipping.
    """
    func = Function(1)
    clipped_func = func.clip([(-2, 2)])

    assert isinstance(func, Function)
    assert isinstance(clipped_func, Function)
    assert func._source_type is SourceType.SCALAR
    assert func._scalar_value == 1.0
    assert clipped_func._source_type is SourceType.SCALAR
    assert clipped_func._scalar_value == 1.0


@pytest.mark.parametrize(
    "y_lo, y_hi, x_in, expected_out",
    [
        (-4.0, 4.0, 0.0, 0.0),  # inside range, unchanged
        (-4.0, 4.0, 2.0, 4.0),  # inside range, unchanged
        (-4.0, 4.0, 3.0, 4.0),  # clamped at upper bound
        (-4.0, 4.0, -3.0, 4.0),  # clamped at upper bound (x**2)
        (1.0, 9.0, 0.0, 1.0),  # clamped at lower bound
        (1.0, 9.0, 4.0, 9.0),  # clamped at upper bound
    ],
)
def test_clip_callable_clamps_output_values(y_lo, y_hi, x_in, expected_out):
    """Test that clip on a callable Function clamps output values to the
    specified range rather than removing any domain points."""
    func = Function(lambda x: x**2, inputs="x", outputs="y")
    clipped = func.clip([(y_lo, y_hi)])

    assert np.isclose(clipped(x_in), expected_out)


@pytest.mark.parametrize(
    "y_lo, y_hi, n_rows_kept",
    [
        (-3.0, 3.0, 5),  # z=-6 and z=6 excluded; remaining 5 rows in range
        (-10.0, 10.0, 7),  # all rows kept
        (0.0, 0.1, 1),  # only row with z≈0
    ],
)
def test_clip_ndarray_2d_removes_rows_outside_range(y_lo, y_hi, n_rows_kept):
    """Test that clip on a 2-D ndarray source removes rows whose output
    column falls outside the specified y_lim range."""
    func = Function(source_array, inputs=["x1", "x2"], outputs="y")
    clipped = func.clip([(y_lo, y_hi)])

    assert isinstance(clipped, Function)
    assert np.all(clipped.source[:, 2] >= y_lo)
    assert np.all(clipped.source[:, 2] <= y_hi)
    assert len(clipped.source) == n_rows_kept


def test_clip_constant_clamps_output():
    """Test that clipping a constant Function clamps its output to y_lim.

    Function(5) stores source as a scalar, so clip clamps the value directly;
    values are clamped to the specified range rather than raising."""
    func = Function(5)  # constant 5, stored as SCALAR
    clipped = func.clip([(10.0, 20.0)])  # 5 < 10, so output should be clamped to 10
    assert clipped.get_value(0) == 10.0
    clipped_hi = func.clip([(-1.0, 3.0)])  # 5 > 3, clamped to 3
    assert clipped_hi.get_value(0) == 3.0


@pytest.mark.parametrize(
    "bad_y_lim, exc_type",
    [
        ((-1, 1), TypeError),  # not a list
        ([(-1, 1), (-1, 1)], ValueError),  # wrong length for single-output func
    ],
)
def test_clip_invalid_input_raises(bad_y_lim, exc_type):
    """Test that clip raises the appropriate error for invalid y_lim."""
    func = Function(lambda x: x**2, inputs="x", outputs="y")
    with pytest.raises(exc_type):
        func.clip(bad_y_lim)


@pytest.mark.parametrize(
    "x, y, expected_x, expected_y",
    [
        (
            np.array([1, 2, 3, 4, 5, 6]),
            np.array([10, 20, 30, 40, 50000, 60]),
            np.array([1, 2, 3, 4, 6]),
            np.array([10, 20, 30, 40, 60]),
        ),
    ],
)
def test_remove_outliers_iqr(x, y, expected_x, expected_y):
    """Test the function remove_outliers_iqr which is expected to remove
    outliers from the data based on the Interquartile Range (IQR) method.
    """
    func = Function(source=np.column_stack((x, y)))
    filtered_func = func.remove_outliers_iqr(threshold=1.5)

    # Check if the outliers are removed
    assert np.array_equal(filtered_func.x_array, expected_x)
    assert np.array_equal(filtered_func.y_array, expected_y)

    # Check if the other attributes are preserved
    assert filtered_func.__inputs__ == func.__inputs__
    assert filtered_func.__outputs__ == func.__outputs__
    assert filtered_func.__interpolation__ == func.__interpolation__
    assert filtered_func.__extrapolation__ == func.__extrapolation__
    assert filtered_func.title == func.title


def test_set_get_value_opt():
    """Test the set_value_opt and get_value_opt methods of the Function class."""
    func = Function(lambda x: x**2)
    func.set_source(np.array([[1, 1], [2, 4], [3, 9], [4, 16], [5, 25]]))
    func.set_interpolation("linear")
    func.set_get_value_opt()
    assert func.get_value_opt(2.5) == 6.5


def test_get_image_dim(linear_func):
    """Test the get_img_dim method of the Function class."""
    assert linear_func.get_image_dim() == 1


def test_get_domain_dim(linear_func):
    """Test the get_domain_dim method of the Function class."""
    assert linear_func.get_domain_dim() == 1


def test_bool(linear_func):
    """Test the __bool__ method of the Function class."""
    assert bool(linear_func)


def test_getters(func_from_csv, func_2d_from_csv):
    """Test the different getters of the Function class.

    Parameters
    ----------
    func_from_csv : rocketpy.Function
        A Function object created from a .csv file.
    """
    assert func_from_csv.get_inputs() == ["Scalar"]
    assert func_from_csv.get_outputs() == ["Scalar"]
    assert func_from_csv.get_interpolation_method() == "spline"
    assert func_from_csv.get_extrapolation_method() == "constant"
    assert np.isclose(func_from_csv.get_value(0), 0.0, atol=1e-6)
    assert np.isclose(func_from_csv.get_value_opt(0), 0.0, atol=1e-6)

    assert func_2d_from_csv.get_inputs() == ["Input 1", "Input 2"]
    assert func_2d_from_csv.get_outputs() == ["Scalar"]
    assert func_2d_from_csv.get_interpolation_method() == "shepard"
    assert func_2d_from_csv.get_extrapolation_method() == "natural"
    assert np.isclose(func_2d_from_csv.get_value(0.1, 0.8), 0.058, atol=1e-6)
    assert np.isclose(func_2d_from_csv.get_value_opt(0.1, 0.8), 0.058, atol=1e-6)


def test_setters(func_from_csv, func_2d_from_csv):
    """Test the different setters of the Function class.

    Parameters
    ----------
    func_from_csv : rocketpy.Function
        A Function object created from a .csv file.
    """
    # Test set methods
    func_from_csv.set_inputs(["Scalar2"])
    assert func_from_csv.get_inputs() == ["Scalar2"]
    func_from_csv.set_outputs(["Scalar2"])
    assert func_from_csv.get_outputs() == ["Scalar2"]
    func_from_csv.set_interpolation("linear")
    assert func_from_csv.get_interpolation_method() == "linear"
    func_from_csv.set_extrapolation("natural")
    assert func_from_csv.get_extrapolation_method() == "natural"

    func_2d_from_csv.set_inputs(["Scalar1", "Scalar2"])
    assert func_2d_from_csv.get_inputs() == ["Scalar1", "Scalar2"]
    func_2d_from_csv.set_outputs(["Scalar3"])
    assert func_2d_from_csv.get_outputs() == ["Scalar3"]
    func_2d_from_csv.set_interpolation("shepard")
    assert func_2d_from_csv.get_interpolation_method() == "shepard"
    func_2d_from_csv.set_extrapolation("natural")
    assert func_2d_from_csv.get_extrapolation_method() == "natural"


class TestInterpolationMethods:
    """Tests some of the interpolation methods of the Function class."""

    def test_akima_interpolation(self, linear_func):
        """Tests Akima interpolation method"""
        assert isinstance(linear_func.set_interpolation("akima"), Function)
        linear_func.set_interpolation("akima")
        assert isinstance(linear_func.get_interpolation_method(), str)
        assert linear_func.get_interpolation_method() == "akima"
        assert np.isclose(linear_func.get_value(0), 0.0, atol=1e-6)

    def test_akima_two_point_interpolation(self):
        """Akima with only two points reduces to linear interpolation and must
        not raise (regression for a 2-point IndexError during construction)."""
        func = Function([(0.0, 1.0), (2.0, 5.0)], interpolation="akima")
        assert np.isclose(func.get_value(1.0), 3.0, atol=1e-6)
        assert np.isclose(func.get_value(0.5), 2.0, atol=1e-6)

    def test_polynomial_interpolation(self, linear_func):
        """Tests polynomial interpolation method"""
        assert isinstance(linear_func.set_interpolation("polynomial"), Function)
        linear_func.set_interpolation("polynomial")
        assert isinstance(linear_func.get_interpolation_method(), str)
        assert linear_func.get_interpolation_method() == "polynomial"
        assert np.isclose(linear_func.get_value(0), 0.0, atol=1e-6)


class TestExtrapolationMethods:
    """Test some of the extrapolation methods of the Function class."""

    def test_zero_extrapolation(self, linear_func):
        linear_func.set_extrapolation("zero")
        assert linear_func.get_extrapolation_method() == "zero"
        assert np.isclose(linear_func.get_value(-1), 0, atol=1e-6)

    def test_constant_extrapolation(self, linear_func):
        assert isinstance(linear_func.set_extrapolation("constant"), Function)
        linear_func.set_extrapolation("constant")
        assert isinstance(linear_func.get_extrapolation_method(), str)
        assert linear_func.get_extrapolation_method() == "constant"
        assert np.isclose(linear_func.get_value(-1), 0, atol=1e-6)

    def test_natural_extrapolation_linear(self, linear_func):
        linear_func.set_interpolation("linear")
        assert isinstance(linear_func.set_extrapolation("natural"), Function)
        linear_func.set_extrapolation("natural")
        assert isinstance(linear_func.get_extrapolation_method(), str)
        assert linear_func.get_extrapolation_method() == "natural"
        assert np.isclose(linear_func.get_value(-1), -1, atol=1e-6)

    def test_natural_extrapolation_spline(self, linear_func):
        linear_func.set_interpolation("spline")
        assert isinstance(linear_func.set_extrapolation("natural"), Function)
        linear_func.set_extrapolation("natural")
        assert isinstance(linear_func.get_extrapolation_method(), str)
        assert linear_func.get_extrapolation_method() == "natural"
        assert np.isclose(linear_func.get_value(-1), -1, atol=1e-6)

    def test_natural_extrapolation_akima(self, linear_func):
        linear_func.set_interpolation("akima")
        assert isinstance(linear_func.set_extrapolation("natural"), Function)
        linear_func.set_extrapolation("natural")
        assert isinstance(linear_func.get_extrapolation_method(), str)
        assert linear_func.get_extrapolation_method() == "natural"
        assert np.isclose(linear_func.get_value(-1), -1, atol=1e-6)

    def test_natural_extrapolation_polynomial(self, linear_func):
        linear_func.set_interpolation("polynomial")
        assert isinstance(linear_func.set_extrapolation("natural"), Function)
        linear_func.set_extrapolation("natural")
        assert isinstance(linear_func.get_extrapolation_method(), str)
        assert linear_func.get_extrapolation_method() == "natural"
        assert np.isclose(linear_func.get_value(-1), -1, atol=1e-6)


@pytest.mark.parametrize("a", [-1, 0, 1])
@pytest.mark.parametrize("b", [-1, 0, 1])
def test_multivariate_dataset(a, b):
    """Test the Function class with a multivariate dataset."""
    # Test plane f(x,y) = x + y
    source = [
        (-1, -1, -2),
        (-1, 0, -1),
        (-1, 1, 0),
        (0, -1, -1),
        (0, 0, 0),
        (0, 1, 1),
        (1, -1, 0),
        (1, 0, 1),
        (1, 1, 2),
    ]
    func = Function(source=source, inputs=["x", "y"], outputs=["z"])

    # The points cover every combination of x and y: they are read as a grid
    assert func.is_regular_grid
    assert func.get_interpolation_method() == "linear"
    assert func.get_extrapolation_method() == "natural"

    # Assert values
    assert np.isclose(func(a, b), a + b, atol=1e-6)

    # Asking for an interpolation written for scattered points keeps them so
    scattered = Function(
        source=source, inputs=["x", "y"], outputs=["z"], interpolation="shepard"
    )
    assert not scattered.is_regular_grid
    assert scattered.get_interpolation_method() == "shepard"
    assert np.isclose(scattered(a, b), a + b, atol=1e-6)


@pytest.mark.parametrize(
    "x,y,z_expected",
    [
        (1, 0, 0),
        (0, 1, 0),
        (0, 0, 1),
        (0.5, 0.5, 1 / 3),
        (0.25, 0.25, 25 / (25 + 2 * 5**0.5)),
        ([0, 0.5], [0, 0.5], [1, 1 / 3]),
    ],
)
def test_2d_shepard_interpolation(x, y, z_expected):
    """Test the shepard interpolation method of the Function class."""
    # Test plane x + y + z = 1
    source = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    func = Function(
        source=source, inputs=["x", "y"], outputs=["z"], interpolation="shepard"
    )
    z = func(x, y)
    z_opt = func.get_value_opt(x, y)
    assert np.isclose(z, z_opt, atol=1e-8).all()
    assert np.isclose(z_expected, z, atol=1e-8).all()


@pytest.mark.parametrize(
    "x,y,z,w_expected",
    [
        (0, 0, 0, 1),
        (1, 0, 0, 0),
        (0, 1, 0, 0),
        (0, 0, 1, 0),
        (0.5, 0.5, 0.5, 1 / 4),
        (0.25, 0.25, 0.25, 0.700632626832),
        ([0, 0.5], [0, 0.5], [0, 0.5], [1, 1 / 4]),
    ],
)
def test_3d_shepard_interpolation(x, y, z, w_expected):
    """Test the shepard interpolation method of the Function class."""
    # Test plane x + y + z + w = 1
    source = [(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)]
    func = Function(
        source=source, inputs=["x", "y", "z"], outputs=["w"], interpolation="shepard"
    )
    w = func(x, y, z)
    w_opt = func.get_value_opt(x, y, z)
    assert np.isclose(w, w_opt, atol=1e-8).all()
    assert np.isclose(w_expected, w, atol=1e-8).all()


@pytest.mark.parametrize(
    "x,y,z_expected",
    [
        (1, 0, 0),
        (0, 1, 0),
        (0, 0, 1),
        (0.5, 0.5, 0),
        (0.25, 0.25, 0.5),
        ([0, 0.5], [0, 0.5], [1, 0]),
    ],
)
def test_2d_rbf_interpolation(x, y, z_expected):
    """Test the rbf interpolation method of the Function class."""
    # Test plane x + y + z = 1
    source = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    func = Function(
        source=source, inputs=["x", "y"], outputs=["z"], interpolation="rbf"
    )
    z = func(x, y)
    z_opt = func.get_value_opt(x, y)
    assert np.isclose(z, z_opt, atol=1e-8).all()
    assert np.isclose(z_expected, z, atol=1e-8).all()


@pytest.mark.parametrize(
    "x,y,z,w_expected",
    [
        (0, 0, 0, 1),
        (1, 0, 0, 0),
        (0, 1, 0, 0),
        (0, 0, 1, 0),
        (0.5, 0.5, 0.5, -0.5),
        (0.25, 0.25, 0.25, 0.25),
        ([0, 0.5], [0, 0.5], [0, 0.5], [1, -0.5]),
    ],
)
def test_3d_rbf_interpolation(x, y, z, w_expected):
    """Test the rbf interpolation method of the Function class."""
    # Test plane x + y + z + w = 1
    source = [(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)]
    func = Function(
        source=source, inputs=["x", "y", "z"], outputs=["w"], interpolation="rbf"
    )
    w = func(x, y, z)
    w_opt = func.get_value_opt(x, y, z)
    assert np.isclose(w, w_opt, atol=1e-8).all()
    assert np.isclose(w_expected, w, atol=1e-8).all()


@pytest.mark.parametrize(
    "x,y,z_expected",
    [
        (1, 0, 0),
        (0, 1, 0),
        (0, 0, 1),
        (0.5, 0.5, 0),
        (0.25, 0.25, 0.5),
        ([0, 0.5], [0, 0.5], [1, 0]),
    ],
)
def test_2d_linear_interpolation(x, y, z_expected):
    """Test the linear interpolation method of the Function class."""
    # Test plane x + y + z = 1
    source = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    func = Function(
        source=source, inputs=["x", "y"], outputs=["z"], interpolation="linear"
    )
    z = func(x, y)
    z_opt = func.get_value_opt(x, y)
    assert np.isclose(z, z_opt, atol=1e-8).all()
    assert np.isclose(z_expected, z, atol=1e-8).all()


@pytest.mark.parametrize(
    "x,y,z,w_expected",
    [
        (1, 0, 0, 0),
        (0, 1, 0, 0),
        (0, 0, 1, 0),
        (0, 0, 0, 1),
        (0.5, 0.5, 0.5, -0.5),
        (0.25, 0.25, 0.25, 0.25),
        ([0, 0.25], [0, 0.25], [0, 0.25], [1, 0.25]),
    ],
)
def test_3d_linear_interpolation(x, y, z, w_expected):
    """Test the linear interpolation method of the Function class."""
    # Test plane x + y + z + w = 1
    source = [
        (1, 0, 0, 0),
        (0, 1, 0, 0),
        (0, 0, 1, 0),
        (0, 0, 0, 1),
        (0.5, 0.5, 0.5, -0.5),
    ]
    func = Function(
        source=source, inputs=["x", "y", "z"], outputs=["w"], interpolation="linear"
    )
    w = func(x, y, z)
    w_opt = func.get_value_opt(x, y, z)
    assert np.isclose(w, w_opt, atol=1e-8).all()
    assert np.isclose(w_expected, w, atol=1e-8).all()


@pytest.mark.parametrize("a", [-1, -0.5, 0, 0.5, 1])
@pytest.mark.parametrize("b", [-1, -0.5, 0, 0.5, 1])
def test_multivariate_function(a, b):
    """Test the Function class with a multivariate function."""

    def source(x, y):
        return np.sin(x + y)

    func = Function(source=source, inputs=["x", "y"], outputs=["z"])

    # Assert values
    assert np.isclose(func(a, b), np.sin(a + b), atol=1e-6)


def test_set_discrete_2d():
    """Tests the set_discrete method of the Function for
    two dimensional domains.
    """
    func = Function(lambda x, y: x**2 + y**2)
    discretized_func = func.set_discrete([-5, -7], [8, 10], [50, 100])

    assert isinstance(discretized_func, Function)
    assert isinstance(func, Function)
    assert discretized_func.source.shape == (50 * 100, 3)
    assert np.isclose(discretized_func.source[0, 0], -5)
    assert np.isclose(discretized_func.source[0, 1], -7)
    assert np.isclose(discretized_func.source[-1, 0], 8)
    assert np.isclose(discretized_func.source[-1, 1], 10)


def test_set_discrete_2d_simplified():
    """Tests the set_discrete method of the Function for
    two dimensional domains with simplified inputs.
    """
    source = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    func = Function(source=source, inputs=["x", "y"], outputs=["z"])
    discretized_func = func.set_discrete(-1, 1, 10)

    assert isinstance(discretized_func, Function)
    assert isinstance(func, Function)
    assert discretized_func.source.shape == (100, 3)
    assert np.isclose(discretized_func.source[0, 0], -1)
    assert np.isclose(discretized_func.source[0, 1], -1)
    assert np.isclose(discretized_func.source[-1, 0], 1)
    assert np.isclose(discretized_func.source[-1, 1], 1)


def test_set_discrete_based_on_2d_model(func_2d_from_csv):
    """Tests the set_discrete_based_on_model method with a 2d model
    Function.
    """
    func = Function(lambda x, y: x**2 + y**2)
    discretized_func = func.set_discrete_based_on_model(func_2d_from_csv)

    assert isinstance(discretized_func, Function)
    assert isinstance(func, Function)
    assert np.array_equal(
        discretized_func.source[:, :2], func_2d_from_csv.source[:, :2]
    )
    assert discretized_func.__interpolation__ == func_2d_from_csv.__interpolation__
    assert discretized_func.__extrapolation__ == func_2d_from_csv.__extrapolation__


@pytest.mark.parametrize(
    "interpolation, extrapolation",
    [
        ("spline", "constant"),
        ("linear", "natural"),
        ("akima", "zero"),
    ],
)
def test_set_discrete_1d_respects_interpolation_extrapolation(
    interpolation, extrapolation
):
    """Test that set_discrete preserves the caller-specified interpolation and
    extrapolation methods for 1-D functions after discretisation."""
    func = Function(lambda x: x**2)
    disc = func.set_discrete(
        -5,
        5,
        50,
        interpolation=interpolation,
        extrapolation=extrapolation,
        mutate_self=False,
    )

    assert disc.__interpolation__ == interpolation
    assert disc.__extrapolation__ == extrapolation


@pytest.mark.parametrize(
    "samples",
    [3, 5, 10],
)
def test_set_discrete_nd_shape_and_forced_interp(samples):
    """Test that set_discrete on an N-D (3-D) function produces a source array
    with the correct shape (samples^3, 4), interpolated linearly on the grid
    the samples form, with natural extrapolation."""
    func = Function(lambda x, y, z: x + y + z, inputs=["x", "y", "z"])
    disc = func.set_discrete(0, 2, samples, mutate_self=False)

    assert isinstance(disc, Function)
    assert disc.source.shape == (samples**3, 4)
    assert disc.is_regular_grid
    assert disc.__interpolation__ == "linear"
    assert disc.__extrapolation__ == "natural"


def test_set_discrete_nd_scalar_bounds():
    """Test set_discrete on a 3-D function using scalar bounds, which should
    be broadcast to all three dimensions."""
    func = Function(lambda x, y, z: x * y * z, inputs=["x", "y", "z"])
    disc = func.set_discrete(-1, 1, 5, mutate_self=False)

    assert disc.source.shape == (125, 4)
    assert np.isclose(disc.source[:, 0].min(), -1.0)
    assert np.isclose(disc.source[:, 0].max(), 1.0)


def test_set_discrete_nd_list_bounds_and_samples():
    """Test set_discrete on a 3-D function using per-dimension bounds and
    sample counts."""
    func = Function(lambda x, y, z: x + y + z, inputs=["x", "y", "z"])
    lowers = [0.0, 1.0, 2.0]
    uppers = [1.0, 2.0, 3.0]
    samples = [3, 4, 5]
    disc = func.set_discrete(lowers, uppers, samples, mutate_self=False)

    assert disc.source.shape == (3 * 4 * 5, 4)
    assert np.isclose(disc.source[:, 0].min(), 0.0)
    assert np.isclose(disc.source[:, 1].min(), 1.0)
    assert np.isclose(disc.source[:, 2].min(), 2.0)


@pytest.mark.parametrize("mutate_self", [True, False])
def test_set_discrete_nd_mutate_self(mutate_self):
    """Test that mutate_self=True replaces in-place while mutate_self=False
    leaves the original callable untouched for N-D functions."""
    func = Function(lambda x, y, z: x + y + z, inputs=["x", "y", "z"])
    result = func.set_discrete(0, 1, 3, mutate_self=mutate_self)

    assert isinstance(result, Function)
    if mutate_self:
        assert func is result
        assert isinstance(func.source, np.ndarray)
    else:
        assert callable(func.source)


def test_set_discrete_based_on_model_nd():
    """Test that set_discrete_based_on_model works for N-D (3-D) functions,
    evaluating the target function at all domain points of the model."""
    pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], dtype=float)
    zs_model = pts.sum(axis=1)
    model = Function(np.column_stack([pts, zs_model]), inputs=["x", "y", "z"])

    target = Function(lambda x, y, z: 2 * (x + y + z), inputs=["x", "y", "z"])
    disc = target.set_discrete_based_on_model(model, mutate_self=False)

    assert isinstance(disc, Function)
    assert disc.source.shape == (len(pts), 4)
    # Values should be 2 * sum of coordinates
    for i, row in enumerate(pts):
        expected_z = 2 * row.sum()
        assert np.isclose(disc.source[i, 3], expected_z, atol=1e-6)


def test_set_discrete_based_on_model_keep_self_false(linear_func):
    """Test that keep_self=False replaces interpolation and extrapolation
    with those from the model Function."""
    func = Function([(0, 0), (1, 1), (2, 4), (3, 9), (4, 16)], interpolation="linear")
    disc = func.set_discrete_based_on_model(
        linear_func, keep_self=False, mutate_self=False
    )

    assert disc.__interpolation__ == linear_func.__interpolation__
    assert disc.__extrapolation__ == linear_func.__extrapolation__


def test_set_discrete_based_on_model_keep_self_true(linear_func):
    """Test that keep_self=True (default) preserves the caller's interpolation
    and extrapolation after discretisation."""
    # Use an ndarray-based func with a non-default (linear) interpolation so
    # the setting is not None and can be verified after discretisation.
    func = Function([(0, 0), (1, 1), (2, 4), (3, 9), (4, 16)], interpolation="linear")
    original_interp = func.__interpolation__  # "linear"
    original_extrap = func.__extrapolation__
    disc = func.set_discrete_based_on_model(
        linear_func, keep_self=True, mutate_self=False
    )

    assert disc.__interpolation__ == original_interp
    assert disc.__extrapolation__ == original_extrap


@pytest.mark.parametrize(
    "bad_model, exc_type",
    [
        (Function(lambda x: x), TypeError),  # callable model
        # ndarray model with dim=2, but func has dim=1 → mismatch
        (
            Function(
                np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0]]),
                inputs=["x1", "x2"],
            ),
            ValueError,
        ),
    ],
)
def test_set_discrete_based_on_model_invalid_model_raises(bad_model, exc_type):
    """Test that set_discrete_based_on_model raises for invalid model inputs."""
    func = Function(lambda x: x**2)
    with pytest.raises(exc_type):
        func.set_discrete_based_on_model(bad_model)


@pytest.mark.parametrize("other", [1, 0.1, np.int_(1), np.float64(0.1), np.array([1])])
def test_sum_arithmetic_priority(other):
    """Test the arithmetic priority of the add operation of the Function class,
    specially comparing to the numpy array operations.
    """
    func_lambda = Function(lambda x: x**2)
    func_array = Function([(0, 0), (1, 1), (2, 4)])

    assert isinstance(func_lambda + func_array, Function)
    assert isinstance(func_array + func_lambda, Function)
    assert isinstance(func_lambda + other, Function)
    assert isinstance(other + func_lambda, Function)
    assert isinstance(func_array + other, Function)
    assert isinstance(other + func_array, Function)


@pytest.mark.parametrize("other", [1, 0.1, np.int_(1), np.float64(0.1), np.array([1])])
def test_sub_arithmetic_priority(other):
    """Test the arithmetic priority of the sub operation of the Function class,
    specially comparing to the numpy array operations.
    """
    func_lambda = Function(lambda x: x**2)
    func_array = Function([(0, 0), (1, 1), (2, 4)])

    assert isinstance(func_lambda - func_array, Function)
    assert isinstance(func_array - func_lambda, Function)
    assert isinstance(func_lambda - other, Function)
    assert isinstance(other - func_lambda, Function)
    assert isinstance(func_array - other, Function)
    assert isinstance(other - func_array, Function)


@pytest.mark.parametrize("other", [1, 0.1, np.int_(1), np.float64(0.1), np.array([1])])
def test_mul_arithmetic_priority(other):
    """Test the arithmetic priority of the mul operation of the Function class,
    specially comparing to the numpy array operations.
    """
    func_lambda = Function(lambda x: x**2)
    func_array = Function([(0, 0), (1, 1), (2, 4)])

    assert isinstance(func_lambda * func_array, Function)
    assert isinstance(func_array * func_lambda, Function)
    assert isinstance(func_lambda * other, Function)
    assert isinstance(other * func_lambda, Function)
    assert isinstance(func_array * other, Function)
    assert isinstance(other * func_array, Function)


@pytest.mark.parametrize("other", [1, 0.1, np.int_(1), np.float64(0.1), np.array([1])])
def test_truediv_arithmetic_priority(other):
    """Test the arithmetic priority of the truediv operation of the Function class,
    specially comparing to the numpy array operations.
    """
    func_lambda = Function(lambda x: x**2)
    func_array = Function([(1, 1), (2, 4)])

    assert isinstance(func_lambda / func_array, Function)
    assert isinstance(func_array / func_lambda, Function)
    assert isinstance(func_lambda / other, Function)
    assert isinstance(other / func_lambda, Function)
    assert isinstance(func_array / other, Function)
    assert isinstance(other / func_array, Function)


@pytest.mark.parametrize("other", [1, 0.1, np.int_(1), np.float64(0.1), np.array([1])])
def test_pow_arithmetic_priority(other):
    """Test the arithmetic priority of the pow operation of the Function class,
    specially comparing to the numpy array operations.
    """
    func_lambda = Function(lambda x: x**2)
    func_array = Function([(0, 0), (1, 1), (2, 4)])

    assert isinstance(func_lambda**func_array, Function)
    assert isinstance(func_array**func_lambda, Function)
    assert isinstance(func_lambda**other, Function)
    assert isinstance(other**func_lambda, Function)
    assert isinstance(func_array**other, Function)
    assert isinstance(other**func_array, Function)


@pytest.mark.parametrize(
    "other",
    [
        3.0,
        np.float64(3.0),
        np.array(3),
        np.array([3]),
        lambda _: 3,
        Function(3.0),
        Function([(0, 3), (1, 3), (2, 3)], interpolation="linear"),
    ],
)
def test_2d_function_arithmetic_add(other):
    """Test the add operation of the Function class with 2D functions."""
    func_lambda = Function(lambda x: x**2)
    func_array = Function([(0, 0), (1, 1), (2, 4)], interpolation="linear")

    assert np.isclose((func_lambda + other)(2), 7)
    assert np.isclose((func_array + other)(2), 7)
    assert np.isclose((other + func_lambda)(2), 7)
    assert np.isclose((other + func_array)(2), 7)


@pytest.mark.parametrize(
    "other",
    [
        3.0,
        np.float64(3.0),
        np.array(3),
        np.array([3]),
        lambda _: 3,
        Function(3.0),
        Function([(0, 3), (1, 3), (2, 3)], interpolation="linear"),
    ],
)
def test_2d_function_arithmetic_sub(other):
    """Test the sub operation of the Function class with 2D functions."""
    func_lambda = Function(lambda x: x**2)
    func_array = Function([(0, 0), (1, 1), (2, 4)], interpolation="linear")

    assert np.isclose((func_lambda - other)(2), 1)
    assert np.isclose((func_array - other)(2), 1)
    assert np.isclose((other - func_lambda)(2), -1)
    assert np.isclose((other - func_array)(2), -1)


@pytest.mark.parametrize(
    "other",
    [
        3.0,
        np.float64(3.0),
        np.array(3),
        np.array([3]),
        lambda _: 3,
        Function(3.0),
        Function([(0, 3), (1, 3), (2, 3)], interpolation="linear"),
    ],
)
def test_2d_function_arithmetic_mul(other):
    """Test the mul operation of the Function class with 2D functions."""
    func_lambda = Function(lambda x: x**2)
    func_array = Function([(0, 0), (1, 1), (2, 4)], interpolation="linear")

    assert np.isclose((func_lambda * other)(2), 12)
    assert np.isclose((func_array * other)(2), 12)
    assert np.isclose((other * func_lambda)(2), 12)
    assert np.isclose((other * func_array)(2), 12)


@pytest.mark.parametrize(
    "other",
    [
        3.0,
        np.float64(3.0),
        np.array(3),
        np.array([3]),
        lambda _: 3,
        Function(3.0),
        Function([(0, 3), (1, 3), (2, 3)], interpolation="linear"),
    ],
)
def test_2d_function_arithmetic_div(other):
    """Test the div operation of the Function class with 2D functions."""
    func_lambda = Function(lambda x: x**2)
    func_array = Function([(0, 0), (1, 1), (2, 4)], interpolation="linear")

    assert np.isclose((func_lambda / other)(2), 4 / 3)
    assert np.isclose((func_array / other)(2), 4 / 3)
    assert np.isclose((other / func_lambda)(2), 0.75)
    assert np.isclose((other / func_array)(2), 0.75)


@pytest.mark.parametrize(
    "other",
    [
        3.0,
        np.float64(3.0),
        np.array(3),
        np.array([3]),
        lambda _: 3,
        Function(3.0),
        Function([(0, 3), (1, 3), (2, 3)], interpolation="linear"),
    ],
)
def test_2d_function_arithmetic_pow(other):
    """Test the pow operation of the Function class with 2D functions."""
    func_lambda = Function(lambda x: x**2)
    func_array = Function([(0, 0), (1, 1), (2, 4)], interpolation="linear")

    assert np.isclose((func_lambda**other)(2), 64)
    assert np.isclose((func_array**other)(2), 64)
    assert np.isclose((other**func_lambda)(2), 3**4)
    assert np.isclose((other**func_array)(2), 3**4)


@pytest.mark.parametrize(
    "other",
    [
        3.0,
        np.float64(3.0),
        np.array(3),
        np.array([3]),
        lambda _: 3,
        Function(3.0),
        Function([(0, 3), (1, 3), (2, 3)], interpolation="linear"),
    ],
)
def test_2d_function_arithmetic_mod(other):
    """Test the mod operation of the Function class with 2D functions."""
    func_lambda = Function(lambda x: x**2)
    func_array = Function([(0, 0), (1, 1), (2, 4)], interpolation="linear")

    assert np.isclose((func_lambda % other)(2), 1)
    assert np.isclose((func_array % other)(2), 1)


@pytest.mark.parametrize(
    "other",
    [
        3.0,
        np.float64(3.0),
        np.array(3),
        np.array([3]),
        lambda _: 3,
        Function(3.0),
        Function([(0, 3), (1, 3), (2, 3)], interpolation="linear"),
        Function(
            [(0, 0, 0, 3), (1, 0, 0, 3), (0, 1, 0, 3), (0, 0, 1, 3), (1, 1, 1, 3)]
        ),
        lambda x, y, z: 3,
        Function(lambda x, y, z: 3),
    ],
)
def test_nd_function_arithmetic_add(other):
    """Test the add operation of the Function class with ND functions."""
    func_lambda = Function(lambda x, y, z: x + y + z)
    func_array = Function(
        [(0, 0, 0, 0), (1, 0, 0, 1), (0, 1, 0, 1), (0, 0, 1, 1), (1, 1, 1, 3)]
    )

    assert np.isclose((func_lambda + other)(1, 0, 0), 4)
    assert np.isclose((func_array + other)(1, 0, 0), 4)
    assert np.isclose((other + func_lambda)(1, 0, 0), 4)
    assert np.isclose((other + func_array)(1, 0, 0), 4)


@pytest.mark.parametrize(
    "other",
    [
        3.0,
        np.float64(3.0),
        np.array(3),
        np.array([3]),
        lambda _: 3,
        Function(3.0),
        Function([(0, 3), (1, 3), (2, 3)], interpolation="linear"),
        Function(
            [(0, 0, 0, 3), (1, 0, 0, 3), (0, 1, 0, 3), (0, 0, 1, 3), (1, 1, 1, 3)]
        ),
        lambda x, y, z: 3,
        Function(lambda x, y, z: 3),
    ],
)
def test_nd_function_arithmetic_sub(other):
    """Test the sub operation of the Function class with ND functions."""
    func_lambda = Function(lambda x, y, z: x + y + z)
    func_array = Function(
        [(0, 0, 0, 0), (1, 0, 0, 1), (0, 1, 0, 1), (0, 0, 1, 1), (1, 1, 1, 3)]
    )

    assert np.isclose((func_lambda - other)(1, 0, 0), -2)
    assert np.isclose((func_array - other)(1, 0, 0), -2)
    assert np.isclose((other - func_lambda)(1, 0, 0), 2)
    assert np.isclose((other - func_array)(1, 0, 0), 2)


@pytest.mark.parametrize(
    "other",
    [
        3.0,
        np.float64(3.0),
        np.array(3),
        np.array([3]),
        lambda _: 3,
        Function(3.0),
        Function([(0, 3), (1, 3), (2, 3)], interpolation="linear"),
        Function(
            [(0, 0, 0, 3), (1, 0, 0, 3), (0, 1, 0, 3), (0, 0, 1, 3), (1, 1, 1, 3)]
        ),
        lambda x, y, z: 3,
        Function(lambda x, y, z: 3),
    ],
)
def test_nd_function_arithmetic_mul(other):
    """Test the mul operation of the Function class with ND functions."""
    func_lambda = Function(lambda x, y, z: x + y + z)
    func_array = Function(
        [(0, 0, 0, 0), (1, 0, 0, 1), (0, 1, 0, 1), (0, 0, 1, 1), (1, 1, 1, 3)]
    )

    assert np.isclose((func_lambda * other)(1, 0, 0), 3)
    assert np.isclose((func_array * other)(1, 0, 0), 3)
    assert np.isclose((other * func_lambda)(1, 0, 0), 3)
    assert np.isclose((other * func_array)(1, 0, 0), 3)


@pytest.mark.parametrize(
    "other",
    [
        3.0,
        np.float64(3.0),
        np.array(3),
        np.array([3]),
        lambda _: 3,
        Function(3.0),
        Function([(0, 3), (1, 3), (2, 3)], interpolation="linear"),
        Function(
            [(0, 0, 0, 3), (1, 0, 0, 3), (0, 1, 0, 3), (0, 0, 1, 3), (1, 1, 1, 3)]
        ),
        lambda x, y, z: 3,
        Function(lambda x, y, z: 3),
    ],
)
def test_nd_function_arithmetic_div(other):
    """Test the div operation of the Function class with ND functions."""
    func_lambda = Function(lambda x, y, z: x + y + z)
    func_array = Function(
        [(0, 0, 0, 0), (1, 0, 0, 1), (0, 1, 0, 1), (0, 0, 1, 1), (1, 1, 1, 3)]
    )

    assert np.isclose((func_lambda / other)(1, 0, 0), 1 / 3)
    assert np.isclose((func_array / other)(1, 0, 0), 1 / 3)
    assert np.isclose((other / func_lambda)(1, 0, 0), 3)
    assert np.isclose((other / func_array)(1, 0, 0), 3)


@pytest.mark.parametrize(
    "other",
    [
        3.0,
        np.float64(3.0),
        np.array(3),
        np.array([3]),
        lambda _: 3,
        Function(3.0),
        Function([(0, 3), (1, 3), (2, 3)], interpolation="linear"),
        Function(
            [(0, 0, 0, 3), (1, 0, 0, 3), (0, 1, 0, 3), (0, 0, 1, 3), (1, 1, 1, 3)]
        ),
        lambda x, y, z: 3,
        Function(lambda x, y, z: 3),
    ],
)
def test_nd_function_arithmetic_pow(other):
    """Test the pow operation of the Function class with ND functions."""
    func_lambda = Function(lambda x, y, z: x + y + z)
    func_array = Function(
        [(0, 0, 0, 0), (1, 0, 0, 1), (0, 1, 0, 1), (0, 0, 1, 1), (1, 1, 1, 3)]
    )

    assert np.isclose((func_lambda**other)(1, 0, 0), 1)
    assert np.isclose((func_array**other)(1, 0, 0), 1)
    assert np.isclose((other**func_lambda)(1, 0, 0), 3)
    assert np.isclose((other**func_array)(1, 0, 0), 3)


@pytest.mark.parametrize(
    "other",
    [
        3.0,
        np.float64(3.0),
        np.array(3),
        np.array([3]),
        lambda _: 3,
        Function(3.0),
        Function([(0, 3), (1, 3), (2, 3)], interpolation="linear"),
        Function(
            [(0, 0, 0, 3), (1, 0, 0, 3), (0, 1, 0, 3), (0, 0, 1, 3), (1, 1, 1, 3)]
        ),
        lambda x, y, z: 3,
        Function(lambda x, y, z: 3),
    ],
)
def test_nd_function_arithmetic_mod(other):
    """Test the mod operation of the Function class with ND functions."""
    func_lambda = Function(lambda x, y, z: x + y + z)
    func_array = Function(
        [(0, 0, 0, 0), (1, 0, 0, 1), (0, 1, 0, 1), (0, 0, 1, 1), (1, 1, 1, 3)]
    )

    assert np.isclose((func_lambda % other)(1, 0, 0), 1)
    assert np.isclose((func_array % other)(1, 0, 0), 1)


@pytest.mark.parametrize("alpha", [0.1, 0.5, 0.9])
def test_low_pass_filter(alpha):
    """Test the low_pass_filter method of the Function class.

    Parameters
    ----------
    alpha : float
        Attenuation coefficient, 0 < alpha < 1.
    """
    # Create a test function, sinus here
    source = np.array(
        [(1, np.sin(1)), (2, np.sin(2)), (3, np.sin(3)), (4, np.sin(4)), (5, np.sin(5))]
    )
    func = Function(source)

    # Apply low pass filter
    filtered_func = func.low_pass_filter(alpha)

    # Check that the method works as intended and returns the right object with no issue
    assert isinstance(filtered_func, Function), "The returned type is not a Function"
    assert np.array_equal(filtered_func.source[0], source[0]), (
        "The initial value is not the expected value"
    )
    assert len(filtered_func.source) == len(source), (
        "The filtered Function and the Function have different lengths"
    )
    assert filtered_func.__interpolation__ == func.__interpolation__, (
        "The interpolation method was unexpectedly changed"
    )
    assert filtered_func.__extrapolation__ == func.__extrapolation__, (
        "The extrapolation method was unexpectedly changed"
    )
    for i in range(1, len(source)):
        expected = alpha * source[i][1] + (1 - alpha) * filtered_func.source[i - 1][1]
        assert np.isclose(filtered_func.source[i][1], expected, atol=1e-6), (
            f"The filtered value at index {i} is not the expected value. "
            f"Expected: {expected}, Actual: {filtered_func.source[i][1]}"
        )


def test_average_function_ndarray():
    dummy_function = Function(
        source=[
            [0, 0],
            [1, 1],
            [2, 0],
            [3, 1],
            [4, 0],
            [5, 1],
            [6, 0],
            [7, 1],
            [8, 0],
            [9, 1],
        ],
        inputs=["x"],
        outputs=["y"],
    )
    avg_function = dummy_function.average_function()

    assert isinstance(avg_function, Function)
    assert np.isclose(avg_function(0), 0)
    assert np.isclose(avg_function(9), 0.5)


def test_average_function_callable():
    dummy_function = Function(lambda x: 2)
    avg_function = dummy_function.average_function(lower=0)

    assert isinstance(avg_function, Function)
    assert np.isclose(avg_function(1), 2)
    assert np.isclose(avg_function(9), 2)


@pytest.mark.parametrize(
    "lower, upper, sampling_frequency, window_size, step_size, remove_dc, only_positive",
    [
        (0, 10, 100, 1, 0.5, True, True),
        (0, 10, 100, 1, 0.5, True, False),
        (0, 10, 100, 1, 0.5, False, True),
        (0, 10, 100, 1, 0.5, False, False),
        (0, 20, 200, 2, 1, True, True),
    ],
)
def test_short_time_fft(
    lower, upper, sampling_frequency, window_size, step_size, remove_dc, only_positive
):
    """Test the short_time_fft method of the Function class.

    Parameters
    ----------
    lower : float
        Lower bound of the time range.
    upper : float
        Upper bound of the time range.
    sampling_frequency : float
        Sampling frequency at which to perform the Fourier transform.
    window_size : float
        Size of the window for the STFT, in seconds.
    step_size : float
        Step size for the window, in seconds.
    remove_dc : bool
        If True, the DC component is removed from each window before
        computing the Fourier transform.
    only_positive: bool
        If True, only the positive frequencies are returned.
    """
    # Generate a test signal
    t = np.linspace(lower, upper, int((upper - lower) * sampling_frequency))
    signal = np.sin(2 * np.pi * 5 * t)  # 5 Hz sine wave
    func = Function(np.column_stack((t, signal)))

    # Perform STFT
    stft_results = func.short_time_fft(
        lower=lower,
        upper=upper,
        sampling_frequency=sampling_frequency,
        window_size=window_size,
        step_size=step_size,
        remove_dc=remove_dc,
        only_positive=only_positive,
    )

    # Check the results
    assert isinstance(stft_results, list)
    assert all(isinstance(f, Function) for f in stft_results)

    for f in stft_results:
        assert f.get_inputs() == ["Frequency (Hz)"]
        assert f.get_outputs() == ["Amplitude"]
        assert f.get_interpolation_method() == "linear"
        assert f.get_extrapolation_method() == "zero"

        frequencies = f.source[:, 0]
        # amplitudes = f.source[:, 1]

        if only_positive:
            assert np.all(frequencies >= 0)
        else:
            assert np.all(frequencies >= -sampling_frequency / 2)
            assert np.all(frequencies <= sampling_frequency / 2)


def _grid_points(axes, data):
    """Write data on a grid as a table of points, one row per node."""
    mesh = np.meshgrid(*axes, indexing="ij")
    return np.column_stack([m.ravel() for m in mesh] + [np.ravel(data)])


@pytest.fixture
def bilinear_grid_2d():
    """Return a 2-D regular_grid Function for f(x, y) = 2x + 3y.

    Because the true function is bilinear, RegularGridInterpolator can
    reproduce it exactly both on grid nodes and at any interior point.

    Returns
    -------
    Function
        Regular-grid Function object sampled over x in [0, 2] and y in [0, 2].
    """
    x_axis = np.array([0.0, 1.0, 2.0])
    y_axis = np.array([0.0, 1.0, 2.0])
    X, Y = np.meshgrid(x_axis, y_axis, indexing="ij")
    data = 2.0 * X + 3.0 * Y
    return Function(
        _grid_points([x_axis, y_axis], data), inputs=["x", "y"], outputs=["z"]
    )


def test_regular_grid_constructor_sets_metadata(bilinear_grid_2d):
    """Test that a regular_grid Function is initialised with correct metadata.

    Checks that the interpolation method, domain dimension, inputs and outputs
    are all stored correctly after construction via the ``(axes, grid_data)``
    tuple form.
    """
    assert bilinear_grid_2d.is_regular_grid
    assert bilinear_grid_2d.get_interpolation_method() == "linear"
    assert bilinear_grid_2d.get_extrapolation_method() == "natural"
    assert bilinear_grid_2d.get_domain_dim() == 2
    assert bilinear_grid_2d.get_inputs() == ["x", "y"]
    assert bilinear_grid_2d.get_outputs() == ["z"]


@pytest.mark.parametrize(
    "x, y, expected",
    [
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 2.0),
        (0.0, 1.0, 3.0),
        (2.0, 2.0, 10.0),
        (0.5, 0.5, 2.5),
        (1.5, 1.0, 6.0),
        ([0.0, 1.0], [0.0, 1.0], [0.0, 5.0]),
    ],
)
def test_2d_regular_grid_interpolation(bilinear_grid_2d, x, y, expected):
    """Test in-domain evaluation of a 2-D regular_grid Function.

    Parameters
    ----------
    bilinear_grid_2d : Function
        2-D regular_grid Function for f(x, y) = 2x + 3y.
    x : float or list
        First input coordinate(s).
    y : float or list
        Second input coordinate(s).
    expected : float or list
        Expected function value(s).
    """
    result = bilinear_grid_2d(x, y)
    result_opt = bilinear_grid_2d.get_value_opt(x, y)

    assert np.isclose(result, expected, atol=1e-10).all()
    assert np.isclose(result_opt, expected, atol=1e-10).all()


@pytest.mark.parametrize(
    "x, y, z, expected",
    [
        (0.0, 0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0, 1.0),
        (0.0, 1.0, 0.0, 2.0),
        (0.0, 0.0, 1.0, 3.0),
        (0.5, 0.5, 0.5, 3.0),
        ([0.0, 1.0], [0.0, 0.0], [0.0, 0.0], [0.0, 1.0]),
    ],
)
def test_3d_regular_grid_interpolation(x, y, z, expected):
    """Test in-domain evaluation of a 3-D regular_grid Function.

    The sampled function is f(x, y, z) = x + 2y + 3z, which is trilinear so
    RegularGridInterpolator reproduces it exactly everywhere inside the domain.

    Parameters
    ----------
    x : float or list
        First input coordinate(s).
    y : float or list
        Second input coordinate(s).
    z : float or list
        Third input coordinate(s).
    expected : float or list
        Expected function value(s).
    """
    x_axis = np.array([0.0, 1.0])
    y_axis = np.array([0.0, 1.0])
    z_axis = np.array([0.0, 1.0])
    X, Y, Z = np.meshgrid(x_axis, y_axis, z_axis, indexing="ij")
    data = X + 2.0 * Y + 3.0 * Z
    func = Function(
        _grid_points([x_axis, y_axis, z_axis], data),
        inputs=["x", "y", "z"],
        outputs=["w"],
    )
    assert func.is_regular_grid

    result = func(x, y, z)
    result_opt = func.get_value_opt(x, y, z)

    assert np.isclose(result, expected, atol=1e-10).all()
    assert np.isclose(result_opt, expected, atol=1e-10).all()


@pytest.mark.parametrize(
    "extrapolation, x_out, y_out, expected",
    [
        # constant: clamp to boundary face and interpolate
        ("constant", 3.0, 0.0, 4.0),  # x clamped to 2 → 2*2 + 3*0 = 4
        ("constant", -1.0, 1.0, 3.0),  # x clamped to 0 → 2*0 + 3*1 = 3
        ("constant", 1.0, 5.0, 8.0),  # y clamped to 2 → 2*1 + 3*2 = 8
        # zero: always returns 0 outside domain
        ("zero", 3.0, 0.0, 0.0),
        ("zero", -1.0, 1.0, 0.0),
        # natural: linear continuation — exact for a bilinear underlying function
        ("natural", 3.0, 0.0, 6.0),  # 2*3 + 3*0 = 6
        ("natural", -1.0, 0.0, -2.0),  # 2*(-1) + 3*0 = -2
        ("natural", 0.0, 3.0, 9.0),  # 2*0 + 3*3 = 9
    ],
)
def test_regular_grid_extrapolation(extrapolation, x_out, y_out, expected):
    """Test out-of-domain behaviour for all extrapolation modes.

    Parameters
    ----------
    extrapolation : str
        Extrapolation mode: ``'constant'``, ``'zero'``, or ``'natural'``.
    x_out : float
        Out-of-domain x coordinate.
    y_out : float
        Out-of-domain y coordinate.
    expected : float
        Expected function value at the out-of-domain point.
    """
    x_axis = np.array([0.0, 1.0, 2.0])
    y_axis = np.array([0.0, 1.0, 2.0])
    X, Y = np.meshgrid(x_axis, y_axis, indexing="ij")
    data = 2.0 * X + 3.0 * Y
    func = Function(
        _grid_points([x_axis, y_axis], data),
        inputs=["x", "y"],
        outputs=["z"],
        extrapolation=extrapolation,
    )
    assert func.is_regular_grid

    result = func(x_out, y_out)

    assert np.isclose(result, expected, atol=1e-10)


@pytest.mark.parametrize(
    "bad_source, match",
    [
        # axes count doesn't match grid_data.ndim
        (
            ([np.array([0.0, 1.0])], np.ones((2, 2))),
            "Number of axes",
        ),
        # first axis length doesn't match first grid dimension
        (
            ([np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0])], np.ones((2, 2))),
            "Axis 0",
        ),
    ],
)
def test_regular_grid_invalid_source_raises(bad_source, match):
    """Test that a malformed ``(axes, grid_data)`` source raises ValueError.

    Parameters
    ----------
    bad_source : tuple
        An ``(axes, grid_data)`` tuple that is structurally invalid.
    match : str
        Substring expected in the exception message.
    """
    with pytest.raises(ValueError, match=match):
        Function(
            bad_source,
            inputs=["x", "y"],
            outputs=["z"],
            interpolation="regular_grid",
        )


def test_regular_grid_sorts_unsorted_axes():
    """A descending (or shuffled) axis is sorted, with the grid data reordered
    to match, so the resulting Function matches the equivalent ascending grid."""
    x_axis = np.array([0.0, 1.0, 2.0])
    y_axis = np.array([0.0, 1.0, 2.0])
    x_grid, y_grid = np.meshgrid(x_axis, y_axis, indexing="ij")
    data = 2.0 * x_grid + 3.0 * y_grid

    # The (axes, values) form is deprecated but must keep working
    with pytest.warns(DeprecationWarning, match="regular_grid"):
        ascending = Function(
            ([x_axis, y_axis], data),
            interpolation="regular_grid",
            extrapolation="natural",
        )
        # First axis descending, data reversed along that axis to describe the
        # SAME surface. It must be read in ascending order with the same values.
        descending = Function(
            ([x_axis[::-1], y_axis], data[::-1, :]),
            interpolation="regular_grid",
            extrapolation="natural",
        )
    assert np.all(np.diff(descending._grid.axes[0]) > 0)
    assert np.isclose(descending(1.5, 0.5), ascending(1.5, 0.5))


def test_regular_grid_repeated_axis_coordinate_raises():
    """An axis with duplicate coordinates cannot form a grid and raises a clear
    error instead of a cryptic SciPy failure."""
    with pytest.raises(ValueError, match="repeated coordinates"):
        Function(
            ([np.array([0.0, 1.0, 1.0]), np.array([0.0, 1.0, 2.0])], np.ones((3, 3))),
            interpolation="regular_grid",
        )


def test_regular_grid_dict_round_trip(bilinear_grid_2d):
    """A regular_grid Function round-trips through to_dict/from_dict, rebuilding
    from the (axes, grid_data) structure rather than the flat scatter source."""
    restored = Function.from_dict(bilinear_grid_2d.to_dict())

    assert restored.is_regular_grid
    assert restored.get_domain_dim() == 2
    for x, y in [(0.5, 1.5), (1.25, 0.75), (2.0, 2.0)]:
        assert np.isclose(restored(x, y), bilinear_grid_2d(x, y))


def test_previous_interpolation_holds_each_value_until_the_next_point():
    """A sampled signal keeps its value until the next sample."""
    held = Function(
        [[0.0, 0.0], [1.0, 0.5], [2.0, 0.2]],
        interpolation="previous",
        extrapolation="constant",
    )
    assert held.get_interpolation_method() == "previous"
    assert held(0.5) == 0.0
    assert held(1.0) == 0.5  # a point holds from its own time on
    assert held(1.99) == 0.5
    assert held(2.0) == 0.2
    assert held(5.0) == 0.2
    assert held(-1.0) == 0.0
    assert list(held.get_value([0.5, 1.5])) == [0.0, 0.5]


def test_previous_interpolation_extrapolates_at_the_edge_values():
    held = Function(
        [[0.0, 1.0], [1.0, 3.0]], interpolation="previous", extrapolation="natural"
    )
    assert held(-2.0) == 1.0
    assert held(4.0) == 3.0


def test_previous_interpolation_is_integrated_and_differentiated_exactly():
    """The area is that of the steps, and the slope between points is zero."""
    held = Function([[0.0, 1.0], [1.0, 3.0], [3.0, 5.0]], interpolation="previous")
    assert held.integral(0, 3) == pytest.approx(1.0 + 2 * 3.0)
    assert held.integral(0.5, 2.0) == pytest.approx(0.5 * 1.0 + 1.0 * 3.0)
    assert held.integral(2.0, 0.5) == pytest.approx(-3.5)
    assert held.integral_function()(3.0) == pytest.approx(7.0)
    assert held.average_function()(3.0) == pytest.approx(7.0 / 3)
    assert held.derivative_function(order=2)(0.5) == 0.0


def test_2d_linear_interpolation_no_nan_outside_convex_hull():
    """Test that querying a point inside the bounding box but outside the
    convex hull does not silently return NaN.

    Regression test for https://github.com/RocketPy-Team/RocketPy/issues/926.
    The point (0.3, 0.3) lies within the axis-aligned bounding box of the
    data but outside the convex hull, so LinearNDInterpolator would return
    NaN without proper hull detection.
    """
    data = [
        [0.0, 0.0, 0.000],
        [0.0, 0.1, 0.100],
        [0.0, 0.4, 0.400],
        [0.3, 0.2, 0.150],
    ]
    func = Function(data, interpolation="linear")
    result = func(0.3, 0.3)
    linear_nd = LinearNDPolation(np.array(data)[:, :-1], np.array(data)[:, -1])

    assert not np.isnan(result), (
        "f(0.3, 0.3) returned NaN. Point is outside the convex hull and "
        "should be routed to extrapolation, not silently return NaN."
    )
    assert linear_nd.extrapolation_mask(np.array([[0.3, 0.3]])).item()


def test_3d_linear_interpolation_no_nan_outside_convex_hull():
    """Extend the convex-hull regression (issue #926) to three dimensions.

    The fix in PR #969 targets N-dimensional linear interpolation, so a point
    inside the axis-aligned bounding box but outside the convex hull must not
    silently return NaN for 3D data either.
    """
    # Tetrahedron-like point cloud in the [0, 1]^3 bounding box.
    data = [
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 1.0],
        [0.2, 0.2, 0.2, 0.6],
    ]
    func = Function(data, interpolation="linear")
    # (0.9, 0.9, 0.9) is inside the bounding box but far outside the hull
    # (its coordinates sum to 2.7, well beyond the x + y + z <= 1 face).
    result = func(0.9, 0.9, 0.9)

    assert not np.isnan(result), (
        "f(0.9, 0.9, 0.9) returned NaN. Point is outside the 3D convex hull "
        "and should be routed to extrapolation, not silently return NaN."
    )


def _doubling_function():
    """Function f(x) = 2x on the domain [0, 10]."""
    return Function(np.column_stack([np.linspace(0, 10, 11), np.linspace(0, 20, 11)]))


@pytest.mark.parametrize("offset", [-1e-16, -1e-10, -9e-9])
def test_compose_clips_values_within_domain_tolerance(offset):
    """Inner values a roundoff below the domain are clipped, not rejected."""
    times = np.linspace(0.0, 5.0, 6)
    inner = Function(np.column_stack([times, np.full_like(times, offset)]))

    composed = _doubling_function().compose(inner)

    assert float(composed(2.0)) == pytest.approx(0.0, abs=1e-9)
    # Clipped to the domain edge, so the result is not extrapolated below 0
    assert float(composed(2.0)) >= 0.0


def test_compose_clips_values_above_domain_within_tolerance():
    times = np.linspace(0.0, 5.0, 6)
    inner = Function(np.column_stack([times, np.full_like(times, 10.0 + 1e-10)]))

    composed = _doubling_function().compose(inner)

    assert float(composed(2.0)) == pytest.approx(20.0)
    assert float(composed(2.0)) <= 20.0


def test_compose_tolerance_is_relative_to_domain_size():
    """The same absolute overshoot is accepted on a large domain only."""
    overshoot = 1e-7
    times = np.linspace(0.0, 5.0, 6)
    inner = Function(np.column_stack([times, np.full_like(times, -overshoot)]))

    wide_domain = np.linspace(0.0, 1e3, 11)
    wide = Function(np.column_stack([wide_domain, 2 * wide_domain]))
    narrow_domain = np.linspace(0.0, 1.0, 11)
    narrow = Function(np.column_stack([narrow_domain, 2 * narrow_domain]))

    assert float(wide.compose(inner)(2.0)) == pytest.approx(0.0, abs=1e-9)
    with pytest.raises(ValueError, match="must be within the domain"):
        narrow.compose(inner)


def test_compose_tol_widens_accepted_overshoot():
    times = np.linspace(0.0, 5.0, 6)
    inner = Function(np.column_stack([times, np.full_like(times, -1e-6)]))
    outer = _doubling_function()

    with pytest.raises(ValueError, match="must be within the domain"):
        outer.compose(inner)
    assert float(outer.compose(inner, tol=1e-6)(2.0)) == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("bad_value", [-1e-6, 10.0 + 1e-6])
def test_compose_raises_beyond_domain_tolerance(bad_value):
    times = np.linspace(0.0, 5.0, 6)
    inner = Function(np.column_stack([times, np.full_like(times, bad_value)]))

    with pytest.raises(ValueError, match="must be within the domain"):
        _doubling_function().compose(inner)


def test_compose_extrapolate_true_does_not_clip():
    times = np.linspace(0.0, 5.0, 6)
    inner = Function(np.column_stack([times, np.full_like(times, -1.0)]))
    outer = _doubling_function()
    outer.set_extrapolation("natural")

    composed = outer.compose(inner, extrapolate=True)

    assert float(composed(2.0)) == pytest.approx(-2.0)


@pytest.mark.parametrize(
    "outer_is_array, inner_is_array",
    [(True, False), (False, True), (False, False)],
    ids=["array-callable", "callable-array", "callable-callable"],
)
def test_compose_with_callable_source(outer_is_array, inner_is_array):
    doubling = np.column_stack([np.linspace(0, 10, 11), np.linspace(0, 20, 11)])
    outer = Function(doubling) if outer_is_array else Function(lambda v: v * 2.0)

    shift = np.column_stack([np.linspace(0, 5, 6), np.linspace(1, 6, 6)])
    inner = Function(shift) if inner_is_array else Function(lambda t: t + 1.0)

    # outer(inner(3)) == (3 + 1) * 2
    assert float(outer.compose(inner)(3.0)) == pytest.approx(8.0)


@pytest.mark.parametrize(
    "interpolation, value_at_jump", [("linear", 1), ("previous", 5)]
)
def test_repeated_input_of_a_table_is_a_jump(interpolation, value_at_jump):
    """A table that gives the same input twice jumps there, from the first
    value given to the second, and stays finite everywhere. Exactly at the
    jump, "linear" gives the first value and "previous" the second."""
    func = Function([[0, 1], [1, 1], [1, 5], [2, 5]], "x", "y", interpolation)

    assert func(0.999) == pytest.approx(1)
    assert func(1) == pytest.approx(value_at_jump)
    assert func(1.001) == pytest.approx(5)
    assert np.isfinite(func(np.linspace(0, 2, 201))).all()


@pytest.mark.parametrize(
    "points, start, value_at_start",
    [
        ([[0, 0], [0, 2], [1, 4]], 0, 0),
        ([[0, 0], [1, 4], [1, 6]], 1, 4),
    ],
    ids=["repeated first input", "repeated last input"],
)
def test_linear_table_is_finite_at_a_repeated_edge_input(points, start, value_at_start):
    """A jump at the first or at the last input of a linear table gives a
    number there, and a finite integral, instead of a division by zero."""
    func = Function(points, "x", "y", "linear", "constant")

    assert func(start) == pytest.approx(value_at_start)
    # No division by the zero width of the jump either
    with np.errstate(divide="raise", invalid="raise"):
        assert func.integral(0, 1) == pytest.approx(3 if start == 0 else 2)


@pytest.mark.parametrize(
    "source",
    [
        np.nan,
        np.inf,
        -np.inf,
        [[0, 0], [0.1, 2000], [3, 2000], [3.5, np.nan], [3.9, 0]],
        [[0, 0], [0.1, np.nan], [1, 2000]],
        [[0, 0], [np.inf, 1]],
    ],
)
def test_function_rejects_non_finite_source_values(source):
    """Scalar and array Function sources must contain only finite values."""
    with pytest.raises(ValueError, match="finite"):
        Function(source)


def test_function_array_error_reports_bad_row_index():
    """Array validation reports the first row index containing a non-finite value."""
    with pytest.raises(ValueError, match="row index 2"):
        Function([[0, 0], [1, 10], [2, np.nan], [3, 30]])


def test_function_regular_grid_rejects_non_finite_values():
    """Regular-grid sources reject non-finite axes and grid data."""
    with pytest.raises(ValueError, match="finite"):
        Function(
            (
                [np.array([0.0, 1.0]), np.array([0.0, 1.0])],
                np.array([[1.0, np.nan], [2.0, 3.0]]),
            ),
            interpolation="regular_grid",
        )
    with pytest.raises(ValueError, match="finite"):
        Function(
            (
                [np.array([0.0, np.inf]), np.array([0.0, 1.0])],
                np.array([[1.0, 2.0], [3.0, 4.0]]),
            ),
            interpolation="regular_grid",
        )
