"""N-D interpolation and extrapolation strategies.

Sampled N-D coordinates are real-valued. Complex query coordinates are not
supported and are rejected by the evaluator before reaching these strategies.
"""

from __future__ import annotations

from bisect import bisect_right

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import (
    LinearNDInterpolator,
    NearestNDInterpolator,
    RBFInterpolator,
    RegularGridInterpolator,
)
from scipy.spatial import Delaunay  # pylint: disable=no-name-in-module
from scipy.spatial.distance import cdist

from rocketpy.mathutils._calc.polation_base import PolationBase


class LinearNDPolation(PolationBase):
    """Linear interpolation for N-dimensional scattered data."""

    __slots__ = ("_interpolator", "_triangulation")

    def __init__(self, domain: NDArray[np.float64], image: NDArray[np.float64]) -> None:
        """Initialize the LinearNDPolation.

        Parameters
        ----------
        domain : np.ndarray
            The domain coordinates of shape (n_samples, n_dimensions).
        image : np.ndarray
            The function values at the domain coordinates of shape
            (n_samples,).
        """
        self._triangulation = Delaunay(domain)
        self._interpolator = LinearNDInterpolator(self._triangulation, image)

    def evaluate(
        self, x: NDArray[np.float64], _is_iterable: bool | None = None
    ) -> NDArray[np.float64]:
        """Evaluate the linear interpolation at the given coordinates.

        Parameters
        ----------
        x : np.ndarray
            The points where the function is to be evaluated, of shape
            (n_points, n_dimensions).
        _is_iterable : bool, optional
            Whether the input represents a batch of points. Default is None.

        Returns
        -------
        np.ndarray
            The interpolated values at the given coordinates.
        """
        return self._interpolator(x)

    def extrapolation_mask(self, x: NDArray[np.float64]) -> NDArray[np.bool_]:
        """Return True for points outside the Delaunay triangulation.

        ``LinearNDInterpolator`` returns NaN outside the convex hull even when
        a point is inside the axis-aligned bounds. Pre-checking the simplex
        lets the evaluator route those points directly to extrapolation.
        """
        points = np.asarray(x, dtype=float)
        return self._triangulation.find_simplex(points) < 0


class RbfNDPolation(PolationBase):
    """Radial Basis Function (RBF) interpolation for N-dimensional scattered data."""

    __slots__ = ("_interpolator",)

    def __init__(
        self,
        domain: NDArray[np.float64],
        image: NDArray[np.float64],
        neighbors: int = 100,
    ) -> None:
        """Initialize the RbfNDPolation.

        Parameters
        ----------
        domain : np.ndarray
            The domain coordinates of shape (n_samples, n_dimensions).
        image : np.ndarray
            The function values at the domain coordinates of shape (n_samples,).
        neighbors : int, optional
            Number of nearest neighbors to use for interpolation. Default is 100.
        """
        self._interpolator = RBFInterpolator(domain, image, neighbors=neighbors)

    def evaluate(
        self, x: NDArray[np.float64], _is_iterable: bool | None = None
    ) -> NDArray[np.float64]:
        """Evaluate the RBF interpolation at the given coordinates.

        Parameters
        ----------
        x : np.ndarray
            The points where the function is to be evaluated, of shape
            (n_points, n_dimensions).
        _is_iterable : bool, optional
            Whether the input represents a batch of points. Default is None.

        Returns
        -------
        np.ndarray
            The interpolated values at the given coordinates.
        """
        return self._interpolator(x)


class ShepardNDPolation(PolationBase):
    """Shepard (IDW) interpolation for scattered ND data."""

    __slots__ = ("_domain", "_image")

    def __init__(self, domain: NDArray[np.float64], image: NDArray[np.float64]) -> None:
        """Initialize the ShepardNDPolation.

        Parameters
        ----------
        domain : np.ndarray
            The domain coordinates of shape (n_samples, n_dimensions).
        image : np.ndarray
            The function values at the domain coordinates of shape
            (n_samples,).
        """
        self._domain = np.asarray(domain, dtype=float)
        self._image = np.asarray(image, dtype=float)

    def evaluate(
        self, x: NDArray[np.float64], _is_iterable: bool | None = None
    ) -> NDArray[np.float64]:
        """Evaluate the Shepard interpolation at the given coordinates.

        Parameters
        ----------
        x : np.ndarray
            The points where the function is to be evaluated, of shape
            (n_points, n_dimensions).
        _is_iterable : bool, optional
            Whether the input represents a batch of points. Default is None.

        Returns
        -------
        np.ndarray
            The interpolated values at the given coordinates.
        """
        points = np.asarray(x, dtype=float)
        arg_qty = points.shape[0]

        # Vectorized path
        distances_sq = cdist(points, self._domain, metric="sqeuclidean")
        zero_mask = distances_sq == 0
        exact_match_rows = np.any(zero_mask, axis=1)

        with np.errstate(divide="ignore"):
            weights = distances_sq ** (-1.5)
        weights[exact_match_rows] = 0.0

        numerator = np.sum(self._image * weights, axis=1)
        denominator = np.sum(weights, axis=1)

        result = np.empty(arg_qty, dtype=float)
        valid = ~exact_match_rows
        result[valid] = numerator[valid] / denominator[valid]

        if exact_match_rows.any():
            match_indices = np.argmax(zero_mask[exact_match_rows], axis=1)
            result[exact_match_rows] = self._image[match_indices]

        return result


class ConstantNDExtrapolation(PolationBase):
    """Constant extrapolation for N-dimensional data using nearest neighbors."""

    __slots__ = ("_interpolator",)

    def __init__(self, domain: NDArray[np.float64], image: NDArray[np.float64]) -> None:
        """Initialize the ConstantNDExtrapolation.

        Parameters
        ----------
        domain : np.ndarray
            The domain coordinates of shape (n_samples, n_dimensions).
        image : np.ndarray
            The function values at the domain coordinates of shape
            (n_samples,).
        """
        self._interpolator = NearestNDInterpolator(domain, image)

    def evaluate(
        self, x: NDArray[np.float64], _is_iterable: bool | None = None
    ) -> NDArray[np.float64]:
        """Evaluate the constant extrapolation at the given coordinates.

        Parameters
        ----------
        x : np.ndarray
            The points where the function is to be evaluated, of shape
            (n_points, n_dimensions).
        _is_iterable : bool, optional
            Whether the input represents a batch of points. Default is None.

        Returns
        -------
        np.ndarray
            The extrapolated values at the given coordinates.
        """
        return self._interpolator(x)


class ZeroNDExtrapolation(PolationBase):
    """Zero extrapolation for N-dimensional data, returning zero
    for all points.
    """

    __slots__ = ()

    def evaluate(
        self, x: NDArray[np.float64], _is_iterable: bool | None = None
    ) -> NDArray[np.float64]:
        """Evaluate the zero extrapolation at the given coordinates.

        Parameters
        ----------
        x : np.ndarray
            The points where the function is to be evaluated, of shape
            (n_points, n_dimensions).
        _is_iterable : bool, optional
            Whether the input represents a batch of points. Default is None.

        Returns
        -------
        np.ndarray
            An array of zeros matching the number of input points.
        """
        points = np.asarray(x)
        return np.zeros(points.shape[0], dtype=float)


class RbfNaturalNDExtrapolation(PolationBase):
    """Natural RBF extrapolation for N-dimensional data."""

    __slots__ = ("_interpolator",)

    def __init__(self, domain: NDArray[np.float64], image: NDArray[np.float64]) -> None:
        """Initialize the RbfNaturalNDExtrapolation.

        Parameters
        ----------
        domain : np.ndarray
            The domain coordinates of shape (n_samples, n_dimensions).
        image : np.ndarray
            The function values at the domain coordinates of shape
            (n_samples,).
        """
        self._interpolator = RBFInterpolator(domain, image)

    def evaluate(
        self, x: NDArray[np.float64], _is_iterable: bool | None = None
    ) -> NDArray[np.float64]:
        """Evaluate the natural RBF extrapolation at the given coordinates.

        Parameters
        ----------
        x : np.ndarray
            The points where the function is to be evaluated, of shape
            (n_points, n_dimensions).
        _is_iterable : bool, optional
            Whether the input represents a batch of points. Default is None.

        Returns
        -------
        np.ndarray
            The extrapolated values at the given coordinates.
        """
        return self._interpolator(x)


class RegularGridInterpolation(PolationBase):
    """Interpolation one variable at a time, on data given on a regular grid.

    Outside the grid it continues the interpolation of the cells at its edge,
    which is the natural extrapolation of the grid.
    """

    __slots__ = ("_interpolator", "evaluate_point")

    def __init__(
        self,
        grid_axes: list[NDArray[np.float64]],
        grid_data: NDArray[np.float64],
        method: str = "linear",
    ) -> None:
        """Initialize the RegularGridInterpolation.

        Parameters
        ----------
        grid_axes : list of np.ndarray
            Values taken by each variable, in increasing order.
        grid_data : np.ndarray
            Value at each node, with one dimension per variable.
        method : str, optional
            One of SciPy's ``RegularGridInterpolator`` methods: ``"linear"``,
            ``"nearest"``, ``"slinear"``, ``"cubic"``, ``"quintic"`` or
            ``"pchip"``. Default is ``"linear"``.
        """
        self._interpolator = RegularGridInterpolator(
            grid_axes, grid_data, method=method, bounds_error=False, fill_value=None
        )
        if method == "linear":
            self.evaluate_point = _linear_grid_point(grid_axes, grid_data)
        else:
            self.evaluate_point = self._scipy_point

    def evaluate(
        self, x: NDArray[np.float64], _is_iterable: bool | None = None
    ) -> NDArray[np.float64]:
        """Evaluate the interpolation at points of shape (n_points, n_dims)."""
        return self._interpolator(x)

    def _scipy_point(self, *args):
        """Evaluate the interpolation at a single point given as numbers."""
        if any(np.iscomplexobj(x) for x in args):
            raise TypeError("Complex coordinates are not supported.")
        return float(self._interpolator([args])[0])


def _linear_grid_point(grid_axes, grid_data):
    """Build the evaluation of the linear interpolation at a single point.

    A simulation asks for one point at a time, which SciPy is slow at. This
    finds the cell around the point and blends the values at its corners, which
    gives the values of SciPy's interpolator, inside and outside the grid. It
    keeps plain lists, faster to index one number at a time than arrays: the
    axes, the values in a flat list, the step in that list between neighbors
    along each axis, and, for each corner of a cell, whether it lies on the
    lower (0) or upper (1) grid line of each variable with its offset in the
    flat list.
    """
    axes = [axis.tolist() for axis in grid_axes]
    strides = [int(np.prod(grid_data.shape[i + 1 :])) for i in range(len(axes))]
    corners = [
        (corner, sum(bit * stride for bit, stride in zip(corner, strides)))
        for corner in np.ndindex(*([2] * len(axes)))
    ]
    values = np.asarray(grid_data, dtype=np.float64).ravel().tolist()

    def evaluate_point(*args):
        base = 0
        fractions = []
        for x, axis, stride in zip(args, axes, strides):
            i = min(max(bisect_right(axis, x) - 1, 0), len(axis) - 2)
            fractions.append((x - axis[i]) / (axis[i + 1] - axis[i]))
            base += i * stride
        result = 0.0
        for corner, offset in corners:
            weight = 1.0
            for bit, fraction in zip(corner, fractions):
                weight *= fraction if bit else 1.0 - fraction
            result += weight * values[base + offset]
        return result

    return evaluate_point


class RegularGridConstantExtrapolation(PolationBase):
    """Extrapolation on a regular grid holding the value at its nearest edge."""

    __slots__ = ("_interpolation", "_lower", "_upper")

    def __init__(
        self,
        interpolation: RegularGridInterpolation,
        grid_axes: list[NDArray[np.float64]],
    ) -> None:
        """Initialize the RegularGridConstantExtrapolation.

        Parameters
        ----------
        interpolation : RegularGridInterpolation
            The interpolation of the grid, evaluated at the point moved onto
            the edge of the grid.
        grid_axes : list of np.ndarray
            Values taken by each variable, in increasing order.
        """
        self._interpolation = interpolation
        self._lower = [float(axis[0]) for axis in grid_axes]
        self._upper = [float(axis[-1]) for axis in grid_axes]

    def evaluate(
        self, x: NDArray[np.float64], _is_iterable: bool | None = None
    ) -> NDArray[np.float64]:
        """Evaluate at points of shape (n_points, n_dims), each moved onto the
        edge of the grid."""
        return self._interpolation.evaluate(np.clip(x, self._lower, self._upper))

    def evaluate_point(self, *args):
        """Evaluate at a single point, moved onto the edge of the grid."""
        return self._interpolation.evaluate_point(
            *(min(max(x, lo), hi) for x, lo, hi in zip(args, self._lower, self._upper))
        )


class RegularGridZeroExtrapolation(PolationBase):
    """Regular grid extrapolation using zeros."""

    __slots__ = ()

    def evaluate(
        self, x: NDArray[np.float64], _is_iterable: bool | None = None
    ) -> NDArray[np.float64]:
        """Return zeros, one per point of the (n_points, n_dims) input."""
        return np.zeros(len(x))

    def evaluate_point(self, *args):  # pylint: disable=unused-argument
        """Return zero for a single point."""
        return 0.0
