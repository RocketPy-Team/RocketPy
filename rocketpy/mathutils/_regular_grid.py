"""Find out whether a table of points covers a regular grid.

A table of points over two or more variables covers a regular grid when it
holds every combination of the values taken by each variable, exactly once.
Such a table is interpolated one variable at a time, which is both faster and
more accurate than treating its points as scattered. The ``Function`` class
checks every table it is given; the interpolation itself is built in
``rocketpy.mathutils._calc``.
"""

import warnings
from typing import NamedTuple

import numpy as np

# The methods of SciPy's ``RegularGridInterpolator``, under the names a
# ``Function`` accepts. ``spline``, ``akima`` and ``polynomial`` are written for
# a single variable, so they are read as their closest counterparts on a grid.
GRID_METHODS = {
    "linear": "linear",
    "nearest": "nearest",
    "slinear": "slinear",
    "cubic": "cubic",
    "quintic": "quintic",
    "pchip": "pchip",
    "spline": "cubic",
    "akima": "pchip",
    "polynomial": "cubic",
}
# Points each method needs along every axis. SciPy raises on a coarser grid.
GRID_MIN_POINTS = {
    "nearest": 1,
    "linear": 2,
    "slinear": 2,
    "pchip": 4,
    "cubic": 4,
    "quintic": 6,
}
# Methods written for scattered points, which keep a table off the grid
SCATTERED_METHODS = ("shepard", "rbf")


class RegularGrid(NamedTuple):
    """Values on a regular grid.

    Attributes
    ----------
    axes : list of numpy.ndarray
        Values taken by each variable, in increasing order.
    values : numpy.ndarray
        Value at each node, with one dimension per variable: ``values[i, j]``
        is the value at ``axes[0][i]`` and ``axes[1][j]``.
    """

    axes: list
    values: np.ndarray


def find_grid(points):
    """Read a table of points as a regular grid, if it is one.

    Parameters
    ----------
    points : numpy.ndarray
        One row per point: the value of each variable, then the value of the
        data there. The rows may come in any order.

    Returns
    -------
    RegularGrid or None
        The grid, or ``None`` when the points do not cover one: fewer than
        two variables, fewer than two values of any of them, a combination
        missing or repeated, or a coordinate that is not finite.
    """
    coordinates = points[:, :-1]
    if coordinates.shape[1] < 2 or not np.isfinite(coordinates).all():
        return None
    # The values each variable takes, and where each point sits along them
    axes, indices = zip(
        *(np.unique(column, return_inverse=True) for column in coordinates.T)
    )
    shape = tuple(len(axis) for axis in axes)
    if min(shape) < 2 or np.prod(shape) != len(points):
        return None
    # There are as many points as nodes, so a node left empty means that
    # another one is repeated
    values = np.empty(shape)
    filled = np.zeros(shape, dtype=bool)
    values[indices] = points[:, -1]
    filled[indices] = True
    if not filled.all():
        return None
    return RegularGrid([np.asarray(axis, dtype=np.float64) for axis in axes], values)


def grid_method(method, axes, name=None):
    """The interpolation used on a grid for the method asked for.

    Parameters
    ----------
    method : str or None
        Interpolation asked for, under any name a ``Function`` accepts:
        ``"linear"``, ``"nearest"``, ``"slinear"``, ``"cubic"``,
        ``"quintic"``, ``"pchip"``, or ``"spline"``, ``"akima"`` and
        ``"polynomial"``, which are read as ``"cubic"``, ``"pchip"`` and
        ``"cubic"``. ``None`` gives ``"linear"``.
    axes : list of numpy.ndarray
        Values taken by each variable.
    name : str, optional
        What the data is called, used in the warnings only.

    Returns
    -------
    str
        The method. An unknown name, or a method needing more points along an
        axis than the grid has (4 for ``"cubic"`` and ``"pchip"``, 6 for
        ``"quintic"``), gives ``"linear"`` with a warning.
    """
    of_name = f" of '{name}'" if isinstance(name, str) else ""
    resolved = GRID_METHODS.get((method or "linear").lower())
    if resolved is None:
        warnings.warn(
            f"Interpolation method set to 'linear' because the {method} "
            f"method is not supported for the regular grid{of_name}. The "
            "supported methods are 'linear', 'nearest', 'slinear', 'cubic', "
            "'quintic' and 'pchip'."
        )
        return "linear"
    smallest_axis = min(len(axis) for axis in axes)
    if smallest_axis < GRID_MIN_POINTS[resolved]:
        warnings.warn(
            f"Interpolation method '{resolved}' needs at least "
            f"{GRID_MIN_POINTS[resolved]} points per axis, but the coarsest "
            f"axis{of_name} has {smallest_axis}; falling back to 'linear'."
        )
        return "linear"
    return resolved


def is_axes_and_values(source):
    """Check whether ``source`` is given as a grid, ``(axes, values)``.

    That is one sequence of values for each variable, then the data on the
    grid they span. A table of points never matches, since its rows hold
    numbers where the axes hold sequences.

    Parameters
    ----------
    source : object
        The data to check.

    Returns
    -------
    bool
        True if ``source`` is an ``(axes, values)`` pair.
    """
    return (
        isinstance(source, (tuple, list))
        and len(source) == 2
        and isinstance(source[0], (tuple, list))
        and len(source[0]) > 0
        and all(np.ndim(axis) == 1 for axis in source[0])
    )


def points_from_axes(axes, values):
    """Write values given on a grid as a table of points.

    Parameters
    ----------
    axes : sequence of array_like
        Values taken by each variable, in any order, without repetition.
    values : array_like
        Value at each node, with one dimension per variable.

    Returns
    -------
    numpy.ndarray
        One row per node: the value of each variable, then the value of the
        data there.
    """
    axes = [np.asarray(axis, dtype=np.float64) for axis in axes]
    values = np.asarray(values, dtype=np.float64)
    if len(axes) != values.ndim:
        raise ValueError(
            f"Number of axes ({len(axes)}) must match grid_data dimensions "
            f"({values.ndim})."
        )
    for i, axis in enumerate(axes):
        if axis.size != values.shape[i]:
            raise ValueError(
                f"Axis {i} has {axis.size} points but grid dimension {i} has "
                f"{values.shape[i]} points."
            )
        if len(np.unique(axis)) != axis.size:
            raise ValueError(f"Axis {i} has repeated coordinates.")
    mesh = np.meshgrid(*axes, indexing="ij")
    return np.column_stack([m.ravel() for m in mesh] + [values.ravel()])
