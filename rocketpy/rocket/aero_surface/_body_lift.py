"""Body lift: the force of the air that crosses the rocket's body sideways.

At an angle of attack the air has a velocity component across the rocket's
axis, the crossflow. Each slice of the body feels the drag of that crossflow,
as a cylinder placed across the wind does:

    dF = 1/2 * rho * K * 2 r(x) * |c(x)| * c(x) * dx

with ``c(x)`` the crossflow velocity at the slice, ``r(x)`` the body radius
there and ``K = eta * Cdn``:

- ``Cdn`` is the drag coefficient of a very long cylinder across the wind. It
  depends on the Reynolds and Mach numbers of the crossflow.
- ``eta`` corrects for the finite length of the body, since the air also
  escapes around its two ends.

The method is that of Allen and Perkins [2], as written by Jorgensen [1], who
also gives ``Cdn`` and ``eta``. Galejs [3] describes its effect on model
rockets, where it is known as body lift.

References
----------
[1] Jorgensen, L. H. "Prediction of Static Aerodynamic Characteristics for
    Space-Shuttle-Like and Other Bodies at Angles of Attack from 0 to 180
    degrees". NASA TN D-6996, 1973.
[2] Allen, H. J., and Perkins, E. W. "A Study of Effects of Viscosity on Flow
    over Slender Inclined Bodies of Revolution". NACA Report 1048, 1951.
[3] Galejs, R. "Wind Instability: What Barrowman Left Out".
"""

import math
from functools import lru_cache

from rocketpy.mathutils.function import Function

# Finite-length factor against the length-to-diameter ratio, at low speed:
# figure 4 of [1]
_ETA_BY_LOG_FINENESS = Function(
    [
        (math.log10(ratio), eta)
        for ratio, eta in (
            (1, 0.53),
            (2, 0.57),
            (5, 0.62),
            (10, 0.68),
            (20, 0.755),
            (40, 0.82),
        )
    ],
    "Logarithm of the length-to-diameter ratio",
    "Finite-length factor",
    interpolation="linear",
    extrapolation="constant",
)
# The factor is 1 at supersonic speed [1]. The Mach numbers between which it
# gets there are a choice made here.
_ETA_LOW_SPEED_UNTIL = 0.8
_ETA_SUPERSONIC_SHARE = Function(
    [(_ETA_LOW_SPEED_UNTIL, 0.0), (1.1, 1.0)],
    "Mach number",
    "Share of the supersonic finite-length factor",
    interpolation="linear",
    extrapolation="constant",
)

# Crossflow drag coefficient against the crossflow Mach number: figure 1 of [1]
_CDN_LOW_SPEED = 1.2
_CDN_BY_MACH = Function(
    [
        (0.0, _CDN_LOW_SPEED),
        (0.2, _CDN_LOW_SPEED),
        (0.3, 1.25),
        (0.4, 1.29),
        (0.5, 1.37),
        (0.6, 1.52),
        (0.7, 1.62),
        (0.8, 1.62),
        (0.95, 2.10),
        (1.0, 2.03),
        (1.1, 1.81),
        (1.2, 1.67),
        (1.3, 1.60),
        (1.4, 1.57),
        (1.5, 1.53),
        (2.0, 1.43),
        (2.4, 1.38),
        (2.8, 1.36),
        (3.2, 1.34),
        (4.0, 1.32),
        (4.8, 1.30),
    ],
    "Crossflow Mach number",
    "Crossflow drag coefficient",
    interpolation="linear",
    extrapolation="constant",
)

# Crossflow drag coefficient against the crossflow Reynolds number, at low
# crossflow Mach numbers: figure 2 of [1]
_REYNOLDS_DROP_START = 1.7e5
_CDN_BY_LOG_REYNOLDS = Function(
    [
        (math.log10(reynolds), cdn)
        for reynolds, cdn in (
            (_REYNOLDS_DROP_START, _CDN_LOW_SPEED),
            (2.0e5, 1.15),
            (2.5e5, 1.065),
            (2.85e5, 1.00),
            (3.3e5, 0.86),
            (3.6e5, 0.76),
            (3.9e5, 0.60),
            (4.3e5, 0.32),
            (5.0e5, 0.29),
            (1.0e6, 0.33),
            (2.0e6, 0.45),
            (3.2e6, 0.57),
            (5.0e6, 0.62),
            (1.0e7, 0.65),
        )
    ],
    "Logarithm of the crossflow Reynolds number",
    "Crossflow drag coefficient",
    interpolation="linear",
    extrapolation="constant",
)
# Crossflow Mach numbers between which the Reynolds number stops mattering [1]
_REYNOLDS_DROP_SHARE = Function(
    [(0.4, 1.0), (0.5, 0.0)],
    "Crossflow Mach number",
    "Share of the drop with the Reynolds number",
    interpolation="linear",
    extrapolation="constant",
)

# Below these crossflow Reynolds and Mach numbers ``Cdn`` is the low-speed value
_CONSTANT_CDN_BELOW = (_REYNOLDS_DROP_START, 0.2)

# Gauss's rule with 4 points on [-1, 1], used on this many pieces of each
# side of a tube where ``Cdn`` changes along it
_PIECES_PER_SIDE = 4
_GAUSS_POINTS = (
    -0.8611363115940526,
    -0.3399810435848563,
    0.3399810435848563,
    0.8611363115940526,
)
_GAUSS_WEIGHTS = (
    0.3478548451374538,
    0.6521451548625461,
    0.6521451548625461,
    0.3478548451374538,
)
# Change of the crossflow from the middle of a tube to its ends, as a share of
# the crossflow at the middle, below which the exact sum loses its precision
_SLOW_ROTATION = 1e-3


@lru_cache(maxsize=256)
def _low_speed_finite_length_factor(fineness):
    """Factor ``eta`` at low speed. Kept for the last bodies asked for, since
    a flight asks for the same body at every step."""
    return _ETA_BY_LOG_FINENESS.get_value_opt(math.log10(fineness))


def finite_length_factor(fineness, mach):
    """Factor ``eta`` that corrects the crossflow drag for the finite length of
    the body.

    Parameters
    ----------
    fineness : float
        Length of the whole body divided by its diameter.
    mach : float
        Free-stream Mach number.

    Returns
    -------
    float
        ``eta``, between 0.53 and 1.
    """
    low_speed = _low_speed_finite_length_factor(fineness)
    if mach <= _ETA_LOW_SPEED_UNTIL:
        return low_speed
    share = _ETA_SUPERSONIC_SHARE.get_value_opt(mach)
    return low_speed + (1.0 - low_speed) * share


def crossflow_drag_coefficient(reynolds, mach):
    """Drag coefficient ``Cdn`` of a very long circular cylinder placed across
    the wind.

    Parameters
    ----------
    reynolds : float
        Reynolds number of the crossflow, based on the cylinder's diameter.
    mach : float
        Mach number of the crossflow.

    Returns
    -------
    float
        ``Cdn``, based on the cylinder's diameter times its length.
    """
    if reynolds <= _REYNOLDS_DROP_START:
        if mach <= _CONSTANT_CDN_BELOW[1]:
            return _CDN_LOW_SPEED
        return _CDN_BY_MACH.get_value_opt(mach)
    by_mach = _CDN_BY_MACH.get_value_opt(mach)
    drop = 1.0 - (
        _CDN_BY_LOG_REYNOLDS.get_value_opt(math.log10(reynolds)) / _CDN_LOW_SPEED
    )
    return by_mach * (1.0 - drop * _REYNOLDS_DROP_SHARE.get_value_opt(mach))


def crossflow_force_at_a_point(crossflow_x, crossflow_y, reynolds, mach):
    """Crossflow drag on a slice of the body, per unit of its side-view area,
    of dynamic pressure and of ``eta``.

    Parameters
    ----------
    crossflow_x, crossflow_y : float
        Velocity of the slice relative to the air, across the rocket's axis,
        divided by the free-stream speed.
    reynolds : float
        Reynolds number based on the free-stream speed and the diameter of the
        slice.
    mach : float
        Free-stream Mach number.

    Returns
    -------
    tuple of float
        The two components ``Cdn * |c| * c``. The force on the body is opposite
        to them.
    """
    speed = math.hypot(crossflow_x, crossflow_y)
    scale = crossflow_drag_coefficient(reynolds * speed, mach * speed) * speed
    return scale * crossflow_x, scale * crossflow_y


def _speed_moments(distance, gradient, x):
    """Antiderivatives of ``speed``, ``x * speed`` and ``x**2 * speed`` at
    ``x``, for ``speed = sqrt(distance**2 + (gradient * x)**2)``."""
    speed = math.sqrt(distance**2 + (gradient * x) ** 2)
    if distance > 0:
        curved = distance**2 / gradient * math.asinh(gradient * x / distance)
    else:
        curved = 0.0
    zeroth = (x * speed + curved) / 2
    first = speed**3 / (3 * gradient**2)
    second = (x * speed**3 - distance**2 * zeroth) / (4 * gradient**2)
    return zeroth, first, second


def _sum_by_gauss(crossflow, gradient, sides, pieces, reynolds, mach):
    """Sum of the slice forces of a tube and of their moments by Gauss's rule.

    ``crossflow`` and ``gradient`` are the ``(x, y)`` pairs that
    :func:`crossflow_force_along_a_tube` takes. ``sides`` are the distances
    from the middle of the tube that bound the stretches to sum over, each one
    cut in ``pieces`` equal pieces."""
    force_x = force_y = moment_x = moment_y = 0.0
    for side_start, side_end in zip(sides, sides[1:]):
        half_width = (side_end - side_start) / (2 * pieces)
        for piece in range(pieces):
            middle = side_start + (2 * piece + 1) * half_width
            for point, weight in zip(_GAUSS_POINTS, _GAUSS_WEIGHTS):
                s = middle + half_width * point
                at_x, at_y = crossflow_force_at_a_point(
                    crossflow[0] + gradient[0] * s,
                    crossflow[1] + gradient[1] * s,
                    reynolds,
                    mach,
                )
                weight *= half_width
                force_x += weight * at_x
                force_y += weight * at_y
                moment_x += weight * at_x * s
                moment_y += weight * at_y * s
    return force_x, force_y, moment_x, moment_y


def crossflow_force_along_a_tube(
    crossflow_x, crossflow_y, gradient_x, gradient_y, length, reynolds, mach
):
    """Crossflow drag on a tube of constant diameter whose crossflow changes
    along its length, as it does when the rocket rotates.

    The crossflow at a distance ``s`` from the middle of the tube is
    ``c(s) = crossflow + gradient * s``, and the force of each slice (see
    :func:`crossflow_force_at_a_point`) is summed along the tube.

    Where ``Cdn`` is the same all along the tube, which is the usual case,
    the sum is exact. Otherwise it is taken by Gauss's rule on pieces of the
    tube, cut first where the crossflow is weakest, since it may reverse
    there. A slow rotation, which changes the crossflow little along the
    tube, is also summed by Gauss's rule, in one piece.

    Parameters
    ----------
    crossflow_x, crossflow_y : float
        Crossflow at the middle of the tube, divided by the free-stream speed.
    gradient_x, gradient_y : float
        Change of that crossflow per meter along the tube, toward the nose.
    length : float
        Length of the tube, in meters.
    reynolds : float
        Reynolds number based on the free-stream speed and the tube diameter.
    mach : float
        Free-stream Mach number.

    Returns
    -------
    tuple of float
        ``(force_x, force_y, moment_x, moment_y)``: the sum of
        ``Cdn * |c| * c`` along the tube, in meters, and the sum of the same
        times ``s``, in square meters.
    """
    half = length / 2
    gradient = math.hypot(gradient_x, gradient_y)
    # Change of the crossflow from the middle of the tube to its ends
    change = gradient * half
    # A rotation too slow to change the crossflow along the tube
    if change <= 1e-12:
        force_x, force_y = crossflow_force_at_a_point(
            crossflow_x, crossflow_y, reynolds, mach
        )
        return force_x * length, force_y * length, 0.0, 0.0
    crossflow = (crossflow_x, crossflow_y)
    gradients = (gradient_x, gradient_y)
    # A slow rotation, where the exact sum below would lose its precision
    if change <= _SLOW_ROTATION * math.hypot(crossflow_x, crossflow_y):
        return _sum_by_gauss(crossflow, gradients, (-half, half), 1, reynolds, mach)

    # The crossflow is weakest at ``weakest``. From there, with ``x`` the
    # distance to that point, c = across + gradient * x, where ``across`` is
    # the part of the crossflow that the rotation does not change.
    weakest = -(crossflow_x * gradient_x + crossflow_y * gradient_y) / gradient**2
    across_x = crossflow_x + gradient_x * weakest
    across_y = crossflow_y + gradient_y * weakest
    start, end = -half - weakest, half - weakest

    # The crossflow is strongest at one of the two ends
    distance = math.hypot(across_x, across_y)
    strongest = math.hypot(distance, gradient * max(abs(start), abs(end)))
    reynolds_limit, mach_limit = _CONSTANT_CDN_BELOW
    if reynolds * strongest <= reynolds_limit and mach * strongest <= mach_limit:
        zeroth, first, second = _speed_moments(distance, gradient, end)
        at_start = _speed_moments(distance, gradient, start)
        zeroth = _CDN_LOW_SPEED * (zeroth - at_start[0])
        first = _CDN_LOW_SPEED * (first - at_start[1])
        second = _CDN_LOW_SPEED * (second - at_start[2])
        return (
            across_x * zeroth + gradient_x * first,
            across_y * zeroth + gradient_y * first,
            across_x * (first + weakest * zeroth)
            + gradient_x * (second + weakest * first),
            across_y * (first + weakest * zeroth)
            + gradient_y * (second + weakest * first),
        )

    sides = (-half, weakest, half) if -half < weakest < half else (-half, half)
    return _sum_by_gauss(crossflow, gradients, sides, _PIECES_PER_SIDE, reynolds, mach)
