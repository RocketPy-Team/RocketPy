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

The method is that of Allen and Perkins, as written by Jorgensen (1973), who
also gives ``Cdn`` and ``eta``. Galejs named the effect "body lift".

References
----------
[1] Jorgensen, L. H. "Prediction of Static Aerodynamic Characteristics for
    Space-Shuttle-Like and Other Bodies at Angles of Attack from 0 to 180
    degrees". NASA TN D-6996, 1973.
[2] Allen, H. J., and Perkins, E. W. "Characteristics of Flow over Inclined
    Bodies of Revolution". NACA RM A50L07, 1951.
[3] Galejs, R. "Wind Instability: What Barrowman Left Out".
"""

import math
from bisect import bisect_right

# Finite-length factor of a circular cylinder against its length-to-diameter
# ratio, read from figure 4 of [1]. Measured at low speed.
_ETA_LOG_FINENESS = tuple(math.log10(ratio) for ratio in (1, 2, 5, 10, 20, 40))
_ETA = (0.53, 0.57, 0.62, 0.68, 0.755, 0.82)
# At supersonic speed the factor is taken as 1 [1]. Nothing was measured in
# between, so it goes from its low-speed value to 1 along a straight line over
# the band the Barrowman surfaces use for their own transonic correction.
_ETA_MACH_BAND = (0.8, 1.1)

# Crossflow drag coefficient against the crossflow Mach number, read from
# figure 1 of [1]. Between Mach 0.8 and 1.3 it follows the only data of that
# range, a flight test.
# fmt: off
_CDN_MACH = (
    0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.95, 1.0, 1.1,
    1.2, 1.3, 1.4, 1.5, 2.0, 2.4, 2.8, 3.2, 4.0, 4.8,
)
_CDN_BY_MACH = (
    1.20, 1.20, 1.25, 1.29, 1.37, 1.52, 1.62, 1.62, 2.10, 2.03, 1.81,
    1.67, 1.60, 1.57, 1.53, 1.43, 1.38, 1.36, 1.34, 1.32, 1.30,
)
# fmt: on

# Crossflow drag coefficient against the crossflow Reynolds number at low
# crossflow Mach numbers, read from figure 2 of [1]: 1.2 until the flow around
# the cylinder turns turbulent, a sharp drop, and a slow recovery. Above the
# drop the measurements are a wide band; this is a line through its middle.
_CDN_LOG_REYNOLDS = tuple(
    math.log10(reynolds)
    for reynolds in (
        1.7e5,
        2.0e5,
        2.5e5,
        2.85e5,
        3.3e5,
        3.6e5,
        3.9e5,
        4.3e5,
        5.0e5,
        1.0e6,
        2.0e6,
        3.2e6,
        5.0e6,
        1.0e7,
    )
)
# fmt: off
_CDN_BY_REYNOLDS = (
    1.20, 1.15, 1.065, 1.00, 0.86, 0.76, 0.60,
    0.32, 0.29, 0.33, 0.45, 0.57, 0.62, 0.65,
)
# fmt: on
_CDN_LOW_SPEED = 1.2
_REYNOLDS_DROP_START = 1.7e5
# The Reynolds number only matters while the crossflow is well subsonic [1]:
# in full up to the first Mach number, not at all from the second
_REYNOLDS_MACH_BAND = (0.4, 0.5)

# Below these crossflow Reynolds and Mach numbers ``Cdn`` is the low-speed value
_CONSTANT_CDN_BELOW = (_REYNOLDS_DROP_START, 0.2)

# Where ``Cdn`` changes along a tube, the force is summed by Gauss's rule:
# each side of the tube is cut in this many equal pieces, with these points
# and weights (on [-1, 1]) in each. Chosen so that the sum is within about
# 1% of the exact one in the hardest cases (see the unit tests).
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


def _interpolate(x, xs, ys):
    """Linear interpolation in a table, held constant outside it."""
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    i = bisect_right(xs, x)
    x0, x1 = xs[i - 1], xs[i]
    return ys[i - 1] + (ys[i] - ys[i - 1]) * (x - x0) / (x1 - x0)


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
    low_speed = _interpolate(math.log10(fineness), _ETA_LOG_FINENESS, _ETA)
    start, end = _ETA_MACH_BAND
    if mach <= start:
        return low_speed
    if mach >= end:
        return 1.0
    return low_speed + (1.0 - low_speed) * (mach - start) / (end - start)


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
    by_mach = (
        _CDN_LOW_SPEED if mach <= 0.2 else _interpolate(mach, _CDN_MACH, _CDN_BY_MACH)
    )
    start, end = _REYNOLDS_MACH_BAND
    if reynolds <= _REYNOLDS_DROP_START or mach >= end:
        return by_mach
    drop = (
        _interpolate(math.log10(reynolds), _CDN_LOG_REYNOLDS, _CDN_BY_REYNOLDS)
        / _CDN_LOW_SPEED
    )
    if mach > start:
        drop = 1.0 - (1.0 - drop) * (end - mach) / (end - start)
    return by_mach * drop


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


def crossflow_force_along_a_tube(  # pylint: disable=too-many-locals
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
    there.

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
    # A rotation too slow to change the crossflow along the tube
    if gradient * half <= 1e-12:
        force_x, force_y = crossflow_force_at_a_point(
            crossflow_x, crossflow_y, reynolds, mach
        )
        return force_x * length, force_y * length, 0.0, 0.0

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
        zeroth, first, second = (
            _CDN_LOW_SPEED * (at_end - at_start)
            for at_start, at_end in zip(
                _speed_moments(distance, gradient, start),
                _speed_moments(distance, gradient, end),
            )
        )
        return (
            across_x * zeroth + gradient_x * first,
            across_y * zeroth + gradient_y * first,
            across_x * (first + weakest * zeroth)
            + gradient_x * (second + weakest * first),
            across_y * (first + weakest * zeroth)
            + gradient_y * (second + weakest * first),
        )

    sides = (start, 0.0, end) if start < 0.0 < end else (start, end)
    force_x = force_y = moment_x = moment_y = 0.0
    for side_start, side_end in zip(sides, sides[1:]):
        half_width = (side_end - side_start) / (2 * _PIECES_PER_SIDE)
        for piece in range(_PIECES_PER_SIDE):
            middle = side_start + (2 * piece + 1) * half_width
            for point, weight in zip(_GAUSS_POINTS, _GAUSS_WEIGHTS):
                x = middle + half_width * point
                at_x, at_y = crossflow_force_at_a_point(
                    across_x + gradient_x * x,
                    across_y + gradient_y * x,
                    reynolds,
                    mach,
                )
                weight *= half_width
                force_x += weight * at_x
                force_y += weight * at_y
                moment_x += weight * at_x * (x + weakest)
                moment_y += weight * at_y * (x + weakest)
    return force_x, force_y, moment_x, moment_y
