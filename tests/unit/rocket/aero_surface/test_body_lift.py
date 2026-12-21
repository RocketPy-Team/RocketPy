"""Tests of the body lift: the drag of the air that crosses the rocket's body
sideways (``_body_lift.py``), the body parts that carry it and how a rocket
turns it on."""

import warnings

import numpy as np
import pytest

from rocketpy import (
    BodyTube,
    Function,
    GenericSurface,
    NoseCone,
    Rocket,
    StochasticBodyTube,
    StochasticRocket,
    Tail,
)
from rocketpy.mathutils.vector_matrix import Vector
from rocketpy.rocket._helpers import _is_linear_by_construction
from rocketpy.rocket.aero_surface import _body_lift as body_lift

RADIUS = 0.0635
TUBE_LENGTH = 1.914366
NOSE_LENGTH = 0.55829
# Air properties used where a test needs dimensional forces
DENSITY, VISCOSITY, SOUND_SPEED = 1.1, 1.8e-5, 340.0


def _trapezoid(values, points):
    """Trapezoid rule, whatever the NumPy version calls it."""
    return float(np.sum((values[1:] + values[:-1]) * np.diff(points)) / 2)


def _sum_over_slices(crossflow, gradient, length, reynolds, mach, slices=20001):
    """Sum ``Cdn * |c| * c`` and its moment along a tube, slice by slice."""
    s = np.linspace(-length / 2, length / 2, slices)
    c_x = crossflow[0] + gradient[0] * s
    c_y = crossflow[1] + gradient[1] * s
    speed = np.hypot(c_x, c_y)
    cdn = np.array(
        [body_lift.crossflow_drag_coefficient(reynolds * v, mach * v) for v in speed]
    )
    f_x, f_y = cdn * speed * c_x, cdn * speed * c_y
    sums = (
        _trapezoid(f_x, s),
        _trapezoid(f_y, s),
        _trapezoid(f_x * s, s),
        _trapezoid(f_y * s, s),
    )
    return np.array(sums), _trapezoid(cdn * speed**2, s)


def _rocket(tube=True):
    """Calisto's body: nose cone, tube (optional), fins and tail."""
    rocket = Rocket(
        radius=RADIUS,
        mass=14.426,
        inertia=(6.321, 6.321, 0.034),
        power_off_drag=0.5,
        power_on_drag=0.5,
        center_of_mass_without_motor=0,
        coordinate_system_orientation="tail_to_nose",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rocket.add_nose(length=NOSE_LENGTH, kind="von karman", position=1.278)
        if tube:
            rocket.add_body_tube(length=TUBE_LENGTH, position=0.71971)
        rocket.add_trapezoidal_fins(
            n=4, root_chord=0.120, tip_chord=0.060, span=0.110, position=-1.04956
        )
        rocket.add_tail(
            top_radius=RADIUS, bottom_radius=0.0435, length=0.060, position=-1.194656
        )
    return rocket


# --------------------------------------------------------------------------
# The finite-length factor and the crossflow drag coefficient
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fineness, expected",
    [(1, 0.53), (2, 0.57), (5, 0.62), (10, 0.68), (20, 0.755), (40, 0.82)],
)
def test_finite_length_factor_follows_the_table(fineness, expected):
    assert body_lift.finite_length_factor(fineness, 0.0) == pytest.approx(expected)


def test_finite_length_factor_is_constant_outside_the_table():
    assert body_lift.finite_length_factor(0.2, 0.0) == pytest.approx(0.53)
    assert body_lift.finite_length_factor(300, 0.0) == pytest.approx(0.82)


def test_finite_length_factor_goes_to_one_through_mach_one():
    low = body_lift.finite_length_factor(10, 0.0)
    assert body_lift.finite_length_factor(10, 0.8) == pytest.approx(low)
    assert body_lift.finite_length_factor(10, 0.95) == pytest.approx((low + 1) / 2)
    assert body_lift.finite_length_factor(10, 1.1) == pytest.approx(1.0)
    assert body_lift.finite_length_factor(10, 3.0) == pytest.approx(1.0)


def test_crossflow_drag_coefficient_at_low_speed():
    assert body_lift.crossflow_drag_coefficient(0.0, 0.0) == pytest.approx(1.2)
    assert body_lift.crossflow_drag_coefficient(1.0e5, 0.1) == pytest.approx(1.2)


def test_crossflow_drag_coefficient_drops_at_high_reynolds():
    assert body_lift.crossflow_drag_coefficient(5.0e5, 0.1) == pytest.approx(0.29)
    assert body_lift.crossflow_drag_coefficient(1.0e7, 0.1) == pytest.approx(0.65)
    # and stays there beyond the measured range
    assert body_lift.crossflow_drag_coefficient(1.0e9, 0.1) == pytest.approx(0.65)


def test_crossflow_drag_coefficient_ignores_reynolds_at_high_crossflow_mach():
    for mach in (0.5, 0.95, 2.0):
        assert body_lift.crossflow_drag_coefficient(
            5.0e5, mach
        ) == body_lift.crossflow_drag_coefficient(0.0, mach)
    # the drop fades out between crossflow Mach 0.4 and 0.5
    full = body_lift.crossflow_drag_coefficient(5.0e5, 0.4)
    half = body_lift.crossflow_drag_coefficient(5.0e5, 0.45)
    none = body_lift.crossflow_drag_coefficient(5.0e5, 0.5)
    assert full < half < none


def test_crossflow_drag_coefficient_rises_with_crossflow_mach():
    assert body_lift.crossflow_drag_coefficient(0.0, 0.95) == pytest.approx(2.10)
    assert body_lift.crossflow_drag_coefficient(0.0, 2.0) == pytest.approx(1.43)
    assert body_lift.crossflow_drag_coefficient(0.0, 10.0) == pytest.approx(1.30)


# --------------------------------------------------------------------------
# The sum along a tube
# --------------------------------------------------------------------------


def test_tube_sum_without_rotation_is_the_point_force_times_the_length():
    at_a_point = body_lift.crossflow_force_at_a_point(0.1, -0.2, 1.0e6, 0.5)
    along = body_lift.crossflow_force_along_a_tube(0.1, -0.2, 0.0, 0.0, 2.0, 1.0e6, 0.5)
    assert along[:2] == pytest.approx([2.0 * value for value in at_a_point])
    assert along[2:] == (0.0, 0.0)


@pytest.mark.parametrize(
    "crossflow, gradient",
    [
        ((0.17, 0.0), (0.0, 0.05)),  # rotation across the wind
        ((0.17, 0.0), (0.4, 0.0)),  # crossflow reverses along the tube
        ((0.05, 0.12), (-0.3, 0.1)),
        ((0.0, 0.0), (0.2, -0.1)),  # rotation only
        ((0.3, 0.0), (0.02, 0.0)),  # weakest crossflow beyond the tube's end
    ],
)
def test_tube_sum_is_exact_where_the_drag_coefficient_is_constant(crossflow, gradient):
    expected, size = _sum_over_slices(crossflow, gradient, TUBE_LENGTH, 0.0, 0.0)
    result = body_lift.crossflow_force_along_a_tube(
        *crossflow, *gradient, TUBE_LENGTH, 0.0, 0.0
    )
    assert result[:2] == pytest.approx(expected[:2], abs=1e-7 * size)
    assert result[2:] == pytest.approx(expected[2:], abs=1e-7 * size * TUBE_LENGTH)


@pytest.mark.parametrize(
    "reynolds, mach", [(2.0e6, 0.3), (6.0e5, 0.1), (0.0, 0.9), (5.0e6, 2.0)]
)
@pytest.mark.parametrize(
    "crossflow, gradient",
    [
        ((0.17, 0.0), (0.0, 0.3)),
        ((0.5, 0.0), (1.0, 0.0)),
        ((0.05, 0.12), (-0.3, 0.1)),
        ((1.0, 0.0), (0.0, 0.01)),
    ],
)
def test_tube_sum_is_close_where_the_drag_coefficient_changes(
    reynolds, mach, crossflow, gradient
):
    expected, size = _sum_over_slices(crossflow, gradient, TUBE_LENGTH, reynolds, mach)
    result = body_lift.crossflow_force_along_a_tube(
        *crossflow, *gradient, TUBE_LENGTH, reynolds, mach
    )
    assert result[:2] == pytest.approx(expected[:2], abs=1e-2 * size)
    assert result[2:] == pytest.approx(expected[2:], abs=1e-2 * size * TUBE_LENGTH)


@pytest.mark.parametrize("ratio", [1e-10, 1e-8, 1e-6, 1e-4, 0.9e-3, 1.1e-3, 1e-2])
def test_tube_sum_keeps_its_precision_for_a_slow_rotation(ratio):
    """The crossflow changes by ``ratio`` of itself from the middle of the
    tube to its ends, along its own direction. Each slice then gives
    ``Cdn * (c + g * s)**2``, whose sums along the tube are known."""
    crossflow = 0.05
    gradient = ratio * crossflow / (TUBE_LENGTH / 2)
    direction = np.array([np.cos(0.6), np.sin(0.6)])
    result = body_lift.crossflow_force_along_a_tube(
        *(crossflow * direction), *(gradient * direction), TUBE_LENGTH, 0.0, 0.0
    )
    force = 1.2 * (crossflow**2 * TUBE_LENGTH + gradient**2 * TUBE_LENGTH**3 / 12)
    moment = 1.2 * crossflow * gradient * TUBE_LENGTH**3 / 6
    assert result[:2] == pytest.approx(force * direction, rel=1e-12)
    # The slowest rotations give a moment too small, next to the force, for
    # more than a few digits of it to be kept
    assert result[2:] == pytest.approx(
        moment * direction, rel=1e-6, abs=1e-13 * force * TUBE_LENGTH
    )


def test_rotation_alone_gives_a_moment_and_no_force():
    force_x, force_y, moment_x, moment_y = body_lift.crossflow_force_along_a_tube(
        0.0, 0.0, 0.2, 0.0, TUBE_LENGTH, 0.0, 0.0
    )
    assert force_x == pytest.approx(0.0, abs=1e-12)
    assert (force_y, moment_y) == (0.0, 0.0)
    # 2 * integral of Cdn * (g*s)**2 * s from 0 to L/2 = Cdn * g**2 * L**4 / 32
    assert moment_x == pytest.approx(1.2 * 0.2**2 * TUBE_LENGTH**4 / 32)


# --------------------------------------------------------------------------
# The side-view area of the body parts
# --------------------------------------------------------------------------


def test_planform_of_a_conical_nose_cone():
    nose = NoseCone(0.5, "conical", RADIUS, rocket_radius=RADIUS)
    assert nose.planform_area == pytest.approx(RADIUS * 0.5, rel=1e-6)
    assert nose.planform_centroid == pytest.approx(2 * 0.5 / 3, rel=1e-4)


def test_planform_of_a_nose_cone_follows_its_geometry():
    nose = NoseCone(0.5, "conical", RADIUS, rocket_radius=RADIUS)
    nose.length = 0.8
    assert nose.planform_area == pytest.approx(RADIUS * 0.8, rel=1e-6)
    nose.kind = "ogive"
    assert nose.planform_area > RADIUS * 0.8


def test_planform_of_a_tail():
    tail = Tail(0.06, 0.04, 0.09, 0.06)
    assert tail.planform_area == pytest.approx((0.06 + 0.04) * 0.09)
    assert tail.planform_centroid == pytest.approx(0.09 / 3 * 0.14 / 0.10)


def test_planform_of_a_body_tube():
    tube = BodyTube(TUBE_LENGTH, RADIUS)
    assert tube.planform_area == pytest.approx(2 * RADIUS * TUBE_LENGTH)
    assert tube.planform_centroid == pytest.approx(TUBE_LENGTH / 2)
    assert tube.cpz == pytest.approx(TUBE_LENGTH / 2)
    assert tube.surface_area == pytest.approx(2 * np.pi * RADIUS * TUBE_LENGTH)


# --------------------------------------------------------------------------
# The body parts on their own
# --------------------------------------------------------------------------


def test_nose_cone_and_tail_have_no_body_lift_on_their_own():
    nose = NoseCone(NOSE_LENGTH, "vonkarman", RADIUS, rocket_radius=RADIUS)
    tail = Tail(RADIUS, 0.0435, 0.06, RADIUS)
    alpha = np.radians(10)
    for surface in (nose, tail):
        slope = surface.clalpha(0.0)
        assert surface.cN(alpha, 0, 0, 0, 0, 0, 0) == pytest.approx(slope * alpha)
        assert surface.cm.is_zero and surface.cn.is_zero
        assert _is_linear_by_construction(surface)


@pytest.mark.parametrize("angle", [2, 10, 30, 90])
def test_body_tube_force_grows_with_the_sine_squared(angle):
    tube = BodyTube(TUBE_LENGTH, RADIUS)
    fineness = TUBE_LENGTH / (2 * RADIUS)
    factor = body_lift.finite_length_factor(fineness, 0.0)
    area_ratio = tube.planform_area / tube.reference_area
    alpha = np.radians(angle)
    expected = factor * 1.2 * area_ratio * np.sin(alpha) ** 2
    assert tube.cN(alpha, 0, 0, 0, 0, 0, 0) == pytest.approx(expected)
    assert tube.cY(0, alpha, 0, 0, 0, 0, 0) == pytest.approx(-expected)
    # at mid-length without rotation: no moment about the application point
    assert tube.cm(alpha, 0, 0, 0, 0, 0, 0) == pytest.approx(0.0, abs=1e-12)


def test_body_tube_has_no_barrowman_force():
    tube = BodyTube(TUBE_LENGTH, RADIUS)
    assert tube.clalpha(0.3) == 0.0
    assert tube.cN_alpha(0, 0, 0.3, 0, 0, 0, 0) == pytest.approx(0.0, abs=1e-9)
    assert tube.cA.is_zero and tube.cl.is_zero
    assert not _is_linear_by_construction(tube)


def test_body_tube_force_is_along_the_crossflow():
    tube = BodyTube(TUBE_LENGTH, RADIUS)
    alpha_total, roll = np.radians(15), np.radians(35)
    # the body's velocity relative to the air, tilted toward the roll angle
    u = (
        np.sin(alpha_total) * np.cos(roll),
        np.sin(alpha_total) * np.sin(roll),
        np.cos(alpha_total),
    )
    alpha, beta = np.arctan2(u[1], u[2]), np.arctan2(u[0], u[2])
    total = tube.cN(np.radians(15), 0, 0, 0, 0, 0, 0)
    assert tube.cN(alpha, beta, 0, 0, 0, 0, 0) == pytest.approx(total * np.sin(roll))
    assert tube.cY(alpha, beta, 0, 0, 0, 0, 0) == pytest.approx(-total * np.cos(roll))


def test_body_tube_resists_rotation():
    tube = BodyTube(TUBE_LENGTH, RADIUS)
    # no angle of attack: a pitch or yaw rate gives a moment against it
    assert tube.cm(0, 0, 0, 0, 0.02, 0, 0) < 0
    assert tube.cm(0, 0, 0, 0, -0.02, 0, 0) > 0
    assert tube.cn(0, 0, 0, 0, 0, 0.02, 0) < 0
    assert tube.cN(0, 0, 0, 0, 0.02, 0, 0) == pytest.approx(0.0, abs=1e-12)


def test_body_tube_uses_the_reynolds_number():
    tube = BodyTube(TUBE_LENGTH, RADIUS)
    alpha = np.radians(30)
    low = tube.cN(alpha, 0, 0.1, 1.0e5, 0, 0, 0)
    high = tube.cN(alpha, 0, 0.1, 1.0e6, 0, 0, 0)  # crossflow Reynolds 5e5
    assert high == pytest.approx(low * 0.29 / 1.2)


def test_body_tube_forces_match_a_sum_over_its_slices():
    tube = BodyTube(TUBE_LENGTH, RADIUS)
    density = Function(lambda z: DENSITY)
    viscosity = Function(lambda z: VISCOSITY)
    fineness = TUBE_LENGTH / (2 * RADIUS)
    rng = np.random.default_rng(3)
    for speed, angle, rate in [
        (20, 3, 0.3),
        (80, 10, 3.0),
        (250, 25, 0.3),
        (600, 60, 3),
    ]:
        mach = speed / SOUND_SPEED
        angle, roll = np.radians(angle), rng.uniform(0, 2 * np.pi)
        # velocity of the middle of the tube relative to the air, body frame
        velocity = speed * np.array(
            [np.sin(angle) * np.cos(roll), np.sin(angle) * np.sin(roll), np.cos(angle)]
        )
        omega = rate * rng.normal(size=3)
        cp = Vector([0.0, 0.0, 0.4])
        result = tube.compute_forces_and_moments(
            Vector(list(-velocity)),
            speed,
            mach,
            DENSITY,
            cp,
            tuple(omega),
            density,
            viscosity,
            0.0,
        )
        # A point at a distance s ahead of the middle moves with the rotation
        sums, size = _sum_over_slices(
            velocity[:2] / speed,
            (omega[1] / speed, -omega[0] / speed),
            TUBE_LENGTH,
            DENSITY * speed * 2 * RADIUS / VISCOSITY,
            mach,
        )
        pressure = 0.5 * DENSITY * speed**2
        scale = -pressure * body_lift.finite_length_factor(fineness, mach) * 2 * RADIUS
        force = scale * np.array([sums[0], sums[1], 0.0])
        moment = scale * np.array([-sums[3], sums[2], 0.0])
        moment += np.cross([0.0, 0.0, 0.4], force)
        tolerance = 5e-3 * abs(scale) * size
        assert np.array(result[:3]) == pytest.approx(force, abs=tolerance)
        assert np.array(result[3:]) == pytest.approx(
            moment, abs=tolerance * TUBE_LENGTH
        )


@pytest.mark.parametrize("part", ["nose", "tube", "tail"])
def test_flight_forces_match_the_coefficients(part):
    """The simulation computes the Barrowman force and the body lift directly
    (``compute_forces_and_moments``). It must give what the coefficients say."""
    surface = {
        "nose": NoseCone(NOSE_LENGTH, "vonkarman", RADIUS, rocket_radius=RADIUS),
        "tube": BodyTube(TUBE_LENGTH, RADIUS),
        "tail": Tail(RADIUS, 0.0435, 0.06, RADIUS),
    }[part]
    surface._set_body_fineness(19.94)
    density = Function(lambda z: DENSITY)
    viscosity = Function(lambda z: VISCOSITY)
    rng = np.random.default_rng(7)
    for speed, angle, rate in [
        (20, 3, 0.3),
        (80, 10, 3.0),
        (250, 25, 0.3),
        (600, 60, 3),
    ]:
        angle, roll = np.radians(angle), rng.uniform(0, 2 * np.pi)
        stream = Vector(
            [
                -speed * np.sin(angle) * np.cos(roll),
                -speed * np.sin(angle) * np.sin(roll),
                -speed * np.cos(angle),
            ]
        )
        state = (
            stream,
            speed,
            speed / SOUND_SPEED,
            DENSITY,
            Vector([0.01, -0.02, 0.4]),
            tuple(rate * rng.normal(size=3)),
            density,
            viscosity,
            0.0,
        )
        direct = np.array(surface.compute_forces_and_moments(*state))
        from_coefficients = np.array(
            GenericSurface.compute_forces_and_moments(surface, *state)
        )
        size = np.abs(from_coefficients).max()
        assert direct == pytest.approx(from_coefficients, abs=1e-9 * size)


def test_body_tube_follows_its_geometry():
    tube = BodyTube(TUBE_LENGTH, RADIUS)
    alpha = np.radians(10)
    before = tube.cN(alpha, 0, 0, 0, 0, 0, 0)
    version = tube._version
    tube.radius = 2 * RADIUS
    assert tube._version > version
    assert tube.cN(alpha, 0, 0, 0, 0, 0, 0) == pytest.approx(2 * before)
    tube.length = 2 * TUBE_LENGTH
    assert tube.cpz == pytest.approx(TUBE_LENGTH)
    # Twice the side-view area again, and a longer body lets less air escape
    # around its ends
    longer = body_lift.finite_length_factor(2 * TUBE_LENGTH / (2 * RADIUS), 0)
    shorter = body_lift.finite_length_factor(TUBE_LENGTH / (2 * RADIUS), 0)
    assert tube.cN(alpha, 0, 0, 0, 0, 0, 0) == pytest.approx(
        4 * before * longer / shorter
    )


def test_body_tube_alone_is_its_own_whole_body():
    """Alone, a tube takes its own length over the rocket's diameter for the
    body lift, and follows a change to either."""
    angles = (np.radians(10), 0, 0, 0, 0, 0, 0)
    tube = BodyTube(TUBE_LENGTH, RADIUS)
    tube.length = 3 * TUBE_LENGTH
    built = BodyTube(3 * TUBE_LENGTH, RADIUS)
    assert tube.cN(*angles) == pytest.approx(built.cN(*angles))
    tube.rocket_radius = 2 * RADIUS
    built = BodyTube(3 * TUBE_LENGTH, RADIUS, rocket_radius=2 * RADIUS)
    assert tube.cN(*angles) == pytest.approx(built.cN(*angles))


@pytest.mark.parametrize("length, radius", [(0, 0.05), (-1, 0.05), (1, 0), (1, -0.05)])
def test_body_tube_rejects_a_size_that_is_not_positive(length, radius):
    with pytest.raises(ValueError, match="must be positive"):
        BodyTube(length, radius)


def test_body_tube_is_saved_and_loaded():
    tube = BodyTube(TUBE_LENGTH, 0.05, rocket_radius=RADIUS, name="Upper tube")
    data = tube.to_dict()
    assert data == {
        "length": TUBE_LENGTH,
        "radius": 0.05,
        "rocket_radius": RADIUS,
        "name": "Upper tube",
    }
    copy = BodyTube.from_dict(data)
    alpha = np.radians(10)
    assert copy.name == "Upper tube"
    assert copy.cN(alpha, 0, 0, 0, 0, 0, 0) == tube.cN(alpha, 0, 0, 0, 0, 0, 0)
    outputs = tube.to_dict(include_outputs=True)
    assert outputs["planform_area"] == pytest.approx(2 * 0.05 * TUBE_LENGTH)


# --------------------------------------------------------------------------
# The rocket
# --------------------------------------------------------------------------


def test_rocket_without_a_body_tube_has_no_body_lift():
    rocket = _rocket(tube=False)
    assert rocket.body_tubes == []
    for surface, _ in rocket.aerodynamic_surfaces:
        assert surface._body_fineness is None
        assert _is_linear_by_construction(surface)
    for angle in (2, 10, 20):
        assert rocket.center_of_pressure(np.radians(angle), 0.0) == pytest.approx(
            rocket.cp_position(0.0)
        )


def test_body_tube_turns_the_body_lift_on_for_the_whole_body():
    rocket = _rocket()
    # from the tip of the nose cone to the end of the tail, in diameters
    fineness = (NOSE_LENGTH + TUBE_LENGTH + 0.060) / (2 * RADIUS)
    (tube,) = rocket.body_tubes
    assert tube.rocket_radius == RADIUS and tube.radius == RADIUS
    for surface in (rocket.nosecones[0], tube, rocket.tails[0]):
        assert surface._body_fineness == pytest.approx(fineness, rel=1e-4)
        assert not _is_linear_by_construction(surface)
    assert rocket.fins[0]._body_fineness is None
    assert _is_linear_by_construction(rocket.fins[0])


def test_body_tube_does_not_change_the_rocket_at_zero_angle():
    without, with_tube = _rocket(tube=False), _rocket()
    assert with_tube.static_margin(0) == pytest.approx(without.static_margin(0))
    assert with_tube.cp_position(0.3) == pytest.approx(without.cp_position(0.3))
    assert with_tube.length == pytest.approx(without.length)


@pytest.mark.parametrize("angle", [2, 5, 10, 20])
def test_rocket_center_of_pressure_moves_forward_with_the_angle(angle):
    without, rocket = _rocket(tube=False), _rocket()
    alpha = np.radians(angle)
    # Barrowman forces, at the center of pressure of zero angle
    barrowman = sum(
        surface.cN(alpha, 0, 0, 0, 0, 0, 0)
        for surface, _ in without.aerodynamic_surfaces
    )
    forces, moments = barrowman, barrowman * without.cp_position(0.0)
    # Body lift of each part, at the centroid of its side-view area
    fineness = (NOSE_LENGTH + TUBE_LENGTH + 0.060) / (2 * RADIUS)
    k = body_lift.finite_length_factor(fineness, 0.0) * 1.2
    for surface, position in rocket.aerodynamic_surfaces:
        if not isinstance(surface, (NoseCone, BodyTube, Tail)):
            continue
        force = k * surface.planform_area / surface.reference_area * np.sin(alpha) ** 2
        forces += force
        moments += force * (position.z - surface.planform_centroid)
    expected = moments / forces
    assert rocket.center_of_pressure(alpha, 0.0) == pytest.approx(expected, rel=1e-6)
    assert expected > without.cp_position(0.0)  # toward the nose


def test_rocket_follows_a_change_in_the_tube():
    rocket = _rocket()
    alpha = np.radians(10)
    before = rocket.center_of_pressure(alpha, 0.0)
    (tube,) = rocket.body_tubes
    tube.radius = 0.5 * RADIUS
    assert rocket.center_of_pressure(alpha, 0.0) < before  # less body lift


def test_add_body_tube_with_its_own_radius():
    rocket = _rocket(tube=False)
    tube = rocket.add_body_tube(length=0.5, position=0.7, radius=0.04, name="Slim")
    assert (tube.radius, tube.rocket_radius, tube.name) == (0.04, RADIUS, "Slim")
    assert tube.reference_area == pytest.approx(np.pi * RADIUS**2)


def test_rocket_length_counts_a_body_tube():
    rocket = Rocket(
        radius=RADIUS,
        mass=10,
        inertia=(5, 5, 0.03),
        power_off_drag=0.5,
        power_on_drag=0.5,
        center_of_mass_without_motor=0,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rocket.add_nose(length=0.5, kind="ogive", position=1.0)
        assert rocket.length is None
        rocket.add_body_tube(length=1.5, position=0.5)
    assert rocket.length == pytest.approx(2.0)


def _body(tube_position, tube_length=1.0, tube=True):
    """A nose cone from 1.5 to 1.0, a tube, and a tail from 0.0 to -0.1."""
    rocket = Rocket(
        radius=RADIUS,
        mass=10,
        inertia=(5, 5, 0.03),
        power_off_drag=0.5,
        power_on_drag=0.5,
        center_of_mass_without_motor=0,
        coordinate_system_orientation="tail_to_nose",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rocket.add_nose(length=0.5, kind="ogive", position=1.5)
        rocket.add_tail(top_radius=RADIUS, bottom_radius=0.04, length=0.1, position=0.0)
        if tube:
            rocket.add_body_tube(length=tube_length, position=tube_position)
    return rocket


def test_body_parts_that_fit_give_no_warning():
    rocket = _body(tube_position=1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rocket.static_margin(0)
    # a few millimeters are let through
    rocket = _body(tube_position=1.003)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rocket.static_margin(0)


def test_overlapping_body_parts_warn():
    rocket = _body(tube_position=1.05)
    with pytest.warns(
        UserWarning, match="'Nose Cone' and 'Body Tube' overlap by 0.050"
    ):
        rocket.static_margin(0)
    with pytest.warns(UserWarning, match="'Body Tube' and 'Tail' overlap by 0.050"):
        _body(tube_position=1.0, tube_length=1.05).static_margin(0)


def test_a_gap_between_body_parts_warns():
    rocket = _body(tube_position=0.9, tube_length=0.8)
    with pytest.warns(UserWarning) as record:
        rocket.static_margin(0)
    (warning,) = [w for w in record if "do not fit together" in str(w.message)]
    assert "a gap of 0.100 m between 'Nose Cone' and 'Body Tube'" in str(
        warning.message
    )
    assert "a gap of 0.100 m between 'Body Tube' and 'Tail'" in str(warning.message)


def test_body_parts_warning_is_given_once_and_follows_a_fix():
    rocket = _body(tube_position=1.05)
    with pytest.warns(UserWarning, match="overlap"):
        rocket.static_margin(0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rocket.center_of_pressure(0.1, 0.3)
        # a change elsewhere on the rocket does not repeat it
        rocket.tails[0].bottom_radius = 0.045
        rocket.static_margin(0)
        # and the fix silences it
        rocket.body_tubes[0].length = 1.0
        rocket.static_margin(0)


def test_body_parts_are_not_checked_without_a_body_tube():
    rocket = _body(tube_position=None, tube=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rocket.static_margin(0)


# --------------------------------------------------------------------------
# Monte Carlo
# --------------------------------------------------------------------------


def test_stochastic_body_tube_creates_a_body_tube():
    tube = BodyTube(TUBE_LENGTH, RADIUS, name="Upper tube")
    stochastic = StochasticBodyTube(tube, length=0.01, radius=0.0005)
    sample = stochastic.create_object()
    assert isinstance(sample, BodyTube) and sample is not tube
    assert sample.name == "Upper tube"
    assert sample.length != TUBE_LENGTH and sample.radius != RADIUS
    assert sample.rocket_radius == RADIUS


def test_stochastic_rocket_carries_the_body_tube():
    rocket = _rocket()
    stochastic = StochasticRocket(rocket)
    parts = {type(s).__name__: (s, p) for s, p in rocket.aerodynamic_surfaces}
    stochastic.add_nose(parts["NoseCone"][0], position=0.001)
    stochastic.add_body_tube(parts["BodyTube"][0], position=0.001)
    stochastic.add_tail(parts["Tail"][0], position=0.001)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sample = stochastic.create_object()
    (tube,) = sample.body_tubes
    assert tube is not parts["BodyTube"][0]
    assert tube.length == pytest.approx(TUBE_LENGTH)
    # the sampled rocket turns the body lift on for its own parts
    assert sample.nosecones[0]._body_fineness is not None
    assert tube._body_fineness == sample.nosecones[0]._body_fineness
    # sampled parts never fit exactly: a sample does not warn about it
    tube.length = TUBE_LENGTH + 0.1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sample.static_margin(0)
