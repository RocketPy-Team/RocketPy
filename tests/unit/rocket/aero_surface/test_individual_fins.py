"""Unit tests for individual fin classes."""

from unittest.mock import patch

import numpy as np
import pytest

from rocketpy import (
    EllipticalFin,
    EllipticalFins,
    FreeFormFin,
    FreeFormFins,
    Rocket,
    TrapezoidalFin,
    TrapezoidalFins,
)
from rocketpy.mathutils.vector_matrix import Vector


@pytest.mark.parametrize(
    "fixture_name,expected_class",
    [
        ("calisto_trapezoidal_fin", TrapezoidalFin),
        ("calisto_elliptical_fin", EllipticalFin),
        ("calisto_free_form_fin", FreeFormFin),
    ],
)
def test_individual_fin_info_returns_none(request, fixture_name, expected_class):
    """Ensure info() executes for all individual fin classes."""
    # Arrange
    fin = request.getfixturevalue(fixture_name)

    # Act
    result = fin.info()

    # Assert
    assert isinstance(fin, expected_class)
    assert result is None


@patch("matplotlib.pyplot.show")
@pytest.mark.parametrize(
    "fixture_name",
    [
        "calisto_trapezoidal_fin",
        "calisto_elliptical_fin",
        "calisto_free_form_fin",
    ],
)
def test_individual_fin_draw_returns_none(mock_show, request, fixture_name):  # pylint: disable=unused-argument
    """Ensure draw() executes for all individual fin classes."""
    # Arrange
    fin = request.getfixturevalue(fixture_name)

    # Act
    result = fin.draw(filename=None)

    # Assert
    assert result is None


@pytest.mark.parametrize(
    "fixture_name",
    [
        "calisto_trapezoidal_fin",
        "calisto_elliptical_fin",
        "calisto_free_form_fin",
    ],
)
def test_individual_fin_angular_position_updates_radians(request, fixture_name):
    """Ensure angular_position setter updates angular_position_rad."""
    # Arrange
    fin = request.getfixturevalue(fixture_name)

    # Act
    fin.angular_position = 45

    # Assert
    assert fin.angular_position == 45
    np.testing.assert_allclose(fin.angular_position_rad, np.pi / 4)


def test_trapezoidal_fin_setters_update_geometry(calisto_trapezoidal_fin):
    """Ensure trapezoidal fin geometry setters update exposed values."""
    # Arrange
    fin = calisto_trapezoidal_fin

    # Act and assert
    fin.tip_chord = 0.05
    np.testing.assert_allclose(fin.tip_chord, 0.05)

    fin.sweep_angle = 12.0
    np.testing.assert_allclose(fin.sweep_angle, 12.0)
    np.testing.assert_allclose(fin.sweep_length, np.tan(np.radians(12.0)) * fin.span)

    # A length replaces the angle, which no longer describes the fin
    fin.sweep_length = 0.03
    np.testing.assert_allclose(fin.sweep_length, 0.03)
    assert fin.sweep_angle is None


def test_individual_fin_rocket_diameter_aliases_are_kept_in_sync(
    calisto_trapezoidal_fin,
):
    """Ensure rocket_diameter is canonical and old aliases remain compatible."""
    # Arrange
    fin = calisto_trapezoidal_fin

    # Act
    fin.rocket_diameter = 0.15

    # Assert
    np.testing.assert_allclose(fin.rocket_diameter, 0.15)
    np.testing.assert_allclose(fin.diameter, 0.15)
    np.testing.assert_allclose(fin.d, 0.15)
    np.testing.assert_allclose(fin.rocket_radius, 0.075)
    np.testing.assert_allclose(fin.reference_length, 0.15)

    # Act
    fin.d = 0.20

    # Assert
    np.testing.assert_allclose(fin.rocket_diameter, 0.20)
    np.testing.assert_allclose(fin.diameter, 0.20)
    np.testing.assert_allclose(fin.d, 0.20)
    np.testing.assert_allclose(fin.rocket_radius, 0.10)
    np.testing.assert_allclose(fin.reference_length, 0.20)


def test_individual_fin_reference_area_and_ref_area_alias_are_kept_in_sync(
    calisto_trapezoidal_fin,
):
    """Ensure reference_area is canonical and ref_area remains compatible."""
    # Arrange
    fin = calisto_trapezoidal_fin

    # Act
    fin.reference_area = 0.123

    # Assert
    np.testing.assert_allclose(fin.reference_area, 0.123)
    np.testing.assert_allclose(fin.ref_area, 0.123)

    # Act
    fin.ref_area = 0.456

    # Assert
    np.testing.assert_allclose(fin.reference_area, 0.456)
    np.testing.assert_allclose(fin.ref_area, 0.456)


def test_individual_fin_to_dict_include_outputs_exposes_diameter_aliases(
    calisto_trapezoidal_fin,
):
    """Ensure output serialization exposes canonical and alias diameter keys."""
    # Arrange
    fin = calisto_trapezoidal_fin

    # Act
    data = fin.to_dict(include_outputs=True)

    # Assert
    np.testing.assert_allclose(data["rocket_diameter"], fin.rocket_diameter)
    np.testing.assert_allclose(data["diameter"], fin.rocket_diameter)
    np.testing.assert_allclose(data["d"], fin.rocket_diameter)
    np.testing.assert_allclose(data["reference_area"], fin.reference_area)
    np.testing.assert_allclose(data["ref_area"], fin.reference_area)


def test_trapezoidal_fin_rejects_inconsistent_sweep_inputs():
    """Ensure trapezoidal fin rejects sweep_length with sweep_angle together."""
    # Arrange / Act / Assert
    with pytest.raises(
        ValueError, match="Cannot use sweep_length and sweep_angle together"
    ):
        TrapezoidalFin(
            angular_position=0,
            root_chord=0.12,
            tip_chord=0.04,
            span=0.1,
            rocket_radius=0.0635,
            sweep_length=0.02,
            sweep_angle=10.0,
        )


def test_free_form_fin_shape_points_property(calisto_free_form_fin):
    """Ensure free-form fin exposes the original shape points."""
    # Arrange
    fin = calisto_free_form_fin

    # Act
    shape_points = fin.shape_points

    # Assert
    assert shape_points == [(0, 0), (0.08, 0.1), (0.12, 0.1), (0.12, 0)]


@pytest.mark.parametrize(
    "fixture_name,required_keys",
    [
        (
            "calisto_trapezoidal_fin",
            {
                "angular_position",
                "root_chord",
                "span",
                "rocket_radius",
                "cant_angle",
                "airfoil",
                "name",
                "tip_chord",
                "sweep_length",
                "sweep_angle",
            },
        ),
        (
            "calisto_elliptical_fin",
            {
                "angular_position",
                "root_chord",
                "span",
                "rocket_radius",
                "cant_angle",
                "airfoil",
                "name",
            },
        ),
        (
            "calisto_free_form_fin",
            {
                "angular_position",
                "rocket_radius",
                "cant_angle",
                "airfoil",
                "name",
                "shape_points",
            },
        ),
    ],
)
def test_individual_fin_to_dict_contains_expected_keys(
    request, fixture_name, required_keys
):
    """Ensure to_dict for each individual fin exposes expected input keys."""
    # Arrange
    fin = request.getfixturevalue(fixture_name)

    # Act
    data = fin.to_dict()

    # Assert
    assert required_keys.issubset(data.keys())


@pytest.mark.parametrize(
    "fixture_name,fin_class,comparisons",
    [
        (
            "calisto_trapezoidal_fin",
            TrapezoidalFin,
            ["angular_position", "root_chord", "tip_chord", "span", "rocket_radius"],
        ),
        (
            "calisto_elliptical_fin",
            EllipticalFin,
            ["angular_position", "root_chord", "span", "rocket_radius"],
        ),
        (
            "calisto_free_form_fin",
            FreeFormFin,
            ["angular_position", "rocket_radius"],
        ),
    ],
)
def test_individual_fin_from_dict_roundtrip(
    request, fixture_name, fin_class, comparisons
):
    """Ensure each individual fin can be reconstructed with from_dict."""
    # Arrange
    fin = request.getfixturevalue(fixture_name)
    data = fin.to_dict()

    # Act
    reconstructed = fin_class.from_dict(data)

    # Assert
    assert isinstance(reconstructed, fin_class)
    for field in comparisons:
        np.testing.assert_allclose(getattr(reconstructed, field), getattr(fin, field))

    if fin_class is FreeFormFin:
        assert reconstructed.shape_points == fin.shape_points


def test_trapezoidal_fin_from_dict_roundtrip_preserves_sweep_length():
    """Ensure TrapezoidalFin round-trip preserves non-default sweep geometry."""
    # Arrange
    original = TrapezoidalFin(
        angular_position=0,
        root_chord=0.12,
        tip_chord=0.04,
        span=0.1,
        rocket_radius=0.0635,
        cant_angle=0,
        sweep_angle=15.0,
        name="roundtrip_trapezoidal_fin",
    )
    data = original.to_dict()

    # Act
    reconstructed = TrapezoidalFin.from_dict(data)

    # Assert
    np.testing.assert_allclose(reconstructed.sweep_length, original.sweep_length)


def test_calisto_finset_vs_four_individual_fins_close():
    """Ensure a 4-fin set and 4 individual fins produce close aerodynamics.

    Notes
    -----
    A fin set model includes finite-set lift correction for the number of fins.
    For 4 fins, this correction is equivalent to scaling the sum of 4
    individual-fin lift derivatives by 1/2.
    """
    # Arrange
    finset_rocket = Rocket(
        radius=0.0635,
        mass=14.426,
        inertia=(6.321, 6.321, 0.034),
        power_off_drag="data/rockets/calisto/powerOffDragCurve.csv",
        power_on_drag="data/rockets/calisto/powerOnDragCurve.csv",
        center_of_mass_without_motor=0,
        coordinate_system_orientation="tail_to_nose",
    )
    finset_rocket.add_surfaces(
        TrapezoidalFins(
            n=4,
            span=0.100,
            root_chord=0.120,
            tip_chord=0.040,
            rocket_radius=0.0635,
            name="calisto_trapezoidal_fins",
            cant_angle=0,
            sweep_length=None,
            sweep_angle=None,
            airfoil=None,
        ),
        -1.168,
    )

    individual_fins_rocket = Rocket(
        radius=0.0635,
        mass=14.426,
        inertia=(6.321, 6.321, 0.034),
        power_off_drag="data/rockets/calisto/powerOffDragCurve.csv",
        power_on_drag="data/rockets/calisto/powerOnDragCurve.csv",
        center_of_mass_without_motor=0,
        coordinate_system_orientation="tail_to_nose",
    )

    individual_fins = [
        TrapezoidalFin(
            angular_position=angle,
            root_chord=0.120,
            tip_chord=0.040,
            span=0.100,
            rocket_radius=0.0635,
            name=f"calisto_trapezoidal_fin_{i}",
            cant_angle=0,
            sweep_length=None,
            sweep_angle=None,
            airfoil=None,
        )
        for i, angle in enumerate((0, 90, 180, 270), start=1)
    ]
    individual_fins_rocket.add_surfaces(individual_fins, [-1.168] * 4)

    mach_grid = np.linspace(0, 2, 21)

    # Act
    cp_finset = finset_rocket.aerodynamic_center(mach_grid)
    cp_individual = individual_fins_rocket.aerodynamic_center(mach_grid)
    clalpha_finset = finset_rocket.total_lift_coeff_der(mach_grid)
    clalpha_individual = individual_fins_rocket.total_lift_coeff_der(mach_grid)

    # Assert. Each individual fin projects its lift slope onto the pitch plane by
    # sin(phi)**2, so an evenly spaced set of 4 sums to fin_num_correction(4) = 2
    # in the plane -- matching the fin set directly, with no extra correction.
    np.testing.assert_allclose(cp_individual, cp_finset, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(clalpha_individual, clalpha_finset)


@pytest.mark.parametrize(
    "fin_cls, geometry",
    [
        (
            TrapezoidalFin,
            {
                "root_chord": 0.120,
                "tip_chord": 0.040,
                "span": 0.100,
                "rocket_radius": 0.0635,
            },
        ),
        (EllipticalFin, {"root_chord": 0.120, "span": 0.100, "rocket_radius": 0.0635}),
        (
            FreeFormFin,
            {
                "shape_points": [(0, 0), (0.06, 0.1), (0.12, 0.0)],
                "rocket_radius": 0.0635,
            },
        ),
    ],
)
def test_canted_individual_fin_builds_and_places(fin_cls, geometry):
    """A canted individual fin of any shape must build its body<->fin rotation
    matrices at construction, so it can be placed on a rocket. Regression test
    for a crash where non-trapezoidal individual fins lacked
    ``_rotation_fin_to_body_uncanted`` and failed in
    ``_compute_leading_edge_position``."""
    fin = fin_cls(angular_position=30, cant_angle=2.0, **geometry)
    assert hasattr(fin, "_rotation_fin_to_body_uncanted")
    position = fin._compute_leading_edge_position(-1.168, 1)
    assert position is not None


@pytest.mark.parametrize(
    "fin_cls, geometry",
    [
        (
            TrapezoidalFin,
            {
                "root_chord": 0.120,
                "tip_chord": 0.040,
                "span": 0.100,
                "rocket_radius": 0.0635,
            },
        ),
        (EllipticalFin, {"root_chord": 0.120, "span": 0.100, "rocket_radius": 0.0635}),
        (
            FreeFormFin,
            {
                "shape_points": [(0, 0), (0.06, 0.1), (0.12, 0.0)],
                "rocket_radius": 0.0635,
            },
        ),
    ],
)
def test_individual_fin_roll_moment_independent_of_angular_position(fin_cls, geometry):
    """A canted individual fin's roll moment must be the same at any angular
    position (rotational symmetry about the roll axis). Regression test for a bug
    where the fin's center of pressure was not rotated to its azimuth (the
    rotation matrix was left as the identity), making the roll moment vary with
    angular position."""
    stream_velocity = Vector([0, 0, -1.0])
    omega = Vector([0, 0, 0])

    roll_moments = []
    for angle in (0, 90, 180, 270):
        rocket = Rocket(
            radius=0.0635,
            mass=14.426,
            inertia=(6.321, 6.321, 0.034),
            power_off_drag="data/rockets/calisto/powerOffDragCurve.csv",
            power_on_drag="data/rockets/calisto/powerOnDragCurve.csv",
            center_of_mass_without_motor=0,
            coordinate_system_orientation="tail_to_nose",
        )
        fin = fin_cls(angular_position=angle, cant_angle=2.0, **geometry)
        rocket.add_surfaces(fin, -1.168)
        cp = rocket.surfaces_cp_to_cdm[fin]
        roll = fin.compute_forces_and_moments(
            stream_velocity, 1.0, 0.3, 1.0, cp, omega
        )[5]
        roll_moments.append(roll)

    np.testing.assert_allclose(roll_moments, roll_moments[0], rtol=1e-9)
    assert abs(roll_moments[0]) > 0


@pytest.mark.parametrize(
    "set_cls, fin_cls, geometry",
    [
        (
            TrapezoidalFins,
            TrapezoidalFin,
            {
                "root_chord": 0.120,
                "tip_chord": 0.040,
                "span": 0.100,
                "rocket_radius": 0.0635,
            },
        ),
        (
            EllipticalFins,
            EllipticalFin,
            {"root_chord": 0.120, "span": 0.100, "rocket_radius": 0.0635},
        ),
        (
            FreeFormFins,
            FreeFormFin,
            {
                "shape_points": [(0, 0), (0.06, 0.1), (0.12, 0.0)],
                "rocket_radius": 0.0635,
            },
        ),
    ],
)
def test_finset_roll_forcing_equals_n_single_fins(set_cls, fin_cls, geometry):
    """A fin set's roll forcing coefficient must scale with the full fin count
    ``n`` (every identically-canted fin adds the same roll moment), so it equals
    ``n`` times a single fin's roll forcing -- for every fin shape. Regression
    test for a bug where the set used the normal-force ``fin_num_correction(n)``
    (~n/2), halving the roll forcing (and roll rate) of a fin set."""
    n = 4
    finset = set_cls(n=n, cant_angle=2.0, **geometry)
    single = fin_cls(angular_position=0, cant_angle=2.0, **geometry)

    mach_grid = np.linspace(0, 2, 11)
    clf_finset = finset.roll_parameters[0](mach_grid)
    clf_single = single.roll_parameters[0](mach_grid)
    np.testing.assert_allclose(clf_finset, n * np.array(clf_single), rtol=1e-6)


def test_individual_fin_roll_damping_not_double_counted():
    """Regression: roll damping for an individual fin must come solely from the
    roll-rate velocity that the Flight loop injects into the local stream
    velocity (``w ^ cp`` at the off-axis center of pressure), captured by the
    ``cp ^ R`` moment. An extra explicit ``cld_omega * omega3`` term used to be
    added on top, double-counting the damping. The roll moment must therefore be
    invariant to the explicit ``omega`` argument for a fixed stream velocity, and
    must still respond to a tangential (roll-induced) stream component."""
    fin = TrapezoidalFin(
        angular_position=0,  # fin located at +y, so its CP is off the roll axis
        root_chord=0.12,
        tip_chord=0.04,
        span=0.10,
        rocket_radius=0.0635,
        cant_angle=0,
    )
    cp = Vector([0.0, 0.0635, -1.0])
    axial_stream = Vector([0.0, 0.0, 30.0])
    tangential_stream = Vector([3.0, 0.0, 30.0])  # +x mimics roll-induced flow

    def roll_moment(stream, omega3):
        return fin.compute_forces_and_moments(
            stream, abs(stream), 0.1, 1.2, cp, (0.0, 0.0, omega3)
        )[5]

    # The explicit omega argument must not add a separate damping term.
    m_omega_0 = roll_moment(tangential_stream, 0.0)
    m_omega_50 = roll_moment(tangential_stream, 50.0)
    np.testing.assert_allclose(m_omega_0, m_omega_50, atol=1e-12)

    # Damping is still produced: a tangential (roll-induced) stream component
    # changes the roll moment relative to purely axial flow.
    m_axial = roll_moment(axial_stream, 0.0)
    assert abs(m_omega_0 - m_axial) > 1e-6


@pytest.mark.parametrize(
    "position_input",
    [
        (0.02, -0.01, -1.2),
        Vector([0.02, -0.01, -1.2]),
    ],
)
def test_add_individual_fin_accepts_full_3d_position(position_input):
    """Ensure individual fins accept full (x, y, z) position inputs."""
    # Arrange
    rocket = Rocket(
        radius=0.0635,
        mass=14.426,
        inertia=(6.321, 6.321, 0.034),
        power_off_drag="data/rockets/calisto/powerOffDragCurve.csv",
        power_on_drag="data/rockets/calisto/powerOnDragCurve.csv",
        center_of_mass_without_motor=0,
        coordinate_system_orientation="tail_to_nose",
    )
    fin = TrapezoidalFin(
        angular_position=30,
        root_chord=0.120,
        tip_chord=0.040,
        span=0.100,
        rocket_radius=0.0635,
        cant_angle=0,
        name="position_test_fin",
    )

    # Act
    rocket.add_surfaces(fin, position_input)
    stored_position = rocket.aerodynamic_surfaces[0].position

    # Assert
    assert stored_position == Vector([0.02, -0.01, -1.2])


@pytest.mark.parametrize("cant_angle", [0.0, 2.0, 10.0])
@pytest.mark.parametrize("angular_position", [0.0, 30.0, 90.0, 200.0])
def test_fin_stability_slopes_are_the_slopes_of_what_flies(
    cant_angle, angular_position
):
    """The slopes a fin gives the rocket for its aerodynamic center and static
    margin must be the slopes of the force it produces in flight, which a cant
    angle reduces by its cosine."""
    fin = TrapezoidalFin(
        angular_position=angular_position,
        span=0.1,
        root_chord=0.12,
        tip_chord=0.04,
        rocket_radius=0.0635,
        cant_angle=cant_angle,
    )
    mach = 0.3
    at_zero = (0.0, 0.0, mach, 0.0, 0.0, 0.0, 0.0)

    assert fin.cN_alpha(*at_zero) == pytest.approx(
        fin.cN.slope("alpha", "mach")(mach), rel=1e-6, abs=1e-9
    )
    assert fin.cY_beta(*at_zero) == pytest.approx(
        fin.cY.slope("beta", "mach")(mach), rel=1e-6, abs=1e-9
    )


def test_fin_slopes_follow_a_change_of_cant_angle():
    fin = TrapezoidalFin(
        angular_position=90,
        span=0.1,
        root_chord=0.12,
        tip_chord=0.04,
        rocket_radius=0.0635,
    )
    at_zero = (0.0, 0.0, 0.3, 0.0, 0.0, 0.0, 0.0)
    straight = fin.cN_alpha(*at_zero)
    fin.cant_angle = 10
    assert fin.cN_alpha(*at_zero) == pytest.approx(straight * np.cos(np.radians(10)))


@pytest.mark.parametrize(
    "fixture_name",
    [
        "calisto_trapezoidal_fins",
        "calisto_trapezoidal_fin",
        "calisto_free_form_fins",
        "calisto_free_form_fin",
        "calisto_elliptical_fin",
    ],
)
def test_changing_the_geometry_of_a_built_fin_updates_it_once(request, fixture_name):
    """A fin is built once by its constructor and updated by its setters: a
    wider span must give a larger normal-force slope, and count as one change
    for the rockets that hold the fin."""
    fin = request.getfixturevalue(fixture_name)
    # The fin's own lift slope: an individual fin at 0 degrees around the body
    # has no share of it in the pitch plane, so cN_alpha would not show it
    slope_before = fin.clalpha(0.3)
    version_before = fin._version

    fin.span = 1.5 * fin.span

    assert fin.clalpha(0.3) > slope_before
    assert fin._version == version_before + 1


@pytest.mark.parametrize(
    "fixture_name",
    ["calisto_trapezoidal_fin", "calisto_free_form_fin", "calisto_elliptical_fin"],
)
def test_individual_fin_keeps_its_rotation_when_built_and_updated(
    request, fixture_name
):
    """The frame of an individual fin is turned by its angular position. That
    rotation must be the one the surface uses, both right after the fin is
    built and after its angular position changes."""
    fin = request.getfixturevalue(fixture_name)
    assert fin._rotation_surface_to_body == fin._rotation_fin_to_body

    fin.angular_position = fin.angular_position + 90

    assert fin._rotation_surface_to_body == fin._rotation_fin_to_body
    assert fin._rotation_fin_to_body == fin._rotation_body_to_fin.transpose


@pytest.mark.parametrize(
    "fixture_name",
    [
        "calisto_trapezoidal_fins",
        "calisto_trapezoidal_fin",
        "calisto_free_form_fins",
        "calisto_free_form_fin",
        "calisto_elliptical_fin",
    ],
)
def test_a_fin_canted_later_flies_like_one_built_canted(request, fixture_name):
    """A controller may change the cant angle at every step, so the change is
    made cheap: nothing is rebuilt, the coefficients read the angle when they
    are evaluated. The forces, moments and coefficients must then be exactly
    those of a fin built with that cant angle from the start."""
    fin = request.getfixturevalue(fixture_name)
    built_canted = type(fin).from_dict(
        {**fin.to_dict(), "cant_angle": fin.to_dict()["cant_angle"] + 3.0}
    )
    version_before = fin._version

    fin.cant_angle += 3.0

    assert fin._version == version_before + 1
    stream = Vector([-4.0, 6.0, -70.0])
    call = (stream, abs(stream), 0.2, 1.1, Vector([0.0, 0.0, -1.1]), (0.3, -0.2, 5.0))
    assert fin.compute_forces_and_moments(*call) == pytest.approx(
        built_canted.compute_forces_and_moments(*call), rel=1e-12, abs=1e-15
    )
    state = (0.05, -0.02, 0.6, 0.0, 0.0, 0.0, 0.1)
    for name in ("cN", "cY", "cA", "cl", "cN_alpha", "cY_beta", "cl_0", "cl_p"):
        assert getattr(fin, name)(*state) == pytest.approx(
            getattr(built_canted, name)(*state), rel=1e-12, abs=1e-15
        )
    assert fin.roll_parameters[2] == pytest.approx(built_canted.roll_parameters[2])
    if hasattr(fin, "_rotation_fin_to_body"):
        assert fin._rotation_surface_to_body == built_canted._rotation_surface_to_body


def test_changing_the_cant_angle_rebuilds_nothing(calisto_trapezoidal_fin):
    """The cant angle is a control input: setting it must not run the
    geometry chain, which is far too slow for a controller step."""
    fin = calisto_trapezoidal_fin
    with patch.object(
        type(fin), "_update_geometry_chain", side_effect=AssertionError("rebuilt")
    ):
        fin.cant_angle = 2.0
    assert fin.cant_angle == 2.0


def test_trapezoidal_fins_invalid_airfoil_unit():
    """Ensure an invalid airfoil angle unit raises ValueError."""
    with pytest.raises(ValueError):
        TrapezoidalFins(
            n=4,
            root_chord=0.12,
            tip_chord=0.04,
            span=0.1,
            rocket_radius=0.0635,
            airfoil=("data/airfoils/e473-10e6-degrees.csv", "deg"),
        )
