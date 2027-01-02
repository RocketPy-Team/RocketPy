from copy import deepcopy
from unittest.mock import patch

import numpy as np
import pytest
from scipy.integrate import quad

from rocketpy import GenericSurface, NoseCone, Tail, TrapezoidalFin, TrapezoidalFins

NOSECONE_LENGTH = 1
NOSECONE_BASE_RADIUS = 1
NOSECONE_ROCKET_RADIUS = 1
NOSECONE_KIND = "powerseries"


@pytest.mark.parametrize(
    "kind, power",
    [
        ("conical", None),
        ("ogive", None),
        ("elliptical", None),
        ("vonkarman", None),
        ("lvhaack", None),
        ("parabolic", None),
        ("powerseries", 0.5),
    ],
)
def test_nose_cone_center_of_pressure_matches_shape(kind, power):
    """Checks the center of pressure against the volume of the nose cone shape.
    From slender body theory, it's at L - V / A from the tip, where L is the
    length, V is the volume and A is the base area.
    """
    length, base_radius = 0.5, 0.06
    nose_cone = NoseCone(
        length=length,
        base_radius=base_radius,
        rocket_radius=base_radius,
        kind=kind,
        power=power,
    )
    volume, _ = quad(lambda x: np.pi * nose_cone.y_nosecone(x) ** 2, 0, length)
    base_area = np.pi * base_radius**2

    assert nose_cone.cpz == pytest.approx(length - volume / base_area, rel=1e-6)


@pytest.mark.parametrize(
    "power, bluffness",
    [
        (0, None),
        (None, None),
        (0, 0.5),
        (None, 0.5),
        (0.5, 0.1),
        (-1, None),
        (10, None),
    ],
)
def test_powerseries_nosecones_invalid_inputs(power, bluffness):
    """Checks if Exceptions are raised correctly when invalid inputs
    are passed for the creation of power series nose cones
    """

    # Tests for invalid power parameter
    with pytest.raises(ValueError):
        NoseCone(
            length=NOSECONE_LENGTH,
            base_radius=NOSECONE_BASE_RADIUS,
            rocket_radius=NOSECONE_ROCKET_RADIUS,
            kind=NOSECONE_KIND,
            power=power,
            bluffness=bluffness,
        )


@pytest.mark.parametrize(
    "power, invalid_power, new_power",
    [
        (0.1, -1, 0.05),
        (0.5, 0, 0.7),
        (0.9, 10, 1),
    ],
)
def test_powerseries_nosecones_setters(power, invalid_power, new_power):
    """Checks if Exceptions are raised correctly when the 'power' or
    'bluffness' attributes are changed to invalid values. Also checks
    that modifying the 'power' attribute also modifies the 'k' attribute.
    """
    test_nosecone = NoseCone(
        length=NOSECONE_LENGTH,
        base_radius=NOSECONE_BASE_RADIUS,
        rocket_radius=NOSECONE_ROCKET_RADIUS,
        kind=NOSECONE_KIND,
        power=power,
        bluffness=None,
    )
    # Test invalid power value modification
    with pytest.raises(ValueError):
        test_nosecone.power = invalid_power

    # Test invalid bluffness value modification
    with pytest.raises(ValueError):
        test_nosecone.bluffness = 0.5

    # Checks if self.k was updated correctly
    test_nosecone.power = new_power
    expected_k = (2 * new_power) / ((2 * new_power) + 1)

    assert pytest.approx(test_nosecone.k) == expected_k


@patch("matplotlib.pyplot.show")
def test_elliptical_fins_draw(mock_show, elliptical_fin_set):  # pylint: disable=unused-argument
    assert elliptical_fin_set.plots.draw(filename=None) is None


def test_nose_cone_info(calisto_nose_cone):
    assert calisto_nose_cone.info() is None


@patch("matplotlib.pyplot.show")
def test_nose_cone_draw(mock_show, calisto_nose_cone):  # pylint: disable=unused-argument
    assert calisto_nose_cone.draw(filename=None) is None


def test_trapezoidal_fins_info(calisto_trapezoidal_fins):
    assert calisto_trapezoidal_fins.info() is None


def test_trapezoidal_fins_tip_chord_setter(calisto_trapezoidal_fins):
    calisto_trapezoidal_fins.tip_chord = 0.1
    assert calisto_trapezoidal_fins.tip_chord == 0.1


def test_trapezoidal_fins_root_chord_setter(calisto_trapezoidal_fins):
    calisto_trapezoidal_fins.root_chord = 0.1
    assert calisto_trapezoidal_fins.root_chord == 0.1


def test_trapezoidal_fins_sweep_angle_setter(calisto_trapezoidal_fins):
    calisto_trapezoidal_fins.sweep_angle = 0.1
    assert calisto_trapezoidal_fins.sweep_angle == 0.1


def test_trapezoidal_fins_sweep_length_setter(calisto_trapezoidal_fins):
    calisto_trapezoidal_fins.sweep_length = 0.1
    assert calisto_trapezoidal_fins.sweep_length == 0.1


def test_tail_info(calisto_tail):
    assert calisto_tail.info() is None


def test_tail_length_setter(calisto_tail):
    calisto_tail.length = 0.1
    assert calisto_tail.length == 0.1


def test_tail_rocket_radius_setter(calisto_tail):
    calisto_tail.rocket_radius = 0.1
    assert calisto_tail.rocket_radius == 0.1


def test_tail_bottom_radius_setter(calisto_tail):
    calisto_tail.bottom_radius = 0.1
    assert calisto_tail.bottom_radius == 0.1


def test_tail_top_radius_setter(calisto_tail):
    calisto_tail.top_radius = 0.1
    assert calisto_tail.top_radius == 0.1


@pytest.mark.parametrize(
    "surface_fixture, attribute, value",
    [
        ("calisto_nose_cone", "length", 0.8),
        ("calisto_tail", "bottom_radius", 0.03),
        ("calisto_trapezoidal_fins", "n", 3),
    ],
)
def test_setter_rebuilds_the_coefficients(surface_fixture, attribute, value, request):
    """A setter updates the slope and center of pressure a rocket reads."""
    surface = request.getfixturevalue(surface_fixture)
    before = (surface.cN_alpha.slice("mach")(0.3), surface.aerodynamic_center(0.3))
    setattr(surface, attribute, value)
    after = (surface.cN_alpha.slice("mach")(0.3), surface.aerodynamic_center(0.3))
    assert after != pytest.approx(before)
    assert surface._version == 1


@pytest.mark.parametrize("surface_fixture", ["calisto_nose_cone", "calisto_tail"])
def test_rocket_radius_setter_updates_the_reference_area(surface_fixture, request):
    surface = request.getfixturevalue(surface_fixture)
    surface.rocket_radius = 0.1
    assert surface.reference_area == pytest.approx(np.pi * 0.1**2)
    assert surface.reference_length == pytest.approx(0.2)


@pytest.mark.parametrize(
    "surface, change",
    [
        (NoseCone(0.5, "vonkarman", 0.06, rocket_radius=0.06), ("rocket_radius", 0.1)),
        (Tail(0.06, 0.04, 0.1, rocket_radius=0.06), ("bottom_radius", 0.05)),
        (TrapezoidalFins(4, 0.12, 0.06, 0.11, 0.06), ("cant_angle", 3.0)),
        (TrapezoidalFins(4, 0.12, 0.06, 0.11, 0.06), ("span", 0.2)),
        (TrapezoidalFin(0, 0.12, 0.06, 0.11, 0.06), ("cant_angle", 20.0)),
        (
            GenericSurface(0.01, 0.1, {"cN": lambda alpha: 2 * alpha}),
            ("center_of_pressure", (0, 0, 0.5)),
        ),
    ],
    ids=["nose", "tail", "fins cant", "fins span", "fin", "generic"],
)
def test_a_deep_copy_reads_its_own_geometry(surface, change):
    """Changing a copy changes the copy alone, and changing the original
    leaves the copy as it was."""

    def read(surface):
        state = (0.05, 0.02, 0.5, 0.0, 0.0, 0.0, 0.1)
        names = ("cN", "cY", "cA", "cm", "cn", "cl", "cN_alpha", "cY_beta")
        return [getattr(surface, name)(*state) for name in names] + [
            surface.aerodynamic_center(0.5),
            surface.aerodynamic_center_yaw(0.5),
        ]

    original = deepcopy(surface)
    before = read(surface)
    copied = deepcopy(surface)
    setattr(copied, *change)
    assert read(surface) == pytest.approx(before)
    changed = read(copied)
    assert changed != pytest.approx(before)

    untouched = deepcopy(original)
    setattr(original, *change)
    assert read(original) == pytest.approx(changed)
    assert read(untouched) == pytest.approx(before)
