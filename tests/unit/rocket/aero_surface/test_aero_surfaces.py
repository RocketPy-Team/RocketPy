from unittest.mock import patch

import numpy as np
import pytest
from scipy.integrate import quad

from rocketpy import NoseCone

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
@pytest.mark.parametrize(
    "attribute, initial_value", [("length", 0.1), ("base_radius", 0.03)]
)
def test_nose_cone_setters_match_new_nose_cone(kind, power, attribute, initial_value):
    """Checks that a nose cone whose length or base radius is changed is the
    same as one created with the final dimensions."""
    dimensions = {"length": 0.2, "base_radius": 0.06}
    parameters = {"kind": kind, "power": power, "rocket_radius": 0.06}
    expected = NoseCone(**dimensions, **parameters)

    changed = NoseCone(**{**dimensions, attribute: initial_value}, **parameters)
    setattr(changed, attribute, dimensions[attribute])

    assert changed.k == pytest.approx(expected.k)
    assert changed.cpz == pytest.approx(expected.cpz)
    assert changed.clalpha(0) == pytest.approx(expected.clalpha(0))
    np.testing.assert_allclose(changed.shape_vec, expected.shape_vec, atol=1e-12)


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
