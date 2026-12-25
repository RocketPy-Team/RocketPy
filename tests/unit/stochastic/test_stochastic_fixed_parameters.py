"""Fixed design parameters must not vary between simulations.

``grain_number``, the nose cone ``kind`` and the number of fins ``n`` are
design choices, not uncertainties. Passing more than one candidate value
for any of them raises ``StochasticValueError``; a single value (or
``None``) keeps working.
"""

import pytest

from rocketpy.exceptions import StochasticValueError
from rocketpy.stochastic import (
    StochasticEllipticalFins,
    StochasticFreeFormFins,
    StochasticNoseCone,
    StochasticSolidMotor,
    StochasticTrapezoidalFins,
)


def test_grain_number_cannot_be_varied(cesaroni_m1670):
    with pytest.raises(StochasticValueError, match="grain_number.*fixed"):
        StochasticSolidMotor(cesaroni_m1670, grain_number=[4, 5, 6])


def test_single_grain_number_is_accepted(cesaroni_m1670):
    stochastic = StochasticSolidMotor(cesaroni_m1670, grain_number=[5])
    assert stochastic.create_object().grain_number == 5


def test_nose_cone_kind_cannot_be_varied(calisto_nose_cone):
    with pytest.raises(StochasticValueError, match="kind.*fixed"):
        StochasticNoseCone(calisto_nose_cone, kind=["vonKarman", "ogive", "conical"])


def test_single_nose_cone_kind_is_accepted(calisto_nose_cone):
    stochastic = StochasticNoseCone(calisto_nose_cone, kind=["vonkarman"])
    assert stochastic.create_object().kind == "vonkarman"


@pytest.mark.parametrize(
    "stochastic_class, fixture_name, object_kwarg",
    [
        (
            StochasticTrapezoidalFins,
            "calisto_trapezoidal_fins",
            "trapezoidal_fins",
        ),
        (StochasticEllipticalFins, "elliptical_fin_set", "elliptical_fins"),
        (StochasticFreeFormFins, "calisto_free_form_fins", "free_form_fins"),
    ],
)
def test_number_of_fins_cannot_be_varied(
    request, stochastic_class, fixture_name, object_kwarg
):
    fins = request.getfixturevalue(fixture_name)
    with pytest.raises(StochasticValueError, match="`n`.*fixed"):
        stochastic_class(**{object_kwarg: fins}, n=[3, 4, 5])


@pytest.mark.parametrize(
    "stochastic_class, fixture_name, object_kwarg",
    [
        (
            StochasticTrapezoidalFins,
            "calisto_trapezoidal_fins",
            "trapezoidal_fins",
        ),
        (StochasticEllipticalFins, "elliptical_fin_set", "elliptical_fins"),
        (StochasticFreeFormFins, "calisto_free_form_fins", "free_form_fins"),
    ],
)
def test_single_number_of_fins_is_accepted(
    request, stochastic_class, fixture_name, object_kwarg
):
    fins = request.getfixturevalue(fixture_name)
    stochastic = stochastic_class(**{object_kwarg: fins}, n=[4])
    assert stochastic.create_object().n == 4
