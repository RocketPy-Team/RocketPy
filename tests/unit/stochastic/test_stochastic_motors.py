import pytest

from rocketpy.exceptions import StochasticValueError
from rocketpy.motors import GenericMotor
from rocketpy.stochastic import StochasticSolidMotor


def test_stochastic_generic_motor_create_object(stochastic_generic_motor):
    obj = stochastic_generic_motor.create_object()
    assert isinstance(obj, GenericMotor)


def test_solid_motor_grain_number_cannot_be_varied(cesaroni_m1670):
    """The number of grains is a design choice, not an uncertainty, so more
    than one candidate value has to be rejected instead of sampled."""
    with pytest.raises(StochasticValueError, match="cannot be varied"):
        StochasticSolidMotor(solid_motor=cesaroni_m1670, grain_number=[4, 5, 6])


def test_solid_motor_single_grain_number_is_kept(cesaroni_m1670):
    """A single grain count keeps working and the generated motor uses it."""
    stochastic = StochasticSolidMotor(solid_motor=cesaroni_m1670, grain_number=[4])

    assert stochastic.create_object().grain_number == 4
