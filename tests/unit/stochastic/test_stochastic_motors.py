import numpy as np
import pytest

from rocketpy.exceptions import StochasticValueError
from rocketpy.motors import GenericMotor, HybridMotor
from rocketpy.stochastic import (
    StochasticHybridMotor,
    StochasticRocket,
    StochasticSolidMotor,
)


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


@pytest.fixture
def two_tank_hybrid_motor(hybrid_motor, spherical_oxidizer_tank):
    """The hybrid motor fixture with a second, different tank at 1.8 m."""
    hybrid_motor.add_tank(spherical_oxidizer_tank, position=1.8)
    return hybrid_motor


def _tank_positions(motor):
    return [tank["position"] for tank in motor.positioned_tanks]


def test_hybrid_motor_without_uncertainties_matches_the_input(two_tank_hybrid_motor):
    """With nothing varied, the created motor behaves as the one given."""
    two_tank_hybrid_motor.reference_pressure = 90000

    motor = StochasticHybridMotor(two_tank_hybrid_motor).create_object()

    assert isinstance(motor, HybridMotor)
    assert motor is not two_tank_hybrid_motor
    assert motor.reference_pressure == 90000
    for quantity in ("thrust", "total_mass", "center_of_mass", "I_11", "I_33"):
        for time in (0, 5, 9):
            assert getattr(motor, quantity)(time) == pytest.approx(
                getattr(two_tank_hybrid_motor, quantity)(time)
            )


@pytest.mark.parametrize("only_radial_burn", [True, False])
def test_hybrid_motor_keeps_only_radial_burn(only_radial_burn):
    """The grain regression mode is held by the solid part of the motor."""
    motor = HybridMotor(
        thrust_source=2000,
        burn_time=5,
        dry_mass=5,
        dry_inertia=(1, 1, 0.05),
        nozzle_radius=0.035,
        grain_number=1,
        grain_density=900,
        grain_outer_radius=0.05,
        grain_initial_inner_radius=0.025,
        grain_initial_height=0.4,
        grain_separation=0,
        grains_center_of_mass_position=0.3,
        center_of_dry_mass_position=0.5,
        only_radial_burn=only_radial_burn,
    )

    sampled = StochasticHybridMotor(motor).create_object()

    assert sampled.solid.only_radial_burn is only_radial_burn


def test_hybrid_motor_keeps_its_tanks(two_tank_hybrid_motor):
    """Every created motor has the same tanks, and the input gains none."""
    tanks = [tank["tank"] for tank in two_tank_hybrid_motor.positioned_tanks]
    stochastic = StochasticHybridMotor(two_tank_hybrid_motor, tank_position=0.01)

    motors = [stochastic.create_object() for _ in range(3)]

    for motor in motors:
        assert [tank["tank"] for tank in motor.positioned_tanks] == tanks
    assert _tank_positions(two_tank_hybrid_motor) == [0.3, 1.8]


def test_hybrid_motor_draws_follow_the_distributions(two_tank_hybrid_motor):
    """The draws have the requested mean and deviation, and one deviation for
    all tanks moves each around its own position, independently."""
    stochastic = StochasticHybridMotor(
        two_tank_hybrid_motor,
        dry_mass=0.2,
        grain_density=(1700, 20),
        tank_position=0.01,
    )
    stochastic._set_stochastic(42)

    draws = [next(stochastic.dict_generator()) for _ in range(4000)]

    for name, mean, deviation in (
        ("dry_mass", 8, 0.2),
        ("grain_density", 1700, 20),
        ("tank_0_position", 0.3, 0.01),
        ("tank_1_position", 1.8, 0.01),
    ):
        values = [draw[name] for draw in draws]
        assert np.mean(values) == pytest.approx(mean, abs=0.1 * deviation)
        assert np.std(values) == pytest.approx(deviation, rel=0.1)
    first, second = ([d[f"tank_{i}_position"] for d in draws] for i in (0, 1))
    assert abs(np.corrcoef(first, second)[0, 1]) < 0.1


def test_hybrid_motor_same_seed_gives_the_same_motor(two_tank_hybrid_motor):
    """Reseeding repeats the motor, and another seed gives another one."""
    stochastic = StochasticHybridMotor(
        two_tank_hybrid_motor, grain_density=20, tank_position=0.01
    )

    def create_with(seed):
        stochastic._set_stochastic(seed)
        return stochastic.create_object()

    first, repeated, other = create_with(7), create_with(7), create_with(8)

    assert first.grain_density == repeated.grain_density
    assert _tank_positions(first) == _tank_positions(repeated)
    assert first.grain_density != other.grain_density
    assert _tank_positions(first) != _tank_positions(other)


def test_hybrid_motor_records_the_positions_it_used(two_tank_hybrid_motor):
    """The Monte Carlo inputs log is written from ``last_rnd_dict``."""
    stochastic = StochasticHybridMotor(two_tank_hybrid_motor, tank_position=0.01)

    motor = stochastic.create_object()

    assert _tank_positions(motor) == [
        stochastic.last_rnd_dict["tank_0_position"],
        stochastic.last_rnd_dict["tank_1_position"],
    ]


def test_hybrid_motor_list_has_one_entry_per_tank(two_tank_hybrid_motor):
    """An entry takes the usual formats, and None keeps a tank in place."""
    stochastic = StochasticHybridMotor(
        two_tank_hybrid_motor, tank_position=[None, [1.7, 1.9]]
    )

    positions = [_tank_positions(stochastic.create_object()) for _ in range(30)]

    assert {first for first, _ in positions} == {0.3}
    assert {second for _, second in positions} == {1.7, 1.9}


@pytest.mark.parametrize(
    "tank_position, nominal, deviation",
    [
        (0.01, 0.3, 0.01),
        ((0.02, "normal"), 0.3, 0.02),
        ((0.35, 0.01), 0.35, 0.01),
        ([(0.35, 0.01)], 0.35, 0.01),
    ],
)
def test_hybrid_motor_single_tank_position(
    hybrid_motor, tank_position, nominal, deviation
):
    """With one tank, the argument takes the usual formats directly."""
    stochastic = StochasticHybridMotor(hybrid_motor, tank_position=tank_position)

    assert stochastic.tank_0_position[:2] == (nominal, deviation)


@pytest.mark.parametrize(
    "tank_position, message",
    [
        ((0.3, 0.01), "single tank"),
        ((0.3, 0.01, "normal"), "single tank"),
        ([0.01], "one entry per tank"),
        ([0.01, 0.01, 0.01], "one entry per tank"),
    ],
)
def test_hybrid_motor_rejects_positions_that_do_not_match_the_tanks(
    two_tank_hybrid_motor, tank_position, message
):
    """One nominal position would put both tanks in the same place."""
    with pytest.raises(StochasticValueError, match=message):
        StochasticHybridMotor(two_tank_hybrid_motor, tank_position=tank_position)


def test_hybrid_motor_rejects_a_tank_position_without_tanks(hybrid_motor):
    """There is nothing to vary, so the argument is not ignored in silence."""
    hybrid_motor.positioned_tanks.clear()

    with pytest.raises(StochasticValueError, match="no tanks"):
        StochasticHybridMotor(hybrid_motor, tank_position=0.01)


def test_stochastic_rocket_wraps_a_hybrid_motor(calisto_hybrid_modded, hybrid_motor):
    """A deterministic hybrid motor is wrapped, as the other motors are."""
    stochastic_rocket = StochasticRocket(calisto_hybrid_modded)

    stochastic_rocket.add_motor(hybrid_motor, position=0.001)
    rocket = stochastic_rocket.create_object()

    assert isinstance(stochastic_rocket.motors[0].component, StochasticHybridMotor)
    assert isinstance(rocket.motor, HybridMotor)
    assert _tank_positions(rocket.motor) == [0.3]
