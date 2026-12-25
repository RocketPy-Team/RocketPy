from rocketpy.motors import GenericMotor, SolidMotor
from rocketpy.stochastic import StochasticGenericMotor, StochasticSolidMotor


def test_stochastic_generic_motor_create_object(stochastic_generic_motor):
    obj = stochastic_generic_motor.create_object()
    assert isinstance(obj, GenericMotor)


def _generic_motor(**kwargs):
    return GenericMotor(
        thrust_source=1500,
        burn_time=3.9,
        propellant_initial_mass=2.956,
        chamber_radius=0.033,
        chamber_height=0.6,
        chamber_position=0.4,
        nozzle_radius=0.033,
        dry_mass=1.815,
        **kwargs,
    )


def test_stochastic_generic_motor_keeps_the_reference_pressure():
    motor = _generic_motor(reference_pressure=101325)

    sampled = StochasticGenericMotor(motor).create_object()

    assert sampled.reference_pressure == 101325


def test_stochastic_solid_motor_keeps_reference_pressure_and_radial_burn():
    motor = SolidMotor(
        thrust_source="data/motors/cesaroni/Cesaroni_M1670.eng",
        burn_time=3.9,
        dry_mass=1.815,
        dry_inertia=(0.125, 0.125, 0.002),
        nozzle_radius=33 / 1000,
        grain_number=5,
        grain_density=1815,
        grain_outer_radius=33 / 1000,
        grain_initial_inner_radius=15 / 1000,
        grain_initial_height=120 / 1000,
        grain_separation=5 / 1000,
        grains_center_of_mass_position=0.397,
        center_of_dry_mass_position=0.317,
        nozzle_position=0,
        throat_radius=11 / 1000,
        coordinate_system_orientation="nozzle_to_combustion_chamber",
        reference_pressure=101325,
        only_radial_burn=True,
    )

    sampled = StochasticSolidMotor(motor).create_object()

    assert sampled.reference_pressure == 101325
    assert sampled.only_radial_burn is True
