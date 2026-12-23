"""Mission flies groups of stages and payloads as one Rocket built from their
parts. These tests check what a stage brings to that Rocket in a flight: its
place, whatever coordinate system it is built in, and its sensors.
"""

import warnings

import numpy as np
import pytest

from rocketpy import GenericSurface
from rocketpy.motors.point_mass_motor import PointMassMotor
from rocketpy.rocket.multistage import (
    Deployable,
    MultiStageRocket,
    Stage,
    after_burnout,
    at_apogee,
    at_time,
)
from rocketpy.rocket.rocket import Rocket
from rocketpy.sensors import Barometer
from rocketpy.simulation.mission import Mission


def _booster():
    """A booster with its center of mass and motor at the vehicle's origin,
    separating 0.5 s after its burnout."""
    rocket = Rocket(
        radius=0.1,
        mass=10.0,
        inertia=(1.0, 1.0, 0.01),
        power_off_drag=0.5,
        power_on_drag=0.6,
        center_of_mass_without_motor=0.0,
    )
    rocket.add_motor(
        PointMassMotor(
            thrust_source=400, dry_mass=1.0, propellant_initial_mass=2.0, burn_time=1
        ),
        position=0.0,
    )
    return Stage("booster", rocket, separation=after_burnout(0.5))


def _payload_rocket():
    return Rocket(
        radius=0.02,
        mass=0.2,
        inertia=(0.001, 0.001, 0.0001),
        power_off_drag=0.5,
        power_on_drag=0.5,
        center_of_mass_without_motor=0.0,
    )


def _mission(vehicle, environment):
    return Mission(
        vehicle,
        environment,
        rail_length=1.0,
        inclination=84,
        heading=30,
        max_time=30,
    )


def _sustainer_rocket(origin):
    """The sustainer of _two_stage_vehicle, built with the origin of its
    coordinate system at ``origin`` in the vehicle's: its center of mass and
    its motor sit at 2.0 m in the vehicle."""
    rocket = Rocket(
        radius=0.08,
        mass=5.0,
        inertia=(0.5, 0.5, 0.005),
        power_off_drag=0.3,
        power_on_drag=0.4,
        center_of_mass_without_motor=2.0 - origin,
    )
    rocket.add_motor(
        PointMassMotor(
            thrust_source=200, dry_mass=0.5, propellant_initial_mass=1.0, burn_time=1
        ),
        position=2.0 - origin,
    )
    return rocket


def test_a_vehicle_flies_the_same_whatever_coordinate_system_its_stages_use(
    example_plain_env,
):
    # The same vehicle twice: the sustainer and its payload built in the
    # vehicle's coordinate system, or in the sustainer's own, placed with
    # Stage(position=). Every flight must be the same.
    missions = []
    for origin in (0.0, 1.5):
        sustainer = Stage("sustainer", _sustainer_rocket(origin), position=origin)
        sustainer.rocket.add_deployable(
            Deployable("payload", _payload_rocket(), ejection=at_apogee()),
            2.5 - origin,
        )
        vehicle = MultiStageRocket([_booster(), sustainer])
        missions.append(_mission(vehicle, example_plain_env))

    shared, own = missions[0], missions[1]
    assert [name for _, name in own.timeline] == [name for _, name in shared.timeline]
    np.testing.assert_allclose(
        [time for time, _ in own.timeline], [time for time, _ in shared.timeline]
    )
    for body in ("booster", "sustainer", "payload"):
        np.testing.assert_allclose(
            np.asarray(own.flights_by_body[body][-1].solution)[:, :7],
            np.asarray(shared.flights_by_body[body][-1].solution)[:, :7],
            rtol=1e-9,
            atol=1e-9,
        )


@pytest.mark.parametrize("ignition_delay", [0.0, 0.3])
def test_a_stage_sensor_reads_in_every_flight_of_its_stage(
    example_plain_env, ignition_delay
):
    # The sustainer's barometer reads while the stack flies and once the
    # sustainer flies alone; its parachute trigger, which only a lone stage
    # has, reads the user's own sensor. Flight resets a
    # sensor when it starts, so each Flight's sensor_history keeps its own
    # readings and the sensor keeps the last Flight's.
    sustainer_rocket = _sustainer_rocket(1.5)
    barometer = Barometer(sampling_rate=50, name="Barometer")
    sustainer_rocket.add_sensor(barometer, 0.5)
    pressures = []

    def trigger(context):
        pressures.append(context.sensors.barometer.pressure)
        return context.state.vz < 0

    sustainer_rocket.add_parachute("main", 1.0, trigger, sampling_rate=50)
    sustainer = Stage(
        "sustainer", sustainer_rocket, position=1.5, ignition_delay=ignition_delay
    )
    vehicle = MultiStageRocket([_booster(), sustainer])

    mission = _mission(vehicle, example_plain_env)

    flights = mission.flights_by_body["sustainer"]
    assert [flight.name for flight in flights] == ["booster+sustainer", "sustainer"]
    for flight in flights:
        middle = (flight.solution[0][0] + flight.t_final) / 2
        assert flight.sensor_history["Barometer"].pressure(middle) == pytest.approx(
            example_plain_env.pressure(flight.z(middle)), rel=1e-3
        )
    assert pressures
    assert barometer.measured_data[0][0] == pytest.approx(flights[-1].solution[0][0])
    assert any(name == "impact:sustainer" for _, name in mission.timeline)


def test_a_stack_flies_with_the_full_body_model_set_for_it(example_plain_env):
    # The model's axial force is the stack's only drag: it is slower at
    # burnout than the same stack with no drag at all.
    def vehicle(**aerodynamics):
        stages = [_booster(), Stage("sustainer", _sustainer_rocket(0.0))]
        vehicle = MultiStageRocket(stages)
        vehicle.set_aerodynamics(["booster", "sustainer"], **aerodynamics)
        return vehicle

    model = GenericSurface(np.pi * 0.1**2, 0.2, {"cA": 0.5}, name="stack model")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the model has no yaw coefficients
        modeled = _mission(vehicle(full_body=model), example_plain_env)
    no_drag = _mission(vehicle(power_off_drag=0, power_on_drag=0), example_plain_env)

    stack = modeled.flights_by_body["booster"][0]
    assert [surface for surface, *_ in stack.rocket.aerodynamic_surfaces] == [model]
    assert stack.rocket.power_on_drag(0.3) == 0
    # About 1.4 N of drag on 19 kg, over the 1 s burn at about 12 m/s
    assert stack.speed(1.0) < no_drag.flights_by_body["booster"][0].speed(1.0) - 0.015


def test_a_sensor_reads_on_after_a_split_under_an_open_parachute(example_plain_env):
    # The payload leaves while the drogue is open, so the rocket flies on as
    # a copy that keeps its drogue deployed; the barometer must know that
    # copy too, and read in its Flight.
    rocket = _sustainer_rocket(0.0)
    rocket.add_sensor(Barometer(sampling_rate=50, name="Barometer"), 2.5)
    rocket.add_parachute("drogue", 0.5, "apogee", lag=0.2)
    rocket.add_deployable(Deployable("payload", _payload_rocket(), at_time(5)), 2.6)

    mission = _mission(rocket, example_plain_env)

    before, after = mission.flights_by_body["rocket"]
    assert before.parachute_events
    middle = (after.solution[0][0] + after.t_final) / 2
    assert after.sensor_history["Barometer"].pressure(middle) == pytest.approx(
        example_plain_env.pressure(after.z(middle)), rel=1e-3
    )
