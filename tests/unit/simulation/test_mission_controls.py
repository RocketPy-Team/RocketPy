"""The controllers and the thrust effectors of a stage, through the Flights of
a Mission."""

import math
import warnings

import numpy as np
import pytest

from rocketpy import Controller, ThrustEffector
from rocketpy.motors.point_mass_motor import PointMassMotor
from rocketpy.rocket.multistage import MultiStageRocket
from rocketpy.simulation.mission import Mission
from tests.unit.simulation.test_mission import _two_stage_vehicle


def _mission_with_vanes_on_the_sustainer(environment, pitch):
    """A two-stage Mission whose sustainer has jet vanes, held at ``pitch``
    radians by a controller of the sustainer from liftoff."""

    def vanes(thrust, nozzle, pitch, conditions):  # pylint: disable=unused-argument
        turned = [thrust[2] * math.sin(pitch), thrust[1], thrust[2] * math.cos(pitch)]
        return turned, nozzle

    def hold(context):
        context.controls.vanes.pitch = pitch

    booster, sustainer = _two_stage_vehicle(sustainer_ignition_delay=0.4)
    motor = PointMassMotor(
        thrust_source=200, dry_mass=0.5, propellant_initial_mass=1.0, burn_time=1.0
    )
    motor.add_effector(ThrustEffector(vanes, controls=("pitch",), name="Vanes"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the motor replaces the one it had
        sustainer.rocket.add_motor(motor, position=2.0)
    sustainer.rocket.add_controller(Controller(hold, 50, name="Guidance"))
    return Mission(
        MultiStageRocket([booster, sustainer]),
        environment,
        rail_length=1.0,
        inclination=90,
        heading=0,
        max_time=4,
    )


def test_a_controller_of_a_stage_counts_from_the_burnout_of_its_own_motor(
    example_plain_env,
):
    # The booster burns out at 1.0 s and separates at 1.5 s. The sustainer
    # ignites 0.4 s later and burns for 1 s, until 2.9 s.
    booster, sustainer = _two_stage_vehicle(sustainer_ignition_delay=0.4)
    ran_at = []
    sustainer.rocket.add_controller(
        Controller(
            lambda context: ran_at.append(context.time),
            50,
            enabled=False,
            enable_on="burnout",
            name="Coast guidance",
        )
    )

    Mission(
        MultiStageRocket([booster, sustainer]),
        example_plain_env,
        rail_length=1.0,
        inclination=90,
        heading=0,
        max_time=4,
    )

    assert min(ran_at) == pytest.approx(2.9, abs=1 / 50)
    assert min(ran_at) >= 2.9


def test_a_thrust_effector_of_a_stage_acts_once_its_own_motor_fires(
    example_plain_env,
):
    gentle = _mission_with_vanes_on_the_sustainer(example_plain_env, 0.02)
    steered = _mission_with_vanes_on_the_sustainer(example_plain_env, 0.05)

    # While the booster fires, the sustainer's controller runs, and the angle
    # it holds its vanes at changes nothing
    stack = steered.flights_of("sustainer")[0]
    assert stack.name == "booster+sustainer"
    assert dict(stack._controls) == {"vanes.pitch": 0.05}
    np.testing.assert_array_equal(
        np.array(stack.solution[-1], dtype=float)[:14],
        np.array(gentle.flights_of("sustainer")[0].solution[-1], dtype=float)[:14],
    )
    # The booster flies on without them
    assert steered.flights_of("booster")[-1].rocket.control_names == ()
    # Alone, the sustainer is pushed sideways by the thrust its vanes turn,
    # more for the larger angle
    sideways = [
        mission.flights_of("sustainer")[-1].vx(2.9) for mission in (gentle, steered)
    ]
    assert 0.1 < sideways[0] < sideways[1]


def test_the_controllers_of_a_stage_go_on_across_a_separation(example_plain_env):
    # The booster separates at 1.5 s. A controller of the sustainer that
    # starts at 1.0 s is still running after it, and goes on counting.
    booster, sustainer = _two_stage_vehicle(sustainer_ignition_delay=0.4)
    ran_at = []

    def count(context):
        context.memory["runs"] = context.memory.get("runs", 0) + 1
        context.outputs.guidance.runs = context.memory["runs"]
        ran_at.append((context.time, context.memory["runs"]))

    guidance = Controller(
        count,
        20,
        memory={},
        outputs={"runs": 0},
        enabled=False,
        enable_on=1.0,
        name="Guidance",
    )
    sustainer.rocket.add_controller(guidance)

    mission = Mission(
        MultiStageRocket([booster, sustainer]),
        example_plain_env,
        rail_length=1.0,
        inclination=90,
        heading=0,
        max_time=2.5,
    )

    times, runs = zip(*ran_at)
    # One run every 0.05 s from 1.0 s on, counted without starting again
    assert times == pytest.approx([1.0 + 0.05 * index for index in range(31)])
    assert runs == tuple(range(1, 32))
    alone = mission.flights_of("sustainer")[-1]
    assert alone.event_outputs.guidance.runs[0][1] == 12
    # The booster's own Flight has no controller of the sustainer
    assert mission.flights_of("booster")[-1].controllers == []
