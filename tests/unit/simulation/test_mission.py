import logging
import math
import warnings

import numpy as np
import pytest

from rocketpy import (
    Environment,
    Event,
    Flight,
    GenericMotor,
)
from rocketpy.mathutils.vector_matrix import Matrix, Vector
from rocketpy.motors.point_mass_motor import PointMassMotor
from rocketpy.plots.compare.compare_flights import CompareFlights
from rocketpy.rocket.multistage import Deployable, MultiStageRocket, Stage
from rocketpy.rocket.point_mass_rocket import PointMassRocket
from rocketpy.rocket.rocket import Rocket
from rocketpy.sensors import Barometer
from rocketpy.simulation.helpers.flight_derivatives import _compute_drag_area
from rocketpy.simulation.helpers.staging import (
    handoff_state,
    motor_igniting_at,
    shift_motor_ignition,
)
from rocketpy.simulation.mission import Mission


def _two_stage_vehicle(
    booster_separation=0.5,
    sustainer_ignition_delay=0.0,
    booster_separation_delta_v=0.0,
):
    """Same lightweight two-stage rig as test_multistage.py's
    _two_stage_vehicle, plus separation/ignition timing so Mission can
    orchestrate a full two-stage flight.
    """
    booster_rocket = Rocket(
        radius=0.1,
        mass=10.0,
        inertia=(1.0, 1.0, 0.01),
        power_off_drag=0.5,
        power_on_drag=0.6,
        center_of_mass_without_motor=0.0,
    )
    booster_rocket.add_motor(
        PointMassMotor(
            thrust_source=400,
            dry_mass=1.0,
            propellant_initial_mass=2.0,
            burn_time=1.0,
        ),
        position=0.0,
    )
    booster = Stage(
        name="booster",
        rocket=booster_rocket,
        separation=Event.after_burnout(booster_separation),
        separation_delta_v=booster_separation_delta_v,
    )

    sustainer_rocket = Rocket(
        radius=0.08,
        mass=5.0,
        inertia=(0.5, 0.5, 0.005),
        power_off_drag=0.3,
        power_on_drag=0.4,
        center_of_mass_without_motor=2.0,
    )
    sustainer_rocket.add_motor(
        PointMassMotor(
            thrust_source=200,
            dry_mass=0.5,
            propellant_initial_mass=1.0,
            burn_time=1.0,
        ),
        position=2.0,
    )
    sustainer = Stage(
        name="sustainer",
        rocket=sustainer_rocket,
        ignition_delay=sustainer_ignition_delay,
    )

    return booster, sustainer


def test_mission_degenerates_to_a_single_flight_for_a_plain_rocket(
    calisto, example_plain_env
):
    mission = Mission(
        vehicle=calisto,
        environment=example_plain_env,
        rail_length=5.2,
        inclination=85,
        heading=0,
    )

    assert [stage.name for stage in mission.vehicle.stages] == ["rocket"]
    assert len(mission.flights_of("rocket")) == 1
    assert isinstance(mission.flights_of("rocket")[0], Flight)


def _rocket_carrying_a_payload(ejection):
    """The booster of _two_stage_vehicle, carrying a 0.5 kg payload."""
    rocket = _two_stage_vehicle()[0].rocket
    payload_rocket = Rocket(
        radius=0.02,
        mass=0.5,
        inertia=(0.001, 0.001, 0.0001),
        power_off_drag=0.5,
        power_on_drag=0.5,
        center_of_mass_without_motor=0.0,
    )
    rocket.add_deployable(Deployable("payload", payload_rocket, ejection), 1.0)
    return rocket


def test_mission_releases_the_payload_of_a_plain_rocket(example_plain_env):
    rocket = _rocket_carrying_a_payload(Event.at_apogee())

    mission = _mission(rocket, example_plain_env)

    assert mission.flights_of("rocket") and mission.flights_of("payload")
    (ejection_time,) = [
        time for time, name in mission.timeline if name == "ejection:payload"
    ]
    climb, coast = mission.flights_of("rocket")
    assert climb.rocket is rocket
    assert coast.rocket.total_mass(ejection_time) == pytest.approx(
        rocket.total_mass(ejection_time) - 0.5
    )


def test_a_part_that_splits_close_to_the_rail_does_not_go_back_on_it(
    example_plain_env,
):
    """The rocket leaves a 1 m rail and drops its payload 2 cm above it. Its
    own Flight then starts lower than the rail's length, and off the rail."""
    rocket = _rocket_carrying_a_payload(Event.at_altitude_agl(1.02))

    mission = _mission(rocket, example_plain_env, max_time=1)

    climb, coast = mission.flights_of("rocket")
    assert climb.out_of_rail_time < climb.t_final
    assert coast.solution[0][3] - example_plain_env.elevation < 1.0
    assert coast.out_of_rail_time == coast.t_initial == climb.t_final


def test_control_inputs_are_kept_through_an_ejection(example_plain_env):
    """Air brakes opened to 0.6 before a payload leaves are still at 0.6 in
    the first instant of the Flight that follows."""

    def open_the_brakes(context):
        if context.time >= 2.1:
            context.controls.air_brakes.deployment_level = 0.6

    rocket = _rocket_carrying_a_payload(Event.at_time(4.0))
    rocket.add_air_brakes(
        drag_coefficient_curve=lambda deployment_level, mach: 0.5 * deployment_level,
        controller_function=open_the_brakes,
        sampling_rate=10,
    )

    mission = _mission(rocket, example_plain_env, max_time=5)

    with_payload, alone = mission.flights_of("rocket")
    for flight, row in ((with_payload, -1), (alone, 0)):
        levels = flight.solution.controls.air_brakes.deployment_level
        assert levels[row, 1] == 0.6


def test_a_flight_warns_that_it_keeps_a_releasable_payload_aboard(
    example_plain_env,
):
    rocket = _rocket_carrying_a_payload(Event.at_apogee())

    with pytest.warns(UserWarning, match="payload.*Mission"):
        flight = Flight(
            rocket=rocket,
            environment=example_plain_env,
            rail_length=1,
            inclination=90,
            terminate_on_apogee=True,
        )

    assert flight.rocket.total_mass(0) == pytest.approx(
        _two_stage_vehicle()[0].rocket.total_mass(0) + 0.5
    )


def test_a_flight_does_not_warn_for_a_payload_never_released(example_plain_env):
    rocket = _rocket_carrying_a_payload(None)

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="The payloads")
        Flight(
            rocket=rocket,
            environment=example_plain_env,
            rail_length=1,
            inclination=90,
            terminate_on_apogee=True,
        )


def test_plain_rocket_mission_preserves_recovery(example_plain_env):
    """A plain Rocket has the same recovery in Mission and Flight."""
    direct_rocket = _two_stage_vehicle()[0].rocket
    mission_rocket = _two_stage_vehicle()[0].rocket
    for rocket in (direct_rocket, mission_rocket):
        rocket.add_parachute("recovery", 1.0, "apogee", lag=0.1)
    options = {
        "environment": example_plain_env,
        "rail_length": 1,
        "inclination": 90,
        "max_time": 15,
    }

    direct = Flight(rocket=direct_rocket, **options)
    mission = Mission(vehicle=mission_rocket, **options)

    assert len(mission.flights) == 1
    phase = mission.flights[0]
    assert phase.rocket is mission_rocket
    assert len(direct.parachute_events) == len(phase.parachute_events) == 1
    np.testing.assert_allclose(
        phase.parachute_events[0][0], direct.parachute_events[0][0]
    )
    np.testing.assert_allclose(phase.t_final, direct.t_final)


def test_mission_timeline_has_no_separation_or_ejection_for_a_plain_rocket(
    calisto, example_plain_env
):
    # The degenerate single-stage, no-deployables case: every event type
    # Mission can ever record (ignition, liftoff, rail_departure,
    # burnout, apogee, impact) EXCEPT separation/ejection, which only
    # apply to multi-stage vehicles and deployables respectively.
    mission = Mission(
        vehicle=calisto,
        environment=example_plain_env,
        rail_length=5.2,
        inclination=85,
        heading=0,
    )

    event_names = [name for _, name in mission.timeline]

    assert "liftoff" in event_names
    assert any(name.startswith("ignition:") for name in event_names)
    assert any(name.startswith("burnout:") for name in event_names)
    assert any(name.startswith("apogee:") for name in event_names)
    assert any(name.startswith("impact:") for name in event_names)
    assert not any("separation" in name or "ejection" in name for name in event_names)


def test_mission_uses_the_stage_name_as_the_flights_key(calisto, example_plain_env):
    stage = Stage(name="first_stage", rocket=calisto)
    vehicle = MultiStageRocket(stages=[stage])

    mission = Mission(
        vehicle=vehicle,
        environment=example_plain_env,
        rail_length=5.2,
        inclination=85,
        heading=0,
    )

    assert mission.flights_of("first_stage") == mission.flights


def test_two_stage_mission_separates_at_burnout_plus_delay(example_plain_env):
    booster, sustainer = _two_stage_vehicle(booster_separation=0.5)
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    mission = Mission(
        vehicle=vehicle,
        environment=example_plain_env,
        rail_length=1.0,
        inclination=90,
        heading=0,
        max_time=5,
    )

    assert mission.flights_of("booster")
    assert mission.flights_of("sustainer")
    # The full stack's flight appears under every body aboard it.
    assert mission.flights_of("sustainer")[0] is mission.flights_of("booster")[0]
    assert len(mission.flights_of("booster")) == 2  # stack, then booster alone
    assert len(mission.flights_of("sustainer")) == 2  # stack, then sustainer alone

    event_times = dict((name, t) for t, name in mission.timeline)
    assert event_times["separation:booster"] == pytest.approx(1.5)
    assert event_times["ignition:sustainer"] == pytest.approx(1.5)


def test_shifted_stage_uses_its_own_parachute_event(example_plain_env):
    """The upper stage's recovery event must deploy the copied parachute."""
    booster, sustainer = _two_stage_vehicle()
    original = sustainer.rocket.add_parachute("recovery", 1.0, ("time", 4.0), lag=0.1)
    vehicle = MultiStageRocket([booster, sustainer])

    mission = Mission(vehicle, example_plain_env, rail_length=1, inclination=90)

    descent = mission.flights_of("sustainer")[-1]
    ((time, parachute),) = descent.parachute_events
    np.testing.assert_allclose(time, 4.0, rtol=0, atol=1e-6)
    assert parachute is descent.rocket.parachutes[0]
    assert parachute is not original


def _carrier_dropping_light_payloads(rocket, *ejections):
    """``rocket`` as the only stage, dropping one 0.1 g payload per ejection
    Event, light enough to leave the carrier's own trajectory unchanged.
    """
    vehicle = MultiStageRocket([Stage("carrier", rocket)])
    for number, ejection in enumerate(ejections, start=1):
        rocket.add_deployable(
            Deployable(
                f"payload_{number}",
                rocket=Rocket(
                    radius=0.02,
                    mass=1e-4,
                    inertia=(1e-6, 1e-6, 1e-7),
                    power_off_drag=0.5,
                    power_on_drag=0.5,
                    center_of_mass_without_motor=0.0,
                ),
                ejection=ejection,
            ),
            0.5,
        )
    return vehicle


@pytest.mark.parametrize("sampling_rate", [100, 2])
@pytest.mark.parametrize("delay", [0.5, 2.0], ids=["opening", "open"])
def test_carrier_parachute_stays_deployed_after_ejection(
    example_plain_env, delay, sampling_rate
):
    """A drogue deployed before an ejection opens on time on the carrier,
    however seldom its trigger is sampled."""
    options = {
        "environment": example_plain_env,
        "rail_length": 1,
        "inclination": 90,
        "max_time": 60,
    }
    direct_rocket, mission_rocket = (_two_stage_vehicle()[0].rocket for _ in "ab")
    for rocket in (direct_rocket, mission_rocket):
        rocket.add_parachute(
            "drogue", 1.0, "apogee", sampling_rate=sampling_rate, lag=1.0
        )
    direct = Flight(rocket=direct_rocket, **options)
    assert len(direct.parachute_events) == 1
    vehicle = _carrier_dropping_light_payloads(
        mission_rocket, Event.at_time(direct.parachute_events[0][0] + delay)
    )

    mission = Mission(vehicle, **options)

    ascent, descent = mission.flights_of("carrier")
    ((deployed_at, _),) = ascent.parachute_events
    ((redeployed_at, drogue),) = descent.parachute_events
    # Deploys again at the split and opens when it would have
    np.testing.assert_allclose(
        [redeployed_at, redeployed_at + drogue.lag],
        [ascent.t_final, max(deployed_at + 1.0, ascent.t_final)],
        rtol=0,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        [descent.t_final, descent.impact_velocity],
        [direct.t_final, direct.impact_velocity],
        rtol=1e-3,
    )


def test_a_parachute_is_listed_once_in_the_timeline(example_plain_env):
    """The carrier's drogue deploys before the ejection and again in the
    Flight that follows. The timeline lists it once, when its trigger first
    fired, under the body that carries it."""
    options = {
        "environment": example_plain_env,
        "rail_length": 1,
        "inclination": 90,
        "max_time": 60,
    }
    direct_rocket, mission_rocket = (_two_stage_vehicle()[0].rocket for _ in "ab")
    for rocket in (direct_rocket, mission_rocket):
        rocket.add_parachute("drogue", 1.0, "apogee", lag=1.0)
    direct = Flight(rocket=direct_rocket, **options)
    vehicle = _carrier_dropping_light_payloads(
        mission_rocket, Event.at_time(direct.parachute_events[0][0] + 0.5)
    )

    mission = Mission(vehicle, **options)

    ascent, descent = mission.flights_of("carrier")
    assert len(ascent.parachute_events) == len(descent.parachute_events) == 1
    assert [
        (time, name) for time, name in mission.timeline if name.startswith("parachute")
    ] == [(ascent.parachute_events[0][0], "parachute:drogue:carrier")]


def test_the_timeline_of_a_plain_rocket_lists_the_events_of_its_flight(
    calisto, example_plain_env
):
    calisto.add_parachute("main", 1.0, "apogee")
    mission = Mission(
        vehicle=calisto,
        environment=example_plain_env,
        rail_length=5.2,
        inclination=85,
        heading=0,
    )

    (flight,) = mission.flights
    assert mission.timeline == [
        (0, "ignition:rocket"),
        (0, "liftoff"),
        (pytest.approx(flight.out_of_rail_time), "rail_departure"),
        (pytest.approx(calisto.motor.burn_out_time), "burnout:rocket"),
        (pytest.approx(flight.apogee_time), "apogee:rocket"),
        (pytest.approx(flight.parachute_events[0][0]), "parachute:main:rocket"),
        (pytest.approx(flight.t_final), "impact:rocket"),
    ]


def test_a_replaced_parachute_is_not_deployed_again(example_plain_env, caplog):
    """Once the main replaces the drogue, later configurations fly the main."""
    options = {
        "environment": example_plain_env,
        "rail_length": 1,
        "inclination": 90,
        "max_time": 60,
    }
    apogee_time = Flight(
        rocket=_two_stage_vehicle()[0].rocket, terminate_on_apogee=True, **options
    ).apogee_time
    main_time = apogee_time + 1.0
    rocket = _two_stage_vehicle()[0].rocket
    rocket.add_parachute("drogue", 0.3, "apogee", lag=0.5)
    rocket.add_parachute("main", 1.5, ("time", main_time), lag=1.0)
    # The first payload leaves while the main opens, the second once it is open
    vehicle = _carrier_dropping_light_payloads(
        rocket, Event.at_time(main_time + 0.5), Event.at_time(main_time + 1.5)
    )

    with caplog.at_level(logging.WARNING, logger="rocketpy"):
        mission = Mission(vehicle, **options)

    ascent, main_opening, main_open = mission.flights_of("carrier")
    names = [
        sorted(parachute.name for _, parachute in flight.parachute_events)
        for flight in (ascent, main_opening, main_open)
    ]
    assert names == [["drogue", "main"], ["drogue", "main"], ["main"]]
    main_deployed_at = ascent.parachute_events[1][0]
    ((main_redeployed_at, main),) = [
        (time, chute)
        for time, chute in main_opening.parachute_events
        if chute.name == "main"
    ]
    np.testing.assert_allclose(
        main_redeployed_at + main.lag, main_deployed_at + 1.0, rtol=0, atol=1e-5
    )
    # Both deploy at once, and their phases go in without a clash
    assert not [r for r in caplog.records if "flight phase" in r.getMessage()]


def test_a_stage_opens_its_parachute_only_once_it_flies_alone(example_plain_env):
    """A booster's drogue stays packed while the sustainer still sits on it."""
    # The stack peaks at about 2.2 s and the booster separates at 2.9 s, so
    # the drogue's apogee trigger is due while the two are still stacked.
    booster, sustainer = _two_stage_vehicle(booster_separation=1.9)
    booster.rocket.add_parachute("drogue", 1.0, "apogee", lag=1.0)

    mission = Mission(
        MultiStageRocket([booster, sustainer]),
        example_plain_env,
        rail_length=1,
        inclination=90,
        max_time=60,
    )

    stack, descent = mission.flights_of("booster")
    assert stack.apogee_time < stack.t_final
    assert stack.parachute_events == []
    ((deployed_at, drogue),) = descent.parachute_events
    assert drogue.name == "drogue"
    assert deployed_at >= stack.t_final


def test_igniting_stage_keeps_its_opening_parachute(example_plain_env):
    """A sustainer that ignites while its drogue opens keeps it opening."""
    booster, sustainer = _two_stage_vehicle_igniting_on(Event.at_time(2.5))
    sustainer.rocket.add_parachute("drogue", 0.3, "apogee", lag=1.0)

    mission = Mission(
        MultiStageRocket([booster, sustainer]),
        example_plain_env,
        rail_length=1,
        inclination=90,
        max_time=60,
    )

    _, coast, ignited = mission.flights_of("sustainer")
    ((deployed_at, _),) = coast.parachute_events
    ((redeployed_at, drogue),) = ignited.parachute_events
    assert deployed_at < coast.t_final < deployed_at + 1.0
    np.testing.assert_allclose(
        [redeployed_at, redeployed_at + drogue.lag],
        [coast.t_final, deployed_at + 1.0],
        rtol=0,
        atol=1e-5,
    )


def test_mission_timeline_includes_burnout_for_every_stage(example_plain_env):
    # Useful on its own (a natural "what happened when" event, same
    # status as ignition/separation/impact) and needed to plot it -
    # burnout isn't derivable from the other timeline entries alone.
    booster, sustainer = _two_stage_vehicle(booster_separation=0.5)
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    mission = Mission(
        vehicle=vehicle,
        environment=example_plain_env,
        rail_length=1.0,
        inclination=90,
        heading=0,
        max_time=5,
    )

    event_times = dict((name, t) for t, name in mission.timeline)
    # Hand-computed: booster is the root stage (never shifted), so its
    # own burn_out_time is already absolute. sustainer ignites at
    # separation (1.5s, independently verified by the test above) and
    # its own local burn_time=1.0s is shifted by that same amount.
    assert event_times["burnout:booster"] == pytest.approx(
        booster.rocket.motor.burn_out_time
    )
    assert event_times["burnout:sustainer"] == pytest.approx(1.5 + 1.0)


def test_mission_timeline_records_each_stages_burnout_exactly_once(
    example_plain_env,
):
    # A stage riding through an ejection (deployable leaving, stage
    # unchanged) re-enters _fly_stack with the SAME bottom stage - burnout
    # must not be recorded a second time for it.
    vehicle, _stage, _deployable = _single_stage_with_deployable_vehicle()

    mission = Mission(
        vehicle=vehicle,
        environment=example_plain_env,
        rail_length=1.0,
        inclination=90,
        heading=0,
        max_time=20,
    )

    burnout_entries = [
        (t, name) for t, name in mission.timeline if name == "burnout:carrier"
    ]
    assert len(burnout_entries) == 1


def test_mission_timeline_includes_apogee_for_every_flight_that_reaches_one(
    example_plain_env,
):
    # Not literally every flight - see
    # test_mission_timeline_omits_apogee_for_a_flight_truncated_before_reaching_it
    # for the case of a flight that ends (via separation) before ever
    # reaching its own apogee, which must NOT get an entry.
    booster, sustainer = _two_stage_vehicle(booster_separation=0.5)
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    mission = Mission(
        vehicle=vehicle,
        environment=example_plain_env,
        rail_length=1.0,
        inclination=90,
        heading=0,
        max_time=5,
    )

    event_times = dict((name, t) for t, name in mission.timeline)
    for flight in mission.flights:
        start_time = flight.solution[0][0]
        end_time = flight.solution[-1][0]
        if start_time < flight.apogee_time < end_time:
            assert event_times[f"apogee:{flight.name}"] == pytest.approx(
                flight.apogee_time
            )
        else:
            assert f"apogee:{flight.name}" not in event_times


def test_two_stage_mission_handoff_matches_hand_computed_kinematics(
    example_plain_env,
):
    booster, sustainer = _two_stage_vehicle(
        booster_separation=0.5, booster_separation_delta_v=0.0
    )
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    mission = Mission(
        vehicle=vehicle,
        environment=example_plain_env,
        rail_length=1.0,
        inclination=90,
        heading=0,
        max_time=5,
    )

    stack_flight = mission.flights_of("booster")[0]
    sustainer_flight = mission.flights_of("sustainer")[-1]
    ending_t, x, y, z, vx, vy, vz, e0, e1, e2, e3, w1, w2, w3 = stack_flight.solution[
        -1
    ]

    # Independent re-derivation of the handoff formula from
    # mission_multistage_design.md's handoff_state, using the actual
    # ending state and the actual Rocket objects Mission built - not a
    # call into Mission's own code path.
    stack_rocket = vehicle._flight_rocket(active_stages=(booster, sustainer))
    offset = (
        sustainer_flight.rocket.center_of_dry_mass_position
        - stack_rocket.center_of_dry_mass_position
    )
    rotation = Matrix.transformation((e0, e1, e2, e3))
    d = Vector([0, 0, offset])
    omega = Vector([w1, w2, w3])

    expected_position = Vector([x, y, z]) + rotation @ d
    expected_velocity = Vector([vx, vy, vz]) + rotation @ omega.cross(d)

    handoff_state = sustainer_flight.solution[0]
    assert handoff_state[0] == pytest.approx(ending_t)
    assert handoff_state[1:4] == pytest.approx(list(expected_position))
    assert handoff_state[4:7] == pytest.approx(list(expected_velocity))
    assert handoff_state[7:11] == pytest.approx([e0, e1, e2, e3])
    assert handoff_state[11:14] == pytest.approx([w1, w2, w3])


def test_two_stage_mission_splits_separation_delta_v_by_momentum_conservation(
    example_plain_env,
):
    delta_v = 2.0
    booster, sustainer = _two_stage_vehicle(
        booster_separation=0.5, booster_separation_delta_v=delta_v
    )
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    mission = Mission(
        vehicle=vehicle,
        environment=example_plain_env,
        rail_length=1.0,
        inclination=90,
        heading=0,
        max_time=5,
    )

    # Hand-computed momentum-conserving split, independent of Mission's
    # own code path: booster is spent (dry_mass) and sustainer is full
    # (total_mass at its own t=0, not yet ignited) at the separation
    # instant.
    booster_mass_after = booster.rocket.dry_mass
    sustainer_mass_after = sustainer.rocket.total_mass(0)
    total_mass_after = booster_mass_after + sustainer_mass_after
    expected_booster_delta_v = -(sustainer_mass_after / total_mass_after) * delta_v
    expected_sustainer_delta_v = (booster_mass_after / total_mass_after) * delta_v

    stack_flight = mission.flights_of("booster")[0]
    ending_vz = stack_flight.solution[-1][6]

    booster_flight = mission.flights_of("booster")[-1]
    sustainer_flight = mission.flights_of("sustainer")[-1]

    # inclination=90, heading=0 -> identity rotation, so the body-frame
    # axial delta_v maps directly onto the inertial vz component.
    assert booster_flight.solution[0][6] == pytest.approx(
        ending_vz + expected_booster_delta_v
    )
    assert sustainer_flight.solution[0][6] == pytest.approx(
        ending_vz + expected_sustainer_delta_v
    )


def _carrier_stage():
    """A 13 kg single stage named "carrier", burning for 1 s."""
    stage_rocket = Rocket(
        radius=0.1,
        mass=10.0,
        inertia=(1.0, 1.0, 0.01),
        power_off_drag=0.5,
        power_on_drag=0.6,
        center_of_mass_without_motor=0.0,
    )
    stage_rocket.add_motor(
        PointMassMotor(
            thrust_source=400,
            dry_mass=1.0,
            propellant_initial_mass=2.0,
            burn_time=1.0,
        ),
        position=0.0,
    )
    return Stage(name="carrier", rocket=stage_rocket)


def _single_stage_with_deployable_vehicle(
    deployable_delta_v=0.0, ejection=None, *, payload_com=0.0, payload_motor=None
):
    """A carrier stage with a payload that ejects at apogee, flying
    afterwards as its own Rocket. The payload's structure has its center of
    mass at ``payload_com`` in the payload's own coordinate system, whose
    origin is placed so that this center of mass sits 1.0 m up the carrier.
    ``payload_motor`` is an optional ``(motor, position)`` for the payload.
    """
    stage = _carrier_stage()
    payload_rocket = Rocket(
        radius=0.02,
        mass=1.0,
        inertia=(0.001, 0.001, 0.0001),
        power_off_drag=0.5,
        power_on_drag=0.5,
        center_of_mass_without_motor=payload_com,
    )
    if payload_motor is not None:
        payload_rocket.add_motor(*payload_motor)

    deployable = Deployable(
        "payload",
        rocket=payload_rocket,
        ejection=ejection if ejection is not None else Event.at_apogee(),
        ejection_delta_v=deployable_delta_v,
    )
    stage.rocket.add_deployable(deployable, 1.0 - payload_com)

    return MultiStageRocket(stages=[stage]), stage, deployable


def test_deployable_ejects_when_its_event_fires(example_plain_env):
    # Ejection on a condition that is not apogee: the payload leaves as the
    # carrier climbs through 20 m above ground, located exactly.
    vehicle, _, _ = _single_stage_with_deployable_vehicle(
        ejection=Event.at_altitude_agl(20.0)
    )

    mission = Mission(
        vehicle=vehicle,
        environment=example_plain_env,
        rail_length=1.0,
        inclination=90,
        heading=0,
        max_time=20,
    )

    carrier_flight = mission.flights_of("carrier")[0]
    event_times = dict((name, t) for t, name in mission.timeline)
    assert event_times["ejection:payload"] == pytest.approx(carrier_flight.t_final)
    final_height = carrier_flight.solution[-1][3] - example_plain_env.elevation
    assert final_height == pytest.approx(20.0, abs=1e-6)
    assert carrier_flight.solution[-1][6] > 0  # still climbing: not at apogee


def test_a_deployable_never_ejected_lands_aboard_with_a_warning(example_plain_env):
    # Never reaching the altitude of the ejection is a result, not an input
    # error: the payload lands aboard its carrier.
    vehicle, _, _ = _single_stage_with_deployable_vehicle(
        ejection=Event.at_altitude_agl(1.0e6)
    )

    with pytest.warns(UserWarning, match="payload.*ejection.*never fired.*landed"):
        mission = _mission(vehicle, example_plain_env, max_time=200)

    names = [name for _, name in mission.timeline]
    assert "ejection:payload" not in names
    assert {"impact:carrier", "impact:payload"} <= set(names)
    assert mission.flights_of("payload") == mission.flights_of("carrier")


def test_deployable_ejects_at_apogee(example_plain_env):
    vehicle, _, _ = _single_stage_with_deployable_vehicle()

    mission = Mission(
        vehicle=vehicle,
        environment=example_plain_env,
        rail_length=1.0,
        inclination=90,
        heading=0,
        max_time=20,
    )

    assert mission.flights_of("carrier")
    assert mission.flights_of("payload")
    # The carrier's flight while the payload is aboard appears under both.
    assert mission.flights_of("payload")[0] is mission.flights_of("carrier")[0]
    assert (
        len(mission.flights_of("carrier")) == 2
    )  # carrier+payload, then carrier alone
    assert (
        len(mission.flights_of("payload")) == 2
    )  # carrier+payload, then payload alone

    carrier_flight = mission.flights_of("carrier")[0]
    event_times = dict((name, t) for t, name in mission.timeline)
    assert event_times["ejection:payload"] == pytest.approx(carrier_flight.apogee_time)
    assert not any("separation" in name for _, name in mission.timeline)


@pytest.mark.parametrize(
    ("inclination", "heading"), [(90, 0), (84, 30)], ids=["vertical", "tilted"]
)
@pytest.mark.parametrize("payload_com", [0.0, 0.5], ids=["centered", "translated"])
def test_deployable_handoff_uses_mount_position(
    example_plain_env, inclination, heading, payload_com
):
    """Translation of the free rocket's origin leaves its mounted location fixed."""
    vehicle, _, _ = _single_stage_with_deployable_vehicle(payload_com=payload_com)

    mission = Mission(
        vehicle=vehicle,
        environment=example_plain_env,
        rail_length=1.0,
        inclination=inclination,
        heading=heading,
        max_time=20,
    )

    # 1 kg at z=1 m on a 12 kg dry stack puts the stack dry CoM at z=1/12 m.
    _assert_payload_starts_at(mission, 11 / 12)


def test_deployable_handoff_starts_a_loaded_payload_at_its_dry_center_of_mass(
    example_plain_env,
):
    """Flight tracks the payload's dry CoM, not its loaded one, so a payload
    whose motor sets the two apart starts at the dry one.

    Only the geometry matters here: the payload's motor runs on mission time,
    so it has burnt out by the release.
    """
    motor = PointMassMotor(
        thrust_source=10, dry_mass=0.5, propellant_initial_mass=0.5, burn_time=0.5
    )
    vehicle, _, _ = _single_stage_with_deployable_vehicle(payload_motor=(motor, -0.3))

    mission = Mission(
        vehicle=vehicle,
        environment=example_plain_env,
        rail_length=1.0,
        inclination=84,
        heading=30,
        max_time=20,
    )

    # The payload's origin is at z=1 m. Its dry CoM (1 kg at 0, 0.5 kg at
    # -0.3 m) is at 0.9 m, its loaded CoM (another 0.5 kg at -0.3 m) at
    # 0.85 m. Aboard, the 2 kg loaded payload on 11 kg of carrier dry mass
    # at z=0 puts the stack dry CoM at z=2 * 0.85/13 m.
    _assert_payload_starts_at(mission, 0.9 - 2 * 0.85 / 13)


def _assert_payload_starts_at(mission, axial_offset):
    """The payload's first state is the carrier's last one moved
    ``axial_offset`` along the body axis, with the velocity of that point.
    """
    parent_state = mission.flights_of("carrier")[0].solution[-1]
    child_state = mission.flights_of("payload")[-1].solution[0]
    offset = Vector([0, 0, axial_offset])
    rotation = Matrix.transformation(parent_state[7:11])
    angular_velocity = Vector(parent_state[11:14])
    position = Vector(parent_state[1:4]) + rotation @ offset
    velocity = Vector(parent_state[4:7]) + rotation @ angular_velocity.cross(offset)
    np.testing.assert_allclose(
        child_state[:7], [parent_state[0], *position, *velocity], rtol=0, atol=1e-8
    )


@pytest.mark.parametrize(
    "ejects", [False, True], ids=["plain-rocket", "after-ejection"]
)
def test_mission_cutoff_does_not_record_an_impact(example_plain_env, ejects):
    """A time limit can end the carrier or payload flight above the ground."""
    vehicle, stage, _ = _single_stage_with_deployable_vehicle()
    cutoff = 4 if ejects else 0.5

    mission = Mission(
        vehicle if ejects else stage.rocket,
        example_plain_env,
        rail_length=1,
        inclination=90,
        max_time=cutoff,
    )

    assert len(mission.flights) == (3 if ejects else 1)
    terminal_flights = mission.flights[1:] if ejects else mission.flights
    np.testing.assert_allclose(
        [flight.t_final for flight in terminal_flights], cutoff, rtol=0, atol=1e-6
    )
    assert all(time <= cutoff for time, _ in mission.timeline)
    assert all(not name.startswith("impact:") for _, name in mission.timeline)


def test_deployable_splits_separation_delta_v_by_momentum_conservation(
    example_plain_env,
):
    delta_v = 3.0
    vehicle, stage, deployable = _single_stage_with_deployable_vehicle(
        deployable_delta_v=delta_v
    )

    mission = Mission(
        vehicle=vehicle,
        environment=example_plain_env,
        rail_length=1.0,
        inclination=90,
        heading=0,
        max_time=20,
    )

    carrier_flight = mission.flights_of("carrier")[0]
    ending_vz = carrier_flight.solution[-1][6]

    # Hand-computed momentum-conserving split, independent of Mission's
    # own code path.
    # The stage's Rocket holds the payload's mass until it is ejected.
    payload_mass_after = deployable.rocket.total_mass(0)
    stage_mass_after = (
        stage.rocket.total_mass(carrier_flight.apogee_time) - payload_mass_after
    )
    total_mass_after = stage_mass_after + payload_mass_after
    expected_stage_delta_v = -(payload_mass_after / total_mass_after) * delta_v
    expected_payload_delta_v = (stage_mass_after / total_mass_after) * delta_v

    stage_flight = mission.flights_of("carrier")[-1]
    payload_flight = mission.flights_of("payload")[-1]

    # inclination=90, heading=0 -> identity rotation, so the body-frame
    # axial delta_v maps directly onto the inertial vz component.
    assert stage_flight.solution[0][6] == pytest.approx(
        ending_vz + expected_stage_delta_v
    )
    assert payload_flight.solution[0][6] == pytest.approx(
        ending_vz + expected_payload_delta_v
    )


def test_flights_is_the_single_flight_for_the_degenerate_case(
    calisto, example_plain_env
):
    mission = Mission(
        vehicle=calisto,
        environment=example_plain_env,
        rail_length=5.2,
        inclination=85,
        heading=0,
    )

    assert mission.flights == [mission.flights_of("rocket")[0]]


def test_flights_has_no_duplicate_for_the_shared_stack_flight(example_plain_env):
    booster, sustainer = _two_stage_vehicle(booster_separation=0.5)
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    mission = Mission(
        vehicle=vehicle,
        environment=example_plain_env,
        rail_length=1.0,
        inclination=90,
        heading=0,
        max_time=5,
    )

    assert len(mission.flights) == 3
    assert len(set(id(flight) for flight in mission.flights)) == 3
    assert mission.flights == [
        mission.flights_of("booster")[0],
        mission.flights_of("booster")[1],
        mission.flights_of("sustainer")[1],
    ]


def test_flights_work_with_compare_flights(example_plain_env):
    booster, sustainer = _two_stage_vehicle(booster_separation=0.5)
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    mission = Mission(
        vehicle=vehicle,
        environment=example_plain_env,
        rail_length=1.0,
        inclination=90,
        heading=0,
        max_time=5,
    )

    assert CompareFlights(mission.flights).trajectories_3d(filename=None) is None


def test_flight_names_distinguish_each_body_and_phase(example_plain_env):
    # CompareFlights labels each line in a plot legend using flight.name;
    # every Flight Mission creates must have a name that distinguishes it
    # (Flight's own default "Flight" would make every legend entry
    # identical and useless).
    booster, sustainer = _two_stage_vehicle(booster_separation=0.5)
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    mission = Mission(
        vehicle=vehicle,
        environment=example_plain_env,
        rail_length=1.0,
        inclination=90,
        heading=0,
        max_time=5,
    )

    names = [flight.name for flight in mission.flights]
    assert len(names) == len(set(names))
    assert all(name != "Flight" for name in names)


def _three_stage_vehicle():
    """Booster -> sustainer -> kick stage, each separating in turn (delay
    0.5s after its own burnout), same lightweight PointMassMotor rig as
    _two_stage_vehicle - extended by one more stage, to exercise the
    general N-stage walk beyond the degenerate 1- and 2-stage cases.
    """
    booster_rocket = Rocket(
        radius=0.1,
        mass=10.0,
        inertia=(1.0, 1.0, 0.01),
        power_off_drag=0.5,
        power_on_drag=0.6,
        center_of_mass_without_motor=0.0,
    )
    booster_rocket.add_motor(
        PointMassMotor(
            thrust_source=400,
            dry_mass=1.0,
            propellant_initial_mass=2.0,
            burn_time=1.0,
        ),
        position=0.0,
    )
    booster = Stage(
        name="booster", rocket=booster_rocket, separation=Event.after_burnout(0.5)
    )

    sustainer_rocket = Rocket(
        radius=0.08,
        mass=5.0,
        inertia=(0.5, 0.5, 0.005),
        power_off_drag=0.3,
        power_on_drag=0.4,
        center_of_mass_without_motor=2.0,
    )
    sustainer_rocket.add_motor(
        PointMassMotor(
            thrust_source=200,
            dry_mass=0.5,
            propellant_initial_mass=1.0,
            burn_time=1.0,
        ),
        position=2.0,
    )
    sustainer = Stage(
        name="sustainer", rocket=sustainer_rocket, separation=Event.after_burnout(0.5)
    )

    kick_rocket = Rocket(
        radius=0.04,
        mass=2.0,
        inertia=(0.1, 0.1, 0.001),
        power_off_drag=0.2,
        power_on_drag=0.3,
        center_of_mass_without_motor=3.0,
    )
    kick_rocket.add_motor(
        PointMassMotor(
            thrust_source=100,
            dry_mass=0.2,
            propellant_initial_mass=0.5,
            burn_time=1.0,
        ),
        position=3.0,
    )
    kick = Stage(name="kick", rocket=kick_rocket)

    return booster, sustainer, kick


def test_three_stage_mission_separates_in_order(example_plain_env):
    booster, sustainer, kick = _three_stage_vehicle()
    vehicle = MultiStageRocket(stages=[booster, sustainer, kick])

    mission = Mission(
        vehicle=vehicle,
        environment=example_plain_env,
        rail_length=1.0,
        inclination=90,
        heading=0,
        max_time=8,
    )

    assert mission.flights_of("booster")
    assert mission.flights_of("sustainer")
    assert mission.flights_of("kick")

    event_times = dict((name, t) for t, name in mission.timeline)
    booster_separation = event_times["separation:booster"]
    sustainer_separation = event_times["separation:sustainer"]
    assert booster_separation == pytest.approx(1.5)
    # sustainer's own motor ignites at booster_separation (ignition_delay
    # defaults to 0), then burns for 1.0s and separates 0.5s after that.
    assert sustainer_separation == pytest.approx(booster_separation + 1.5)
    assert sustainer_separation > booster_separation

    # Full stack flight appears under all three; booster falls away alone
    # after the first separation; sustainer+kick continue together until
    # the second separation, then each finishes alone.
    assert mission.flights_of("sustainer")[0] is mission.flights_of("booster")[0]
    assert mission.flights_of("kick")[0] is mission.flights_of("booster")[0]
    assert mission.flights_of("sustainer")[1] is mission.flights_of("kick")[1]
    assert len(mission.flights_of("booster")) == 2  # stack, then booster alone
    assert (
        len(mission.flights_of("sustainer")) == 3
    )  # stack, stack-minus-booster, alone
    assert len(mission.flights_of("kick")) == 3  # stack, stack-minus-booster, alone

    assert len(mission.flights) == 5
    assert len(set(id(flight) for flight in mission.flights)) == 5


def _three_stage_mission(environment):
    booster, sustainer, kick = _three_stage_vehicle()
    return (
        booster,
        sustainer,
        kick,
        lambda: Mission(
            vehicle=MultiStageRocket(stages=[booster, sustainer, kick]),
            environment=environment,
            rail_length=1.0,
            inclination=90,
            heading=0,
            max_time=8,
        ),
    )


def test_the_top_stage_can_separate_first(example_plain_env):
    # The kick stage leaves at 0.9 s, while the booster still burns under the
    # sustainer. The two lower stages fly on together and separate in turn.
    _, sustainer, _, fly = _three_stage_mission(example_plain_env)
    sustainer.separation = Event.at_time(0.9)

    mission = fly()

    assert [flight.name for flight in mission.flights] == [
        "booster+sustainer+kick",
        "booster+sustainer",
        "booster",
        "sustainer",
        "kick",
    ]
    event_times = {name: time for time, name in mission.timeline}
    assert event_times["separation:sustainer"] == pytest.approx(0.9)
    assert event_times["ignition:kick"] == pytest.approx(0.9)
    # The booster burns on under the sustainer and separates as before
    assert event_times["burnout:booster"] == pytest.approx(1.0)
    assert event_times["separation:booster"] == pytest.approx(1.5)
    assert event_times["ignition:sustainer"] == pytest.approx(1.5)
    kick_flight = mission.flights_of("kick")[-1]
    assert kick_flight.solution[0][0] == pytest.approx(0.9)


def test_a_separation_out_of_order_conserves_momentum(example_plain_env):
    _, sustainer, _, fly = _three_stage_mission(example_plain_env)
    sustainer.separation = Event.at_time(0.9)
    sustainer.separation_delta_v = 3.0

    mission = fly()

    flights = {flight.name: flight for flight in mission.flights}
    before = flights["booster+sustainer+kick"]
    lower, upper = flights["booster+sustainer"], flights["kick"]
    speed = before.solution[-1][6]
    lower_speed, upper_speed = lower.solution[0][6], upper.solution[0][6]
    # The lower part counts as it is at the separation, the kick stage at its
    # full mass, since it has not ignited yet
    lower_mass, upper_mass = lower.rocket.total_mass(0.9), upper.rocket.total_mass(0)
    assert upper_speed - lower_speed == pytest.approx(3.0)
    assert lower_mass * lower_speed + upper_mass * upper_speed == pytest.approx(
        (lower_mass + upper_mass) * speed
    )


def test_two_separations_at_the_same_instant_split_the_vehicle_in_three(
    example_plain_env,
):
    booster, sustainer, _, fly = _three_stage_mission(example_plain_env)
    booster.separation = Event.at_time(1.2)
    sustainer.separation = Event.at_time(1.2)

    mission = fly()

    # No Flight of the sustainer and the kick stage together
    assert [flight.name for flight in mission.flights] == [
        "booster+sustainer+kick",
        "booster",
        "sustainer",
        "kick",
    ]
    assert [name for _, name in mission.timeline if name.startswith("separation:")] == [
        "separation:booster",
        "separation:sustainer",
    ]
    for flight in mission.flights[1:]:
        assert flight.solution[0][0] == pytest.approx(1.2)


def test_a_stage_that_left_first_coasts_until_its_ignition_event(
    example_plain_env,
):
    _, sustainer, kick, fly = _three_stage_mission(example_plain_env)
    sustainer.separation = Event.at_time(0.9)
    kick.ignition = Event.at_time(2.0)

    mission = fly()

    event_times = {name: time for time, name in mission.timeline}
    assert event_times["ignition:kick"] == pytest.approx(2.0)
    coast, burn = mission.flights_of("kick")[-2:]
    assert (coast.solution[0][0], coast.t_final) == pytest.approx((0.9, 2.0))
    assert burn.solution[0][0] == pytest.approx(2.0)


def test_deployable_riding_sustainer_ejects_after_booster_separation(
    example_plain_env,
):
    # The case explicitly called out as unsupported before Gap 1: a
    # deployable riding the sustainer of a two-stage vehicle, still
    # aboard through the booster's own separation, only ejecting later
    # at the sustainer's own apogee.
    booster, sustainer = _two_stage_vehicle(booster_separation=0.5)
    vehicle = MultiStageRocket(stages=[booster, sustainer])
    sustainer.rocket.add_deployable(
        Deployable(
            "payload",
            rocket=Rocket(
                radius=0.02,
                mass=0.2,
                inertia=(0.001, 0.001, 0.0001),
                power_off_drag=0.5,
                power_on_drag=0.5,
                center_of_mass_without_motor=0.0,
            ),
            ejection=Event.at_apogee(),
        ),
        1.5,
    )

    mission = Mission(
        vehicle=vehicle,
        environment=example_plain_env,
        rail_length=1.0,
        inclination=90,
        heading=0,
        max_time=20,
    )

    assert mission.flights_of("booster")
    assert mission.flights_of("sustainer")
    assert mission.flights_of("payload")

    event_times = dict((name, t) for t, name in mission.timeline)
    booster_separation = event_times["separation:booster"]
    payload_ejection = event_times["ejection:payload"]
    assert payload_ejection > booster_separation
    assert not any(
        name.startswith("separation:") and name != "separation:booster"
        for name in event_times
    )

    # Full stack (with payload aboard) appears under all three bodies;
    # booster falls away alone; sustainer+payload continue together
    # until apogee, then each finishes alone.
    assert mission.flights_of("sustainer")[0] is mission.flights_of("booster")[0]
    assert mission.flights_of("payload")[0] is mission.flights_of("booster")[0]
    assert mission.flights_of("sustainer")[1] is mission.flights_of("payload")[1]
    assert len(mission.flights_of("booster")) == 2  # stack, then booster alone
    assert (
        len(mission.flights_of("sustainer")) == 3
    )  # stack, stack-minus-booster, alone
    assert len(mission.flights_of("payload")) == 3  # stack, stack-minus-booster, alone

    assert len(mission.flights) == 5
    assert len(set(id(flight) for flight in mission.flights)) == 5


def test_deployable_ejection_handles_handoff_already_past_apogee(example_plain_env):
    # A departing stage's separation_delta_v can leave it already
    # descending (vz <= 0) right at the handoff instant - e.g. a big
    # negative kick applied to a stage that's already near its own
    # apogee. A Flight that started past its apogee once crashed deep
    # inside Flight (IndexError from FlightPhases.add) - found via a 300-run
    # randomized sweep over varied Mission configurations (seed 60).
    booster, sustainer = _two_stage_vehicle(
        booster_separation=0.5,
        booster_separation_delta_v=1000.0,
    )
    vehicle = MultiStageRocket(stages=[booster, sustainer])
    booster.rocket.add_deployable(
        Deployable(
            "payload",
            rocket=Rocket(
                radius=0.02,
                mass=0.2,
                inertia=(0.001, 0.001, 0.0001),
                power_off_drag=0.5,
                power_on_drag=0.5,
                center_of_mass_without_motor=0.0,
            ),
            ejection=Event.at_apogee(),
        ),
        0.5,
    )

    mission = Mission(
        vehicle=vehicle,
        environment=example_plain_env,
        rail_length=1.0,
        inclination=90,
        heading=0,
        max_time=10,
    )

    assert mission.flights_of("payload")
    event_times = dict((name, t) for t, name in mission.timeline)
    assert "ejection:payload" in event_times


def test_two_stage_mission_handoff_matches_hand_computed_kinematics_off_vertical(
    example_plain_env,
):
    # Every other handoff test uses inclination=90, heading=0, which makes
    # the quaternion Identity and the rotation term in handoff_state a
    # no-op - the assertions below don't assume that (they read the actual
    # quaternion/omega off the ending state and apply the general formula),
    # but nothing had exercised a genuinely non-Identity rotation. This
    # does: inclination=84, heading=30 gives real lateral (x, y) motion and
    # a non-trivial quaternion at separation.
    booster, sustainer = _two_stage_vehicle(
        booster_separation=0.5, booster_separation_delta_v=0.0
    )
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    mission = Mission(
        vehicle=vehicle,
        environment=example_plain_env,
        rail_length=1.0,
        inclination=84,
        heading=30,
        max_time=5,
    )

    stack_flight = mission.flights_of("booster")[0]
    sustainer_flight = mission.flights_of("sustainer")[-1]
    ending_t, x, y, z, vx, vy, vz, e0, e1, e2, e3, w1, w2, w3 = stack_flight.solution[
        -1
    ]

    # Sanity check this test actually exercises a non-Identity rotation -
    # otherwise it would silently degenerate into a duplicate of the
    # inclination=90 test above.
    rotation = Matrix.transformation((e0, e1, e2, e3))
    assert rotation != Matrix.identity()
    assert x != pytest.approx(0.0)

    # Independent re-derivation of the handoff formula, same as the
    # vertical-launch test above.
    stack_rocket = vehicle._flight_rocket(active_stages=(booster, sustainer))
    offset = (
        sustainer_flight.rocket.center_of_dry_mass_position
        - stack_rocket.center_of_dry_mass_position
    )
    d = Vector([0, 0, offset])
    omega = Vector([w1, w2, w3])

    expected_position = Vector([x, y, z]) + rotation @ d
    expected_velocity = Vector([vx, vy, vz]) + rotation @ omega.cross(d)

    handoff_state = sustainer_flight.solution[0]
    assert handoff_state[0] == pytest.approx(ending_t)
    assert handoff_state[1:4] == pytest.approx(list(expected_position))
    assert handoff_state[4:7] == pytest.approx(list(expected_velocity))
    assert handoff_state[7:11] == pytest.approx([e0, e1, e2, e3])
    assert handoff_state[11:14] == pytest.approx([w1, w2, w3])


def _point_mass_motor_stage(name, radius, mass, thrust, position=0.0, **stage_kwargs):
    rocket = Rocket(
        radius=radius,
        mass=mass,
        inertia=(0.5, 0.5, 0.01),
        power_off_drag=0.5,
        power_on_drag=0.5,
        center_of_mass_without_motor=0.0,
    )
    rocket.add_motor(
        PointMassMotor(
            thrust_source=thrust,
            dry_mass=0.3,
            propellant_initial_mass=0.5,
            burn_time=1.0,
        ),
        position=position,
    )
    return Stage(name=name, rocket=rocket, **stage_kwargs)


def test_two_stage_mission_with_hybrid_motor_bottom_stage(
    hybrid_motor, example_plain_env
):
    # hybrid_motor: thrust 2000-100t, burn_time (0, 10), tank-based mass
    # (not a plain PointMassMotor) - the bottom (never-shifted) stage,
    # so this exercises the vehicle's mass/inertia composition with
    # a real HybridMotor, not shift_motor_ignition.
    booster_rocket = Rocket(
        radius=0.15,
        mass=6.0,
        inertia=(2.0, 2.0, 0.05),
        power_off_drag=0.5,
        power_on_drag=0.6,
        center_of_mass_without_motor=0.0,
    )
    booster_rocket.add_motor(hybrid_motor, position=0.0)
    booster = Stage(
        name="booster", rocket=booster_rocket, separation=Event.after_burnout(2.0)
    )

    sustainer = _point_mass_motor_stage("sustainer", 0.08, 3.0, thrust=100)

    vehicle = MultiStageRocket(stages=[booster, sustainer])
    mission = Mission(
        vehicle=vehicle,
        environment=example_plain_env,
        rail_length=1.0,
        inclination=90,
        heading=0,
        max_time=60,
    )

    event_times = dict((name, t) for t, name in mission.timeline)
    assert event_times["separation:booster"] == pytest.approx(
        hybrid_motor.burn_out_time + 2.0
    )
    assert "impact:booster" in event_times
    assert "impact:sustainer" in event_times
    for flight in mission.flights:
        for state in flight.solution:
            assert all(math.isfinite(v) for v in state)


def test_two_stage_mission_with_liquid_motor_sustainer(liquid_motor, example_plain_env):
    # liquid_motor: burn_time (8, 20) - a burn window that does NOT
    # start at the motor's own local t=0, and tank-derived mass
    # Functions (not a plain analytic curve). As the sustainer (always
    # shifted via shift_motor_ignition), this checks that shifting
    # correctly re-anchors both the non-zero-start burn window AND the
    # tank-based mass/inertia Functions, not just simple ones.
    booster = _point_mass_motor_stage(
        "booster",
        0.2,
        10.0,
        thrust=3000,
        separation=Event.after_burnout(1.5),
    )

    sustainer_rocket = Rocket(
        radius=0.15,
        mass=8.0,
        inertia=(3.0, 3.0, 0.05),
        power_off_drag=0.4,
        power_on_drag=0.5,
        center_of_mass_without_motor=0.0,
    )
    sustainer_rocket.add_motor(liquid_motor, position=0.0)
    sustainer = Stage(name="sustainer", rocket=sustainer_rocket)

    vehicle = MultiStageRocket(stages=[booster, sustainer])
    mission = Mission(
        vehicle=vehicle,
        environment=example_plain_env,
        rail_length=1.0,
        inclination=90,
        heading=0,
        max_time=60,
    )

    event_times = dict((name, t) for t, name in mission.timeline)
    separation_time = event_times["separation:booster"]
    ignition_time = event_times["ignition:sustainer"]
    assert ignition_time == pytest.approx(separation_time)

    sustainer_flight = mission.flights_of("sustainer")[-1]
    shifted_burn_out = ignition_time + liquid_motor.burn_out_time
    assert sustainer_flight.rocket.motor.burn_out_time == pytest.approx(
        shifted_burn_out
    )
    for state in sustainer_flight.solution:
        assert all(math.isfinite(v) for v in state)


def test_two_stage_mission_with_generic_motor_sustainer(
    generic_motor, example_plain_env
):
    # generic_motor: burn_time (2, 7) - thrust is exactly zero for the
    # first 2s of the motor's own local clock. Mirrors the liquid-motor
    # test but for GenericMotor specifically (a different Motor
    # subclass with its own Function wiring).
    booster = _point_mass_motor_stage(
        "booster", 0.2, 8.0, thrust=1500, separation=Event.after_burnout(1.0)
    )

    sustainer_rocket = Rocket(
        radius=0.15,
        mass=6.0,
        inertia=(1.5, 1.5, 0.03),
        power_off_drag=0.4,
        power_on_drag=0.5,
        center_of_mass_without_motor=0.0,
    )
    sustainer_rocket.add_motor(generic_motor, position=0.0)
    sustainer = Stage(name="sustainer", rocket=sustainer_rocket)

    vehicle = MultiStageRocket(stages=[booster, sustainer])
    mission = Mission(
        vehicle=vehicle,
        environment=example_plain_env,
        rail_length=1.0,
        inclination=90,
        heading=0,
        max_time=40,
    )

    event_times = dict((name, t) for t, name in mission.timeline)
    ignition_time = event_times["ignition:sustainer"]
    sustainer_flight = mission.flights_of("sustainer")[-1]
    expected_burn_out = ignition_time + generic_motor.burn_out_time
    assert sustainer_flight.rocket.motor.burn_out_time == pytest.approx(
        expected_burn_out
    )
    for state in sustainer_flight.solution:
        assert all(math.isfinite(v) for v in state)


def test_deployable_with_a_powered_rocket(example_plain_env):
    # A deployable's rocket is "a complete Rocket" per Deployable's own
    # docstring - nothing restricts it to being unpowered. A kick-stage payload that
    # ignites its own motor after ejecting is a real use case.
    carrier = _point_mass_motor_stage("carrier", 0.1, 10.0, thrust=400)

    kick_rocket = Rocket(
        radius=0.03,
        mass=1.0,
        inertia=(0.01, 0.01, 0.001),
        power_off_drag=0.5,
        power_on_drag=0.5,
        center_of_mass_without_motor=0.0,
    )
    kick_rocket.add_motor(
        PointMassMotor(
            thrust_source=50, dry_mass=0.2, propellant_initial_mass=0.3, burn_time=1.0
        ),
        position=0.0,
    )

    vehicle = MultiStageRocket(stages=[carrier])
    carrier.rocket.add_deployable(
        Deployable("kick", rocket=kick_rocket, ejection=Event.at_apogee()), 1.0
    )

    mission = Mission(
        vehicle=vehicle,
        environment=example_plain_env,
        rail_length=1.0,
        inclination=90,
        heading=0,
        max_time=30,
    )

    # The kick motor ignites at the ejection and burns for its own 1 s, so
    # the kick stage climbs well above the point where it was released.
    kick_flight = mission.flights_of("kick")[-1]
    ejection_time, ejection_height = (
        kick_flight.solution[0][0],
        kick_flight.z(kick_flight.solution[0][0]),
    )
    assert kick_flight.rocket.motor.burn_start_time == pytest.approx(ejection_time)
    assert kick_flight.rocket.motor.burn_out_time == pytest.approx(ejection_time + 1)
    assert kick_flight.rocket.motor.thrust(ejection_time + 0.5) == pytest.approx(50)
    assert kick_flight.apogee > ejection_height + 10
    event_times = {name: time for time, name in mission.timeline}
    assert event_times["ignition:kick"] == pytest.approx(ejection_time)
    assert event_times["burnout:kick"] == pytest.approx(ejection_time + 1)
    # The user's own Rocket is left as it was built.
    assert kick_rocket.motor.burn_out_time == pytest.approx(1.0)
    for state in kick_flight.solution:
        assert all(math.isfinite(v) for v in state)


def test_mission_timeline_omits_apogee_for_a_flight_truncated_before_reaching_it(
    example_plain_env,
):
    # Flight.apogee_time defaults to 0 (not "not found") when a flight
    # ends - via separation, ejection, or max_time - before it ever
    # reaches a genuine local-altitude-maximum. The full-stack flight
    # here is cut short by booster separation while still accelerating
    # upward (never actually apogees) - recording "apogee:<name>" at
    # t=0 for it would be flatly wrong (claiming apogee at liftoff).
    booster, sustainer = _two_stage_vehicle(booster_separation=0.5)
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    mission = Mission(
        vehicle=vehicle,
        environment=example_plain_env,
        rail_length=1.0,
        inclination=84,
        heading=30,
        max_time=10,
    )

    stack_flight = mission.flights_of("booster")[0]
    assert stack_flight.solution[-1][6] > 0  # still ascending when it ends
    event_names = [name for _, name in mission.timeline]
    assert f"apogee:{stack_flight.name}" not in event_names

    # The two post-separation flights DO reach a genuine apogee within
    # their own duration - those must still be recorded correctly.
    booster_flight = mission.flights_of("booster")[-1]
    sustainer_flight = mission.flights_of("sustainer")[-1]
    event_times = dict((name, t) for t, name in mission.timeline)
    assert event_times[f"apogee:{booster_flight.name}"] == pytest.approx(
        booster_flight.apogee_time
    )
    assert event_times[f"apogee:{sustainer_flight.name}"] == pytest.approx(
        sustainer_flight.apogee_time
    )


def test_flight_covering_time_finds_the_right_flight(example_plain_env):
    booster, sustainer = _two_stage_vehicle(booster_separation=0.5)
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    mission = Mission(
        vehicle=vehicle,
        environment=example_plain_env,
        rail_length=1.0,
        inclination=84,
        heading=30,
        max_time=10,
    )

    flights = mission.flights
    assert len(flights) == 3
    stack_flight, booster_flight, sustainer_flight = (
        flights[0],
        flights[1],
        flights[2],
    )

    assert mission.plots._flight_covering_time(0.0) is stack_flight
    assert mission.plots._flight_covering_time(0.75) is stack_flight
    # at the exact separation instant, either the ending stack flight or
    # the just-starting child is an equally correct answer (position is
    # continuous across the handoff) - only assert it resolves to ONE
    # of the two plausible flights, not a specific one.
    assert mission.plots._flight_covering_time(1.5) in (
        stack_flight,
        booster_flight,
        sustainer_flight,
    )
    assert (
        mission.plots._flight_covering_time(booster_flight.apogee_time)
        is booster_flight
    )
    assert (
        mission.plots._flight_covering_time(sustainer_flight.t_final)
        is sustainer_flight
    )
    assert mission.plots._flight_covering_time(1000.0) is None


def test_stage_separates_when_its_event_fires(example_plain_env):
    # Separation on a condition that is not a time: the booster lets go as
    # the stack climbs through 8 m above ground (its apogee is about 12.8 m),
    # located exactly.
    booster, sustainer = _two_stage_vehicle()
    booster.separation = Event.at_altitude_agl(8.0)
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    mission = Mission(
        vehicle=vehicle,
        environment=example_plain_env,
        rail_length=1.0,
        inclination=90,
        heading=0,
        max_time=20,
    )

    stack_flight = mission.flights_of("booster")[0]
    event_times = dict((name, t) for t, name in mission.timeline)
    assert event_times["separation:booster"] == pytest.approx(stack_flight.t_final)
    final_height = stack_flight.solution[-1][3] - example_plain_env.elevation
    assert final_height == pytest.approx(8.0, abs=1e-6)


def test_stage_separates_at_the_exact_apogee(example_plain_env):
    booster, sustainer = _two_stage_vehicle()
    booster.separation = Event.at_apogee()
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    mission = Mission(
        vehicle=vehicle,
        environment=example_plain_env,
        rail_length=1.0,
        inclination=90,
        heading=0,
        max_time=20,
    )

    stack_flight = mission.flights_of("booster")[0]
    event_times = dict((name, t) for t, name in mission.timeline)
    assert event_times["separation:booster"] == pytest.approx(stack_flight.apogee_time)
    assert stack_flight.t_final == pytest.approx(stack_flight.apogee_time)


def test_a_stage_never_separated_lands_with_the_stack_and_a_warning(
    example_plain_env,
):
    booster, sustainer = _two_stage_vehicle()
    booster.separation = Event.at_altitude_agl(1.0e6)
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    with pytest.warns(UserWarning, match="booster.*separation.*never fired"):
        mission = _mission(vehicle, example_plain_env, max_time=200)

    names = [name for _, name in mission.timeline]
    assert {"impact:booster", "impact:sustainer"} <= set(names)
    assert not any(name.startswith("separation:") for name in names)
    assert mission.flights_of("booster") == mission.flights_of("sustainer")


def test_stage_separation_must_be_an_event():
    booster, _ = _two_stage_vehicle()

    with pytest.raises(TypeError, match="after_burnout"):
        Stage(name="booster", rocket=booster.rocket, separation=0.5)


def test_mission_timeline_places_each_apogee_inside_its_own_flight(
    example_plain_env,
):
    # After a deployable ejects at apogee, the carrier and the payload each
    # start their own flight already at (or just past) the peak. Neither
    # reaches an apogee of its own, so Flight leaves apogee_time at its
    # default 0. Logging that would claim an apogee at liftoff.
    vehicle, _stage, _deployable = _single_stage_with_deployable_vehicle()

    mission = Mission(
        vehicle=vehicle,
        environment=example_plain_env,
        rail_length=1.0,
        inclination=90,
        heading=0,
        max_time=20,
    )

    flights_by_name = {flight.name: flight for flight in mission.flights}
    apogees = [
        (time, name.removeprefix("apogee:"))
        for time, name in mission.timeline
        if name.startswith("apogee:")
    ]
    assert apogees
    for time, flight_name in apogees:
        flight = flights_by_name[flight_name]
        assert flight.solution[0][0] < time <= flight.t_final


def test_mission_timeline_includes_apogee_for_an_apogee_terminated_flight(
    example_plain_env,
):
    # A flight ended by an Event.at_apogee() ejection ends EXACTLY at its own
    # apogee, by design. apogee_time then
    # equals (or sits right at the boundary of) that flight's own end
    # time - a strict "start < apogee_time < end" check would wrongly
    # exclude this genuine apogee, the same way it correctly excludes a
    # flight that never reaches one at all.
    vehicle, _stage, _deployable = _single_stage_with_deployable_vehicle()

    mission = Mission(
        vehicle=vehicle,
        environment=example_plain_env,
        rail_length=1.0,
        inclination=90,
        heading=0,
        max_time=20,
    )

    carrier_flight = mission.flights_of("carrier")[0]
    assert carrier_flight.solution[-1][6] <= 0  # already at/past apogee by the end
    event_names = [name for _, name in mission.timeline]
    assert f"apogee:{carrier_flight.name}" in event_names


def _carrier_with_two_deployables(ejection_a, ejection_b):
    """The single carrier stage of _single_stage_with_deployable_vehicle,
    with two payloads aboard, each ejecting on its own Event.
    """
    stage = _carrier_stage()
    for name, ejection in (("payload_a", ejection_a), ("payload_b", ejection_b)):
        stage.rocket.add_deployable(
            Deployable(
                name,
                rocket=Rocket(
                    radius=0.02,
                    mass=0.5,
                    inertia=(0.001, 0.001, 0.0001),
                    power_off_drag=0.5,
                    power_on_drag=0.5,
                    center_of_mass_without_motor=0.0,
                ),
                ejection=ejection,
            ),
            1.0,
        )
    return MultiStageRocket(stages=[stage]), stage


def _mission(vehicle, environment, max_time=20):
    return Mission(
        vehicle=vehicle,
        environment=environment,
        rail_length=1.0,
        inclination=90,
        heading=0,
        max_time=max_time,
    )


def test_an_ejection_that_fires_first_beats_a_pending_separation(
    example_plain_env,
):
    # The payload rides the sustainer, but its ejection condition comes true
    # during the stack's climb, before the booster separates: it leaves the
    # full stack there, not after the separation.
    booster, sustainer = _two_stage_vehicle(booster_separation=0.5)
    vehicle = MultiStageRocket(stages=[booster, sustainer])
    sustainer.rocket.add_deployable(
        Deployable(
            "payload",
            rocket=Rocket(
                radius=0.02,
                mass=0.2,
                inertia=(0.001, 0.001, 0.0001),
                power_off_drag=0.5,
                power_on_drag=0.5,
                center_of_mass_without_motor=0.0,
            ),
            ejection=Event.at_altitude_agl(5.0),
        ),
        1.5,
    )

    mission = _mission(vehicle, example_plain_env)

    event_times = dict((name, t) for t, name in mission.timeline)
    assert event_times["ejection:payload"] < event_times["separation:booster"]
    stack_flight = mission.flights_of("payload")[0]
    assert stack_flight is mission.flights_of("booster")[0]
    assert stack_flight.t_final == pytest.approx(event_times["ejection:payload"])
    final_height = stack_flight.solution[-1][3] - example_plain_env.elevation
    assert final_height == pytest.approx(5.0, abs=1e-6)
    # The stack, the stack without the payload, then the booster alone.
    assert len(mission.flights_of("booster")) == 3


def test_two_deployables_eject_on_their_own_events_in_order(example_plain_env):
    vehicle, _ = _carrier_with_two_deployables(
        Event.at_altitude_agl(10.0), Event.at_apogee()
    )

    mission = _mission(vehicle, example_plain_env)

    event_times = dict((name, t) for t, name in mission.timeline)
    assert event_times["ejection:payload_a"] < event_times["ejection:payload_b"]
    carrier_flights = mission.flights_of("carrier")
    # carrier+payload_a+payload_b, carrier+payload_b, carrier alone.
    assert len(carrier_flights) == 3
    assert carrier_flights[1] is mission.flights_of("payload_b")[1]
    assert event_times["ejection:payload_b"] == pytest.approx(
        carrier_flights[1].apogee_time
    )


def test_deployables_whose_events_fire_together_eject_at_the_same_instant(
    example_plain_env,
):
    vehicle, _ = _carrier_with_two_deployables(Event.at_time(2.0), Event.at_time(2.0))

    mission = _mission(vehicle, example_plain_env)

    event_times = dict((name, t) for t, name in mission.timeline)
    assert event_times["ejection:payload_a"] == pytest.approx(2.0, abs=1e-9)
    assert event_times["ejection:payload_b"] == pytest.approx(2.0, abs=1e-9)
    # No zero-length flight of the carrier with payload_b alone aboard.
    assert len(mission.flights_of("carrier")) == 2
    assert len(mission.flights) == 4
    # Both payloads leave from the same state.
    payload_a_start = mission.flights_of("payload_a")[1].solution[0]
    payload_b_start = mission.flights_of("payload_b")[1].solution[0]
    assert payload_a_start[0] == payload_b_start[0]
    assert payload_a_start[3] == pytest.approx(payload_b_start[3])


def test_the_warning_names_every_event_that_never_fired(example_plain_env):
    vehicle, _ = _carrier_with_two_deployables(
        Event.at_altitude_agl(1.0e6), Event.at_altitude_agl(2.0e6)
    )

    with pytest.warns(UserWarning, match="payload_a.*payload_b.*never"):
        _mission(vehicle, example_plain_env)


def _two_stage_vehicle_igniting_on(ignition):
    booster, sustainer = _two_stage_vehicle(booster_separation=0.5)
    sustainer = Stage(name="sustainer", rocket=sustainer.rocket, ignition=ignition)
    return booster, sustainer


def test_stage_ignites_when_its_ignition_event_fires(example_plain_env):
    # The booster separates at 1.5 s; the sustainer coasts unlit until its
    # ignition Event fires at 2.5 s, then burns for its 1 s burn time.
    booster, sustainer = _two_stage_vehicle_igniting_on(Event.at_time(2.5))
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    mission = _mission(vehicle, example_plain_env)

    event_times = dict((name, t) for t, name in mission.timeline)
    assert event_times["separation:booster"] == pytest.approx(1.5)
    assert event_times["ignition:sustainer"] == pytest.approx(2.5, abs=1e-9)
    assert event_times["burnout:sustainer"] == pytest.approx(3.5, abs=1e-9)
    # The stack, the unlit coast, then the burning sustainer.
    stack, coast, burning = mission.flights_of("sustainer")
    assert coast.solution[0][0] == pytest.approx(1.5)
    assert coast.t_final == pytest.approx(2.5, abs=1e-9)
    assert burning.solution[0][0] == pytest.approx(2.5, abs=1e-9)
    assert stack is mission.flights_of("booster")[0]


@pytest.mark.parametrize(
    "make_ignition",
    [
        lambda callback: Event.at_time(1.0, callback),
        lambda callback: Event.at_altitude_agl(1.0, callback),
    ],
    ids=["at_time", "at_altitude"],
)
def test_an_ignition_already_due_at_the_separation_fires_there(
    example_plain_env, make_ignition
):
    # at_time(1.0) is past and the stack is above 1 m when the booster
    # separates at 1.5 s: the sustainer ignites at once, without a coast
    # and without a warning that its moment could not be found.
    calls = []

    def callback(context):
        calls.append(context.time)

    booster, sustainer = _two_stage_vehicle_igniting_on(make_ignition(callback))
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.filterwarnings("ignore", message=".*point-mass model")
        mission = _mission(vehicle, example_plain_env)

    event_times = dict((name, t) for t, name in mission.timeline)
    assert event_times["ignition:sustainer"] == event_times["separation:booster"]
    assert calls == [event_times["separation:booster"]]
    assert [flight.name for flight in mission.flights_of("sustainer")] == [
        "booster+sustainer",
        "sustainer",
    ]


@pytest.mark.parametrize("ignition_time", [2.5, 1.0], ids=["flown", "at_handoff"])
def test_an_ignition_callback_reads_the_flight_at_its_moment(
    example_plain_env, ignition_time
):
    # Whether the Flight fires the ignition (2.5 s) or it is already due
    # when the booster separates (1.0 s, fired at 1.5 s), its callback reads
    # the sensors, the derivatives, the phase and its own outputs.
    booster, sustainer = _two_stage_vehicle(booster_separation=0.5)
    sustainer.rocket.add_sensor(Barometer(sampling_rate=50, name="Barometer"), 0.5)
    readings = []

    def callback(context):
        context.outputs.ignition.lit = True
        readings.append(
            (
                context.sensors.barometer.pressure,
                context.state_dot.az,
                context.phase_name,
            )
        )

    ignition = Event(
        callback,
        trigger=lambda context: context.time >= ignition_time,
        exact_time_function=lambda context: context.time - ignition_time,
        outputs=("lit",),
        name="Ignition",
    )
    sustainer = Stage(name="sustainer", rocket=sustainer.rocket, ignition=ignition)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mission = _mission(MultiStageRocket([booster, sustainer]), example_plain_env)

    (pressure, vertical_acceleration, phase_name), *more = readings
    assert not more
    assert pressure > 0
    assert vertical_acceleration < 0
    assert phase_name
    event_times = dict((name, t) for t, name in mission.timeline)
    assert event_times["ignition:sustainer"] == pytest.approx(
        max(ignition_time, 1.5), abs=1e-9
    )


def test_an_event_flown_before_is_checked_afresh_at_a_handoff(example_plain_env):
    # A trigger that counts its checks in its memory: one the user already
    # flew in a Flight of their own starts over, as a Flight starts it over.
    def counted(context):
        context.memory["checks"] = context.memory.get("checks", 0) + (
            context.time >= 1.0
        )
        return context.memory["checks"] >= 3

    def ignition_time(flown_before):
        ignition = Event(
            lambda context: None,
            trigger=counted,
            exact_time_function=lambda context: context.time - 1.0,
            name="Ignition",
        )
        booster, sustainer = _two_stage_vehicle(booster_separation=0.5)
        if flown_before:
            Flight(
                rocket=sustainer.rocket,
                environment=example_plain_env,
                rail_length=1.0,
                inclination=90,
                heading=0,
                max_time=3,
                custom_events=[ignition],
            )
            assert ignition.memory["checks"] >= 3
        sustainer = Stage("sustainer", sustainer.rocket, ignition=ignition)
        mission = _mission(MultiStageRocket([booster, sustainer]), example_plain_env)
        return dict((name, t) for t, name in mission.timeline)["ignition:sustainer"]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert ignition_time(flown_before=True) == ignition_time(flown_before=False)


def test_an_unlit_stage_coasts_with_its_power_off_drag(example_plain_env):
    # The booster separates at 0.6 s, before it burns out at 1.0 s: the
    # sustainer coasting unlit has no motor burning, so its drag is its
    # power-off drag at once, not after the booster's burnout.
    booster, sustainer = _two_stage_vehicle_igniting_on(Event.at_time(2.0))
    booster.separation = Event.at_time(0.6)
    sustainer.rocket.power_on_drag = 2.0
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    mission = _mission(vehicle, example_plain_env)

    _, coast, _ = mission.flights_of("sustainer")
    assert coast.solution[0][0] == pytest.approx(0.6)
    air = (Vector([0, 0, -100]), 100, 0.3, 1.2, 1.8e-5, Vector([0, 0, 0]))
    before_burnout = _compute_drag_area(coast, 0.8, *air)
    after_burnout_ = _compute_drag_area(coast, 1.5, *air)
    assert before_burnout == pytest.approx(after_burnout_)
    # Events still read the burnout of the stage that fired last
    assert coast.rocket.motor.burn_out_time == pytest.approx(1.0)


def test_an_unlit_stage_coasts_at_its_full_mass_without_thrust(example_plain_env):
    booster, sustainer = _two_stage_vehicle_igniting_on(Event.at_time(2.5))
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    mission = _mission(vehicle, example_plain_env)

    _, coast, burning = mission.flights_of("sustainer")
    full_mass = sustainer.rocket.total_mass(0)
    assert coast.rocket.total_mass(1.6) == pytest.approx(full_mass)
    assert coast.rocket.total_mass(2.4) == pytest.approx(full_mass)
    assert coast.rocket.motor.thrust(2.0) == 0
    # No jump in mass at ignition.
    assert burning.rocket.total_mass(2.5) == pytest.approx(full_mass)
    assert burning.rocket.motor.thrust(3.0) > 0


def test_a_deployable_can_eject_while_its_stage_coasts_unlit(example_plain_env):
    booster, sustainer = _two_stage_vehicle_igniting_on(Event.at_time(2.5))
    vehicle = MultiStageRocket(stages=[booster, sustainer])
    sustainer.rocket.add_deployable(
        Deployable(
            "payload",
            rocket=Rocket(
                radius=0.02,
                mass=0.2,
                inertia=(0.001, 0.001, 0.0001),
                power_off_drag=0.5,
                power_on_drag=0.5,
                center_of_mass_without_motor=0.0,
            ),
            ejection=Event.at_time(2.0),
        ),
        1.5,
    )

    mission = _mission(vehicle, example_plain_env)

    event_times = dict((name, t) for t, name in mission.timeline)
    assert event_times["ejection:payload"] == pytest.approx(2.0, abs=1e-9)
    assert event_times["ignition:sustainer"] == pytest.approx(2.5, abs=1e-9)
    # The stack, the coast with the payload, the coast without, burning.
    assert len(mission.flights_of("sustainer")) == 4
    coast_alone = mission.flights_of("sustainer")[2]
    payload = mission.vehicle.deployables[0]
    assert coast_alone.rocket.total_mass(2.2) == pytest.approx(
        sustainer.rocket.total_mass(0) - payload.rocket.total_mass(0)
    )


def test_a_stage_never_ignited_coasts_to_the_ground_with_a_warning(
    example_plain_env,
):
    booster, sustainer = _two_stage_vehicle_igniting_on(Event.at_time(1.0e4))
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    with pytest.warns(UserWarning, match="sustainer.*ignition.*never fired"):
        mission = _mission(vehicle, example_plain_env, max_time=200)

    names = [name for _, name in mission.timeline]
    assert "ignition:sustainer" not in names
    assert "burnout:sustainer" not in names
    assert "impact:sustainer" in names


def test_the_first_stage_cannot_ignite_on_an_event():
    booster, sustainer = _two_stage_vehicle()
    booster = Stage(
        name="booster",
        rocket=booster.rocket,
        separation=booster.separation,
        ignition=Event.at_time(1.0),
    )

    with pytest.raises(ValueError, match="booster.*liftoff"):
        MultiStageRocket(stages=[booster, sustainer])


def test_the_first_stage_cannot_take_an_ignition_delay():
    booster, sustainer = _two_stage_vehicle()
    booster = Stage(
        name="booster",
        rocket=booster.rocket,
        separation=booster.separation,
        ignition_delay=1.0,
    )

    with pytest.raises(ValueError, match="booster.*liftoff.*ignition_delay"):
        MultiStageRocket(stages=[booster, sustainer])


def test_a_deployable_that_is_never_released_rides_to_the_ground(
    example_plain_env,
):
    # A deployable with no ejection stays aboard as carried mass; a point
    # mass is enough to describe it.
    carrier = _point_mass_motor_stage("carrier", 0.1, 10.0, thrust=400)
    ballast = PointMassRocket(
        radius=0.02,
        mass=1.5,
        center_of_mass_without_motor=0.0,
        power_off_drag=0.5,
        power_on_drag=0.5,
    )
    carrier.rocket.add_deployable(Deployable("ballast", ballast), 1.0)
    vehicle = MultiStageRocket(stages=[carrier])

    mission = _mission(vehicle, example_plain_env)

    assert mission.flights_of("ballast") == mission.flights_of("carrier")
    assert any(name == "impact:carrier" for _, name in mission.timeline)


def test_stage_ignition_must_be_an_event():
    booster, _ = _two_stage_vehicle()
    with pytest.raises(TypeError, match="ignition"):
        Stage(name="sustainer", rocket=booster.rocket, ignition=2.0)


def test_stage_ignition_event_and_ignition_delay_are_exclusive():
    booster, _ = _two_stage_vehicle()
    with pytest.raises(ValueError, match="ignition_delay"):
        Stage(
            name="sustainer",
            rocket=booster.rocket,
            ignition=Event.at_time(2.0),
            ignition_delay=1.0,
        )


def _small_payload_rocket():
    return Rocket(
        radius=0.02,
        mass=0.2,
        inertia=(0.001, 0.001, 0.0001),
        power_off_drag=0.5,
        power_on_drag=0.5,
        center_of_mass_without_motor=0.0,
    )


def test_a_deployable_riding_the_middle_stage_departs_with_it(example_plain_env):
    booster, sustainer, kick = _three_stage_vehicle()
    vehicle = MultiStageRocket(stages=[booster, sustainer, kick])
    sustainer.rocket.add_deployable(
        Deployable(
            "payload", rocket=_small_payload_rocket(), ejection=Event.at_apogee()
        ),
        1.5,
    )

    mission = _mission(vehicle, example_plain_env)

    flown_with = [flight.name for flight in mission.flights_of("payload")]
    assert flown_with[:3] == [
        "booster+sustainer+kick+payload",
        "sustainer+kick+payload",
        "sustainer+payload",
    ]


def test_a_deployable_is_carried_by_the_stage_whose_rocket_holds_it():
    booster, sustainer = _two_stage_vehicle()
    deployable = Deployable("payload", _small_payload_rocket())
    booster.rocket.add_deployable(deployable, 0.5)

    vehicle = MultiStageRocket(stages=[booster, sustainer])

    assert vehicle.deployables == [deployable]
    assert vehicle._axial_positions["payload"] == pytest.approx(0.5)


def test_one_deployable_aboard_two_stages_is_refused():
    booster, sustainer = _two_stage_vehicle()
    deployable = Deployable("payload", _small_payload_rocket())
    booster.rocket.add_deployable(deployable, 0.5)
    sustainer.rocket.add_deployable(deployable, 0.5)

    with pytest.raises(ValueError, match="payload"):
        MultiStageRocket(stages=[booster, sustainer])


def test_an_apogee_ejection_already_due_at_handoff_runs_its_callback(
    example_plain_env,
):
    # The booster's big separation kick leaves it descending at once, so the
    # payload it carries ejects at its apogee, at the separation itself.
    calls = []
    booster, sustainer = _two_stage_vehicle(
        booster_separation=0.5, booster_separation_delta_v=1000.0
    )
    vehicle = MultiStageRocket(stages=[booster, sustainer])
    booster.rocket.add_deployable(
        Deployable(
            "payload",
            rocket=_small_payload_rocket(),
            ejection=Event.at_apogee(
                callback=lambda context: calls.append(context.time)
            ),
        ),
        0.5,
    )

    mission = _mission(vehicle, example_plain_env)

    event_times = dict((name, t) for t, name in mission.timeline)
    assert calls == [pytest.approx(event_times["ejection:payload"])]
    assert event_times["ejection:payload"] == event_times["separation:booster"]


def test_shifting_a_motor_ignition_logs_no_motor_overwrite_warning(
    example_plain_env, caplog
):
    booster, sustainer = _two_stage_vehicle()
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    _mission(vehicle, example_plain_env)

    assert "Overwriting previous motor" not in caplog.text


def test_a_stage_separating_mid_burn_splits_momentum_with_its_unburnt_propellant(
    example_plain_env,
):
    delta_v = 10.0
    booster, sustainer = _two_stage_vehicle(booster_separation_delta_v=delta_v)
    booster.separation = Event.at_time(0.6)  # the booster burns until 1.0 s
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    mission = _mission(vehicle, example_plain_env)

    booster_mass = booster.rocket.total_mass(0.6)
    assert booster_mass > booster.rocket.dry_mass
    sustainer_mass = sustainer.rocket.total_mass(0)
    total_mass = booster_mass + sustainer_mass
    ending_vz = mission.flights_of("booster")[0].solution[-1][6]
    assert mission.flights_of("booster")[-1].solution[0][6] == pytest.approx(
        ending_vz - (sustainer_mass / total_mass) * delta_v
    )
    assert mission.flights_of("sustainer")[-1].solution[0][6] == pytest.approx(
        ending_vz + (booster_mass / total_mass) * delta_v
    )


def test_after_burnout_during_an_unlit_coast_counts_from_the_last_burnout(
    example_plain_env,
):
    # The booster burns for 1.5 s and separates 0.2 s later; the sustainer
    # coasts unlit until 3.0 s. Its payload ejects 0.9 s after the last
    # burnout, the booster's: at 2.4 s, during the coast.
    booster, sustainer = _two_stage_vehicle_igniting_on(Event.at_time(3.0))
    booster.rocket.add_motor(
        PointMassMotor(
            thrust_source=400,
            dry_mass=1.0,
            propellant_initial_mass=2.0,
            burn_time=1.5,
        ),
        position=0.0,
    )
    booster.separation = Event.after_burnout(0.2)
    vehicle = MultiStageRocket(stages=[booster, sustainer])
    sustainer.rocket.add_deployable(
        Deployable(
            "payload", rocket=_small_payload_rocket(), ejection=Event.after_burnout(0.9)
        ),
        1.5,
    )

    mission = _mission(vehicle, example_plain_env)

    event_times = dict((name, t) for t, name in mission.timeline)
    assert event_times["separation:booster"] == pytest.approx(1.7, abs=1e-9)
    assert event_times["ejection:payload"] == pytest.approx(2.4, abs=1e-9)


def test_ignition_after_burnout_counts_from_the_burnout_of_the_stage_below(
    example_plain_env,
):
    # The booster burns out at 1.0 s and separates at 1.5 s.
    booster, sustainer = _two_stage_vehicle_igniting_on(Event.after_burnout(0.8))
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    mission = _mission(vehicle, example_plain_env)

    event_times = dict((name, t) for t, name in mission.timeline)
    assert event_times["ignition:sustainer"] == pytest.approx(1.8, abs=1e-9)
    assert event_times["burnout:sustainer"] == pytest.approx(2.8, abs=1e-9)


def test_each_staging_callback_runs_once_at_its_own_moment():
    # Both ejections come true in the same solver step, the one listed first
    # later than the other. The flight ends at the earlier one, so the later
    # one must not run its callback there as well as in the next flight.
    calls = []

    def recorded(name, time):
        return Event.at_time(time, callback=lambda c: calls.append((name, c.time)))

    vehicle, _ = _carrier_with_two_deployables(
        recorded("payload_a", 2.0), recorded("payload_b", 1.9)
    )

    Mission(
        vehicle=vehicle,
        environment=Environment(),
        rail_length=1.0,
        inclination=90,
        heading=0,
        max_time=60,
    )

    assert calls == [
        ("payload_b", pytest.approx(1.9, abs=1e-9)),
        ("payload_a", pytest.approx(2.0, abs=1e-9)),
    ]


@pytest.mark.parametrize("delay", [0.5, 0.9, 1.0, 1.1, 1.5, 1.9])
def test_a_separation_due_near_apogee_fires_at_its_moment(example_plain_env, delay):
    # The booster burns out at 1.0 s and the stack peaks at about 2.2 s, so
    # delays 0.9 to 1.1 fall inside the solver step that crosses apogee.
    # Those used to fire at that step's end, about 2.59 s.
    booster, sustainer = _two_stage_vehicle(booster_separation=delay)
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    mission = Mission(
        vehicle, example_plain_env, rail_length=1, inclination=85, heading=0
    )

    event_times = dict((name, t) for t, name in mission.timeline)
    assert event_times["separation:booster"] == pytest.approx(1.0 + delay, abs=1e-6)


def test_max_time_before_the_first_staging_event_ends_the_mission(example_plain_env):
    # The booster would separate at 1.5 s, after the mission's 1.2 s: the
    # mission ends there, the vehicle still whole, without an error.
    booster, sustainer = _two_stage_vehicle(booster_separation=0.5)
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    mission = Mission(
        vehicle, example_plain_env, rail_length=1, inclination=85, max_time=1.2
    )

    names = [name for _, name in mission.timeline]
    assert "separation:booster" not in names
    assert mission.timeline[-2:] == [
        (pytest.approx(1.2), "end:booster"),
        (pytest.approx(1.2), "end:sustainer"),
    ]


def test_a_body_still_flying_at_max_time_ends_there_without_an_impact(
    example_plain_env,
):
    # The booster lands at about 3.8 s; the sustainer is still 70 m up at 6 s.
    booster, sustainer = _two_stage_vehicle(booster_separation=0.5)
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    mission = Mission(
        vehicle, example_plain_env, rail_length=1, inclination=85, max_time=6
    )

    names = [name for _, name in mission.timeline]
    assert "impact:booster" in names
    assert "impact:sustainer" not in names
    assert "end:booster" not in names
    assert mission.timeline[-1] == (pytest.approx(6.0), "end:sustainer")


def _flight_stopping_early(name):
    """A stand-in for the Flight class Mission builds its Flights with. The
    Flight called ``name`` is cut 0.5 s after it starts, as a Flight whose
    solver fails is. The others run as they are."""

    def build_flight(**kwargs):
        if kwargs["name"] == name:
            kwargs["max_time"] = kwargs["initial_solution"]["t"] + 0.5
        return Flight(**kwargs)

    return build_flight


def test_a_body_whose_flight_stops_early_still_gets_an_end(
    example_plain_env, monkeypatch
):
    # A Flight whose solver fails ends early with a warning, not an error.
    # A departing booster with nothing left to fire must still end in the
    # timeline, and the user must be told it neither landed nor reached
    # max_time. Here the booster's lone Flight is cut 0.5 s after it
    # starts, as such a stop.
    booster, sustainer = _two_stage_vehicle(booster_separation=0.5)
    vehicle = MultiStageRocket(stages=[booster, sustainer])
    monkeypatch.setattr(
        "rocketpy.simulation.mission.Flight", _flight_stopping_early("booster")
    )
    with pytest.warns(UserWarning, match="'booster'.*stopped at t="):
        mission = Mission(
            vehicle, example_plain_env, rail_length=1, inclination=85, max_time=6
        )

    stopped = mission.flights_of("booster")[-1].t_final
    booster_ends = [
        (time, name)
        for time, name in mission.timeline
        if name in ("impact:booster", "end:booster")
    ]
    assert booster_ends == [(pytest.approx(stopped), "end:booster")]
    assert stopped < 6


@pytest.mark.parametrize("max_time", [4.7, 5.0, 5.3])
def test_an_ejection_a_rounding_error_before_max_time_is_not_an_early_stop(
    example_plain_env, max_time
):
    # Flight treats times that agree to 7 decimals as one, so a payload
    # ejected 4e-8 s before max_time leaves both Flights at max_time. They
    # reached it: each body ends once, and no warning says they stopped.
    vehicle, _, _ = _single_stage_with_deployable_vehicle(
        ejection=Event.at_time(max_time - 4e-8)
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mission = Mission(
            vehicle,
            example_plain_env,
            rail_length=1,
            inclination=85,
            max_time=max_time,
        )

    assert not [w for w in caught if "stopped at t=" in str(w.message)]
    for body in ("carrier", "payload"):
        ends = [
            name
            for _, name in mission.timeline
            if name in (f"impact:{body}", f"end:{body}")
        ]
        assert ends == [f"end:{body}"]


def test_a_payload_whose_flight_stops_early_still_gets_an_end(
    example_plain_env, monkeypatch
):
    # The same early stop on an ejected payload's Flight, which Mission
    # runs apart from the stages' terminal flights: the payload must still
    # end where its Flight stopped, with the warning.
    vehicle, _, _ = _single_stage_with_deployable_vehicle()
    monkeypatch.setattr(
        "rocketpy.simulation.mission.Flight", _flight_stopping_early("payload")
    )
    with pytest.warns(UserWarning, match="'payload'.*stopped at t="):
        mission = Mission(
            vehicle, example_plain_env, rail_length=1, inclination=85, max_time=60
        )

    stopped = mission.flights_of("payload")[-1].t_final
    payload_ends = [
        (time, name)
        for time, name in mission.timeline
        if name in ("impact:payload", "end:payload")
    ]
    assert payload_ends == [(pytest.approx(stopped), "end:payload")]
    assert stopped < 60


def test_a_separation_while_on_the_rail_raises(example_plain_env):
    booster, sustainer = _two_stage_vehicle()
    booster = Stage(
        name="booster", rocket=booster.rocket, separation=Event.at_time(0.05)
    )
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    with pytest.raises(ValueError, match="rail"):
        Mission(vehicle, example_plain_env, rail_length=5, inclination=85)


def test_a_time_shifted_motor_does_not_warn_about_reference_pressure(
    example_plain_env,
):
    booster, sustainer = _two_stage_vehicle(booster_separation=0.5)
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Reference pressure")
        _mission(vehicle, example_plain_env)


@pytest.mark.parametrize(
    "event_kwargs",
    [
        {"sampling_rate": 10},
        {"enabled": False, "enable_on": lambda context: context.state.vz < -0.5},
    ],
    ids=["sampled", "enabled_later"],
)
def test_an_apogee_event_checked_only_at_times_still_fires(
    example_plain_env, event_kwargs
):
    # An apogee Event that is sampled, or not enabled from the start, may not
    # be checked on the apogee row. The Flight must not stop there, or the
    # event never fires: it fires at a later check, past the apogee, like any
    # Event without an exact_time_function.
    booster, sustainer = _two_stage_vehicle()
    booster = Stage(
        name="booster",
        rocket=booster.rocket,
        separation=Event(lambda context: None, trigger="apogee", **event_kwargs),
    )
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    mission = Mission(vehicle, example_plain_env, rail_length=1, max_time=60)

    stack_flight = mission.flights_of("booster")[0]
    (separation_time,) = [
        t for t, name in mission.timeline if name == "separation:booster"
    ]
    assert separation_time >= stack_flight.apogee_time
    assert "sustainer" in {flight.name for flight in mission.flights}


def test_mission_starts_in_flight_from_an_initial_solution(example_plain_env):
    booster, sustainer = _two_stage_vehicle()
    vehicle = MultiStageRocket(stages=[booster, sustainer])
    # 2000 m above sea level, pointing and moving straight up at 50 m/s
    start = [0.0, 0.0, 0.0, 2000.0, 0.0, 0.0, 50.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # Flight's 3DOF notice
        mission = Mission(
            vehicle, example_plain_env, rail_length=1, initial_solution=start
        )

    assert mission.initial_solution is start
    assert list(mission.flights[0].solution[0]) == pytest.approx(start)
    # It never was on the rail, and the first stage still ignites at t=0
    names = [name for _, name in mission.timeline]
    assert "liftoff" not in names
    assert "rail_departure" not in names
    assert mission.timeline[0] == (0.0, "ignition:booster")
    assert (pytest.approx(1.5), "separation:booster") in mission.timeline
    assert {"impact:booster", "impact:sustainer"} <= set(names)


def test_mission_started_on_the_rail_lifts_off_at_its_start_time(example_plain_env):
    options = {"environment": example_plain_env, "rail_length": 1, "max_time": 5}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # Flight's 3DOF notice
        from_rest = Mission(MultiStageRocket(list(_two_stage_vehicle())), **options)
        # The same start on the rail, a quarter of a second into the burn
        start = [0.25, *from_rest.flights[0].solution[0][1:]]
        mission = Mission(
            MultiStageRocket(list(_two_stage_vehicle())),
            initial_solution=start,
            **options,
        )

    assert mission.timeline[0] == (0.25, "liftoff")
    (rail_departure,) = [t for t, name in mission.timeline if name == "rail_departure"]
    assert rail_departure > 0.25
    # The first stage ignited before the mission started
    assert "ignition:booster" not in [name for _, name in mission.timeline]
    assert (pytest.approx(1.0), "burnout:booster") in mission.timeline


def test_mission_goes_on_from_where_a_flight_ended(example_plain_env):
    options = {
        "environment": example_plain_env,
        "rail_length": 1,
        "inclination": 85,
        "max_time": 20,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # Flight's 3DOF notice
        whole = Mission(MultiStageRocket(list(_two_stage_vehicle())), **options)
        vehicle = MultiStageRocket(list(_two_stage_vehicle()))
        ascent = Flight(
            vehicle.configuration("booster", "sustainer"),
            **{**options, "max_time": 0.7},
        )
        mission = Mission(vehicle, initial_solution=ascent, **options)

    assert mission.flights[0].solution[0][0] == pytest.approx(0.7)
    names = [name for _, name in mission.timeline]
    assert "liftoff" not in names
    assert "rail_departure" not in names
    assert [flight.name for flight in mission.flights] == [
        flight.name for flight in whole.flights
    ]
    for continued, reference in zip(mission.flights, whole.flights):
        np.testing.assert_allclose(
            continued.solution[-1], reference.solution[-1], rtol=1e-3, atol=1e-3
        )


def test_mission_passes_its_solver_settings_to_every_flight(example_plain_env):
    booster, sustainer = _two_stage_vehicle()
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # Flight's 3DOF notice
        mission = Mission(
            vehicle,
            example_plain_env,
            rail_length=1,
            max_time=5,
            max_time_step=0.05,
            min_time_step=1e-6,
            equations_of_motion="solid_propulsion",
            simulation_mode="3DOF",
        )

    assert len(mission.flights) == 3
    for flight in mission.flights:
        assert flight.max_time_step == 0.05
        assert flight.min_time_step == 1e-6
        assert flight.equations_of_motion == "solid_propulsion"
        assert flight.simulation_mode == "3DOF"
        times = [row[0] for row in flight.solution]
        assert np.diff(times).max() <= 0.05 + 1e-9


def test_every_event_firing_at_max_time_is_recorded(example_plain_env):
    # The booster separates and the payload is released at the same instant,
    # which is also max_time: nothing flies on, but both happened.
    booster, sustainer = _two_stage_vehicle()
    booster = Stage(
        name="booster", rocket=booster.rocket, separation=Event.at_time(2.0)
    )
    vehicle = MultiStageRocket(stages=[booster, sustainer])
    payload_rocket = Rocket(
        radius=0.03,
        mass=0.5,
        inertia=(0.01, 0.01, 0.001),
        power_off_drag=0.5,
        power_on_drag=0.5,
        center_of_mass_without_motor=0.0,
    )
    sustainer.rocket.add_deployable(
        Deployable("payload", rocket=payload_rocket, ejection=Event.at_time(2.0)), 2.0
    )

    mission = Mission(
        vehicle, example_plain_env, rail_length=1, inclination=85, max_time=2.0
    )

    names = [name for _, name in mission.timeline]
    assert "separation:booster" in names
    assert "ejection:payload" in names


@pytest.mark.parametrize("reference_pressure", [None, 101325.0])
def test_a_time_shifted_motor_keeps_its_vacuum_thrust(reference_pressure):
    motor = GenericMotor(
        thrust_source=500,
        burn_time=2.0,
        chamber_radius=0.03,
        chamber_height=0.3,
        chamber_position=0.15,
        propellant_initial_mass=1.0,
        nozzle_radius=0.02,
        dry_mass=0.5,
        center_of_dry_mass_position=0.15,
        dry_inertia=(0.01, 0.01, 0.001),
        reference_pressure=reference_pressure,
    )
    rocket = Rocket(
        radius=0.05,
        mass=3.0,
        inertia=(0.3, 0.3, 0.005),
        power_off_drag=0.5,
        power_on_drag=0.5,
        center_of_mass_without_motor=0.0,
    )
    rocket.add_motor(motor, position=0.0)
    stage = Stage(name="sustainer", rocket=rocket)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        (shifted,) = shift_motor_ignition((stage,), 10.0)
        shifted_vacuum = shifted._motor.vacuum_thrust(11.0)
        original_vacuum = motor.vacuum_thrust(1.0)

    assert shifted_vacuum == pytest.approx(original_vacuum)
    # The stage's own rocket and motor are left as they were
    assert shifted.rocket is rocket and rocket.motor is motor


def test_each_configuration_flies_with_the_aerodynamics_set_for_it(example_plain_env):
    # The stack, the falling booster and the sustainer alone each fly with
    # the drag set for them; the sustainer keeps its own parachute.
    booster, sustainer = _two_stage_vehicle(booster_separation=0.5)
    sustainer.rocket.add_parachute("main", cd_s=1.0, trigger="apogee")
    vehicle = MultiStageRocket(stages=[booster, sustainer])
    vehicle.set_aerodynamics(
        "booster", "sustainer", power_off_drag=0.7, power_on_drag=0.7
    )
    vehicle.set_aerodynamics("booster", power_off_drag=2.0, power_on_drag=2.0)
    vehicle.set_aerodynamics("sustainer", power_off_drag=1.5, power_on_drag=1.5)

    mission = _mission(vehicle, example_plain_env)

    stack, falling_booster = mission.flights_of("booster")
    sustainer_flight = mission.flights_of("sustainer")[-1]
    assert stack.rocket.power_off_drag(0.3) == pytest.approx(0.7)
    assert falling_booster.rocket.power_off_drag(0.3) == pytest.approx(2.0)
    assert sustainer_flight.rocket.power_off_drag(0.3) == pytest.approx(1.5)
    assert [p.name for p in sustainer_flight.rocket.parachutes] == ["main"]


def test_a_late_igniting_stage_burns_with_the_aerodynamics_set_for_it(
    example_plain_env,
):
    # The sustainer coasts until 2.5 s, then burns, alone, with the drag set
    # for it and its motor moved to ignite at 2.5 s.
    booster, sustainer = _two_stage_vehicle_igniting_on(Event.at_time(2.5))
    vehicle = MultiStageRocket(stages=[booster, sustainer])
    vehicle.set_aerodynamics("sustainer", power_off_drag=1.5, power_on_drag=1.5)

    mission = _mission(vehicle, example_plain_env)

    _, coast, burning = mission.flights_of("sustainer")
    assert coast.rocket.power_off_drag(0.3) == pytest.approx(1.5)
    assert burning.rocket.power_off_drag(0.3) == pytest.approx(1.5)
    assert burning.rocket.motor.burn_start_time == pytest.approx(2.5)
    assert sustainer.rocket.motor.burn_start_time == pytest.approx(0.0)


def test_a_separation_during_tip_off_raises(calisto_robust, example_plain_env):
    calisto = calisto_robust
    # The upper rail button has left the rail, but the lower one has not:
    # the stack is still pivoting on the rail, which Mission cannot split.
    upper_rocket = Rocket(
        radius=0.0635,
        mass=1.0,
        inertia=(0.1, 0.1, 0.001),
        power_off_drag=0.3,
        power_on_drag=0.3,
        center_of_mass_without_motor=1.5,
        coordinate_system_orientation=calisto.coordinate_system_orientation,
    )
    upper = Stage("upper", upper_rocket)
    probe = Flight(calisto, example_plain_env, rail_length=5.2, max_time=2)
    assert probe.tip_off_end_time > probe.out_of_rail_time
    during_tip_off = (probe.out_of_rail_time + probe.tip_off_end_time) / 2

    booster = Stage("booster", calisto, separation=Event.at_time(during_tip_off))
    vehicle = MultiStageRocket(stages=[booster, upper])

    with pytest.raises(ValueError, match="rail"):
        Mission(vehicle, example_plain_env, rail_length=5.2, max_time=20)


@pytest.mark.parametrize("residual_vz", [3e-7, 4.2e-4])
def test_an_apogee_handed_on_at_an_ejection_is_listed_once(
    example_plain_env, monkeypatch, capsys, residual_vz
):
    # At an ejection at apogee, the root-found apogee row's vz is zero only to
    # within a residual of either sign. With a residual above zero, the
    # carrier's own Flight finds the same apogee again a moment later. 4.2e-4
    # m/s is the residual seen on a three-stage vehicle at t = 38 s, where it
    # moved that apogee about 4e-5 s after the ejection.
    def handoff_still_climbing(*args, **kwargs):
        state = handoff_state(*args, **kwargs)
        state[6] = abs(state[6]) + residual_vz
        return state

    monkeypatch.setattr(
        "rocketpy.simulation.mission.handoff_state", handoff_still_climbing
    )
    vehicle, _, _ = _single_stage_with_deployable_vehicle()

    mission = _mission(vehicle, example_plain_env)

    apogees = [name for _, name in mission.timeline if name.startswith("apogee:")]
    assert apogees == ["apogee:carrier+payload"]
    mission.prints.flights()
    lines = capsys.readouterr().out.splitlines()
    assert next(line for line in lines if line.startswith("carrier:")).endswith(
        "no apogee"
    )


def test_an_apogee_after_an_ejection_push_at_apogee_is_listed(example_plain_env):
    # A 0.5 m/s push sends the payload about 9 mm higher than the apogee it
    # was ejected at: that later apogee is its own.
    vehicle, _, _ = _single_stage_with_deployable_vehicle(deployable_delta_v=0.5)

    mission = _mission(vehicle, example_plain_env)

    apogees = [name for _, name in mission.timeline if name.startswith("apogee:")]
    assert apogees == ["apogee:carrier+payload", "apogee:payload"]


def _generic_motor():
    return GenericMotor(
        thrust_source=300,
        burn_time=1.0,
        chamber_radius=0.03,
        chamber_height=0.3,
        chamber_position=0.15,
        propellant_initial_mass=0.5,
        nozzle_radius=0.02,
        dry_mass=0.3,
        center_of_dry_mass_position=0.15,
        dry_inertia=(0.01, 0.01, 0.001),
    )


def _point_mass_rocket(mass, motor=True):
    rocket = PointMassRocket(
        radius=0.05,
        mass=mass,
        center_of_mass_without_motor=0.0,
        power_off_drag=0.5,
        power_on_drag=0.5,
        weathercock_coeff=0.5,
    )
    if motor:
        rocket.add_motor(_generic_motor(), position=0.0)
    return rocket


def test_a_motor_shifted_before_any_of_its_values_is_read_is_the_same_motor():
    # A GenericMotor works out its center of mass and inertias when first read.
    # On a copy with only some of them shifted, that would mix shifted and
    # unshifted values.
    shifted = motor_igniting_at(_generic_motor(), 5.0)
    motor = _generic_motor()

    for name in ("center_of_mass", "I_11", "propellant_I_11", "total_mass"):
        assert getattr(shifted, name)(5.5) == pytest.approx(getattr(motor, name)(0.5))


def test_a_shifted_motor_reports_its_times_shifted():
    # Flight stops the solver at the motor's maximum thrust and burn times
    motor = GenericMotor(
        thrust_source=[[0, 0], [0.2, 500], [1.0, 100]],
        burn_time=1.0,
        chamber_radius=0.03,
        chamber_height=0.3,
        chamber_position=0.15,
        propellant_initial_mass=0.5,
        nozzle_radius=0.02,
        dry_mass=0.3,
        center_of_dry_mass_position=0.15,
        dry_inertia=(0.01, 0.01, 0.001),
    )

    shifted = motor_igniting_at(motor, 5.0)

    assert shifted.max_thrust_time == pytest.approx(motor.max_thrust_time + 5.0)
    assert shifted.max_thrust == motor.max_thrust
    assert shifted.burn_time == pytest.approx((5.0, 6.0))
    assert (shifted.burn_start_time, shifted.burn_out_time) == pytest.approx((5.0, 6.0))
    assert motor.max_thrust_time == pytest.approx(0.2)


@pytest.mark.parametrize(
    "motor_name", ["cesaroni_m1670", "generic_motor", "liquid_motor", "hybrid_motor"]
)
def test_a_shifted_motor_reports_its_mass_flow_rate_shifted(request, motor_name):
    # all_info() plots the mass flow rate, so it may have been read before
    # the shift; the copy must not keep that curve on the motor's own time
    motor = request.getfixturevalue(motor_name)
    times = np.linspace(motor.burn_start_time, motor.burn_out_time, 7)
    expected = [motor.mass_flow_rate(t) for t in times]

    shifted = motor_igniting_at(motor, 5.0)

    np.testing.assert_allclose(
        [shifted.mass_flow_rate(t + 5.0) for t in times], expected, atol=1e-9
    )
    np.testing.assert_allclose(
        [motor.mass_flow_rate(t) for t in times], expected, atol=1e-9
    )


def test_point_mass_rockets_fly_as_point_masses_in_every_configuration(
    example_plain_env,
):
    carrier = Stage("carrier", _point_mass_rocket(3.0))
    kick = Deployable("kick", _point_mass_rocket(0.5), ejection=Event.at_time(2.0))
    carrier.rocket.add_deployable(kick, 0.5)
    vehicle = MultiStageRocket([carrier])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # Flight's 3DOF notice
        mission = Mission(vehicle, example_plain_env, rail_length=2, max_time=40)

    for flight in mission.flights:
        assert isinstance(flight.rocket, PointMassRocket), flight.name
        assert flight.rocket.weathercock_coeff == 0.5
    names = [name for _, name in mission.timeline]
    assert {"ignition:kick", "burnout:kick", "impact:carrier", "impact:kick"} <= set(
        names
    )


@pytest.mark.parametrize("ignition_delay", [0.0, 0.5])
def test_point_mass_stages_fly_as_point_masses_stacked_and_apart(
    example_plain_env, ignition_delay
):
    booster = Stage(
        "booster", _point_mass_rocket(3.0), separation=Event.after_burnout(0.2)
    )
    upper = Stage(
        "upper", _point_mass_rocket(1.0), position=0.6, ignition_delay=ignition_delay
    )
    vehicle = MultiStageRocket([booster, upper])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # Flight's 3DOF notice
        mission = Mission(vehicle, example_plain_env, rail_length=2, max_time=60)

    assert all(isinstance(flight.rocket, PointMassRocket) for flight in mission.flights)
    times = {name: time for time, name in mission.timeline}
    assert times["ignition:upper"] == pytest.approx(1.2 + ignition_delay)
    assert {"impact:booster", "impact:upper"} <= set(times)


def test_a_stage_without_a_motor_ignited_by_an_event_has_no_ignition(
    example_plain_env,
):
    upper_rocket = Rocket(
        radius=0.08,
        mass=2.0,
        inertia=(0.2, 0.2, 0.01),
        power_off_drag=0.5,
        power_on_drag=0.5,
        center_of_mass_without_motor=0.0,
    )
    booster = _point_mass_motor_stage(
        "booster", 0.1, 5.0, thrust=600, separation=Event.after_burnout(0.5)
    )
    upper = Stage("upper", upper_rocket, position=1.0, ignition=Event.at_time(3.0))
    vehicle = MultiStageRocket([booster, upper])

    mission = _mission(vehicle, example_plain_env)

    names = [name for _, name in mission.timeline]
    assert "separation:booster" in names
    assert "ignition:upper" not in names


def test_a_first_stage_without_a_motor_has_no_ignition(example_plain_env):
    rocket = Rocket(
        radius=0.1,
        mass=10.0,
        inertia=(1.0, 1.0, 0.01),
        power_off_drag=0.5,
        power_on_drag=0.6,
        center_of_mass_without_motor=0.0,
    )

    mission = Mission(rocket, example_plain_env, rail_length=5.2, max_time=5)

    assert not any(name.startswith("ignition:") for _, name in mission.timeline)


def test_summary_takes_each_value_over_the_flights_of_a_stage(example_plain_env):
    booster, sustainer = _two_stage_vehicle(booster_separation=0.5)
    mission = _mission(MultiStageRocket(stages=[booster, sustainer]), example_plain_env)
    stack, booster_alone = mission.flights_of("booster")

    summary = mission.summary

    assert list(summary) == ["booster", "sustainer"]
    of_booster = summary["booster"]
    # The stack separates while climbing, so the booster peaks alone
    assert of_booster["apogee_agl"] == pytest.approx(booster_alone.apogee)
    assert of_booster["apogee_time"] == pytest.approx(booster_alone.apogee_time)
    # Its largest acceleration is the stack's burn and its largest speed is
    # its own fall
    assert of_booster["max_acceleration"] == pytest.approx(stack.max_acceleration)
    assert of_booster["max_speed"] == pytest.approx(booster_alone.max_speed)
    assert of_booster["t_final"] == pytest.approx(booster_alone.t_final)
    assert of_booster["y_impact"] == pytest.approx(booster_alone.y_impact)
    assert of_booster["impact_velocity"] == pytest.approx(booster_alone.impact_velocity)
    event_times = {name: time for time, name in mission.timeline}
    assert of_booster["burn_out_time"] == event_times["burnout:booster"]
    assert of_booster["separation_time"] == event_times["separation:booster"]
    assert summary["sustainer"]["ignition_time"] == event_times["ignition:sustainer"]
    # The top stage never separates
    assert np.isnan(summary["sustainer"]["separation_time"])


def test_summary_of_what_is_still_flying_has_no_landing(example_plain_env):
    vehicle, _, _ = _single_stage_with_deployable_vehicle()
    mission = _mission(vehicle, example_plain_env, max_time=4)

    summary = mission.summary

    assert list(summary) == ["carrier", "payload"]
    for values in summary.values():
        assert values["t_final"] == pytest.approx(4.0)
        assert np.isnan(
            [values["x_impact"], values["y_impact"], values["impact_velocity"]]
        ).all()
    # A payload is ejected, not separated, and this one has no motor
    of_payload = summary["payload"]
    assert "separation_time" not in of_payload
    assert of_payload["ejection_time"] == pytest.approx(
        summary["carrier"]["apogee_time"]
    )
    assert np.isnan(of_payload["ignition_time"])
    assert np.isnan(summary["carrier"]["separation_time"])


def test_summary_gives_the_apogee_above_ground_level():
    # Flight.apogee is above sea level. The summary gives the height above
    # the launch site, as the plots and the list of flights of a Mission do.
    booster, sustainer = _two_stage_vehicle(booster_separation=0.5)
    mission = _mission(
        MultiStageRocket(stages=[booster, sustainer]), Environment(elevation=1400)
    )
    sustainer_alone = mission.flights_of("sustainer")[-1]

    apogee_agl = mission.summary["sustainer"]["apogee_agl"]

    assert apogee_agl == pytest.approx(sustainer_alone.apogee - 1400)
    assert 0 < apogee_agl < 1400


def test_summary_gives_the_highest_apogee_of_a_stage_that_peaks_twice(
    example_plain_env,
):
    # The sustainer coasts unlit past a first apogee and ignites while
    # falling, so it climbs to a second one
    booster, sustainer = _two_stage_vehicle_igniting_on(Event.at_time(3.0))
    mission = _mission(MultiStageRocket(stages=[booster, sustainer]), example_plain_env)
    _, coasting, burning = mission.flights_of("sustainer")

    of_sustainer = mission.summary["sustainer"]

    assert coasting.solution[0][0] < coasting.apogee_time < 3.0
    assert burning.apogee > coasting.apogee
    assert of_sustainer["apogee_agl"] == pytest.approx(burning.apogee)
    assert of_sustainer["apogee_time"] == pytest.approx(burning.apogee_time)
