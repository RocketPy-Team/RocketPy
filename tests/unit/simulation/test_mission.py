import logging
import math
import warnings

import matplotlib.pyplot as plt
from matplotlib.colors import to_hex
from matplotlib.markers import MarkerStyle
import numpy as np
import pytest

from rocketpy import Environment, Event, Flight, GenericMotor
from rocketpy.mathutils.vector_matrix import Matrix, Vector
from rocketpy.motors.point_mass_motor import PointMassMotor
from rocketpy.plots.compare.compare_flights import CompareFlights
from rocketpy.plots.flight_plots import _FlightPlots
from rocketpy.plots.mission_plots import _distinct_labels
from rocketpy.rocket.multistage import (
    Deployable,
    MultiStageRocket,
    Stage,
    after_burnout,
    at_altitude,
    at_apogee,
    at_time,
)
from rocketpy.rocket.point_mass_rocket import PointMassRocket
from rocketpy.rocket.rocket import Rocket
from rocketpy.simulation.helpers.flight_derivatives import _compute_drag_area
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
        separation=after_burnout(booster_separation),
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

    assert list(mission.flights_by_body.keys()) == ["rocket"]
    assert len(mission.flights_by_body["rocket"]) == 1
    assert isinstance(mission.flights_by_body["rocket"][0], Flight)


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
    rocket = _rocket_carrying_a_payload(at_apogee())

    mission = _mission(rocket, example_plain_env)

    assert list(mission.flights_by_body) == ["rocket", "payload"]
    ((ejection_time, deployable),) = [
        (time, event) for time, name, event in mission.fired_events
    ]
    assert deployable is rocket.deployables[0][0].ejection
    climb, coast = mission.flights_by_body["rocket"]
    assert climb.rocket is rocket
    assert coast.rocket.total_mass(ejection_time) == pytest.approx(
        rocket.total_mass(ejection_time) - 0.5
    )


def test_a_flight_warns_that_it_keeps_a_releasable_payload_aboard(
    example_plain_env,
):
    rocket = _rocket_carrying_a_payload(at_apogee())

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

    assert list(mission.flights_by_body.keys()) == ["first_stage"]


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

    assert "booster" in mission.flights_by_body
    assert "sustainer" in mission.flights_by_body
    # The full stack's flight appears under every body aboard it.
    assert (
        mission.flights_by_body["sustainer"][0] is mission.flights_by_body["booster"][0]
    )
    assert len(mission.flights_by_body["booster"]) == 2  # stack, then booster alone
    assert len(mission.flights_by_body["sustainer"]) == 2  # stack, then sustainer alone

    event_times = dict((name, t) for t, name in mission.timeline)
    assert event_times["separation:booster"] == pytest.approx(1.5)
    assert event_times["ignition:sustainer"] == pytest.approx(1.5)


def test_shifted_stage_uses_its_own_parachute_event(example_plain_env):
    """The upper stage's recovery event must deploy the copied parachute."""
    booster, sustainer = _two_stage_vehicle()
    original = sustainer.rocket.add_parachute("recovery", 1.0, ("time", 4.0), lag=0.1)
    vehicle = MultiStageRocket([booster, sustainer])

    mission = Mission(vehicle, example_plain_env, rail_length=1, inclination=90)

    descent = mission.flights_by_body["sustainer"][-1]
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
        mission_rocket, at_time(direct.parachute_events[0][0] + delay)
    )

    mission = Mission(vehicle, **options)

    ascent, descent = mission.flights_by_body["carrier"]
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
        rocket, at_time(main_time + 0.5), at_time(main_time + 1.5)
    )

    with caplog.at_level(logging.WARNING, logger="rocketpy"):
        mission = Mission(vehicle, **options)

    ascent, main_opening, main_open = mission.flights_by_body["carrier"]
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

    stack, descent = mission.flights_by_body["booster"]
    assert stack.apogee_time < stack.t_final
    assert stack.parachute_events == []
    ((deployed_at, drogue),) = descent.parachute_events
    assert drogue.name == "drogue"
    assert deployed_at >= stack.t_final


def test_igniting_stage_keeps_its_opening_parachute(example_plain_env):
    """A sustainer that ignites while its drogue opens keeps it opening."""
    booster, sustainer = _two_stage_vehicle_igniting_on(at_time(2.5))
    sustainer.rocket.add_parachute("drogue", 0.3, "apogee", lag=1.0)

    mission = Mission(
        MultiStageRocket([booster, sustainer]),
        example_plain_env,
        rail_length=1,
        inclination=90,
        max_time=60,
    )

    _, coast, ignited = mission.flights_by_body["sustainer"]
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
    # unchanged) re-enters _walk with the SAME bottom stage - burnout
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

    stack_flight = mission.flights_by_body["booster"][0]
    sustainer_flight = mission.flights_by_body["sustainer"][-1]
    ending_t, x, y, z, vx, vy, vz, e0, e1, e2, e3, w1, w2, w3 = stack_flight.solution[
        -1
    ]

    # Independent re-derivation of the handoff formula from
    # mission_multistage_design.md's _handoff_state, using the actual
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

    stack_flight = mission.flights_by_body["booster"][0]
    ending_vz = stack_flight.solution[-1][6]

    booster_flight = mission.flights_by_body["booster"][-1]
    sustainer_flight = mission.flights_by_body["sustainer"][-1]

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
        ejection=ejection if ejection is not None else at_apogee(),
        ejection_delta_v=deployable_delta_v,
    )
    stage.rocket.add_deployable(deployable, 1.0 - payload_com)

    return MultiStageRocket(stages=[stage]), stage, deployable


def test_deployable_ejects_when_its_event_fires(example_plain_env):
    # Ejection on a condition that is not apogee: the payload leaves as the
    # carrier climbs through 20 m above ground, located exactly.
    vehicle, _, _ = _single_stage_with_deployable_vehicle(ejection=at_altitude(20.0))

    mission = Mission(
        vehicle=vehicle,
        environment=example_plain_env,
        rail_length=1.0,
        inclination=90,
        heading=0,
        max_time=20,
    )

    carrier_flight = mission.flights_by_body["carrier"][0]
    event_times = dict((name, t) for t, name in mission.timeline)
    assert event_times["ejection:payload"] == pytest.approx(carrier_flight.t_final)
    final_height = carrier_flight.solution[-1][3] - example_plain_env.elevation
    assert final_height == pytest.approx(20.0, abs=1e-6)
    assert carrier_flight.solution[-1][6] > 0  # still climbing: not at apogee


def test_a_deployable_never_ejected_lands_aboard_with_a_warning(example_plain_env):
    # Never reaching the altitude of the ejection is a result, not an input
    # error: the payload lands aboard its carrier.
    vehicle, _, _ = _single_stage_with_deployable_vehicle(ejection=at_altitude(1.0e6))

    with pytest.warns(UserWarning, match="payload.*ejection.*never fired.*landed"):
        mission = _mission(vehicle, example_plain_env, max_time=200)

    names = [name for _, name in mission.timeline]
    assert "ejection:payload" not in names
    assert {"impact:carrier", "impact:payload"} <= set(names)
    assert mission.flights_by_body["payload"] == mission.flights_by_body["carrier"]
    assert not mission.fired_events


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

    assert "carrier" in mission.flights_by_body
    assert "payload" in mission.flights_by_body
    # The carrier's flight while the payload is aboard appears under both.
    assert (
        mission.flights_by_body["payload"][0] is mission.flights_by_body["carrier"][0]
    )
    assert (
        len(mission.flights_by_body["carrier"]) == 2
    )  # carrier+payload, then carrier alone
    assert (
        len(mission.flights_by_body["payload"]) == 2
    )  # carrier+payload, then payload alone

    carrier_flight = mission.flights_by_body["carrier"][0]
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
    parent_state = mission.flights_by_body["carrier"][0].solution[-1]
    child_state = mission.flights_by_body["payload"][-1].solution[0]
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

    carrier_flight = mission.flights_by_body["carrier"][0]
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

    stage_flight = mission.flights_by_body["carrier"][-1]
    payload_flight = mission.flights_by_body["payload"][-1]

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

    assert mission.flights == [mission.flights_by_body["rocket"][0]]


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
        mission.flights_by_body["booster"][0],
        mission.flights_by_body["booster"][1],
        mission.flights_by_body["sustainer"][1],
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


def test_trajectories_3d_plots_every_flight_of_the_mission(example_plain_env):
    # The plain (no-events) 3D trajectory view of the whole mission, the
    # way a single Flight exposes its own trajectory_3d() directly.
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

    assert mission.plots.trajectories_3d(filename=None) is None


def test_both_trajectory_plots_share_a_view_and_name_every_flight(
    example_plain_env,
):
    # trajectories_3d and trajectory_events draw the same flights, so
    # they look from the same angle, and each has a legend that tells every
    # flight apart: the sustainer's unlit coast and its burn share a name.
    booster, sustainer = _two_stage_vehicle_igniting_on(at_time(2.5))
    mission = _mission(MultiStageRocket(stages=[booster, sustainer]), example_plain_env)

    views, labels = [], []
    for plot in (mission.plots.trajectories_3d, mission.plots.trajectory_events):
        plot(filename=None)
        ax = plt.gcf().axes[0]
        views.append((ax.elev, ax.azim))
        labels.append([text.get_text() for text in ax.get_legend().get_texts()])
        plt.close("all")

    assert views[0] == views[1]
    flights = labels[0]
    assert len(flights) == len(mission.flights)
    assert len(set(flights)) == len(flights)
    assert "sustainer (coasting)" in flights
    assert labels[1][: len(flights)] == flights


def test_both_trajectory_plots_measure_height_above_the_launch_site():
    # A single Flight's trajectory_3d plots altitude above ground level, so
    # the mission's plots do too: from a pad 1400 m above sea level, the
    # trajectories and every event marker start near zero, not near 1400.
    environment = Environment(elevation=1400)
    booster, sustainer = _two_stage_vehicle(booster_separation=0.5)
    mission = _mission(MultiStageRocket(stages=[booster, sustainer]), environment)
    apogee = max(flight.apogee for flight in mission.flights) - 1400

    for plot in (mission.plots.trajectories_3d, mission.plots.trajectory_events):
        plot(filename=None)
        ax = plt.gcf().axes[0]
        low, high = ax.get_zlim()
        assert low < 0.1 * apogee and high < 1.2 * apogee
        for line in ax.get_lines():
            assert min(line.get_data_3d()[2]) < 0.1 * apogee
        for markers in ax.collections:
            assert all(low <= z <= high for z in markers._offsets3d[2])
        plt.close("all")


def test_timeline_plot_measures_height_above_the_launch_site():
    # Like every Flight height plot, the timeline plots altitude above
    # ground level: from a pad 1400 m above sea level the curves start at 0.
    environment = Environment(elevation=1400)
    booster, sustainer = _two_stage_vehicle(booster_separation=0.5)
    mission = _mission(MultiStageRocket(stages=[booster, sustainer]), environment)

    mission.plots.timeline(filename=None)

    ax = plt.gcf().axes[0]
    for line in ax.get_lines():
        heights = line.get_ydata()
        if len(heights) > 2:  # a flight, not an event's vertical line
            assert min(heights) < 1.0
    assert "AGL" in ax.get_ylabel()
    plt.close("all")


def test_trajectories_3d_can_leave_the_legend_out(example_plain_env):
    booster, sustainer = _two_stage_vehicle(booster_separation=0.5)
    mission = _mission(MultiStageRocket(stages=[booster, sustainer]), example_plain_env)

    mission.plots.trajectories_3d(legend=False, filename=None)

    assert plt.gcf().axes[0].get_legend() is None
    plt.close("all")


@pytest.mark.parametrize(
    "names, labels",
    [
        (["a", "b"], ["a", "b"]),
        (["x", "x"], ["x (1)", "x (2)"]),
        (["x", "x", "x"], ["x (1)", "x (2)", "x (3)"]),
        (["x", "x (1)", "x"], ["x (2)", "x (1)", "x (3)"]),
    ],
)
def test_flights_sharing_a_name_get_distinct_numbered_labels(names, labels):
    assert _distinct_labels(names) == labels


def test_positions_wraps_the_flights_through_compare_flights(example_plain_env):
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

    assert mission.plots.positions(filename=None) is None


def test_mission_prints_every_timeline_event_and_one_line_per_flight(
    example_plain_env, capsys
):
    # The printed summary is the quick way to read a mission: it must list
    # every event of the timeline and every Flight that ran, so that none is
    # silently left out.
    booster, sustainer = _two_stage_vehicle(booster_separation=0.5)
    mission = _mission(MultiStageRocket(stages=[booster, sustainer]), example_plain_env)

    mission.prints.all()

    output = capsys.readouterr().out
    for time, name in mission.timeline:
        assert f"{time:9.3f} s | {name}" in output
    flight_lines = [line for line in output.splitlines() if " s to " in line]
    assert len(flight_lines) == len(mission.flights)
    for line, flight in zip(flight_lines, mission.flights):
        start = flight.solution[0][0]
        assert line.startswith(
            f"{flight.name}: {start:.3f} s to {flight.t_final:.3f} s | "
        )
    # The stack separates while still climbing; the sustainer peaks later.
    assert flight_lines[0].endswith("no apogee")
    assert any("(AGL)" in line for line in flight_lines)


def test_mission_plots_all_draws_every_plot(example_plain_env):
    # all() is the one call that shows a whole mission: each of its plots.
    booster, sustainer = _two_stage_vehicle(booster_separation=0.5)
    mission = _mission(MultiStageRocket(stages=[booster, sustainer]), example_plain_env)
    plt.close("all")

    assert mission.plots.all() is None

    titles = [plt.figure(number).axes[0].get_title() for number in plt.get_fignums()]
    assert "Mission: Trajectories" in titles
    assert "Mission: Flight Profile" in titles
    assert "Mission: Trajectory with Events" in titles
    assert len(titles) == 4
    plt.close("all")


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
        name="booster", rocket=booster_rocket, separation=after_burnout(0.5)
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
        name="sustainer", rocket=sustainer_rocket, separation=after_burnout(0.5)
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

    assert "booster" in mission.flights_by_body
    assert "sustainer" in mission.flights_by_body
    assert "kick" in mission.flights_by_body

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
    assert (
        mission.flights_by_body["sustainer"][0] is mission.flights_by_body["booster"][0]
    )
    assert mission.flights_by_body["kick"][0] is mission.flights_by_body["booster"][0]
    assert mission.flights_by_body["sustainer"][1] is mission.flights_by_body["kick"][1]
    assert len(mission.flights_by_body["booster"]) == 2  # stack, then booster alone
    assert (
        len(mission.flights_by_body["sustainer"]) == 3
    )  # stack, stack-minus-booster, alone
    assert (
        len(mission.flights_by_body["kick"]) == 3
    )  # stack, stack-minus-booster, alone

    assert len(mission.flights) == 5
    assert len(set(id(flight) for flight in mission.flights)) == 5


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
            ejection=at_apogee(),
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

    assert "booster" in mission.flights_by_body
    assert "sustainer" in mission.flights_by_body
    assert "payload" in mission.flights_by_body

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
    assert (
        mission.flights_by_body["sustainer"][0] is mission.flights_by_body["booster"][0]
    )
    assert (
        mission.flights_by_body["payload"][0] is mission.flights_by_body["booster"][0]
    )
    assert (
        mission.flights_by_body["sustainer"][1] is mission.flights_by_body["payload"][1]
    )
    assert len(mission.flights_by_body["booster"]) == 2  # stack, then booster alone
    assert (
        len(mission.flights_by_body["sustainer"]) == 3
    )  # stack, stack-minus-booster, alone
    assert (
        len(mission.flights_by_body["payload"]) == 3
    )  # stack, stack-minus-booster, alone

    assert len(mission.flights) == 5
    assert len(set(id(flight) for flight in mission.flights)) == 5


def test_deployable_ejection_handles_handoff_already_past_apogee(example_plain_env):
    # A departing stage's separation_delta_v can leave it already
    # descending (vz <= 0) right at the handoff instant - e.g. a big
    # negative kick applied to a stage that's already near its own
    # apogee. Flight's own apogee root-finding assumes a flight starts
    # ascending; hand it an already-past-apogee initial_solution with
    # terminate_on_apogee=True and it crashes deep inside Flight
    # (IndexError from FlightPhases.add) - found via a 300-run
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
            ejection=at_apogee(),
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

    assert "payload" in mission.flights_by_body
    event_times = dict((name, t) for t, name in mission.timeline)
    assert "ejection:payload" in event_times


def test_two_stage_mission_handoff_matches_hand_computed_kinematics_off_vertical(
    example_plain_env,
):
    # Every other handoff test uses inclination=90, heading=0, which makes
    # the quaternion Identity and the rotation term in _handoff_state a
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

    stack_flight = mission.flights_by_body["booster"][0]
    sustainer_flight = mission.flights_by_body["sustainer"][-1]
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
    # a real HybridMotor, not _shift_motor_ignition.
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
        name="booster", rocket=booster_rocket, separation=after_burnout(2.0)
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
    # shifted via _shift_motor_ignition), this checks that shifting
    # correctly re-anchors both the non-zero-start burn window AND the
    # tank-based mass/inertia Functions, not just simple ones.
    booster = _point_mass_motor_stage(
        "booster",
        0.2,
        10.0,
        thrust=3000,
        separation=after_burnout(1.5),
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

    sustainer_flight = mission.flights_by_body["sustainer"][-1]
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
        "booster", 0.2, 8.0, thrust=1500, separation=after_burnout(1.0)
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
    sustainer_flight = mission.flights_by_body["sustainer"][-1]
    expected_burn_out = ignition_time + generic_motor.burn_out_time
    assert sustainer_flight.rocket.motor.burn_out_time == pytest.approx(
        expected_burn_out
    )
    for state in sustainer_flight.solution:
        assert all(math.isfinite(v) for v in state)


def test_stages_must_share_one_coordinate_system_orientation():
    # Composition places every stage in one shared frame, which two stages
    # whose axes point opposite ways cannot share: a sustainer 2 m above the
    # booster, described nose_to_tail, landed 2 m below it.
    booster, sustainer = _two_stage_vehicle()
    sustainer_rocket = Rocket(
        radius=0.08,
        mass=5.0,
        inertia=(0.5, 0.5, 0.005),
        power_off_drag=0.3,
        power_on_drag=0.4,
        center_of_mass_without_motor=-2.0,
        coordinate_system_orientation="nose_to_tail",
    )
    sustainer = Stage(name="sustainer", rocket=sustainer_rocket)

    with pytest.raises(ValueError, match="coordinate_system_orientation"):
        MultiStageRocket(stages=[booster, sustainer])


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
        Deployable("kick", rocket=kick_rocket, ejection=at_apogee()), 1.0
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
    kick_flight = mission.flights_by_body["kick"][-1]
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


def test_timeline_plot_marks_every_event_and_plots_every_flight(example_plain_env):
    # A "mission profile" chart: altitude vs time for every flight, with
    # every timeline event (ignition, burnout, separation, ejection,
    # apogee, impact, ...) marked at its own time - useful today from
    # Mission's own deterministic timeline, and designed to keep working
    # unchanged if that timeline is ever built from real Event objects
    # instead (upstream PR #968) - mission.plots.timeline() only ever reads
    # mission.timeline's (time, name) tuples, never how they got there.
    booster, sustainer = _two_stage_vehicle(booster_separation=0.5)
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    mission = Mission(
        vehicle=vehicle,
        environment=example_plain_env,
        rail_length=1.0,
        inclination=84,
        heading=30,
        max_time=5,
    )

    assert mission.plots.timeline(filename=None) is None
    ax = plt.gca()

    # One vertical marker line (2-point, x0==x1) per timeline event.
    event_lines = [
        line
        for line in ax.lines
        if len(line.get_xdata()) == 2 and line.get_xdata()[0] == line.get_xdata()[1]
    ]
    assert len(event_lines) == len(mission.timeline)

    # One trajectory curve (many points) per flight.
    trajectory_lines = [line for line in ax.lines if len(line.get_xdata()) > 2]
    assert len(trajectory_lines) == len(mission.flights)


def test_timeline_plot_runs_for_the_degenerate_single_flight_case(
    calisto, example_plain_env
):
    mission = Mission(
        vehicle=calisto,
        environment=example_plain_env,
        rail_length=5.2,
        inclination=85,
        heading=0,
    )

    assert mission.plots.timeline(filename=None) is None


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

    stack_flight = mission.flights_by_body["booster"][0]
    assert stack_flight.solution[-1][6] > 0  # still ascending when it ends
    event_names = [name for _, name in mission.timeline]
    assert f"apogee:{stack_flight.name}" not in event_names

    # The two post-separation flights DO reach a genuine apogee within
    # their own duration - those must still be recorded correctly.
    booster_flight = mission.flights_by_body["booster"][-1]
    sustainer_flight = mission.flights_by_body["sustainer"][-1]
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


def test_trajectory_events_plot_marks_each_event_on_the_body_it_names(
    example_plain_env,
):
    # After the split, the booster and the sustainer fly at the same
    # times. An event naming the sustainer must be drawn where the
    # sustainer was, not on the booster's path, which was flown first.
    booster, sustainer = _two_stage_vehicle(booster_separation=0.5)
    mission = Mission(
        vehicle=MultiStageRocket(stages=[booster, sustainer]),
        environment=example_plain_env,
        rail_length=1.0,
        inclination=84,
        heading=30,
        max_time=10,
    )
    mission.plots.trajectory_events(filename=None)
    ax = plt.gcf().axes[0]
    plotted = [
        np.array(point, dtype=float)
        for collection in ax.collections
        if hasattr(collection, "_offsets3d")
        for point in zip(*collection._offsets3d)
    ]
    plt.close("all")

    sustainer_alone = mission.flights_by_body["sustainer"][-1]
    booster_alone = mission.flights_by_body["booster"][-1]
    checked = 0
    for time, name in mission.timeline:
        if time <= sustainer_alone.t_initial:
            continue
        body = name.split(":", 1)[1]
        flight = {"sustainer": sustainer_alone, "booster": booster_alone}[body]
        expected = np.array([flight.x(time), flight.y(time), flight.z(time)])
        assert any(np.allclose(point, expected, atol=1e-6) for point in plotted), (
            f"{name} at t={time} is not drawn on {body}'s path"
        )
        checked += 1
    assert checked >= 3  # e.g. burnout:sustainer, apogee:booster, end:...


def test_an_apogee_is_drawn_on_the_flight_that_reached_it(example_plain_env):
    # Once "carrier+p" is ejected, the carrier (still holding "p") and the
    # ejected body both fly as Flights named "carrier+p", at the same
    # times. Each apogee belongs to the one that reached it then.
    booster, _ = _two_stage_vehicle()
    vehicle = MultiStageRocket(stages=[Stage("carrier", booster.rocket)])

    def payload_rocket():
        return Rocket(
            radius=0.05,
            mass=1.0,
            inertia=(0.01, 0.01, 0.002),
            power_off_drag=0.6,
            power_on_drag=0.6,
            center_of_mass_without_motor=0.0,
        )

    booster.rocket.add_deployable(
        Deployable("p", rocket=payload_rocket(), ejection=at_apogee()), 1.0
    )
    booster.rocket.add_deployable(
        Deployable(
            "carrier+p",
            rocket=payload_rocket(),
            ejection=at_altitude(5.0),
            ejection_delta_v=5.0,
        ),
        0.8,
    )
    mission = Mission(
        vehicle=vehicle,
        environment=example_plain_env,
        rail_length=1.0,
        inclination=84,
        heading=30,
        max_time=12,
    )

    same_name = [f for f in mission.flights if f.name == "carrier+p"]
    assert len(same_name) == 2
    apogees = [(t, n) for t, n in mission.timeline if n == "apogee:carrier+p"]
    assert len(apogees) == 2
    for time, name in apogees:
        drawn_on = mission.plots._flight_of_event(time, name)
        assert drawn_on.apogee_time == pytest.approx(time)


def test_trajectory_events_plot_marks_every_resolvable_event(example_plain_env):
    # 3D trajectory with every timeline event as a colored, labeled-by-
    # legend POINT (not a line - a line has no natural per-instant
    # meaning in 3D the way a vertical line does on an altitude-vs-time
    # axis). Reads mission.timeline the same way mission.plots.timeline() does -
    # forward compatible with a future Event-object-backed timeline for
    # the same reason.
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

    assert mission.plots.trajectory_events(filename=None) is None
    ax = plt.gcf().axes[0]

    resolvable = [
        (t, name)
        for t, name in mission.timeline
        if mission.plots._flight_covering_time(t) is not None
    ]
    assert len(resolvable) == len(mission.timeline)  # every event resolves

    total_points = sum(
        collection.get_offsets().shape[0]
        if hasattr(collection, "get_offsets")
        else len(collection._offsets3d[0])
        for collection in ax.collections
    )
    assert total_points == len(mission.timeline)


def test_trajectory_events_plot_runs_for_the_degenerate_single_flight_case(
    calisto, example_plain_env
):
    mission = Mission(
        vehicle=calisto,
        environment=example_plain_env,
        rail_length=5.2,
        inclination=85,
        heading=0,
    )

    assert mission.plots.trajectory_events(filename=None) is None


def test_stage_separates_when_its_event_fires(example_plain_env):
    # Separation on a condition that is not a time: the booster lets go as
    # the stack climbs through 8 m above ground (its apogee is about 12.8 m),
    # located exactly.
    booster, sustainer = _two_stage_vehicle()
    booster.separation = at_altitude(8.0)
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    mission = Mission(
        vehicle=vehicle,
        environment=example_plain_env,
        rail_length=1.0,
        inclination=90,
        heading=0,
        max_time=20,
    )

    stack_flight = mission.flights_by_body["booster"][0]
    event_times = dict((name, t) for t, name in mission.timeline)
    assert event_times["separation:booster"] == pytest.approx(stack_flight.t_final)
    final_height = stack_flight.solution[-1][3] - example_plain_env.elevation
    assert final_height == pytest.approx(8.0, abs=1e-6)


def test_stage_separates_at_the_exact_apogee(example_plain_env):
    booster, sustainer = _two_stage_vehicle()
    booster.separation = at_apogee()
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    mission = Mission(
        vehicle=vehicle,
        environment=example_plain_env,
        rail_length=1.0,
        inclination=90,
        heading=0,
        max_time=20,
    )

    stack_flight = mission.flights_by_body["booster"][0]
    event_times = dict((name, t) for t, name in mission.timeline)
    assert event_times["separation:booster"] == pytest.approx(stack_flight.apogee_time)
    assert stack_flight.t_final == pytest.approx(stack_flight.apogee_time)


def test_a_stage_never_separated_lands_with_the_stack_and_a_warning(
    example_plain_env,
):
    booster, sustainer = _two_stage_vehicle()
    booster.separation = at_altitude(1.0e6)
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    with pytest.warns(UserWarning, match="booster.*separation.*never fired"):
        mission = _mission(vehicle, example_plain_env, max_time=200)

    names = [name for _, name in mission.timeline]
    assert {"impact:booster", "impact:sustainer"} <= set(names)
    assert not any(name.startswith("separation:") for name in names)
    assert mission.flights_by_body["booster"] == mission.flights_by_body["sustainer"]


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
    # A deployable-ejection flight runs with terminate_on_apogee=True -
    # it ends EXACTLY at its own apogee, by design. apogee_time then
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

    carrier_flight = mission.flights_by_body["carrier"][0]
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
            ejection=at_altitude(5.0),
        ),
        1.5,
    )

    mission = _mission(vehicle, example_plain_env)

    event_times = dict((name, t) for t, name in mission.timeline)
    assert event_times["ejection:payload"] < event_times["separation:booster"]
    stack_flight = mission.flights_by_body["payload"][0]
    assert stack_flight is mission.flights_by_body["booster"][0]
    assert stack_flight.t_final == pytest.approx(event_times["ejection:payload"])
    final_height = stack_flight.solution[-1][3] - example_plain_env.elevation
    assert final_height == pytest.approx(5.0, abs=1e-6)
    # The stack, the stack without the payload, then the booster alone.
    assert len(mission.flights_by_body["booster"]) == 3


def test_two_deployables_eject_on_their_own_events_in_order(example_plain_env):
    vehicle, _ = _carrier_with_two_deployables(at_altitude(10.0), at_apogee())

    mission = _mission(vehicle, example_plain_env)

    event_times = dict((name, t) for t, name in mission.timeline)
    assert event_times["ejection:payload_a"] < event_times["ejection:payload_b"]
    carrier_flights = mission.flights_by_body["carrier"]
    # carrier+payload_a+payload_b, carrier+payload_b, carrier alone.
    assert len(carrier_flights) == 3
    assert carrier_flights[1] is mission.flights_by_body["payload_b"][1]
    assert event_times["ejection:payload_b"] == pytest.approx(
        carrier_flights[1].apogee_time
    )


def test_deployables_whose_events_fire_together_eject_at_the_same_instant(
    example_plain_env,
):
    vehicle, _ = _carrier_with_two_deployables(at_time(2.0), at_time(2.0))

    mission = _mission(vehicle, example_plain_env)

    event_times = dict((name, t) for t, name in mission.timeline)
    assert event_times["ejection:payload_a"] == pytest.approx(2.0, abs=1e-9)
    assert event_times["ejection:payload_b"] == pytest.approx(2.0, abs=1e-9)
    # No zero-length flight of the carrier with payload_b alone aboard.
    assert len(mission.flights_by_body["carrier"]) == 2
    assert len(mission.flights) == 4
    # Both payloads leave from the same state.
    payload_a_start = mission.flights_by_body["payload_a"][1].solution[0]
    payload_b_start = mission.flights_by_body["payload_b"][1].solution[0]
    assert payload_a_start[0] == payload_b_start[0]
    assert payload_a_start[3] == pytest.approx(payload_b_start[3])


def test_the_warning_names_every_event_that_never_fired(example_plain_env):
    vehicle, _ = _carrier_with_two_deployables(at_altitude(1.0e6), at_altitude(2.0e6))

    with pytest.warns(UserWarning, match="payload_a.*payload_b.*never"):
        _mission(vehicle, example_plain_env)


def _two_stage_vehicle_igniting_on(ignition):
    booster, sustainer = _two_stage_vehicle(booster_separation=0.5)
    sustainer = Stage(name="sustainer", rocket=sustainer.rocket, ignition=ignition)
    return booster, sustainer


def test_stage_ignites_when_its_ignition_event_fires(example_plain_env):
    # The booster separates at 1.5 s; the sustainer coasts unlit until its
    # ignition Event fires at 2.5 s, then burns for its 1 s burn time.
    booster, sustainer = _two_stage_vehicle_igniting_on(at_time(2.5))
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    mission = _mission(vehicle, example_plain_env)

    event_times = dict((name, t) for t, name in mission.timeline)
    assert event_times["separation:booster"] == pytest.approx(1.5)
    assert event_times["ignition:sustainer"] == pytest.approx(2.5, abs=1e-9)
    assert event_times["burnout:sustainer"] == pytest.approx(3.5, abs=1e-9)
    # The stack, the unlit coast, then the burning sustainer.
    stack, coast, burning = mission.flights_by_body["sustainer"]
    assert coast.solution[0][0] == pytest.approx(1.5)
    assert coast.t_final == pytest.approx(2.5, abs=1e-9)
    assert burning.solution[0][0] == pytest.approx(2.5, abs=1e-9)
    assert stack is mission.flights_by_body["booster"][0]


def test_an_unlit_stage_coasts_with_its_power_off_drag(example_plain_env):
    # The booster separates at 0.6 s, before it burns out at 1.0 s: the
    # sustainer coasting unlit has no motor burning, so its drag is its
    # power-off drag at once, not after the booster's burnout.
    booster, sustainer = _two_stage_vehicle_igniting_on(at_time(2.0))
    booster.separation = at_time(0.6)
    sustainer.rocket.power_on_drag = 2.0
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    mission = _mission(vehicle, example_plain_env)

    _, coast, _ = mission.flights_by_body["sustainer"]
    assert coast.solution[0][0] == pytest.approx(0.6)
    air = (Vector([0, 0, -100]), 100, 0.3, 1.2, 1.8e-5, Vector([0, 0, 0]))
    before_burnout = _compute_drag_area(coast, 0.8, *air)
    after_burnout_ = _compute_drag_area(coast, 1.5, *air)
    assert before_burnout == pytest.approx(after_burnout_)
    # Events still read the burnout of the stage that fired last
    assert coast.rocket.motor.burn_out_time == pytest.approx(1.0)


def test_an_unlit_stage_coasts_at_its_full_mass_without_thrust(example_plain_env):
    booster, sustainer = _two_stage_vehicle_igniting_on(at_time(2.5))
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    mission = _mission(vehicle, example_plain_env)

    _, coast, burning = mission.flights_by_body["sustainer"]
    full_mass = sustainer.rocket.total_mass(0)
    assert coast.rocket.total_mass(1.6) == pytest.approx(full_mass)
    assert coast.rocket.total_mass(2.4) == pytest.approx(full_mass)
    assert coast.rocket.motor.thrust(2.0) == 0
    # No jump in mass at ignition.
    assert burning.rocket.total_mass(2.5) == pytest.approx(full_mass)
    assert burning.rocket.motor.thrust(3.0) > 0


def test_a_deployable_can_eject_while_its_stage_coasts_unlit(example_plain_env):
    booster, sustainer = _two_stage_vehicle_igniting_on(at_time(2.5))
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
            ejection=at_time(2.0),
        ),
        1.5,
    )

    mission = _mission(vehicle, example_plain_env)

    event_times = dict((name, t) for t, name in mission.timeline)
    assert event_times["ejection:payload"] == pytest.approx(2.0, abs=1e-9)
    assert event_times["ignition:sustainer"] == pytest.approx(2.5, abs=1e-9)
    # The stack, the coast with the payload, the coast without, burning.
    assert len(mission.flights_by_body["sustainer"]) == 4
    coast_alone = mission.flights_by_body["sustainer"][2]
    payload = mission.vehicle.deployables[0]
    assert coast_alone.rocket.total_mass(2.2) == pytest.approx(
        sustainer.rocket.total_mass(0) - payload.rocket.total_mass(0)
    )


def test_a_stage_never_ignited_coasts_to_the_ground_with_a_warning(
    example_plain_env,
):
    booster, sustainer = _two_stage_vehicle_igniting_on(at_time(1.0e4))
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
        ignition=at_time(1.0),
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

    assert mission.flights_by_body["ballast"] == mission.flights_by_body["carrier"]
    assert any(name == "impact:carrier" for _, name in mission.timeline)


def test_timeline_plot_names_every_flight_apart(example_plain_env):
    # The sustainer's unlit coast and its burn share a name; the timeline's
    # legend tells them apart the way both 3D trajectory plots do.
    booster, sustainer = _two_stage_vehicle_igniting_on(at_time(2.5))
    mission = _mission(MultiStageRocket(stages=[booster, sustainer]), example_plain_env)

    mission.plots.timeline(filename=None)

    labels = [text.get_text() for text in plt.gca().get_legend().get_texts()]
    plt.close("all")
    flights = labels[: len(mission.flights)]
    assert flights == mission.plots._flight_labels()
    assert "sustainer (coasting)" in flights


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
            ignition=at_time(2.0),
            ignition_delay=1.0,
        )


def _staging_warnings(vehicle, environment):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mission = _mission(vehicle, environment)
    messages = [
        str(w.message) for w in caught if "exact_time_function" in str(w.message)
    ]
    return mission, messages


def test_mission_warns_when_a_staging_event_cannot_be_located_exactly(
    example_plain_env,
):
    booster, sustainer = _two_stage_vehicle()
    booster.separation = Event(lambda context: None, trigger=lambda c: c.time >= 1.5)
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    _, messages = _staging_warnings(vehicle, example_plain_env)

    assert len(messages) == 1
    assert "booster" in messages[0] and "separation" in messages[0]


def test_mission_does_not_warn_for_events_that_fire_exactly(example_plain_env):
    booster, sustainer = _two_stage_vehicle()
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
            ejection=at_apogee(),
        ),
        1.5,
    )

    _, messages = _staging_warnings(vehicle, example_plain_env)

    assert not messages


def test_mission_records_which_event_fired_for_each_split(example_plain_env):
    booster, sustainer = _two_stage_vehicle_igniting_on(at_time(1.8))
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
            ejection=at_apogee(),
        ),
        1.5,
    )

    mission = _mission(vehicle, example_plain_env)

    recorded = [(name, event) for _, name, event in mission.fired_events]
    assert recorded == [
        ("separation:booster", booster.separation),
        ("ignition:sustainer", sustainer.ignition),
        ("ejection:payload", vehicle.deployables[0].ejection),
    ]
    times = [time for time, _, _ in mission.fired_events]
    assert times == sorted(times)
    event_times = dict((name, t) for t, name in mission.timeline)
    for time, name, _ in mission.fired_events:
        assert time == event_times[name]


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
        Deployable("payload", rocket=_small_payload_rocket(), ejection=at_apogee()), 1.5
    )

    mission = _mission(vehicle, example_plain_env)

    flown_with = [flight.name for flight in mission.flights_by_body["payload"]]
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
    assert vehicle._carrier(deployable) is booster
    assert vehicle._deployable_origin(deployable) == booster.position + 0.5


def test_mission_checks_the_names_of_payloads_put_aboard_after_the_vehicle(
    example_plain_env,
):
    # The vehicle checks its names when it is built; Mission checks them
    # again, for a payload put aboard a stage after that.
    booster, sustainer = _two_stage_vehicle()
    vehicle = MultiStageRocket(stages=[booster, sustainer])
    sustainer.rocket.add_deployable(Deployable("booster", _small_payload_rocket()), 0.5)

    with pytest.raises(ValueError, match="booster"):
        _mission(vehicle, example_plain_env)


def test_mission_refuses_a_payload_changed_after_it_was_put_aboard(
    example_plain_env,
):
    # The stage's Rocket holds the payload as it was when it went aboard: a
    # kick motor given to the payload afterwards would be left out of it.
    booster, sustainer = _two_stage_vehicle()
    payload = Deployable("payload", _small_payload_rocket(), ejection=at_apogee())
    sustainer.rocket.add_deployable(payload, 0.5)
    vehicle = MultiStageRocket(stages=[booster, sustainer])
    payload.rocket.add_motor(
        PointMassMotor(
            thrust_source=50, dry_mass=0.1, propellant_initial_mass=0.2, burn_time=1
        ),
        position=0.0,
    )

    with pytest.raises(ValueError, match="payload.*changed after"):
        _mission(vehicle, example_plain_env)


def test_mission_refuses_a_payload_given_payloads_after_it_was_put_aboard(
    example_plain_env,
):
    booster, sustainer = _two_stage_vehicle()
    payload = Deployable("payload", _small_payload_rocket(), ejection=at_apogee())
    sustainer.rocket.add_deployable(payload, 0.5)
    vehicle = MultiStageRocket(stages=[booster, sustainer])
    payload.rocket.add_deployable(Deployable("inner", _small_payload_rocket()), 0.1)

    with pytest.raises(NotImplementedError, match="payload.*payloads of its own"):
        _mission(vehicle, example_plain_env)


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
    # payload it carries ejects at its apogee right after the separation.
    calls = []
    booster, sustainer = _two_stage_vehicle(
        booster_separation=0.5, booster_separation_delta_v=1000.0
    )
    vehicle = MultiStageRocket(stages=[booster, sustainer])
    booster.rocket.add_deployable(
        Deployable(
            "payload",
            rocket=_small_payload_rocket(),
            ejection=at_apogee(callback=lambda context: calls.append(context.time)),
        ),
        0.5,
    )

    mission = _mission(vehicle, example_plain_env)

    event_times = dict((name, t) for t, name in mission.timeline)
    assert calls == [pytest.approx(event_times["ejection:payload"])]
    assert event_times["ejection:payload"] == pytest.approx(
        event_times["separation:booster"], abs=0.05
    )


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
    booster.separation = at_time(0.6)  # the booster burns until 1.0 s
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    mission = _mission(vehicle, example_plain_env)

    booster_mass = booster.rocket.total_mass(0.6)
    assert booster_mass > booster.rocket.dry_mass
    sustainer_mass = sustainer.rocket.total_mass(0)
    total_mass = booster_mass + sustainer_mass
    ending_vz = mission.flights_by_body["booster"][0].solution[-1][6]
    assert mission.flights_by_body["booster"][-1].solution[0][6] == pytest.approx(
        ending_vz - (sustainer_mass / total_mass) * delta_v
    )
    assert mission.flights_by_body["sustainer"][-1].solution[0][6] == pytest.approx(
        ending_vz + (booster_mass / total_mass) * delta_v
    )


def test_after_burnout_during_an_unlit_coast_counts_from_the_last_burnout(
    example_plain_env,
):
    # The booster burns for 1.5 s and separates 0.2 s later; the sustainer
    # coasts unlit until 3.0 s. Its payload ejects 0.9 s after the last
    # burnout, the booster's: at 2.4 s, during the coast.
    booster, sustainer = _two_stage_vehicle_igniting_on(at_time(3.0))
    booster.rocket.add_motor(
        PointMassMotor(
            thrust_source=400,
            dry_mass=1.0,
            propellant_initial_mass=2.0,
            burn_time=1.5,
        ),
        position=0.0,
    )
    booster.separation = after_burnout(0.2)
    vehicle = MultiStageRocket(stages=[booster, sustainer])
    sustainer.rocket.add_deployable(
        Deployable(
            "payload", rocket=_small_payload_rocket(), ejection=after_burnout(0.9)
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
    booster, sustainer = _two_stage_vehicle_igniting_on(after_burnout(0.8))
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
        return at_time(time, callback=lambda c: calls.append((name, c.time)))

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
    assert mission.fired_events == []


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


def test_a_body_whose_flight_stops_early_still_gets_an_end(
    example_plain_env, monkeypatch
):
    # The solver can give up and end a Flight early without an error (it
    # warns "Repeated convergence failures"). A departing booster with
    # nothing left to fire must still end in the timeline, and the user
    # must be told it neither landed nor reached max_time. Here the
    # booster's lone Flight is cut 0.5 s after it starts, as such a stop.
    booster, sustainer = _two_stage_vehicle(booster_separation=0.5)
    vehicle = MultiStageRocket(stages=[booster, sustainer])
    run_flight = Mission._run_flight

    def booster_stops_early(self, rocket, name, initial_solution=None, **kwargs):
        if name == "booster":
            kwargs["max_time"] = initial_solution[0] + 0.5
        return run_flight(self, rocket, name, initial_solution, **kwargs)

    monkeypatch.setattr(Mission, "_run_flight", booster_stops_early)
    with pytest.warns(UserWarning, match="'booster'.*stopped at t="):
        mission = Mission(
            vehicle, example_plain_env, rail_length=1, inclination=85, max_time=6
        )

    stopped = mission.flights_by_body["booster"][-1].t_final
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
        ejection=at_time(max_time - 4e-8)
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
    run_flight = Mission._run_flight

    def payload_stops_early(self, rocket, name, initial_solution=None, **kwargs):
        if name == "payload":
            kwargs["max_time"] = initial_solution[0] + 0.5
        return run_flight(self, rocket, name, initial_solution, **kwargs)

    monkeypatch.setattr(Mission, "_run_flight", payload_stops_early)
    with pytest.warns(UserWarning, match="'payload'.*stopped at t="):
        mission = Mission(
            vehicle, example_plain_env, rail_length=1, inclination=85, max_time=60
        )

    stopped = mission.flights_by_body["payload"][-1].t_final
    payload_ends = [
        (time, name)
        for time, name in mission.timeline
        if name in ("impact:payload", "end:payload")
    ]
    assert payload_ends == [(pytest.approx(stopped), "end:payload")]
    assert stopped < 60


def test_a_flight_ending_on_a_repeated_row_still_plots(example_plain_env, monkeypatch):
    # When the solver gives up, Flight can store the failed step as a copy
    # of the row before it (fuzz seed 1151: rows at 3.230195, 3.23056,
    # 3.23056). Two rows at one time break the spline behind the Flight's
    # x/y/z, so the mission's position plots crashed with "array must not
    # contain infs or NaNs". Here the booster's Flight ends on such a copy.
    booster, sustainer = _two_stage_vehicle(booster_separation=0.5)
    vehicle = MultiStageRocket(stages=[booster, sustainer])

    class EndsOnACopy(Flight):
        """A Flight whose booster ends on a copy of its last row."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if self.name == "booster":
                self.solution._append(list(self.solution.raw_row(-1)))

    monkeypatch.setattr("rocketpy.simulation.mission.Flight", EndsOnACopy)
    mission = Mission(
        vehicle, example_plain_env, rail_length=1, inclination=85, max_time=6
    )

    times = np.asarray(mission.flights_by_body["booster"][-1].solution)[:, 0]
    assert np.all(np.diff(times) > 0)
    assert mission.plots.positions(filename=None) is None
    assert mission.plots.trajectories_3d(filename=None) is None
    assert mission.plots.trajectory_events(filename=None) is None


def test_a_separation_while_on_the_rail_raises(example_plain_env):
    booster, sustainer = _two_stage_vehicle()
    booster = Stage(name="booster", rocket=booster.rocket, separation=at_time(0.05))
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

    with pytest.warns(UserWarning, match="booster.*separation.*exact_time_function"):
        mission = Mission(vehicle, example_plain_env, rail_length=1, max_time=60)

    stack_flight = mission.flights_by_body["booster"][0]
    (separation_time,) = [t for t, name, _ in mission.fired_events]
    assert separation_time >= stack_flight.apogee_time
    assert "sustainer" in {flight.name for flight in mission.flights}


def test_every_event_firing_at_max_time_is_recorded(example_plain_env):
    # The booster separates and the payload is released at the same instant,
    # which is also max_time: nothing flies on, but both happened.
    booster, sustainer = _two_stage_vehicle()
    booster = Stage(name="booster", rocket=booster.rocket, separation=at_time(2.0))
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
        Deployable("payload", rocket=payload_rocket, ejection=at_time(2.0)), 2.0
    )

    mission = Mission(
        vehicle, example_plain_env, rail_length=1, inclination=85, max_time=2.0
    )

    fired = sorted(name for _, name, _ in mission.fired_events)
    assert fired == ["ejection:payload", "separation:booster"]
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
        (shifted,) = Mission._shift_motor_ignition((stage,), 10.0)
        shifted_vacuum = shifted._motor.vacuum_thrust(11.0)
        original_vacuum = motor.vacuum_thrust(1.0)

    assert shifted_vacuum == pytest.approx(original_vacuum)
    # The stage's own rocket and motor are left as they were
    assert shifted.rocket is rocket and rocket.motor is motor


def test_events_that_flight_also_marks_look_the_same_in_mission_plots(
    example_plain_env,
):
    # Rail departure, burnout, apogee and impact are drawn by Flight's own
    # plots too, so Mission's plots use Flight's color and marker for them.
    booster, sustainer = _two_stage_vehicle(booster_separation=0.5)
    mission = _mission(MultiStageRocket(stages=[booster, sustainer]), example_plain_env)

    mission.plots.trajectory_events(filename=None)

    ax = plt.gcf().axes[0]
    legend = {
        text.get_text(): handle
        for text, handle in zip(
            ax.get_legend().get_texts(), ax.get_legend().legend_handles
        )
    }
    plt.close("all")
    flight_colors = _FlightPlots._RESERVED_COLORS
    for event, flight_name, marker in (
        ("rail_departure", "Out Of Rail", "o"),
        ("burnout", "Burnout", "o"),
        ("apogee", "Apogee", "o"),
        ("impact", "Impact", "x"),
    ):
        handle = legend[event]
        assert to_hex(handle.get_facecolor()[0]) == flight_colors[flight_name]
        drawn = handle.get_paths()[0].vertices
        expected = MarkerStyle(marker).get_path().vertices
        assert np.allclose(drawn / abs(drawn).max(), expected / abs(expected).max())


def test_each_group_flies_with_the_aerodynamics_set_for_it(example_plain_env):
    # The stack, the falling booster and the sustainer alone each fly with
    # the drag set for them; the sustainer keeps its own parachute.
    booster, sustainer = _two_stage_vehicle(booster_separation=0.5)
    sustainer.rocket.add_parachute("main", cd_s=1.0, trigger="apogee")
    vehicle = MultiStageRocket(stages=[booster, sustainer])
    vehicle.set_aerodynamics(
        ["booster", "sustainer"], power_off_drag=0.7, power_on_drag=0.7
    )
    vehicle.set_aerodynamics("booster", power_off_drag=2.0, power_on_drag=2.0)
    vehicle.set_aerodynamics("sustainer", power_off_drag=1.5, power_on_drag=1.5)

    mission = _mission(vehicle, example_plain_env)

    stack, falling_booster = mission.flights_by_body["booster"]
    sustainer_flight = mission.flights_by_body["sustainer"][-1]
    assert stack.rocket.power_off_drag(0.3) == pytest.approx(0.7)
    assert falling_booster.rocket.power_off_drag(0.3) == pytest.approx(2.0)
    assert sustainer_flight.rocket.power_off_drag(0.3) == pytest.approx(1.5)
    assert [p.name for p in sustainer_flight.rocket.parachutes] == ["main"]


def test_a_late_igniting_stage_burns_with_the_aerodynamics_set_for_it(
    example_plain_env,
):
    # The sustainer coasts until 2.5 s, then burns, alone, with the drag set
    # for it and its motor moved to ignite at 2.5 s.
    booster, sustainer = _two_stage_vehicle_igniting_on(at_time(2.5))
    vehicle = MultiStageRocket(stages=[booster, sustainer])
    vehicle.set_aerodynamics("sustainer", power_off_drag=1.5, power_on_drag=1.5)

    mission = _mission(vehicle, example_plain_env)

    _, coast, burning = mission.flights_by_body["sustainer"]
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

    booster = Stage("booster", calisto, separation=at_time(during_tip_off))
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
    original = Mission._handoff_state

    def handoff_still_climbing(*args, **kwargs):
        state = original(*args, **kwargs)
        state[6] = abs(state[6]) + residual_vz
        return state

    monkeypatch.setattr(Mission, "_handoff_state", staticmethod(handoff_still_climbing))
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
    shifted = Mission._motor_igniting_at(_generic_motor(), 5.0)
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

    shifted = Mission._motor_igniting_at(motor, 5.0)

    assert shifted.max_thrust_time == pytest.approx(motor.max_thrust_time + 5.0)
    assert shifted.max_thrust == motor.max_thrust
    assert shifted.burn_time == pytest.approx((5.0, 6.0))
    assert (shifted.burn_start_time, shifted.burn_out_time) == pytest.approx((5.0, 6.0))
    assert motor.max_thrust_time == pytest.approx(0.2)


def test_point_mass_rockets_fly_as_point_masses_in_every_configuration(
    example_plain_env,
):
    carrier = Stage("carrier", _point_mass_rocket(3.0))
    kick = Deployable("kick", _point_mass_rocket(0.5), ejection=at_time(2.0))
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
    booster = Stage("booster", _point_mass_rocket(3.0), separation=after_burnout(0.2))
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
        "booster", 0.1, 5.0, thrust=600, separation=after_burnout(0.5)
    )
    upper = Stage("upper", upper_rocket, position=1.0, ignition=at_time(3.0))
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
