"""Plots and prints of a Mission."""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_hex
from matplotlib.markers import MarkerStyle

from rocketpy import Environment
from rocketpy.plots.flight_plots import _FlightPlots
from rocketpy.plots.mission_plots import _distinct_labels
from rocketpy.rocket.multistage import (
    Deployable,
    MultiStageRocket,
    Stage,
    at_altitude,
    at_apogee,
    at_time,
)
from rocketpy.rocket.rocket import Rocket
from rocketpy.simulation.mission import Mission
from tests.unit.simulation.test_mission import (
    _mission,
    _two_stage_vehicle,
    _two_stage_vehicle_igniting_on,
)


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
