"""Plots and prints of a Mission."""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.collections import PathCollection
from matplotlib.colors import to_hex
from matplotlib.markers import MarkerStyle

from rocketpy import Environment, Event
from rocketpy.plots.flight_plots import _FlightPlots
from rocketpy.plots.mission_plots import _EVENT_STYLES
from rocketpy.rocket.multistage import Deployable, MultiStageRocket, Stage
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


def test_both_trajectory_plots_share_a_view_and_name_every_stage_once(
    example_plain_env,
):
    # trajectories_3d and trajectory_events draw the same flights, so
    # they look from the same angle, and the legend of each names every
    # stage once, whatever the number of Flights it flew in.
    booster, sustainer = _two_stage_vehicle_igniting_on(Event.at_time(2.5))
    mission = _mission(MultiStageRocket(stages=[booster, sustainer]), example_plain_env)

    views, labels = [], []
    for plot in (mission.plots.trajectories_3d, mission.plots.trajectory_events):
        plot(filename=None)
        ax = plt.gcf().axes[0]
        views.append((ax.elev, ax.azim))
        labels.append([text.get_text() for text in ax.get_legend().get_texts()])
        plt.close("all")

    assert views[0] == views[1]
    assert len(mission.flights) > 2
    assert sorted(labels[0]) == ["booster", "sustainer"]
    assert sorted(labels[1][:2]) == ["booster", "sustainer"]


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


def test_mission_prints_a_table_with_a_column_per_stage_and_payload(
    example_plain_env, capsys
):
    booster, sustainer = _two_stage_vehicle(booster_separation=0.5)
    mission = _mission(MultiStageRocket(stages=[booster, sustainer]), example_plain_env)

    mission.prints.all()

    lines = capsys.readouterr().out.splitlines()
    table = lines[lines.index("Stages and Payloads") :]
    assert table[2].split() == ["booster", "sustainer"]
    rows = {line.split("  ")[0]: line.split()[-2:] for line in table[3:] if line}
    summary = mission.summary
    assert rows["apogee_agl (m)"] == [
        f"{summary[name]['apogee_agl']:.3f}" for name in ("booster", "sustainer")
    ]
    # The top stage never separates, and no payload is aboard
    assert rows["separation_time (s)"] == ["1.500", "-"]
    assert "ejection_time (s)" not in rows


def test_mission_plots_all_draws_every_plot(example_plain_env):
    # all() is the one call that shows a whole mission. It draws the
    # trajectory and the altitude with the events marked, then the plots over
    # time that a single Flight shows.
    booster, sustainer = _two_stage_vehicle(booster_separation=0.5)
    mission = _mission(MultiStageRocket(stages=[booster, sustainer]), example_plain_env)
    plt.close("all")

    assert mission.plots.all() is None

    titles = [plt.figure(number).axes[0].get_title() for number in plt.get_fignums()]
    assert titles[:2] == [
        "Mission: Trajectory with Events",
        "Mission: Altitude Above Ground Level",
    ]
    assert len(titles) == 9
    plt.close("all")


def test_compare_covers_every_flight_or_those_of_the_named_bodies(
    example_plain_env,
):
    booster, sustainer = _two_stage_vehicle(booster_separation=0.5)
    mission = _mission(MultiStageRocket(stages=[booster, sustainer]), example_plain_env)

    assert mission.compare().flights == mission.flights_of()
    assert mission.compare("booster").flights == mission.flights_of("booster")
    with pytest.raises(ValueError, match="No stage or payload named 'payload'"):
        mission.compare("payload")


@pytest.mark.parametrize(
    "plot",
    [
        "positions",
        "velocities",
        "accelerations",
        "stability_margin",
        "angles_of_attack",
        "aerodynamic_forces",
        "fluid_mechanics",
    ],
)
def test_a_plot_over_time_draws_one_curve_per_flight(example_plain_env, plot):
    booster, sustainer = _two_stage_vehicle(booster_separation=0.5)
    mission = _mission(MultiStageRocket(stages=[booster, sustainer]), example_plain_env)
    plt.close("all")

    assert getattr(mission.plots, plot)() is None

    for axes in plt.gcf().axes:
        assert len(axes.lines) == len(mission.flights)
    plt.close("all")


def test_plots_a_flight_cuts_at_apogee_show_the_ascent_of_the_mission(
    example_plain_env,
):
    # A single Flight plots its stability margin, angle of attack and
    # aerodynamic forces up to apogee. The mission's plots stop at its last
    # apogee by default, and show the whole mission when asked.
    booster, sustainer = _two_stage_vehicle(booster_separation=0.5)
    mission = _mission(MultiStageRocket(stages=[booster, sustainer]), example_plain_env)
    last_apogee = max(
        time for time, name in mission.timeline if name.startswith("apogee:")
    )
    end = max(time for time, _ in mission.timeline)
    assert last_apogee < end

    for plot in ("stability_margin", "angles_of_attack", "aerodynamic_forces"):
        getattr(mission.plots, plot)()
        assert plt.gcf().axes[0].get_xlim() == pytest.approx((0, last_apogee))
        plt.close("all")
        getattr(mission.plots, plot)(x_lim=None)
        assert plt.gcf().axes[0].get_xlim()[1] >= end
        plt.close("all")


def test_a_mission_that_reaches_no_apogee_is_plotted_whole(example_plain_env):
    booster, sustainer = _two_stage_vehicle(booster_separation=0.5)
    mission = Mission(
        vehicle=MultiStageRocket(stages=[booster, sustainer]),
        environment=example_plain_env,
        rail_length=1.0,
        inclination=84,
        heading=30,
        max_time=1.0,
    )
    assert not any(name.startswith("apogee:") for _, name in mission.timeline)

    mission.plots.stability_margin()

    assert plt.gcf().axes[0].get_xlim()[1] >= 1.0
    plt.close("all")


def test_timeline_plot_marks_every_event_and_plots_every_flight(example_plain_env):
    # Altitude against time for every flight, with every timeline event
    # (ignition, burnout, separation, ejection, apogee, impact, ...) marked
    # on the curve of the flight it happened in, as the altitude plot of a
    # single Flight marks its events.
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

    # One marker per timeline event, each at the time of its event. A rail
    # departure is not marked, as in the plots of a single Flight.
    marked = [
        (time, name.split(":")[0])
        for time, name in mission.timeline
        if name != "rail_departure"
    ]
    markers = [c for c in ax.collections if isinstance(c, PathCollection)]
    assert sorted(float(c.get_offsets()[0][0]) for c in markers) == pytest.approx(
        [time for time, _ in marked]
    )
    # The legend names each kind of event once, after the flights.
    labels = [text.get_text() for text in ax.get_legend().get_texts()]
    kinds = list(dict.fromkeys(_EVENT_STYLES[kind][0] for _, kind in marked))
    assert sorted(labels[:2]) == ["booster", "sustainer"]
    assert labels[2:] == kinds

    # One curve per flight.
    assert len(ax.lines) == len(mission.flights)
    plt.close("all")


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

    sustainer_alone = mission.flights_of("sustainer")[-1]
    booster_alone = mission.flights_of("booster")[-1]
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
        Deployable("p", rocket=payload_rocket(), ejection=Event.at_apogee()), 1.0
    )
    booster.rocket.add_deployable(
        Deployable(
            "carrier+p",
            rocket=payload_rocket(),
            ejection=Event.at_altitude_agl(5.0),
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
    # The 3D trajectory with one marker per timeline event. A rail departure
    # is not marked, as in the 3D trajectory of a single Flight.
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
    assert total_points == len(
        [name for _, name in mission.timeline if name != "rail_departure"]
    )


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


def _curve_colors(axes, flights):
    """The color of the curve of each of ``flights``, drawn in that order
    as the first lines of ``axes``, by the name of the Flight."""
    return [
        (flight.name, to_hex(line.get_color()))
        for flight, line in zip(flights, axes.lines)
    ]


def test_a_stage_keeps_one_color_in_every_plot_of_the_mission(example_plain_env):
    # A Flight has the color of its top stage, or of the payload flying
    # alone. The sustainer is then one color from liftoff to landing, through
    # the separation, its unlit coast, its burn and the ejection, and the
    # booster and the payload each start a curve of another color.
    booster, sustainer = _two_stage_vehicle_igniting_on(Event.at_time(2.5))
    payload_rocket = Rocket(
        radius=0.03,
        mass=0.3,
        inertia=(0.01, 0.01, 0.001),
        power_off_drag=0.5,
        power_on_drag=0.5,
        center_of_mass_without_motor=0.0,
    )
    sustainer.rocket.add_deployable(
        Deployable("payload", payload_rocket, ejection=Event.at_time(3.5)), 0.5
    )
    mission = _mission(MultiStageRocket(stages=[booster, sustainer]), example_plain_env)
    expected = {
        "booster+sustainer+payload": "C1",
        "sustainer+payload": "C1",
        "sustainer": "C1",
        "booster": "C0",
        "payload": "C2",
    }

    drawn = {}
    mission.plots.timeline(filename=None)
    drawn["timeline"] = (plt.gca(), mission.flights)
    mission.plots.velocities()
    drawn["velocities"] = (plt.gcf().axes[0], mission.flights_of())

    for axes, flights in drawn.values():
        colors = _curve_colors(axes, flights)
        assert {name for name, _ in colors} == set(expected)
        for name, color in colors:
            assert color == to_hex(expected[name])
    # The legend of the plots over time names each stage and payload once
    legend = plt.gcf().legends[0]
    assert sorted(text.get_text() for text in legend.get_texts()) == [
        "booster",
        "payload",
        "sustainer",
    ]
    plt.close("all")


def test_mission_positions_give_the_altitude_above_ground_level():
    # Every altitude of a Mission is above ground level, so the third panel
    # of positions starts at zero on a pad 1400 m above sea level. The same
    # Flights compared on their own are above sea level.
    environment = Environment(elevation=1400)
    booster, sustainer = _two_stage_vehicle(booster_separation=0.5)
    mission = _mission(MultiStageRocket(stages=[booster, sustainer]), environment)

    mission.plots.positions()

    altitude = plt.gcf().axes[2]
    assert "Above Ground Level" in altitude.get_ylabel()
    assert min(min(line.get_ydata()) for line in altitude.lines) < 1.0
    assert max(max(line.get_ydata()) for line in altitude.lines) < 1400
    plt.close("all")


def test_events_that_flight_also_marks_look_the_same_in_mission_plots(
    example_plain_env,
):
    # Burnout, apogee, parachute deployment and landing are drawn by Flight's
    # own plots too, so Mission's plots use Flight's label, color and marker
    # for them. The others are dots outlined in black, as in Flight's plots.
    booster, sustainer = _two_stage_vehicle(booster_separation=0.5)
    sustainer.rocket.add_parachute("main", 1.0, "apogee")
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
    for label, color, marker in (
        ("Burnout", flight_colors["Burnout"], "o"),
        ("Apogee", flight_colors["Apogee"], "o"),
        ("Parachute Deployment", _FlightPlots._COLOR_CYCLE[0], "s"),
        ("Landing", flight_colors["Impact"], "x"),
        ("Separation", None, "o"),
    ):
        handle = legend[label]
        if color is not None:
            assert to_hex(handle.get_facecolor()[0]) == color
        if marker != "x":
            assert to_hex(handle.get_edgecolor()[0]) == "#000000"
        drawn = handle.get_paths()[0].vertices
        style = MarkerStyle(marker)
        expected = style.get_path().transformed(style.get_transform()).vertices
        assert np.allclose(drawn / abs(drawn).max(), expected / abs(expected).max())
    assert "Out Of Rail" not in legend and "rail_departure" not in legend


def test_trajectory_plots_are_drawn_as_the_trajectory_of_a_single_flight(
    example_plain_env,
):
    # Each flight has its path and the three dashed shadows of it, on the
    # ground and on the two back walls, as in flight.plots.trajectory_3d().
    booster, sustainer = _two_stage_vehicle(booster_separation=0.5)
    mission = _mission(MultiStageRocket(stages=[booster, sustainer]), example_plain_env)

    mission.plots.trajectories_3d(filename=None)

    ax = plt.gcf().axes[0]
    lines = ax.get_lines()
    plt.close("all")
    assert len(lines) == 4 * len(mission.flights)
    assert [line.get_linestyle() for line in lines[:4]] == ["-", "--", "--", "--"]
    assert len({line.get_color() for line in lines[:4]}) == 1
    assert ax.get_xlim() == ax.get_ylim()
    assert ax.get_zlabel() == "Z - Altitude Above Ground Level (m)"
