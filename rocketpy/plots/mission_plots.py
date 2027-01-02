"""rocketpy/plots/mission_plots.py

This module contains the _MissionPlots class, which draws the plots of a
Mission: every Flight of the mission together, and its event timeline.

Notes
-----
- The _MissionPlots is a private class, it is subjected to change without
  notice.
"""

from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.markers import MarkerStyle

from rocketpy.motors.empty_motor import EmptyMotor
from rocketpy.plots.compare.compare_flights import CompareFlights
from rocketpy.plots.flight_plots import _FlightPlots
from rocketpy.plots.plot_helpers import show_or_save_plot

# Colors and markers for the events in timeline() and trajectory_events(),
# keyed by the event name's prefix before ":" (or the whole name, for liftoff
# and rail_departure, which name no body). The events Flight's own plots mark
# too take Flight's color and marker.
_FLIGHT_EVENT_COLORS = _FlightPlots._RESERVED_COLORS
_EVENT_COLORS = {
    "liftoff": "black",
    "rail_departure": _FLIGHT_EVENT_COLORS["Out Of Rail"],
    "ignition": "green",
    "burnout": _FLIGHT_EVENT_COLORS["Burnout"],
    "separation": "royalblue",
    "ejection": "magenta",
    "apogee": _FLIGHT_EVENT_COLORS["Apogee"],
    "impact": _FLIGHT_EVENT_COLORS["Impact"],
    "end": "dimgray",
}
_EVENT_MARKERS = {
    "liftoff": "^",
    "rail_departure": "o",
    "ignition": ">",
    "burnout": "o",
    "separation": "D",
    "ejection": "v",
    "apogee": "o",
    "impact": "x",
    "end": "s",
}

# Elevation and azimuth, in degrees, of both 3D trajectory plots.
_TRAJECTORY_VIEW = (30, -60)


class _MissionPlots:
    """Class that holds plot methods for Mission class.

    Attributes
    ----------
    _MissionPlots.mission : Mission
        Mission object that will be used for the plots.
    """

    def __init__(self, mission):
        """Initializes _MissionPlots class.

        Parameters
        ----------
        mission : Mission
            Instance of the Mission class.

        Returns
        -------
        None
        """
        self.mission = mission

    def trajectories_3d(self, figsize=(10, 8), legend=True, filename=None):
        """Plain 3D trajectory plot for every flight in the mission, with no
        event markers - the mission-level equivalent of a single Flight's
        ``flight.plots.trajectory_3d()``. It is :meth:`trajectory_events`
        without the events: same view, same axes, same legend. Heights are
        above ground level, as in ``flight.plots.trajectory_3d()``.

        Parameters
        ----------
        figsize : tuple, optional
            Figure size, (width, height) in inches. Default (10, 8).
        legend : bool | None, optional
            Whether to show the legend, which names every flight. Default
            True; None also shows it.
        filename : str | None, optional
            Path to save the plot to. Default None, which shows it
            instead.
        """
        _, ax = self._draw_trajectories(
            f"{self.mission.name}: Trajectories", figsize=figsize
        )
        if legend or legend is None:
            ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8)
        show_or_save_plot(filename)

    def _draw_trajectories(self, title, figsize):
        """A 3D figure with one line per flight, labelled so that every
        flight in the legend is told apart, looking from the angle both
        trajectory plots share, with heights above ground level. Returns
        the figure and its axes."""
        fig = plt.figure(figsize=figsize)
        # Room on the right for the legend, which sits outside the axes
        fig.subplots_adjust(left=0.0, right=0.75, bottom=0.05, top=0.93)
        ax = fig.add_subplot(111, projection="3d")
        points = []
        for flight, label in zip(self.mission.flights, self._flight_labels()):
            xyz = np.array([state[1:4] for state in flight.solution], dtype=float)
            xyz[:, 2] -= self.mission.environment.elevation
            points.append(xyz)
            ax.plot(xyz[:, 0], xyz[:, 1], xyz[:, 2], label=label, linewidth=1.5)
        # Fixed limits, so markers drawn later do not rescale the axes and
        # both trajectory plots of a mission frame it alike
        points = np.vstack(points)
        for set_limits, low, high in zip(
            (ax.set_xlim, ax.set_ylim, ax.set_zlim),
            np.nanmin(points, axis=0),
            np.nanmax(points, axis=0),
        ):
            pad = 0.03 * (high - low) or 1.0
            set_limits(low - pad, high + pad)
        ax.set_xlabel("X - East (m)")
        ax.set_ylabel("Y - North (m)")
        ax.set_zlabel("Z - Altitude AGL (m)")
        ax.set_title(title)
        ax.view_init(elev=_TRAJECTORY_VIEW[0], azim=_TRAJECTORY_VIEW[1])
        return fig, ax

    def _flight_labels(self):
        """A legend label for each flight in ``mission.flights``: its name, and
        when two flights share a name, " (coasting)" on the one a stage
        flies unlit before its ignition, then a number if still needed."""
        flights = self.mission.flights
        names = [flight.name for flight in flights]
        stage_names = {stage.name for stage in self.mission.vehicle.stages}
        labels = []
        for flight in flights:
            label = flight.name
            if (
                names.count(flight.name) > 1
                and isinstance(flight.rocket.motor, EmptyMotor)
                and flight.name.split("+")[0] in stage_names
            ):
                label += " (coasting)"
            labels.append(label)
        return _distinct_labels(labels)

    def positions(
        self, figsize=(7, 10), x_lim=None, y_lim=None, legend=True, filename=None
    ):
        """x/y/z vs time, side by side, for every flight in the mission -
        sugar for ``CompareFlights(mission.flights).positions()``.

        Parameters
        ----------
        figsize : tuple, optional
            Size of the figure, ``(width, height)`` in inches, as matplotlib
            takes it. Default (7, 10).
        x_lim : tuple, optional
            ``(lower, upper)`` limits of the time axis, in seconds. Either
            may be the string "apogee", for the latest apogee time of all
            the flights. Default None: matplotlib chooses them.
        y_lim : tuple, optional
            ``(lower, upper)`` limits of the position axis, in meters.
            Default None: matplotlib chooses them.
        legend : bool, optional
            Whether to show the legend, which names each flight. Default
            True.
        filename : str | None, optional
            Path to save the plot to. Default None, which shows it
            instead.
        """
        CompareFlights(self.mission.flights).positions(
            figsize=figsize, x_lim=x_lim, y_lim=y_lim, legend=legend, filename=filename
        )

    def _event_label_positions(self):
        """(time, name, color, label_x, stagger_level) per timeline
        event, for :meth:`timeline`.

        Several events often happen close together (e.g. a stage's ignition
        right after a separation). Events within a small fraction of the
        mission's time span of each other form a cluster, whose labels (not
        the marker lines, which stay at each event's exact time) are fanned
        out horizontally and staggered vertically, so they stay readable.
        """
        timeline = self.mission.timeline
        if not timeline:
            return []
        times = [t for t, _ in timeline]
        time_span = (max(times) - min(times)) or 1.0
        cluster_gap = time_span * 0.03
        fan_width = time_span * 0.06

        clusters = []
        current = []
        last_time = None
        for entry in timeline:
            t, _ = entry
            if last_time is not None and t - last_time > cluster_gap:
                clusters.append(current)
                current = []
            current.append(entry)
            last_time = t
        if current:
            clusters.append(current)

        positions = []
        level = 0
        for cluster in clusters:
            size = len(cluster)
            for i, (t, name) in enumerate(cluster):
                color = _EVENT_COLORS.get(name.split(":")[0], "black")
                spread = (i / (size - 1) - 0.5) if size > 1 else 0.0
                label_x = t + fan_width * spread
                positions.append((t, name, color, label_x, level % 10))
                level += 1
        return positions

    def timeline(self, filename=None):
        """Plot altitude above ground level vs time for every flight in the
        mission, as Flight's own plots do, with every timeline event
        (ignition, burnout, separation, ejection, apogee, impact, ...)
        marked and labeled at its own time - a "mission profile" chart.

        Parameters
        ----------
        filename : str | None, optional
            Path to save the plot to. Default None, which shows it
            instead.
        """
        mission = self.mission
        _, ax = plt.subplots(figsize=(12, 6))

        for flight, label in zip(mission.flights, self._flight_labels()):
            times = [state[0] for state in flight.solution]
            altitudes = [
                state[3] - mission.environment.elevation for state in flight.solution
            ]
            ax.plot(times, altitudes, label=label, linewidth=1.5)

        ymin, ymax = ax.get_ylim()
        label_span = (ymax - ymin) or 1.0
        for time, name, color, label_x, level in self._event_label_positions():
            ax.axvline(time, color=color, linestyle="--", linewidth=0.8, alpha=0.6)
            label_y = ymax - label_span * 0.035 * (1 + level)
            ax.text(
                label_x,
                label_y,
                name,
                rotation=90,
                ha="center",
                va="top",
                color=color,
                fontsize=7,
            )

        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Altitude AGL (m)")
        ax.set_title(f"{mission.name}: Flight Profile")
        ax.legend(
            loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8, title="Flights"
        )
        plt.tight_layout()

        show_or_save_plot(filename)

    def _flight_covering_time(self, time, tolerance=1e-6):
        """The flight (from ``mission.flights``, in execution order) whose own
        solution spans ``time``, or ``None`` if none does.

        Position is continuous across every split, so at an exact boundary
        instant (e.g. a separation time, both the end of the parent flight
        and the start of a child's) either flight is an equally correct
        answer; this returns whichever comes first in execution order.
        """
        return _first_covering(self.mission.flights, time, tolerance)

    def _flight_of_event(self, time, name):
        """The flight to draw timeline event ``name`` on at ``time``.

        After a split several bodies fly at once, so the time alone does not
        say whose position to use. ``apogee:<flight>`` names a Flight, and
        every other ``<kind>:<body>`` names a body: use the flight of that
        name, or a flight of that body, that spans ``time``. Two Flights can
        share a name (e.g. a deployable named "sustainer+p" and the
        sustainer still carrying "p"), so an apogee also goes to the one
        that reached its apogee then. ``liftoff`` and ``rail_departure``
        name nothing and happen before any split.
        """
        kind, _, subject = name.partition(":")
        if kind == "apogee":
            candidates = [
                f
                for f in self.mission.flights
                if f.name == subject and abs(f.apogee_time - time) <= 1e-6
            ]
        else:
            candidates = self.mission._flights_by_name.get(subject, [])
        return _first_covering(candidates, time) or self._flight_covering_time(time)

    def trajectory_events(self, filename=None):
        """3D trajectory for every flight in the mission, with every
        timeline event marked as a colored, shaped point at its own
        position. Heights are above ground level, as in :meth:`timeline`.

        Parameters
        ----------
        filename : str | None, optional
            Path to save the plot to. Default None, which shows it
            instead.
        """
        mission = self.mission
        _, ax = self._draw_trajectories(
            f"{mission.name}: Trajectory with Events", figsize=(10, 8)
        )

        seen_event_types = set()
        for time, name in mission.timeline:
            flight = self._flight_of_event(time, name)
            if flight is None:
                continue
            event_type = name.split(":")[0]
            color = _EVENT_COLORS.get(event_type, "black")
            marker = _EVENT_MARKERS.get(event_type, "o")
            size = 160 if event_type == "apogee" else 70
            ax.scatter(
                [flight.x(time)],
                [flight.y(time)],
                [flight.z(time) - mission.environment.elevation],
                color=color,
                marker=marker,
                s=size,
                # Outline the filled markers; an "x" is all outline
                edgecolor="black" if MarkerStyle(marker).is_filled() else None,
                linewidth=0.5 if MarkerStyle(marker).is_filled() else 2.0,
                zorder=10,
                label=None if event_type in seen_event_types else event_type,
            )
            seen_event_types.add(event_type)

        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8)
        show_or_save_plot(filename)

    def all(self):
        """Prints out all plots available about the Mission.

        Returns
        -------
        None
        """
        print("\n\nTrajectories 3d Plot\n")
        self.trajectories_3d()

        print("\n\nPositions Plots\n")
        self.positions()

        print("\n\nTimeline Plot\n")
        self.timeline()

        print("\n\nTrajectory Events Plot\n")
        self.trajectory_events()


def _distinct_labels(names):
    """The names, with every name that appears more than once numbered
    " (1)", " (2)", ... in order, skipping numbers that would collide with
    another name, so that no two labels are equal."""
    counts = Counter(names)
    used = {name for name in names if counts[name] == 1}
    last_number = Counter()
    labels = []
    for name in names:
        if counts[name] == 1:
            labels.append(name)
            continue
        number = last_number[name] + 1
        while f"{name} ({number})" in used:
            number += 1
        last_number[name] = number
        label = f"{name} ({number})"
        used.add(label)
        labels.append(label)
    return labels


def _first_covering(flights, time, tolerance=1e-6):
    """The first of ``flights`` whose solution spans ``time``, or None."""
    for flight in flights:
        start_time = flight.solution[0][0]
        end_time = flight.solution[-1][0]
        if start_time - tolerance <= time <= end_time + tolerance:
            return flight
    return None
