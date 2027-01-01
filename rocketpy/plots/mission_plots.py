"""rocketpy/plots/mission_plots.py

This module contains the _MissionPlots class, which draws the plots of a
Mission: every Flight of the mission together, and its event timeline.

Notes
-----
- The _MissionPlots is a private class, it is subjected to change without
  notice.
"""

import matplotlib.pyplot as plt
import numpy as np

from rocketpy.plots.flight_plots import _FlightPlots
from rocketpy.plots.plot_helpers import show_or_save_plot

# How timeline() and trajectory_events() mark each kind of event, the part of
# its name before the first ":", as (legend label, marker, color). The events
# that the plots of a single Flight mark too have the label, the marker and the
# color they have there. The others are dots in colors of Flight's palette. A
# rail departure is not marked, as in Flight's plots, where it would sit on
# the launch.
_FLIGHT_EVENT_COLORS = _FlightPlots._RESERVED_COLORS
_EVENT_STYLES = {
    "liftoff": ("Launch", "o", "#ffd400"),
    "ignition": ("Ignition", "o", "#984ea3"),
    "burnout": ("Burnout", "o", _FLIGHT_EVENT_COLORS["Burnout"]),
    "separation": ("Separation", "o", "#377eb8"),
    "ejection": ("Ejection", "o", "#f781bf"),
    "apogee": ("Apogee", "o", _FLIGHT_EVENT_COLORS["Apogee"]),
    "parachute": ("Parachute Deployment", "s", _FlightPlots._COLOR_CYCLE[0]),
    "impact": ("Landing", "x", _FLIGHT_EVENT_COLORS["Impact"]),
    "end": ("End", "o", "#a65628"),
}
# Marker sizes by marker, as in Flight's 3D trajectory and its altitude plot
_MARKER_SIZES_3D = {"o": 20, "s": 45, "x": 70}
_MARKER_SIZES_2D = {"o": 20, "s": 50, "x": 30}

# Elevation and azimuth, in degrees, of both 3D trajectory plots, which are
# those of Flight's 3D trajectory.
_TRAJECTORY_VIEW = (15, 45)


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

    def trajectories_3d(self, figsize=(12, 9), legend=True, filename=None):
        """Plain 3D trajectory plot for every flight in the mission, with no
        event markers - the mission-level equivalent of a single Flight's
        ``flight.plots.trajectory_3d()``. It is :meth:`trajectory_events`
        without the events: same view, same axes, same legend. Heights are
        above ground level, as in ``flight.plots.trajectory_3d()``.

        Parameters
        ----------
        figsize : tuple, optional
            Figure size, (width, height) in inches. Default (12, 9).
        legend : bool | None, optional
            Whether to show the legend, which names the stages and
            payloads by the color of their curves. Default
            True; None also shows it.
        filename : str | None, optional
            Path to save the plot to. Default None, which shows it
            instead.
        """
        _, ax = self._draw_trajectories(
            f"{self.mission.name}: Trajectories", figsize=figsize
        )
        if legend or legend is None:
            self._add_trajectory_legend(ax)
        show_or_save_plot(filename)

    def _draw_trajectories(self, title, figsize):
        """A 3D figure drawn as the 3D trajectory of a single Flight is: one
        line per flight, with its dashed shadows on the ground and on the two
        back walls, the same view and heights above ground level. The flights
        have the colors and the legend names of ``_flight_styles``. Returns
        the figure and its axes."""
        fig = plt.figure(figsize=figsize)
        # Room on the right for the legend, which sits outside the axes
        fig.subplots_adjust(left=0.0, right=0.74, bottom=0.0, top=0.95)
        ax = fig.add_subplot(111, projection="3d")
        elevation = self.mission.environment.elevation
        curves = []
        for flight in self.mission.flights:
            xyz = np.array([state[1:4] for state in flight.solution], dtype=float)
            xyz[:, 2] -= elevation
            curves.append(xyz)
        # One range for East and North, as in Flight's plot
        low, high = (
            limit(np.vstack(curves), axis=0) for limit in (np.nanmin, np.nanmax)
        )
        min_xy, max_xy = min(low[:2]), max(high[:2])
        min_z, max_z = low[2], high[2]
        # Avoids an axis without a range
        if abs(max_z - min_z) < 1e-5:
            max_z += 1
        if abs(max_xy - min_xy) < 1e-5:
            max_xy += 1
        styles = self._flight_styles(self.mission.flights)
        for (x, y, z), style in zip((c.T for c in curves), styles):
            (line,) = ax.plot(x, y, z, linewidth=2, zorder=2, **style)
            shadow = {
                "color": line.get_color(),
                "linestyle": "--",
                "linewidth": 1,
                "alpha": 0.6,
            }
            ax.plot(x, y, zs=min_z, zdir="z", **shadow)
            ax.plot(x, z, zs=min_xy, zdir="y", **shadow)
            ax.plot(y, z, zs=min_xy, zdir="x", **shadow)
        ax.set_xlim(min_xy, max_xy)
        ax.set_ylim(min_xy, max_xy)
        ax.set_zlim(min_z, max_z)
        ax.set_xlabel("X - East (m)")
        ax.set_ylabel("Y - North (m)")
        ax.set_zlabel("Z - Altitude Above Ground Level (m)")
        ax.set_title(title)
        ax.view_init(elev=_TRAJECTORY_VIEW[0], azim=_TRAJECTORY_VIEW[1])
        ax.set_box_aspect(None, zoom=0.95)  # 95% for label adjustment
        return fig, ax

    def _add_trajectory_legend(self, ax):
        """Put the legend of a 3D trajectory plot in the room that
        ``_draw_trajectories`` leaves on the right of the figure."""
        ax.legend(
            loc="center left",
            bbox_to_anchor=(0.74, 0.5),
            bbox_transform=ax.figure.transFigure,
            fontsize=8,
        )

    def _flight_styles(self, flights):
        """The color and the legend name of each of ``flights``, as the
        keyword arguments of a matplotlib line.

        A Flight has the color of the top stage that flies in it, or of the
        payload when it flies alone. A stage then keeps one color from
        liftoff to landing, and what separates from it starts a curve of
        another color. Each stage and payload is named once in the legend, on
        the first of ``flights`` drawn in its color."""
        mission = self.mission
        stages, payloads = mission.vehicle.stages, mission.vehicle.deployables
        colors = {
            body.name: f"C{index}" for index, body in enumerate((*stages, *payloads))
        }
        styles, named = [], set()
        for flight in flights:
            name = next(
                body.name
                for body in (*reversed(stages), *payloads)
                if any(
                    flight is flown
                    for flown in mission._flights_by_name.get(body.name, [])
                )
            )
            # matplotlib leaves a label that starts with "_" out of the legend
            label = "_nolegend_" if name in named else name
            named.add(name)
            styles.append({"color": colors[name], "label": label})
        return styles

    def _time_limits(self, x_lim):
        """The limits of a time axis, with "apogee" in ``x_lim`` replaced by
        the time of the last apogee of the mission. When no flight reached
        one, None is returned and the whole mission is shown."""
        if x_lim is None or "apogee" not in x_lim:
            return x_lim
        apogees = [
            time for time, name in self.mission.timeline if name.startswith("apogee:")
        ]
        if not apogees:
            return None
        return [max(apogees) if limit == "apogee" else limit for limit in x_lim]

    def _over_time(self, plot, figsize, x_lim, y_lim, legend, filename):
        """Draw the comparison plot named ``plot`` for every flight of the
        mission."""
        getattr(self.mission.compare(), plot)(
            figsize=figsize,
            x_lim=self._time_limits(x_lim),
            y_lim=y_lim,
            legend=legend,
            filename=filename,
        )

    def positions(
        self, figsize=(9, 9), x_lim=None, y_lim=None, legend=True, filename=None
    ):
        """x/y/z vs time, side by side, for every flight in the mission. It
        is ``mission.compare().positions()`` with the altitude above ground
        level, as in every other plot of a Mission.

        Parameters
        ----------
        figsize : tuple, optional
            Size of the figure, ``(width, height)`` in inches, as matplotlib
            takes it. Default (9, 9).
        x_lim : tuple, optional
            ``(lower, upper)`` limits of the time axis, in seconds. Either
            may be the string "apogee", for the time of the last apogee of
            the mission. Default None: matplotlib chooses them.
        y_lim : tuple, optional
            ``(lower, upper)`` limits of the position axis, in meters.
            Default None: matplotlib chooses them.
        legend : bool, optional
            Whether to show the legend, which names the stages and
            payloads by the color of their curves. Default True.
        filename : str | None, optional
            Path to save the plot to. Default None, which shows it
            instead.
        """
        self.mission.compare().create_comparison_figure(
            y_attributes=["x", "y", "altitude"],
            n_rows=3,
            n_cols=1,
            figsize=figsize,
            legend=legend,
            title="Comparison of the position of the rocket",
            x_labels=["Time (s)", "Time (s)", "Time (s)"],
            y_labels=[
                "X - East (m)",
                "Y - North (m)",
                "Z - Altitude Above Ground Level (m)",
            ],
            x_lim=self._time_limits(x_lim),
            y_lim=y_lim,
        )
        show_or_save_plot(filename)

    def velocities(
        self,
        figsize=(9, 12),
        x_lim=None,
        y_lim=None,
        legend=True,
        filename=None,
    ):
        """Speed and the three velocity components vs time, for every flight
        in the mission. It is ``mission.compare().velocities()``.

        Parameters
        ----------
        figsize : tuple, optional
            Size of the figure, ``(width, height)`` in inches, as matplotlib
            takes it. Default (9, 12).
        x_lim : tuple, optional
            ``(lower, upper)`` limits of the time axis, in seconds. Either
            may be the string "apogee", for the time of the last apogee of
            the mission. Default None: matplotlib chooses them.
        y_lim : tuple, optional
            ``(lower, upper)`` limits of the velocity axis, in m/s. Default
            None: matplotlib chooses them.
        legend : bool, optional
            Whether to show the legend, which names the stages and
            payloads by the color of their curves. Default True.
        filename : str | None, optional
            Path to save the plot to. Default None, which shows it
            instead.
        """
        self._over_time("velocities", figsize, x_lim, y_lim, legend, filename)

    def accelerations(
        self,
        figsize=(9, 12),
        x_lim=None,
        y_lim=None,
        legend=True,
        filename=None,
    ):
        """Acceleration and its three components vs time, for every flight
        in the mission. It is ``mission.compare().accelerations()``.

        Parameters
        ----------
        figsize : tuple, optional
            Size of the figure, ``(width, height)`` in inches, as matplotlib
            takes it. Default (9, 12).
        x_lim : tuple, optional
            ``(lower, upper)`` limits of the time axis, in seconds. Either
            may be the string "apogee", for the time of the last apogee of
            the mission. Default None: matplotlib chooses them.
        y_lim : tuple, optional
            ``(lower, upper)`` limits of the acceleration axis, in m/s².
            Default None: matplotlib chooses them.
        legend : bool, optional
            Whether to show the legend, which names the stages and
            payloads by the color of their curves. Default True.
        filename : str | None, optional
            Path to save the plot to. Default None, which shows it
            instead.
        """
        self._over_time("accelerations", figsize, x_lim, y_lim, legend, filename)

    def stability_margin(
        self,
        figsize=(9, 4.5),
        x_lim=(0, "apogee"),
        y_lim=None,
        legend=True,
        filename=None,
    ):
        """Stability margin vs time, in calibers, for every flight in the
        mission. It is ``mission.compare().stability_margin()``.

        Parameters
        ----------
        figsize : tuple, optional
            Size of the figure, ``(width, height)`` in inches, as matplotlib
            takes it. Default (9, 4.5).
        x_lim : tuple, optional
            ``(lower, upper)`` limits of the time axis, in seconds. Either
            may be the string "apogee", for the time of the last apogee of
            the mission. Default (0, "apogee"), the ascent, as in the plot of
            a single Flight. None shows the whole mission.
        y_lim : tuple, optional
            ``(lower, upper)`` limits of the stability margin axis, in
            calibers. Default None: matplotlib chooses them.
        legend : bool, optional
            Whether to show the legend, which names the stages and
            payloads by the color of their curves. Default True.
        filename : str | None, optional
            Path to save the plot to. Default None, which shows it
            instead.
        """
        self._over_time("stability_margin", figsize, x_lim, y_lim, legend, filename)

    def angles_of_attack(
        self,
        figsize=(9, 4.5),
        x_lim=(0, "apogee"),
        y_lim=None,
        legend=True,
        filename=None,
    ):
        """Angle of attack vs time, for every flight in the mission. It is
        ``mission.compare().angles_of_attack()``.

        Parameters
        ----------
        figsize : tuple, optional
            Size of the figure, ``(width, height)`` in inches, as matplotlib
            takes it. Default (9, 4.5).
        x_lim : tuple, optional
            ``(lower, upper)`` limits of the time axis, in seconds. Either
            may be the string "apogee", for the time of the last apogee of
            the mission. Default (0, "apogee"), the ascent, as in the plot of
            a single Flight. None shows the whole mission.
        y_lim : tuple, optional
            ``(lower, upper)`` limits of the angle of attack axis, in
            degrees. Default None: matplotlib chooses them.
        legend : bool, optional
            Whether to show the legend, which names the stages and
            payloads by the color of their curves. Default True.
        filename : str | None, optional
            Path to save the plot to. Default None, which shows it
            instead.
        """
        self._over_time("angles_of_attack", figsize, x_lim, y_lim, legend, filename)

    def aerodynamic_forces(
        self,
        figsize=(9, 12),
        x_lim=(0, "apogee"),
        y_lim=None,
        legend=True,
        filename=None,
    ):
        """Drag and lift forces vs time, for every flight in the mission. It
        is ``mission.compare().aerodynamic_forces()``.

        Parameters
        ----------
        figsize : tuple, optional
            Size of the figure, ``(width, height)`` in inches, as matplotlib
            takes it. Default (9, 12).
        x_lim : tuple, optional
            ``(lower, upper)`` limits of the time axis, in seconds. Either
            may be the string "apogee", for the time of the last apogee of
            the mission. Default (0, "apogee"), the ascent, as in the plot of
            a single Flight. None shows the whole mission.
        y_lim : tuple, optional
            ``(lower, upper)`` limits of the force axis, in N. Default None:
            matplotlib chooses them.
        legend : bool, optional
            Whether to show the legend, which names the stages and
            payloads by the color of their curves. Default True.
        filename : str | None, optional
            Path to save the plot to. Default None, which shows it
            instead.
        """
        self._over_time("aerodynamic_forces", figsize, x_lim, y_lim, legend, filename)

    def fluid_mechanics(
        self,
        figsize=(9, 12),
        x_lim=None,
        y_lim=None,
        legend=True,
        filename=None,
    ):
        """Mach number, Reynolds number, dynamic pressure and total pressure
        vs time, for every flight in the mission. It is
        ``mission.compare().fluid_mechanics()``.

        Parameters
        ----------
        figsize : tuple, optional
            Size of the figure, ``(width, height)`` in inches, as matplotlib
            takes it. Default (9, 12).
        x_lim : tuple, optional
            ``(lower, upper)`` limits of the time axis, in seconds. Either
            may be the string "apogee", for the time of the last apogee of
            the mission. Default None: matplotlib chooses them.
        y_lim : tuple, optional
            ``(lower, upper)`` limits of the vertical axes. Default None:
            matplotlib chooses them.
        legend : bool, optional
            Whether to show the legend, which names the stages and
            payloads by the color of their curves. Default True.
        filename : str | None, optional
            Path to save the plot to. Default None, which shows it
            instead.
        """
        self._over_time("fluid_mechanics", figsize, x_lim, y_lim, legend, filename)

    def timeline(self, filename=None):
        """Plot altitude above ground level vs time for every flight in the
        mission, with every timeline event (ignition, burnout, separation,
        ejection, apogee, parachute, impact, ...) marked on the curve of the
        flight it happened in, as the altitude plot of a single Flight marks
        its events. The legend names the stages and payloads by the color
        of their curves, and the kinds of event.

        Parameters
        ----------
        filename : str | None, optional
            Path to save the plot to. Default None, which shows it
            instead.
        """
        mission = self.mission
        elevation = mission.environment.elevation
        _, ax = plt.subplots(figsize=(12, 6))

        styles = self._flight_styles(mission.flights)
        for flight, style in zip(mission.flights, styles):
            times = [state[0] for state in flight.solution]
            altitudes = [state[3] - elevation for state in flight.solution]
            ax.plot(times, altitudes, linewidth=1.5, **style)

        marks = self._mark_events(
            ax,
            lambda flight, time: (time, flight.z(time) - elevation),
            _MARKER_SIZES_2D,
        )
        for kind, (time, altitude) in marks:
            # A dashed line from the ground up to the event
            ax.vlines(
                time,
                0,
                altitude,
                colors=_EVENT_STYLES[kind][2],
                linestyles="--",
                linewidth=0.8,
                alpha=0.6,
            )

        ax.set_ylim(bottom=0)
        ax.grid(True)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Altitude AGL (m)")
        ax.set_title(f"{mission.name}: Altitude Above Ground Level")
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8)
        plt.tight_layout()

        show_or_save_plot(filename)

    def _mark_events(self, ax, point, sizes):
        """Mark the timeline events on ``ax`` at ``point(flight, time)``, the
        two or three coordinates of the flight each happened in, as the plots
        of a single Flight mark them, and return ``(kind, coordinates)`` for
        each. The kind is the part of the event's name before the first ":".
        It sets the marker (see ``_EVENT_STYLES``) and it is named once in
        the legend, in the order of the timeline. ``sizes`` gives the size of
        each marker."""
        marks = []
        for time, name in self.mission.timeline:
            kind = name.split(":")[0]
            flight = self._flight_of_event(time, name)
            if flight is None or kind not in _EVENT_STYLES:
                continue
            coordinates = point(flight, time)
            label, marker, color = _EVENT_STYLES[kind]
            if any(kind == marked for marked, _ in marks):
                label = None
            marks.append((kind, coordinates))
            # An "x" is all outline. The others are outlined in black.
            outline = (
                {"linewidths": 2.0}
                if marker == "x"
                else {"edgecolors": "black", "linewidths": 0.8}
            )
            if len(coordinates) == 3:
                outline["depthshade"] = False
            ax.scatter(
                *([coordinate] for coordinate in coordinates),
                color=color,
                marker=marker,
                s=sizes[marker],
                # An apogee shows over a parachute that opened there
                zorder=100 if kind == "apogee" else 5,
                label=label,
                **outline,
            )
        return marks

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
        every other name ends with ``:<body>``: use the flight of that
        name, or a flight of that body, that spans ``time``. Two Flights can
        share a name (e.g. a deployable named "sustainer+p" and the
        sustainer still carrying "p"), so an apogee also goes to the one
        that reached its apogee then. ``liftoff`` and ``rail_departure``
        name nothing and happen before any split.
        """
        # The Flight, stage or payload comes last in the name
        kind, subject = name.split(":")[0], name.rpartition(":")[2]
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
            f"{mission.name}: Trajectory with Events", figsize=(12, 9)
        )

        elevation = mission.environment.elevation
        self._mark_events(
            ax,
            lambda flight, time: (
                flight.x(time),
                flight.y(time),
                flight.z(time) - elevation,
            ),
            _MARKER_SIZES_3D,
        )

        self._add_trajectory_legend(ax)
        show_or_save_plot(filename)

    def all(self):
        """Prints out all plots available about the Mission, in the order of
        the plots of a single Flight.

        Returns
        -------
        None
        """
        print("\n\nTrajectory with Events Plot\n")
        self.trajectory_events()

        print("\n\nAltitude and Timeline Plot\n")
        self.timeline()

        print("\n\nPositions Plots\n")
        self.positions()

        print("\n\nVelocities Plots\n")
        self.velocities()

        print("\n\nAccelerations Plots\n")
        self.accelerations()

        print("\n\nStability Margin Plot\n")
        self.stability_margin()

        print("\n\nAngle of Attack Plot\n")
        self.angles_of_attack()

        print("\n\nAerodynamic Forces Plots\n")
        self.aerodynamic_forces()

        print("\n\nFluid Mechanics Plots\n")
        self.fluid_mechanics()


def _first_covering(flights, time, tolerance=1e-6):
    """The first of ``flights`` whose solution spans ``time``, or None."""
    for flight in flights:
        start_time = flight.solution[0][0]
        end_time = flight.solution[-1][0]
        if start_time - tolerance <= time <= end_time + tolerance:
            return flight
    return None
