"""rocketpy/plots/multi_stage_rocket_plots.py

This module contains the _MultiStageRocketPlots class, which draws a
MultiStageRocket: its stacked stages and the deployables they carry.

Notes
-----
- The _MultiStageRocketPlots is a private class, it is subjected to change
  without notice.
"""

import os
from copy import deepcopy

import matplotlib.pyplot as plt

from ..motors.empty_motor import EmptyMotor
from ..rocket.aero_surface.fins.control_fins import ControlFins
from ..rocket.aero_surface.fins.fin import Fin
from ..rocket.aero_surface.fins.fins import Fins
from ..rocket.aero_surface.nose_cone import NoseCone
from ..rocket.aero_surface.tail import Tail
from .plot_helpers import show_or_save_plot
from .rocket_plots import _default_vis_args


class _MultiStageRocketPlots:
    """Class that holds plot methods for MultiStageRocket class.

    Attributes
    ----------
    _MultiStageRocketPlots.vehicle : MultiStageRocket
        MultiStageRocket object that will be used for the plots.
    """

    def __init__(self, vehicle):
        """Initializes _MultiStageRocketPlots class.

        Parameters
        ----------
        vehicle : MultiStageRocket
            Instance of the MultiStageRocket class.

        Returns
        -------
        None
        """
        self.vehicle = vehicle

    def draw(self, vis_args=None, plane=None, *, filename=None):
        """Draw the stacked vehicle: the aerodynamic surfaces and motor of
        every stage's ``rocket``, with each stage's span and each
        deployable's position marked and labeled on top of the rocket's
        silhouette, in the coordinate system of the bottom stage. At least
        one stage must have an aerodynamic surface.

        Parameters
        ----------
        vis_args : dict, optional
            Colors and line width of the drawing, as a dict with every one of
            these keys. If None, these defaults are used:

            .. code-block:: python

                {
                    "background": "#EEEEEE",
                    "tail": "black",
                    "nose": "black",
                    "body": "black",
                    "fins": "black",
                    "motor": "black",
                    "buttons": "black",
                    "line_width": 1.0,
                }

            Any matplotlib color name can be used:
            https://matplotlib.org/stable/gallery/color/named_colors
        plane : str, optional
            Plane of the vehicle's own axes in which it is drawn: ``"xz"``,
            also accepted as ``"yaw"``, or ``"yz"``, also accepted as
            ``"pitch"``. By default (``None``) the vehicle is drawn in the
            ``"xz"`` plane, and a vehicle that does not look the same in both
            planes is drawn in both, one figure each.
        filename : str | None, optional
            The path the plot should be saved to. By default None, in which
            case the plot is shown instead of saved. When both planes are
            drawn, each is saved to its own file, with ``_xz`` and ``_yz``
            added before the file ending.
        """
        vehicle = self.vehicle
        plane = {"pitch": "yz", "yaw": "xz"}.get(plane, plane)
        if plane not in (None, "xz", "yz"):
            raise ValueError(
                "The plane must be 'xz' (or 'yaw') or 'yz' (or 'pitch'), "
                f"got {plane!r}."
            )
        # Each stage drawn as its rocket, the stage as it sits in the stack
        stack = vehicle._flight_rocket(
            tuple(vehicle.stages), tuple(vehicle.deployables), as_built=True
        )
        if not stack.aerodynamic_surfaces:
            raise ValueError(
                "At least one stage must have an aerodynamic surface to be drawn."
            )
        if vis_args is None:
            vis_args = _default_vis_args()

        if plane is not None:
            planes = [plane]
        elif stack.is_axisymmetric:
            planes = ["xz"]
        else:
            planes = ["xz", "yz"]

        # The stack is drawn in its bottom stage's coordinate system, and so
        # is everything drawn over it
        frame = vehicle.stages[0].position
        stage_spans, deployable_positions = self._stage_and_deployable_positions(
            vehicle.stages
        )
        stage_spans = [
            (name, bottom - frame, top - frame) for name, bottom, top in stage_spans
        ]
        deployable_positions = [
            (name, position - frame) for name, position in deployable_positions
        ]
        for draw_plane in planes:
            _, ax = plt.subplots(figsize=(8, 6), facecolor=vis_args["background"])
            stack.plots._draw_on_plane(ax, vis_args, draw_plane)
            self._annotate_stack(ax, stack, vis_args, stage_spans, deployable_positions)
            plt.tight_layout()
            show_or_save_plot(_plane_filename(filename, draw_plane, planes))

    def _annotate_stack(self, ax, stack, vis_args, stage_spans, deployable_positions):
        """Add what the composed Rocket's own drawing cannot show: the
        inert upper-stage motors, each stage's span and each deployable's
        position."""
        self._draw_other_stages_motors(ax, vis_args)
        self._remove_cross_stage_tube_lines(stage_spans, ax)
        self._draw_stage_spans(stage_spans, ax, stack.radius)
        self._draw_deployable_markers(deployable_positions, ax, stack.radius)

        # The stage/deployable labels above are centered on their own
        # point and can extend past whatever xlim the underlying
        # Rocket drawing auto-computed from the drawn geometry alone
        # (text extents aren't included in that autoscale) - widen it so
        # labels near either end aren't clipped by the axes edge.
        annotated_x = [
            bound for _, bottom, top in stage_spans for bound in (bottom, top)
        ]
        annotated_x += [position for _, position in deployable_positions]
        if annotated_x:
            xmin, xmax = ax.get_xlim()
            annotated_x += [xmin, xmax]
            xmin, xmax = min(annotated_x), max(annotated_x)
            margin = 0.12 * (xmax - xmin)
            ax.set_xlim(xmin - margin, xmax + margin)

    def _stage_and_deployable_positions(self, stages):
        """(name, bottom, top) per stage and (name, center of mass) per
        deployable, in the vehicle's coordinate system. Used to annotate
        :meth:`draw`.

        ``stages`` run from the bottom of the vehicle to its top. An end that
        the parts of a stage do not show (see :func:`_stage_ends`) is where
        the next stage begins: a stage with no nose cone ends at the bottom
        of the stage above it. A stage that still misses an end gets no span.
        """
        vehicle_csys = self.vehicle.stages[0].rocket._csys
        # The two ends of every stage that its own parts show
        ends = [
            [
                None if end is None else stage.position + vehicle_csys * end
                for end in _stage_ends(stage.rocket)
            ]
            for stage in stages
        ]
        stage_spans, deployable_positions = [], []
        for index, stage in enumerate(stages):
            bottom, top = ends[index]
            if top is None and index + 1 < len(stages):
                top = ends[index + 1][0]
            if bottom is None and index > 0:
                bottom = ends[index - 1][1]
            if bottom is not None and top is not None:
                stage_spans.append((stage.name, bottom, top))
            # -1 for a stage whose axis points the other way than the vehicle's
            sign = stage.rocket._csys * vehicle_csys
            for deployable, position in stage.rocket.deployables:
                center_of_mass = position + deployable.rocket.center_of_mass(0)
                deployable_positions.append(
                    (deployable.name, stage.position + sign * center_of_mass)
                )
        return stage_spans, deployable_positions

    def _draw_other_stages_motors(self, ax, vis_args):
        """Draw every stage past the bottom (currently-firing) one's own
        motor onto ``ax``, at its place in the bottom stage's coordinate
        system.

        The composed stack can only carry ONE motor: a
        Rocket carries a single active motor, so
        ``stack.plots.draw()`` only ever renders the bottom stage's own
        motor, even though every other stage is carrying its own real,
        physical motor as inert cargo. Reuses
        :meth:`~rocketpy.plots.rocket_plots._RocketPlots.draw_motor`
        (the same per-motor-type patch generation ``draw()`` itself
        uses) on a shifted copy of each stage's own rocket, then
        refreshes the legend so each motor's repeated labels ("Grains
        Center of Mass", "Nozzle", ...) collapse to one entry instead of
        one row per stage.
        """
        upper_stages = self.vehicle.stages[1:]
        if not upper_stages:
            return
        bottom = self.vehicle.stages[0]
        for stage in upper_stages:
            # A copy of the stage's rocket in the bottom stage's coordinate
            # system, in which the stack is drawn
            shifted_rocket = deepcopy(stage.rocket)
            sign = stage.rocket._csys * bottom.rocket._csys
            shifted_rocket._csys = bottom.rocket._csys
            shifted_rocket.motor_position = (
                sign * stage.rocket.motor_position + stage.position - bottom.position
            )
            shifted_rocket.plots.draw_motor(ax, vis_args)

        handles, labels = ax.get_legend_handles_labels()
        seen = set()
        unique = [
            (handle, label)
            for handle, label in zip(handles, labels)
            if label not in seen and not seen.add(label)
        ]
        ax.legend(*zip(*unique), bbox_to_anchor=(1.05, 1), loc="upper left")

    @staticmethod
    def _draw_stage_spans(stage_spans, ax, stack_radius):
        """Shade, outline and label every stage's own span."""
        colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        # Data coordinates (not points-offset from a y=0 marker) so the
        # label's vertical position is predictable regardless of the
        # axes' aspect ratio - see _draw_deployable_markers for the
        # matching deployable-label placement below it.
        stage_label_y = stack_radius * 3.2
        for index, (name, bottom, top) in enumerate(stage_spans):
            color = colors[index % len(colors)]
            ax.axvspan(bottom, top, color=color, alpha=0.08)
            ax.axvline(bottom, color=color, linestyle="--", linewidth=1.0)
            ax.axvline(top, color=color, linestyle="--", linewidth=1.0)
            ax.text(
                (bottom + top) / 2,
                stage_label_y,
                name,
                ha="center",
                va="bottom",
                color=color,
                fontsize=8,
            )

    @staticmethod
    def _remove_cross_stage_tube_lines(stage_spans, ax):
        """Remove any straight tube segment ``Rocket.plots.draw()``'s
        own ``_draw_tubes`` drew connecting across a stage boundary.

        ``_draw_tubes`` connects whichever surfaces end up adjacent
        once every stage's surfaces are merged into the composed stack
        and sorted by position - it has no notion of "stage". When one
        stage has no nose of its own (relying on the stage above for
        one) or no aft-marker of its own (relying on the stage below),
        it draws one straight tube connecting directly across the
        interstage gap, at one of the two stages' own - mismatched -
        radius, making the two stages look like the same body
        underneath their own shading.
        """
        if len(stage_spans) < 2:
            return
        # Spans run (aft end, nose end), which in a nose_to_tail rocket
        # runs toward smaller coordinates: order each one low to high.
        intervals = sorted(sorted((bottom, top)) for _, bottom, top in stage_spans)
        boundaries = [
            (intervals[i][1] + intervals[i + 1][0]) / 2
            for i in range(len(intervals) - 1)
        ]
        for line in list(ax.lines):
            xdata = line.get_xdata()
            if len(xdata) != 2:
                continue
            x0, x1 = sorted(xdata)
            if any(x0 < boundary < x1 for boundary in boundaries):
                line.remove()

    @staticmethod
    def _draw_deployable_markers(deployable_positions, ax, stack_radius):
        deployable_label_y = -stack_radius * 3.2
        for name, position in deployable_positions:
            ax.scatter([position], [0], marker="^", color="purple", zorder=11)
            ax.text(
                position,
                deployable_label_y,
                name,
                ha="center",
                va="top",
                color="purple",
                fontsize=8,
            )

    def all(self):
        """Prints out all graphs available about the MultiStageRocket.

        Returns
        -------
        None
        """
        print("\nMultiStageRocket Drawing")
        print("-" * 40)
        self.draw()


def _stage_ends(rocket):
    """Where a stage's ``rocket`` starts and ends along its axis, as
    ``(bottom, top)`` measured toward the nose from the origin of its own
    coordinate system. An end that its parts do not show is None.

    The nose cone's tip is the top. The aft-most point among the tails, the
    fins and the motor nozzle is the bottom. When only one end is known, the
    other is ``rocket.length`` away from it, if the rocket has a length.
    This only labels the drawing: nothing in a flight depends on it.
    """
    csys = rocket._csys
    tops, bottoms = [], []
    for surface, position, *_ in rocket.aerodynamic_surfaces:
        # Measured toward the nose, so both orientations compare alike
        upward = csys * position.z
        if isinstance(surface, NoseCone):
            tops.append(upward)
        elif isinstance(surface, Tail):
            bottoms.append(upward - surface.length)
        elif isinstance(surface, (Fins, Fin)):
            bottoms.append(upward - surface.root_chord)
        elif isinstance(surface, ControlFins):
            bottoms.append(upward - max(fin.root_chord for fin in surface.fins))
    if not isinstance(rocket.motor, EmptyMotor):
        bottoms.append(csys * rocket.nozzle_position)
    top = max(tops) if tops else None
    bottom = min(bottoms) if bottoms else None
    length = rocket.length
    if length is not None:
        if top is None and bottom is not None:
            top = bottom + length
        elif bottom is None and top is not None:
            bottom = top - length
    return bottom, top


def _plane_filename(filename, plane, planes):
    """``filename`` with ``_<plane>`` inserted before its extension when
    more than one plane is drawn, so each figure is saved to its own file
    (the same naming as Rocket.plots.draw())."""
    if filename is None or len(planes) == 1:
        return filename
    root, ext = os.path.splitext(filename)
    return f"{root}_{plane}{ext}"
