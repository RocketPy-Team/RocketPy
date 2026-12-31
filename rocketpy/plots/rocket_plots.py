import os

import matplotlib.pyplot as plt
import numpy as np

from rocketpy.mathutils.vector_matrix import Vector
from rocketpy.motors import HybridMotor, LiquidMotor, SolidMotor
from rocketpy.rocket.aero_surface import (
    BodyTube,
    ControlFins,
    Fin,
    Fins,
    NoseCone,
    Tail,
)
from rocketpy.rocket.aero_surface.generic_surface import GenericSurface

from .plot_helpers import show_or_save_fig, show_or_save_plot


def _default_vis_args():
    """The default ``vis_args`` that ``draw()`` uses when none is given, as a
    fresh dict on each call. Shared with callers that draw onto an existing
    Axes (e.g. ``MultiStageRocket.draw()``) so their defaults match
    ``draw()``'s.
    """
    return {
        "background": "#EEEEEE",
        "tail": "black",
        "nose": "black",
        "body": "black",
        "fins": "black",
        "motor": "black",
        "buttons": "black",
        "line_width": 1.0,
    }


class _RocketPlots:
    """Class that holds plot methods for Rocket class.

    Attributes
    ----------
    _RocketPlots.rocket : Rocket
        Rocket object that will be used for the plots.
    """

    def __init__(self, rocket):
        """Initializes _RocketPlots class.

        Parameters
        ----------
        rocket : Rocket
            Instance of the Rocket class

        Returns
        -------
        None
        """

        self.rocket = rocket

    def total_mass(self):
        """Plots total mass of the rocket as a function of time.

        Returns
        -------
        None
        """

        self.rocket.total_mass()

    def reduced_mass(self):
        """Plots reduced mass of the rocket as a function of time.

        Returns
        -------
        None
        """

        self.rocket.reduced_mass()

    def _caliber_to_length_percent(self):
        """Return the (forward, inverse) pair converting a margin in calibers to
        a percentage of the rocket's overall aerodynamic length.

        A margin in calibers is ``distance / (2 * radius)``; the same distance as
        a fraction of the body length is ``distance / length``. The two therefore
        differ only by the constant factor ``2 * radius / length`` (times 100 for
        a percentage), so the length-percentage scale is a plain rescaling of the
        caliber scale and can be drawn as a secondary axis. See
        :attr:`rocketpy.Rocket.length`. ``None`` when the rocket has no
        length (its two ends are not known and no ``length`` was given), so
        the secondary axis is skipped.
        """
        rocket = self.rocket
        length = rocket.length
        if not length:
            return None
        factor = 2 * rocket.radius / length * 100
        return (lambda calibers: calibers * factor, lambda percent: percent / factor)

    def static_margin(self, *, filename=None):
        """Plots static margin of the rocket as a function of time.

        A secondary y-axis on the right expresses the same margin as a
        percentage of the rocket's overall length (see
        :attr:`rocketpy.Rocket.length`), the convention often used in hobby
        rocketry, alongside the primary caliber (diameter) axis.

        Parameters
        ----------
        filename : str | None, optional
            The path the plot should be saved to. By default None, in which case
            the plot will be shown instead of saved. Supported file endings are:
            eps, jpg, jpeg, pdf, pgf, png, ps, raw, rgba, svg, svgz, tif, tiff
            and webp (these are the formats supported by matplotlib).

        Returns
        -------
        None
        """
        self._plot_static_margin(self.rocket.static_margin, "Static Margin", filename)

    def _plot_static_margin(self, margin, title, filename):
        """Draw a static-margin-vs-time line plot with a caliber primary y-axis
        and a length-percentage secondary y-axis."""
        time = np.linspace(0, self.rocket.motor.burn_out_time, 200)
        values = margin.get_value(time)

        fig, ax = plt.subplots()
        ax.plot(time, values)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Static Margin (calibers)")
        ax.set_title(title)
        ax.grid(True)

        if (functions := self._caliber_to_length_percent()) is not None:
            secondary_axis = ax.secondary_yaxis("right", functions=functions)
            secondary_axis.set_ylabel("Static Margin (% of length)")

        show_or_save_fig(fig, filename)

    def stability_margin(self, *, filename=None):
        """Plots the stability margin of the rocket as a function of Mach number
        and time, at zero angle of attack.

        Parameters
        ----------
        filename : str | None, optional
            The path the plot should be saved to. By default None, in which case
            the plot will be shown instead of saved.

        Returns
        -------
        None
        """
        self.rocket.stability_margin.plot_2d(
            lower=0,
            upper=[2, self.rocket.motor.burn_out_time],  # Mach 2 and burnout
            samples=[20, 20],
            disp_type="surface",
            alpha=1,
            filename=filename,
        )

    def static_margin_yaw(self, *, filename=None):
        """Plots the yaw-plane static margin of the rocket as a function of
        time. Only meaningful for non-axisymmetric rockets; for an axisymmetric
        rocket it is identical to :meth:`static_margin`.

        A secondary y-axis expresses the margin as a percentage of the rocket's
        overall length (see :attr:`rocketpy.Rocket.length`).

        Parameters
        ----------
        filename : str | None, optional
            The path the plot should be saved to. By default None, in which case
            the plot will be shown instead of saved. Supported file endings are:
            eps, jpg, jpeg, pdf, pgf, png, ps, raw, rgba, svg, svgz, tif, tiff
            and webp (these are the formats supported by matplotlib).

        Returns
        -------
        None
        """
        self._plot_static_margin(
            self.rocket.static_margin_yaw, "Static Margin (Yaw Plane)", filename
        )

    def stability_margin_yaw(self, *, filename=None):
        """Plots the yaw-plane stability margin of the rocket as a function of
        Mach number and time. Only meaningful for non-axisymmetric rockets; for
        an axisymmetric rocket it is identical to :meth:`stability_margin`.

        Parameters
        ----------
        filename : str | None, optional
            The path the plot should be saved to. By default None, in which case
            the plot will be shown instead of saved.

        Returns
        -------
        None
        """
        self.rocket.stability_margin_yaw.plot_2d(
            lower=0,
            upper=[2, self.rocket.motor.burn_out_time],  # Mach 2 and burnout
            samples=[20, 20],
            disp_type="surface",
            alpha=1,
            filename=filename,
        )

    # pylint: disable=too-many-statements
    def drag_curves(self, *, filename=None):
        """Plots power off and on drag curves of the rocket as a function of time.

        Parameters
        ----------
        filename : str | None, optional
            The path the plot should be saved to. By default None, in which case
            the plot will be shown instead of saved. Supported file endings are:
            eps, jpg, jpeg, pdf, pgf, png, ps, raw, rgba, svg, svgz, tif, tiff
            and webp (these are the formats supported by matplotlib).

        Returns
        -------
        None
        """

        try:
            x_power_drag_on = self.rocket.power_on_drag_by_mach.x_array
            y_power_drag_on = self.rocket.power_on_drag_by_mach.y_array
        except AttributeError:
            x_power_drag_on = np.linspace(0, 2, 50)
            y_power_drag_on = np.array(
                [
                    self.rocket.power_on_drag_by_mach.get_value_opt(x)
                    for x in x_power_drag_on
                ]
            )
        try:
            x_power_drag_off = self.rocket.power_off_drag_by_mach.x_array
            y_power_drag_off = self.rocket.power_off_drag_by_mach.y_array
        except AttributeError:
            x_power_drag_off = np.linspace(0, 2, 50)
            y_power_drag_off = np.array(
                [
                    self.rocket.power_off_drag_by_mach.get_value_opt(x)
                    for x in x_power_drag_off
                ]
            )

        _, ax = plt.subplots()
        ax.plot(x_power_drag_on, y_power_drag_on, label="Power on Drag")
        ax.plot(
            x_power_drag_off, y_power_drag_off, label="Power off Drag", linestyle="--"
        )

        ax.set_title("Drag Curves")
        ax.set_ylabel("Drag Coefficient")
        ax.set_xlabel("Mach")
        ax.axvspan(0.8, 1.2, alpha=0.3, color="gray", label="Transonic Region")
        ax.legend(loc="best", shadow=True)
        plt.grid(True)
        show_or_save_plot(filename)

    def thrust_to_weight(self):
        """
        Plots the motor thrust force divided by rocket weight as a function of time.
        """

        self.rocket.thrust_to_weight.plot(
            lower=0, upper=self.rocket.motor.burn_out_time
        )

    def draw(self, vis_args=None, plane=None, *, filename=None):
        """Draws the rocket in a matplotlib figure.

        Parameters
        ----------
        vis_args : dict, optional
            Determines the visual aspects when drawing the rocket. If ``None``,
            default values are used. Default values are:

            .. code-block:: python

                {
                    "background": "#EEEEEE",
                    "tail": "black",
                    "nose": "black",
                    "body": "black",
                    "fins": "black",
                    "motor": "black",
                    "buttons": "black",
                    "line_width": 2.0,
                }

            A full list of color names can be found at: \
            https://matplotlib.org/stable/gallery/color/named_colors
        plane : str, optional
            Plane of the rocket's own axes in which it is drawn: ``"xz"``,
            also accepted as ``"yaw"``, or ``"yz"``, also accepted as
            ``"pitch"``. By default (``None``) the rocket is drawn in the
            ``"xz"`` plane, and a rocket that does not look the same in both
            planes (canards on a single axis, a single fin) is drawn in both,
            one figure each.
        filename : str | None, optional
            The path the plot should be saved to. By default None, in which case
            the plot will be shown instead of saved. Supported file endings are:
            eps, jpg, jpeg, pdf, pgf, png, ps, raw, rgba, svg, svgz, tif, tiff
            and webp (these are the formats supported by matplotlib). When
            both planes are drawn, each is saved to its own file, with ``_xz``
            and ``_yz`` added before the file ending.
        """

        # The angle of attack is measured in the yz plane, the sideslip in xz
        plane = {"pitch": "yz", "yaw": "xz"}.get(plane, plane)
        self.__validate_aerodynamic_surfaces(plane)

        if vis_args is None:
            vis_args = _default_vis_args()

        # A non-axisymmetric rocket looks different in the xz and yz planes
        # (e.g. canards or fins present in one plane only), so both are drawn
        # for comparison unless one was asked for; an axisymmetric rocket
        # looks the same in either plane.
        if plane is not None:
            planes = [plane]
        elif self.rocket.is_axisymmetric:
            planes = ["xz"]
        else:
            planes = ["xz", "yz"]

        # Each plane is drawn in its own figure so the projections can be read
        # and saved independently. When saving multiple planes, the plane name
        # is appended to the filename (e.g. ``rocket_xz.png``).
        for draw_plane in planes:
            _, ax = plt.subplots(
                figsize=(8, 6),
                facecolor=vis_args["background"],
            )
            self._draw_on_plane(ax, vis_args, draw_plane)
            plt.tight_layout()
            show_or_save_plot(self.__plane_filename(filename, draw_plane, planes))

    @staticmethod
    def __plane_filename(filename, plane, planes):
        """Inserts the plane name before the extension when more than one plane
        is drawn so each figure is saved to a distinct file."""
        if filename is None or len(planes) == 1:
            return filename
        root, ext = os.path.splitext(filename)
        return f"{root}_{plane}{ext}"

    def draw_motor(self, ax, vis_args=None):
        """Draw only this rocket's motor (grains, chamber and nozzle) onto an
        existing Axes, without aerodynamic surfaces or body tubes.

        A composed multistage Rocket carries a single motor, so every upper
        stage's motor rides along inert and is invisible to that Rocket's own
        ``draw()``. ``MultiStageRocket.draw()`` uses this to add those motors
        to the stack drawing, reusing the same per-motor-type drawing as
        ``draw()``.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            The Axes to draw onto.
        vis_args : dict, optional
            Colors and line width, as in ``draw()``. Defaults to ``draw()``'s.
        """
        if vis_args is None:
            vis_args = _default_vis_args()
        self._draw_motor(self.rocket.radius, self.rocket.motor_position, ax, vis_args)

    def _draw_on_plane(self, ax, vis_args, plane):
        """Draws the rocket onto a single axis for the given projection plane."""
        ax.set_aspect("equal")
        ax.grid(True, linestyle="--", linewidth=0.5)

        csys = self.rocket._csys
        reverse = csys == 1
        surfaces = self.rocket.aerodynamic_surfaces.sort_by_position(reverse=reverse)

        drawn_surfaces = self._draw_aerodynamic_surfaces(ax, vis_args, plane, surfaces)
        last_radius, last_x = self._draw_tubes(ax, drawn_surfaces, vis_args)
        self._draw_motor(last_radius, last_x, ax, vis_args)
        self._draw_rail_buttons(ax, vis_args)
        self._draw_center_of_mass_and_pressure(ax)
        self._draw_sensors(ax, self.rocket.sensors, plane)

        title = "Rocket Representation"
        if not self.rocket.is_axisymmetric:
            title += f" ({plane} plane)"
        ax.set_title(title)
        ax.set_ylim([-self.rocket.radius * 4, self.rocket.radius * 6])
        ax.set_xlabel("Position (m)")
        ax.set_ylabel("Radius (m)")
        ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")

    def __validate_aerodynamic_surfaces(self, plane):
        if not self.rocket.aerodynamic_surfaces:
            raise ValueError(
                "The rocket must have at least one aerodynamic surface to be drawn."
            )
        if plane not in (None, "xz", "yz"):
            raise ValueError(
                "The plane must be 'xz' (or 'yaw') or 'yz' (or 'pitch'), "
                f"got {plane!r}."
            )

    def _draw_aerodynamic_surfaces(self, ax, vis_args, plane, surfaces):
        """Draws the aerodynamic surfaces and saves the position of the points
        of interest for the tubes."""
        # List of drawn surfaces with the position of points of interest
        # and the radius of the rocket at that point
        drawn_surfaces = []
        # Idea is to get the shape of each aerodynamic surface in their own
        # coordinate system and then plot them in the rocket coordinate system
        # using the position of each surface
        # For the tubes, the surfaces need to be checked in order to check for
        # diameter changes. The final point of the last surface is the final
        # point of the last tube

        for surface, position in surfaces:
            if isinstance(surface, NoseCone):
                self._draw_nose_cone(ax, surface, position.z, drawn_surfaces, vis_args)
            elif isinstance(surface, Tail):
                self._draw_tail(ax, surface, position.z, drawn_surfaces, vis_args)
            elif isinstance(surface, BodyTube):
                self._draw_body_tube(ax, surface, position.z, drawn_surfaces, vis_args)
            elif isinstance(surface, Fins):
                self._draw_fins(
                    ax, surface, position.z, drawn_surfaces, vis_args, plane
                )
            elif isinstance(surface, Fin):
                self._draw_fin(ax, surface, position, drawn_surfaces, vis_args, plane)
            elif isinstance(surface, ControlFins):
                for fin in surface.fins:
                    self._draw_fin(ax, fin, position, drawn_surfaces, vis_args, plane)
            elif isinstance(surface, GenericSurface):
                self._draw_generic_surface(
                    ax, surface, position, drawn_surfaces, vis_args, plane
                )
        return drawn_surfaces

    def _draw_nose_cone(self, ax, surface, position, drawn_surfaces, vis_args):
        """Draws the nosecone and saves the position of the points of interest
        for the tubes."""
        x_nosecone = -self.rocket._csys * surface.shape_vec[0] + position
        y_nosecone = surface.shape_vec[1]
        ax.plot(
            x_nosecone,
            y_nosecone,
            color=vis_args["nose"],
            linewidth=vis_args["line_width"],
        )
        ax.plot(
            x_nosecone,
            -y_nosecone,
            color=vis_args["nose"],
            linewidth=vis_args["line_width"],
        )
        # close the nosecone
        ax.plot(
            [x_nosecone[-1], x_nosecone[-1]],
            [y_nosecone[-1], -y_nosecone[-1]],
            color=vis_args["nose"],
            linewidth=vis_args["line_width"],
        )
        # Add the nosecone to the list of drawn surfaces
        drawn_surfaces.append(
            (surface, x_nosecone[-1], surface.rocket_radius, x_nosecone[-1])
        )

    def _draw_body_tube(self, ax, surface, position, drawn_surfaces, vis_args):
        """Draws a body tube and saves the position of the points of interest
        for the tubes that follow it."""
        x_tube = -self.rocket._csys * surface.shape_vec[0] + position
        y_tube = surface.shape_vec[1]
        for side in (1, -1):
            ax.plot(
                x_tube,
                side * y_tube,
                color=vis_args["body"],
                linewidth=vis_args["line_width"],
            )
        drawn_surfaces.append((surface, position, surface.radius, x_tube[-1]))

    def _draw_tail(self, ax, surface, position, drawn_surfaces, vis_args):
        """Draws the tail and saves the position of the points of interest
        for the tubes."""
        x_tail = -self.rocket._csys * surface.shape_vec[0] + position
        y_tail = surface.shape_vec[1]
        ax.plot(
            x_tail, y_tail, color=vis_args["tail"], linewidth=vis_args["line_width"]
        )
        ax.plot(
            x_tail, -y_tail, color=vis_args["tail"], linewidth=vis_args["line_width"]
        )
        # close above and below the tail
        ax.plot(
            [x_tail[-1], x_tail[-1]],
            [y_tail[-1], -y_tail[-1]],
            color=vis_args["tail"],
            linewidth=vis_args["line_width"],
        )
        ax.plot(
            [x_tail[0], x_tail[0]],
            [y_tail[0], -y_tail[0]],
            color=vis_args["tail"],
            linewidth=vis_args["line_width"],
        )
        # Add the tail to the list of drawn surfaces
        drawn_surfaces.append((surface, position, surface.bottom_radius, x_tail[-1]))

    def _draw_fins(self, ax, surface, position, drawn_surfaces, vis_args, plane):
        """Draws the fins and saves the position of the points of interest
        for the tubes."""
        num_fins = surface.n
        x_fin = -self.rocket._csys * surface.shape_vec[0] + position
        y_fin = surface.shape_vec[1] + surface.rocket_radius
        rotation_angles = np.array([2 * np.pi * i / num_fins for i in range(num_fins)])
        if plane == "xz":
            rotation_angles -= np.pi / 2

        for angle in rotation_angles:
            # Create a rotation matrix for the current angle around the x-axis
            rotation_matrix = np.array([[1, 0], [0, np.cos(angle)]])

            # Apply the rotation to the original fin points
            rotated_points_2d = np.dot(rotation_matrix, np.vstack((x_fin, y_fin)))

            # Extract x and y coordinates of the rotated points
            x_rotated, y_rotated = rotated_points_2d

            ax.plot(
                x_rotated,
                y_rotated,
                color=vis_args["fins"],
                linewidth=vis_args["line_width"],
            )

        drawn_surfaces.append((surface, position, surface.rocket_radius, x_rotated[-1]))

    def _draw_fin(self, ax, surface, position, drawn_surfaces, vis_args, plane):
        """Draws individual fins."""
        # The fin's own frame sits at its root leading edge, cant applied
        position = self.rocket._surface_origin(surface, position)

        # Get shape vec
        xs = surface.shape_vec[0]
        ys = surface.shape_vec[1]
        zs = np.zeros_like(xs)

        # Define shape in fin coordinate system
        x_fin = -zs
        y_fin = ys
        z_fin = xs
        points = np.column_stack((x_fin, y_fin, z_fin))

        # Move drawing coordinates to center of fin for cant angle rotation
        xd = np.array([0, 0, max(xs) / 2])
        points -= xd

        # Rotate to body coordinate system
        for i, p in enumerate(points):
            points[i] = surface._rotation_fin_to_body @ Vector(p)

        rotated_xd = surface._rotation_fin_to_body @ Vector(xd)
        points += np.array(rotated_xd)

        # Back to the drawing system
        x_fin_rotated = points[:, 0]
        y_fin_rotated = points[:, 1]
        z_fin_rotated = points[:, 2]

        if plane == "xz":
            x_rotated = self.rocket._csys * z_fin_rotated + position.z
            y_rotated = x_fin_rotated + position.x
        elif plane == "yz":
            x_rotated = self.rocket._csys * z_fin_rotated + position.z
            y_rotated = y_fin_rotated + position.y
        else:  # pragma: no cover
            raise ValueError("Plane must be 'xz' or 'yz'.")

        ax.plot(
            x_rotated,
            y_rotated,
            color=vis_args["fins"],
            linewidth=vis_args["line_width"],
        )

        drawn_surfaces.append(
            (surface, position.z, surface.rocket_radius, x_rotated[-1])
        )

    def _draw_generic_surface(
        self,
        ax,
        surface,
        position,
        drawn_surfaces,
        vis_args,  # pylint: disable=unused-argument
        plane,
    ):
        """Draws the generic surface and saves the position of the points of interest
        for the tubes."""
        match plane:
            case "xz":
                # z position of the sensor is the x position in the plot
                x_pos = position[2]
                # x position of the surface is the y position in the plot
                y_pos = position[0]
            case "yz":
                # z position of the surface is the x position in the plot
                x_pos = position[2]
                # y position of the surface is the y position in the plot
                y_pos = position[1]
            case _:  # pragma: no cover
                raise ValueError("Plane must be 'xz' or 'yz'.")

        ax.scatter(
            x_pos,
            y_pos,
            linewidth=2,
            zorder=10,
            label=surface.name,
        )
        drawn_surfaces.append((surface, position.z, self.rocket.radius, x_pos))

    def _draw_tubes(self, ax, drawn_surfaces, vis_args):
        """Draws the tubes between the aerodynamic surfaces."""
        radius = 0
        last_x = 0
        for i, d_surface in enumerate(drawn_surfaces):
            # Draw the tubes, from the end of the first surface to the beginning
            # of the next surface, with the radius of the rocket at that point
            surface, position, radius, last_x = d_surface

            if i == len(drawn_surfaces) - 1:
                # If the last surface is a tail, do nothing
                if isinstance(surface, Tail):
                    continue
                # Else goes to the end of the surface
                x_tube = [position, last_x]
                y_tube = [radius, radius]
                y_tube_negated = [-radius, -radius]
            else:
                # If it is not the last surface, the tube goes to the beginning
                # of the next surface
                # [next_surface, next_position, next_radius, next_last_x]
                next_position = drawn_surfaces[i + 1][1]
                x_tube = [last_x, next_position]
                y_tube = [radius, radius]
                y_tube_negated = [-radius, -radius]

            ax.plot(
                x_tube,
                y_tube,
                color=vis_args["body"],
                linewidth=vis_args["line_width"],
            )
            ax.plot(
                x_tube,
                y_tube_negated,
                color=vis_args["body"],
                linewidth=vis_args["line_width"],
            )
        return radius, last_x

    def _draw_motor(self, last_radius, last_x, ax, vis_args):
        """Draws the motor from motor patches"""
        total_csys = self.rocket._csys * self.rocket.motor._csys
        is_cluster = hasattr(self.rocket.motor, "number")
        base_motor = self.rocket.motor.motor if is_cluster else self.rocket.motor

        if is_cluster:
            angles = np.linspace(0, 2 * np.pi, self.rocket.motor.number, endpoint=False)
            y_offsets = self.rocket.motor.radius * np.cos(angles)
        else:
            y_offsets = [0]
        nozzle_position = (
            self.rocket.motor_position + base_motor.nozzle_position * total_csys
        )
        # Get motor patches translated to the correct position
        motor_patches = self._generate_motor_patches(total_csys, ax)
        # Draw patches
        if type(self.rocket.motor).__name__ != "EmptyMotor":
            for y_off in y_offsets:
                nozzle = base_motor.plots._generate_nozzle(
                    translate=(nozzle_position, y_off), csys=self.rocket._csys
                )
                if y_off != y_offsets[0]:
                    nozzle.set_label("_nolegend_")
                motor_patches.append(nozzle)

            outline = base_motor.plots._generate_motor_region(
                list_of_patches=motor_patches
            )
            if not is_cluster:
                ax.add_patch(outline)

            for patch in motor_patches:
                if is_cluster:
                    patch.set_alpha(0.6)
                ax.add_patch(patch)
        self._draw_nozzle_tube(last_radius, last_x, nozzle_position, ax, vis_args)

    def _generate_motor_patches(self, total_csys, ax):
        """Generates motor patches for drawing"""
        motor_patches = []

        is_cluster = hasattr(self.rocket.motor, "number")
        base_motor = self.rocket.motor.motor if is_cluster else self.rocket.motor

        if isinstance(base_motor, SolidMotor):
            y_offsets = (
                self.rocket.motor.radius
                * np.cos(
                    np.linspace(0, 2 * np.pi, self.rocket.motor.number, endpoint=False)
                )
                if is_cluster
                else [0]
            )
            grains_cm_position = (
                self.rocket.motor_position
                + base_motor.grains_center_of_mass_position * total_csys
            )
            for y_off in y_offsets:
                ax.scatter(
                    grains_cm_position,
                    y_off,
                    color="brown",
                    label="Grains Center of Mass" if y_off == y_offsets[0] else "",
                    s=8,
                    zorder=10,
                )

                chamber = base_motor.plots._generate_combustion_chamber(
                    translate=(grains_cm_position, y_off), label=None
                )
                grains = base_motor.plots._generate_grains(
                    translate=(grains_cm_position, y_off)
                )
                if y_off != y_offsets[0]:
                    for grain in grains:
                        grain.set_label("_nolegend_")

                motor_patches += [chamber, *grains]

        elif isinstance(self.rocket.motor, HybridMotor):
            grains_cm_position = (
                self.rocket.motor_position
                + self.rocket.motor.grains_center_of_mass_position * total_csys
            )
            ax.scatter(
                grains_cm_position,
                0,
                color="brown",
                label="Grains Center of Mass",
                s=8,
                zorder=10,
            )

            tanks_and_centers = self.rocket.motor.plots._generate_positioned_tanks(
                translate=(self.rocket.motor_position, 0), csys=total_csys
            )
            chamber = self.rocket.motor.plots._generate_combustion_chamber(
                translate=(grains_cm_position, 0), label=None
            )
            grains = self.rocket.motor.plots._generate_grains(
                translate=(grains_cm_position, 0)
            )
            motor_patches += [chamber, *grains]
            for tank, center in tanks_and_centers:
                ax.scatter(
                    center[0],
                    center[1],
                    color="black",
                    alpha=0.2,
                    s=5,
                    zorder=10,
                )
                motor_patches += [tank]

        elif isinstance(self.rocket.motor, LiquidMotor):
            tanks_and_centers = self.rocket.motor.plots._generate_positioned_tanks(
                translate=(self.rocket.motor_position, 0), csys=total_csys
            )
            for tank, center in tanks_and_centers:
                ax.scatter(
                    center[0],
                    center[1],
                    color="black",
                    alpha=0.2,
                    s=4,
                    zorder=10,
                )
                motor_patches += [tank]

        return motor_patches

    def _draw_nozzle_tube(self, last_radius, last_x, nozzle_position, ax, vis_args):
        """Draws the tube from the last surface to the nozzle position."""
        # Check if nozzle is beyond the last surface, if so draw a tube
        # to it, with the radius of the last surface
        if self.rocket._csys == 1:
            if nozzle_position < last_x:
                x_tube = [last_x, nozzle_position]
                y_tube = [last_radius, last_radius]
                y_tube_negated = [-last_radius, -last_radius]

                ax.plot(
                    x_tube,
                    y_tube,
                    color=vis_args["body"],
                    linewidth=vis_args["line_width"],
                )
                ax.plot(
                    x_tube,
                    y_tube_negated,
                    color=vis_args["body"],
                    linewidth=vis_args["line_width"],
                )
        else:  # if self.rocket._csys == -1:
            if nozzle_position > last_x:
                x_tube = [last_x, nozzle_position]
                y_tube = [last_radius, last_radius]
                y_tube_negated = [-last_radius, -last_radius]

                ax.plot(
                    x_tube,
                    y_tube,
                    color=vis_args["body"],
                    linewidth=vis_args["line_width"],
                )
                ax.plot(
                    x_tube,
                    y_tube_negated,
                    color=vis_args["body"],
                    linewidth=vis_args["line_width"],
                )

    def _draw_rail_buttons(self, ax, vis_args):
        """Draws the rail buttons of the rocket."""
        try:
            buttons, pos = self.rocket.rail_buttons[0]
            lower = pos.z
            upper = lower + buttons.buttons_distance * self.rocket._csys
            ax.scatter(
                lower, -self.rocket.radius, marker="s", color=vis_args["buttons"], s=15
            )
            ax.scatter(
                upper, -self.rocket.radius, marker="s", color=vis_args["buttons"], s=15
            )
        except IndexError:
            pass

    def _draw_center_of_mass_and_pressure(self, ax):
        """Draws the center of mass and center of pressure of the rocket.

        The red dot is the (linear) aerodynamic center, conventionally labeled
        the center of pressure.
        """
        # Draw center of mass and center of pressure
        cm = self.rocket.center_of_mass(0)
        ax.scatter(cm, 0, color="#1565c0", label="Center of Mass", s=10)

        cp = self.rocket.aerodynamic_center(0)
        ax.scatter(cp, 0, label="Center of Pressure", color="red", s=10, zorder=10)

    def _draw_sensors(self, ax, sensors, plane):
        """Draw the sensor as a small thick line at the position of the sensor,
        with a vector pointing in the direction normal of the sensor. Get the
        normal vector from the sensor orientation matrix."""
        colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        for i, sensor_pos in enumerate(sensors):
            sensor = sensor_pos[0]
            pos = sensor_pos[1]
            match plane:
                case "xz":
                    # z position of the sensor is the x position in the plot
                    x_pos = pos[2]
                    normal_x = sensor.normal_vector.z
                    # x position of the sensor is the y position in the plot
                    y_pos = pos[0]
                    normal_y = sensor.normal_vector.x
                case "yz":
                    # z position of the sensor is the x position in the plot
                    x_pos = pos[2]
                    normal_x = sensor.normal_vector.z
                    # y position of the sensor is the y position in the plot
                    y_pos = pos[1]
                    normal_y = sensor.normal_vector.y
                case _:  # pragma: no cover
                    raise ValueError("Plane must be 'xz' or 'yz'.")

            # line length is 2/5 of the rocket radius
            line_length = self.rocket.radius / 2.5

            ax.plot(
                [x_pos, x_pos],
                [y_pos + line_length, y_pos - line_length],
                linewidth=2,
                color=colors[(i + 1) % len(colors)],
                zorder=10,
                label=sensor.name,
            )
            if abs(sensor.normal_vector) != 0:
                ax.quiver(
                    x_pos,
                    y_pos,
                    normal_x,
                    normal_y,
                    color=colors[(i + 1) % len(colors)],
                    scale_units="xy",
                    angles="xy",
                    minshaft=2,
                    headwidth=2,
                    headlength=4,
                    zorder=10,
                )

    def all(self):
        """Prints out all graphs available about the Rocket. It simply calls
        all the other plotter methods in this class.

        Returns
        -------
        None
        """

        # Rocket draw
        if len(self.rocket.aerodynamic_surfaces) > 0:
            print("\nRocket Drawing")
            print("-" * 40)
            self.draw()

        # Mass Plots
        print("\nMass Plots")
        print("-" * 40)
        self.total_mass()
        self.reduced_mass()

        # Aerodynamics Plots
        print("\nAerodynamics Plots")
        print("-" * 40)

        # Drag Plots
        print("Drag Plots")
        print("-" * 20)  # Separator for Drag Plots
        self.drag_curves()

        # Stability Plots
        print("\nStability Plots")
        print("-" * 20)  # Separator for Stability Plots
        self.static_margin()
        self.stability_margin()
        # Non-axisymmetric rockets: the above describe the pitch plane only, so
        # also show the yaw-plane margins.
        if not self.rocket.is_axisymmetric:
            self.static_margin_yaw()
            self.stability_margin_yaw()

        # Thrust-to-Weight Plot
        print("\nThrust-to-Weight Plot")
        print("-" * 40)
        self.thrust_to_weight()
