"""The launch vehicle that stacks stages and carries deployables."""

from rocketpy.plots.multistage_rocket_plots import _MultiStageRocketPlots
from rocketpy.prints.multistage_rocket_prints import _MultiStageRocketPrints
from rocketpy.rocket.aero_surface.aero_coefficient import AeroCoefficient
from rocketpy.rocket.aero_surface.generic_surface import GenericSurface
from rocketpy.rocket.multistage.composition import Part, compose
from rocketpy.rocket.multistage.deployable import Deployable
from rocketpy.rocket.multistage.stage import Stage


class MultiStageRocket:
    """A launch vehicle made of stages stacked on top of each other, and
    the payloads it carries.

    Each stage is a complete Rocket. For every group of stages and
    payloads that flies together during a mission, MultiStageRocket builds
    one Rocket that Flight can fly: it adds up their masses, centers of
    mass and inertias, keeps the motor of the bottom stage, and places
    every stage's aerodynamic surfaces at their position in the stack. A
    stage flying alone flies as its own Rocket. The aerodynamics of any
    group can be set with :meth:`set_aerodynamics`, and the Rocket of a
    group is given by :meth:`configuration`. Mission uses it to fly each
    part of the mission.

    Attributes
    ----------
    MultiStageRocket.stages : list of Stage
        The stages, from the bottom of the stack to the top.
    MultiStageRocket.deployables : list of Deployable
        The payloads the vehicle carries, in the order they were added.
    MultiStageRocket.aerodynamics : dict
        What :meth:`set_aerodynamics` was given for each group of stages:
        the group's stage names, bottom first, as a tuple, mapped to a dict
        of its ``power_off_drag``, ``power_on_drag`` and ``full_body``.
    MultiStageRocket.name : str
        Name of the vehicle.
    MultiStageRocket.plots : _MultiStageRocketPlots
        The vehicle's plots, e.g. ``vehicle.plots.draw()``.
    MultiStageRocket.prints : _MultiStageRocketPrints
        The vehicle's printed summaries, e.g. ``vehicle.prints.all()``.
    """

    def __init__(
        self,
        stages,
        deployables=None,
        name="MultiStageRocket",
    ):
        """Initialize the vehicle from its stages and payloads.

        Parameters
        ----------
        stages : list of Stage or Rocket
            The stages, from the bottom of the stack to the top: the first
            one ignites at liftoff and the last one never separates. A plain
            Rocket is turned into a Stage named "stage_1", "stage_2", ...
            by its place in the list, so a single Rocket gives a
            single-stage vehicle. Each stage sits at its ``position`` in the
            vehicle, and every stage's Rocket must use the same
            ``coordinate_system_orientation``.
        deployables : list of Deployable, optional
            The payloads the vehicle carries, each aboard the stage it
            names. Default None: no payloads.
        name : str, optional
            Name of the vehicle. Default "MultiStageRocket".

        Returns
        -------
        None
        """
        self.stages = [
            stage
            if isinstance(stage, Stage)
            else Stage(name=f"stage_{index + 1}", rocket=stage)
            for index, stage in enumerate(stages)
        ]
        self.deployables = []
        _check_stages(self.stages)
        self.aerodynamics = {}
        self.name = name
        self.plots = _MultiStageRocketPlots(self)
        self.prints = _MultiStageRocketPrints(self)
        for deployable in deployables or []:
            self._add_deployable(deployable)

    def _add_deployable(self, deployable):
        """Put ``deployable`` aboard the stage it names and return it."""
        if not isinstance(deployable, Deployable):
            raise TypeError(
                f"Every deployable must be a Deployable, got {deployable!r}."
            )
        taken = [body.name for body in (*self.stages, *self.deployables)]
        if deployable.name in taken:
            raise ValueError(
                f"Deployable {deployable.name!r}: that name is already taken in "
                "this MultiStageRocket. Body names key Mission's results, so "
                "each stage and deployable needs its own."
            )
        stage = self._carrying_stage(deployable.stage)
        if (
            deployable.rocket.coordinate_system_orientation
            != stage.rocket.coordinate_system_orientation
        ):
            raise ValueError(
                f"Deployable {deployable.name!r}: its rocket's "
                "coordinate_system_orientation must be that of the stage "
                f"carrying it, {stage.name!r}: "
                f"{stage.rocket.coordinate_system_orientation!r}."
            )
        deployable.stage = stage
        self.deployables.append(deployable)
        return deployable

    def _carrying_stage(self, stage):
        """The Stage of this vehicle that ``stage`` names: a Stage, a stage
        name, or None for the top stage.
        """
        if stage is None:
            return self.stages[-1]
        if isinstance(stage, str):
            for candidate in self.stages:
                if candidate.name == stage:
                    return candidate
            raise ValueError(f"No stage named {stage!r} in this MultiStageRocket.")
        return self.stages[self._index_of_stage(stage)]

    def _index_of_stage(self, stage):
        """Index of ``stage`` within ``self.stages``, matched by name
        when the object itself isn't a literal member.

        Mission's ignition-time shifting builds a fresh ``Stage`` object
        (same name, motor time-shifted) rather than mutating the
        original in place - callers that walk the mission use that
        fresh object, not the one in ``self.stages``, so an identity
        lookup (``list.index``) would raise even though the stage is
        clearly "the sustainer", just a shifted copy of it. Matching by
        name is safe since stage names are already required to be
        unique within one vehicle (they key Mission's own results).
        """
        for index, candidate in enumerate(self.stages):
            if candidate is stage or candidate.name == stage.name:
                return index
        raise ValueError(f"Stage {stage.name!r} is not part of this MultiStageRocket.")

    def _stack_position_of(self, stage):
        """Position of ``stage``'s own origin in the vehicle's coordinate
        system: its ``position``."""
        return stage.position

    @staticmethod
    def _deployable_offset(deployable):
        """Position, in the vehicle's coordinate system, of the origin of the
        coordinate system ``deployable.position`` is given in: its carrying
        stage's, or the vehicle's when it is not aboard a vehicle yet."""
        stage = getattr(deployable, "stage", None)
        return 0.0 if stage is None else stage.position

    def _deployable_center_of_mass(self, deployable):
        """Center of mass of ``deployable`` aboard, at its own t=0, in the
        vehicle's coordinate system."""
        return (
            self._deployable_offset(deployable)
            + deployable.position
            + deployable.rocket.center_of_mass(0)
        )

    def set_aerodynamics(
        self, stage_names, power_off_drag=None, power_on_drag=None, full_body=None
    ):
        """Set the aerodynamics of one group of stages that flies together,
        in place of the ones worked out from its stages.

        A vehicle of N stages flies as 2N-1 groups: each stage with every
        stage above it, and each stage that separates, alone. A group
        whose aerodynamics are not set keeps its default: a stage alone
        flies with the aerodynamics of its own Rocket, and a stack with the
        surfaces of its stages, each at its place, and the sum of their
        drag, each stage's weighted by its cross-section area relative to
        the stack's. That sum leaves out the interference between the
        stages, such as a booster's open top once the stage above it has
        separated, which this method can make up for.

        Parameters
        ----------
        stage_names : str or list of str
            The names of the stages of the group, e.g.
            ``["booster", "sustainer"]`` for the full stack of a two-stage
            vehicle, or ``"booster"`` for the booster falling alone.
        power_off_drag : int, float, callable, string, array, Function, optional
            Drag coefficient of the group with its motor off, in place of
            its default. Takes the same inputs as a Rocket's
            ``power_off_drag``. Default None: the default drag, or none
            with a ``full_body``.
        power_on_drag : int, float, callable, string, array, Function, optional
            The same as ``power_off_drag``, with the motor on.
        full_body : GenericSurface or list of GenericSurface, optional
            A model of the whole group, in place of every aerodynamic
            surface of its stages but their air brakes, and of its drag, as
            ``Rocket.add_full_body_aerodynamics(..., overwrite=True)`` does
            for a Rocket: a power-on and power-off pair, each with its own
            ``active_during``, is given as a list. It acts at the group's
            center of dry mass. Build it with the cross-section area and
            diameter of the group's widest stage as its reference area and
            length. A ``power_off_drag`` or ``power_on_drag`` given with it
            is added as the group's drag. Default None: the surfaces of the
            group's stages.

        Returns
        -------
        None

        Notes
        -----
        Setting the aerodynamics of a group again replaces what was set
        for it before. The stages' own Rockets are left as they are.
        """
        group = self._group(stage_names)
        names = [stage.name for stage in group]
        if power_off_drag is None and power_on_drag is None and full_body is None:
            raise ValueError(
                f"set_aerodynamics for stages {names}: give a power_off_drag, "
                "power_on_drag or full_body to set."
            )
        for argument, drag in (
            ("power_off_drag", power_off_drag),
            ("power_on_drag", power_on_drag),
        ):
            if drag is not None:
                # Read it now, so that a bad input is reported here
                AeroCoefficient(
                    drag,
                    name=f"{argument} of stages {names}",
                    extrapolation="constant",
                    single_var="mach",
                )
        if full_body is not None:
            surfaces = (
                list(full_body) if isinstance(full_body, (list, tuple)) else [full_body]
            )
            if not surfaces or not all(
                isinstance(surface, GenericSurface) for surface in surfaces
            ):
                raise TypeError(
                    f"set_aerodynamics for stages {names}: full_body must be a "
                    "GenericSurface or a list of GenericSurface, got "
                    f"{full_body!r}."
                )
        self.aerodynamics[tuple(names)] = {
            "power_off_drag": power_off_drag,
            "power_on_drag": power_on_drag,
            "full_body": full_body,
        }

    def configuration(self, *stage_names):
        """The Rocket that a group of stages flies as, e.g. to draw it or to
        plot its stability.

        It is the Rocket that Mission flies for the group from the moment
        it starts flying: with the motor of its bottom stage, the payloads
        its stages carry aboard and the aerodynamics set for it with
        :meth:`set_aerodynamics`. A stage alone, with nothing aboard and
        nothing set, is its own Rocket. A group of several stages is a new
        Rocket, in the coordinate system of its bottom stage.

        Parameters
        ----------
        *stage_names : str
            The names of the stages of the group, e.g.
            ``vehicle.configuration("booster", "sustainer")``. A list of
            names is also accepted.

        Returns
        -------
        Rocket
        """
        if len(stage_names) == 1 and isinstance(stage_names[0], (list, tuple)):
            stage_names = stage_names[0]
        group = self._group(stage_names)
        aboard = tuple(
            deployable for deployable in self.deployables if deployable.stage in group
        )
        return self._flight_rocket(group, aboard)

    def _group(self, stage_names):
        """The stages ``stage_names`` names, bottom first, if they are a
        group that flies: one stage, or a stage with every stage above it.
        """
        if isinstance(stage_names, str):
            stage_names = [stage_names]
        stage_names = list(stage_names)
        if not stage_names:
            raise ValueError("A group of stages needs at least one stage.")
        known = [stage.name for stage in self.stages]
        for name in stage_names:
            if name not in known:
                raise ValueError(
                    f"No stage named {name!r} in this MultiStageRocket; its "
                    f"stages are {known}."
                )
        repeated = sorted({name for name in stage_names if stage_names.count(name) > 1})
        if repeated:
            raise ValueError(
                f"Stages {repeated} appear more than once in the group {stage_names}."
            )
        indices = sorted(known.index(name) for name in stage_names)
        if len(indices) > 1 and indices != list(range(indices[0], len(known))):
            raise ValueError(
                f"Stages {stage_names} never fly together: a group that flies is "
                "one stage alone, or a stage with every stage above it."
            )
        return tuple(self.stages[index] for index in indices)

    def _flight_rocket(self, active_stages, carried_deployables=(), unlit=False):
        """The Rocket Mission flies for one part of the mission: the group
        ``active_stages``, bottom first, with ``carried_deployables`` aboard
        and the aerodynamics set for the group.

        Parameters
        ----------
        active_stages : tuple of Stage
            Stages still attached, bottom to top. ``active_stages[0]`` is
            the one that fires.
        carried_deployables : tuple of Deployable
            Deployables still aboard.
        unlit : bool, optional
            Whether the bottom stage has not ignited yet, e.g. a stage that
            coasts after a separation until its ignition Event fires. It is
            then inert cargo like every other stage, at its full mass, and
            the composed Rocket gets an EmptyMotor. Default False.

        Returns
        -------
        Rocket
        """
        aerodynamics = self.aerodynamics.get(
            tuple(stage.name for stage in active_stages)
        )
        return self._compose(active_stages, carried_deployables, unlit, aerodynamics)

    def _compose(
        self, active_stages, carried_deployables=(), unlit=False, aerodynamics=None
    ):
        """The Rocket of a group, built from its stages' own Rockets, in the
        coordinate system of its bottom stage, with ``aerodynamics``, as
        :meth:`set_aerodynamics` stores it, in place of the default ones.

        A lone stage that fires with its own motor, with nothing aboard and
        nothing replacing its aerodynamics, flies as its own Rocket. Every
        other group flies as a new Rocket built from its stages' parts (see
        :mod:`rocketpy.rocket.multistage.composition`).
        """
        bottom = active_stages[0]
        lone = len(active_stages) == 1
        if (
            lone
            and not carried_deployables
            and not unlit
            and bottom._shifted_motor is None
            and aerodynamics is None
        ):
            return bottom.rocket
        frame = bottom.position
        parts = [
            Part(
                stage.rocket,
                stage.position - frame,
                bottom._motor if stage is bottom and not unlit else None,
            )
            for stage in active_stages
        ]
        payloads = [
            Part(
                deployable.rocket,
                self._deployable_offset(deployable) + deployable.position - frame,
            )
            for deployable in carried_deployables
        ]
        return compose(parts, payloads, lone=lone, **(aerodynamics or {}))

    def draw(self, vis_args=None, plane=None, *, filename=None):
        """Draws the stacked vehicle in a matplotlib figure: every stage's
        aerodynamic surfaces and motor, with each stage's span and each
        deployable's position marked and labeled. At least one stage must
        have an aerodynamic surface.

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
        self.plots.draw(vis_args, plane, filename=filename)

    def info(self):
        """Prints out a summary of the data available about the
        MultiStageRocket.

        Returns
        -------
        None
        """
        self.prints.all()

    def all_info(self):
        """Prints out all data and graphs available about the
        MultiStageRocket.

        Returns
        -------
        None
        """
        self.info()
        self.plots.all()


def _check_stages(stages):
    """Raise for a stack of stages Mission could not fly as described."""
    if not stages:
        raise ValueError("A MultiStageRocket needs at least one stage.")
    names = [stage.name for stage in stages]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(
            f"Stage names must be unique, but {duplicates} appear more than "
            "once. Body names key Mission's results and place each stage in "
            "the stack."
        )
    orientations = {stage.rocket.coordinate_system_orientation for stage in stages}
    if len(orientations) > 1:
        raise ValueError(
            "Every stage must share one coordinate_system_orientation, got "
            f"{sorted(orientations)}: stages are composed in one shared frame, "
            "which stages whose axes point opposite ways cannot share."
        )
    first = stages[0]
    if first.ignition is not None or first.ignition_delay != 0:
        raise ValueError(
            f"Stage {first.name!r}: the first stage ignites at liftoff, so it "
            "cannot take an ignition Event or an ignition_delay."
        )
    if stages[-1].separation is not None:
        raise ValueError(
            f"Stage {stages[-1].name!r} is the top stage, so nothing sits above "
            "it to separate from; remove its separation Event."
        )
