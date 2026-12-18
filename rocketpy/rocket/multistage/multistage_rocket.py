"""The launch vehicle that stacks stages and carries deployables."""

import numpy as np

from rocketpy.mathutils.vector_matrix import Vector
from rocketpy.motors.empty_motor import EmptyMotor
from rocketpy.plots.multistage_rocket_plots import _MultiStageRocketPlots
from rocketpy.prints.multistage_rocket_prints import _MultiStageRocketPrints
from rocketpy.rocket.multistage.deployable import Deployable
from rocketpy.rocket.multistage.stage import Stage
from rocketpy.rocket.rocket import Rocket
from rocketpy.tools import parallel_axis_theorem_from_com


class MultiStageRocket:
    """A launch vehicle made of stages stacked on top of each other, and
    the payloads it carries.

    Each stage is a complete Rocket. For every group of stages and
    payloads that flies together during a mission, MultiStageRocket builds
    one Rocket that Flight can fly: it adds up their masses, centers of
    mass and inertias, keeps the motor of the bottom stage, and places
    every stage's aerodynamic surfaces at their position in the stack. A
    stage that is the only stage flying flies as its ``free_rocket``, if
    it has one. Mission uses it to fly each part of the mission.

    Attributes
    ----------
    MultiStageRocket.stages : list of Stage
        The stages, from the bottom of the stack to the top.
    MultiStageRocket.deployables : list of Deployable
        The payloads the vehicle carries, in the order they were added.
    MultiStageRocket.stack_power_off_drag : optional
        Drag coefficient of the full stack with the motor off, if given.
    MultiStageRocket.stack_power_on_drag : optional
        Drag coefficient of the full stack with the motor on, if given.
    MultiStageRocket.name : str
        Name of the vehicle.
    MultiStageRocket.plots : _MultiStageRocketPlots
        The vehicle's plots, e.g. ``vehicle.plots.draw()``.
    MultiStageRocket.prints : _MultiStageRocketPrints
        The vehicle's printed summaries, e.g. ``vehicle.prints.all()``.
    """

    def __init__(
        self,
        stages=None,
        deployables=None,
        stack_power_off_drag=None,
        stack_power_on_drag=None,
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
            names. More can be added later with :meth:`add_deployable`.
            Default None: no payloads.
        stack_power_off_drag : int, float, callable, string, array, Function, optional
            Drag coefficient of the full stack, every stage attached, with
            the motor off. Takes the same inputs as a Rocket's
            ``power_off_drag``. Default None: each stage's own drag curve,
            scaled by its cross-section area relative to the stack's, is
            added up. Whatever flies on after a separation always uses that
            sum over its own stages, and a stage flying alone uses the
            curve of its ``free_rocket``, or of its ``rocket`` if it has
            none. On a single-stage vehicle, the one stage is the full
            stack, so this curve replaces its ``free_rocket``'s.
        stack_power_on_drag : int, float, callable, string, array, Function, optional
            The same as ``stack_power_off_drag``, with the motor on.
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
            for index, stage in enumerate(stages or [])
        ]
        self.deployables = []
        _check_stages(self.stages)
        self.stack_power_off_drag = stack_power_off_drag
        self.stack_power_on_drag = stack_power_on_drag
        self.name = name
        self.plots = _MultiStageRocketPlots(self)
        self.prints = _MultiStageRocketPrints(self)
        for deployable in deployables or []:
            self._add_deployable(deployable)

    def add_deployable(
        self,
        name,
        mass,
        inertia,
        position,
        stage=None,
        free_rocket=None,
        ejection=None,
        separation_delta_v=0.0,
    ):
        """Build a Deployable and put it aboard the vehicle, the same as
        passing it in ``deployables``. The arguments are those of
        :class:`Deployable`.

        Parameters
        ----------
        name : str
            Name of the deployable, e.g. "payload".
        mass : float
            Mass carried aboard, in kg.
        inertia : tuple of float
            Inertia (I11, I22, I33) about its own center of mass, in kg*m^2.
        position : float
            Position of its center of mass in the coordinate system of the
            stage that carries it, in meters.
        stage : str or Stage, optional
            The stage that carries it, by name or as the Stage itself.
            Default None: the top stage.
        free_rocket : Rocket, PointMassRocket, optional
            How it flies once ejected. Default None.
        ejection : Event, optional
            When it is ejected. Default None: it is never released.
        separation_delta_v : float, optional
            Speed, in m/s, at which it and the vehicle push apart at the
            ejection. Default 0.

        Returns
        -------
        Deployable
            The deployable that was added.
        """
        return self._add_deployable(
            Deployable(
                name=name,
                mass=mass,
                inertia=inertia,
                position=position,
                free_rocket=free_rocket,
                ejection=ejection,
                separation_delta_v=separation_delta_v,
                stage=stage,
            )
        )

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
        deployable.stage = self._carrying_stage(deployable.stage)
        self.deployables.append(deployable)
        return deployable

    def _carrying_stage(self, stage):
        """The Stage of this vehicle that ``stage`` names: a Stage, a stage
        name, or None for the top stage.
        """
        if not self.stages:
            raise ValueError("A deployable requires at least one carrier stage.")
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

    def flight_rocket(self, active_stages, carried_deployables=(), unlit=False):
        """Return the single-body Rocket for one part of the mission.

        A single active stage flies as its ``free_rocket``, if it has one.
        With no deployables and no axial offset it uses that Rocket (or its
        own ``rocket``) directly, unless ``unlit`` is set or the stage is
        the whole vehicle and a stack drag override replaces its drag.

        Composes mass, inertia and CoM of the listed stages and
        deployables (parallel axis theorem), attaches the bottom
        (first) active stage's motor, and its parachutes when it is the
        only stage, takes the rail buttons of the lowest active stage that
        has any, and combines the aerodynamic surfaces and drag curves of
        every active stage.

        The bottom stage contributes its structure-only mass/inertia
        (its motor becomes the composed Rocket's own motor). Every
        other active stage is riding along inert - not yet ignited -
        so it contributes its *full* current mass/inertia/CoM (structure
        + motor + full propellant, evaluated at that stage's own t=0)
        as fixed cargo.

        Every position of a stage is shifted by the stage's ``position``,
        so the composed Rocket is in the vehicle's coordinate system.

        Parameters
        ----------
        active_stages : tuple of Stage
            Stages still attached, bottom to top. active_stages[0] is
            the currently firing stage.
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
        if len(active_stages) == 1:
            # The only stage flying flies as its free_rocket, if it has one
            active_stages = (active_stages[0]._flying_alone(),)
        return self._compose(active_stages, carried_deployables, unlit)

    def _compose(self, active_stages, carried_deployables=(), unlit=False):
        """The Rocket of :meth:`flight_rocket`, built from each stage's
        ``rocket`` as given, with no stage swapped for its ``free_rocket``."""
        bottom_rocket = active_stages[0].rocket
        bottom_offset = self._stack_position_of(active_stages[0])
        if self._flies_as_its_own_rocket(active_stages, carried_deployables, unlit):
            return bottom_rocket

        total_mass, center_of_mass = self._compose_mass_and_center_of_mass(
            active_stages, carried_deployables, unlit
        )
        inertia_11, inertia_22, inertia_33 = self._compose_inertia(
            active_stages, carried_deployables, center_of_mass, unlit
        )

        radius = max(stage.rocket.radius for stage in active_stages)
        # The overrides describe the full stack, not what is left of it
        # after a separation.
        full_stack = self._is_full_stack(active_stages)
        power_off_drag = (
            self.stack_power_off_drag
            if full_stack and self.stack_power_off_drag is not None
            else self._derive_stack_drag(active_stages, "power_off_drag", radius)
        )
        power_on_drag = (
            self.stack_power_on_drag
            if full_stack and self.stack_power_on_drag is not None
            else self._derive_stack_drag(active_stages, "power_on_drag", radius)
        )

        composed_rocket = Rocket(
            radius=radius,
            mass=total_mass,
            inertia=(inertia_11, inertia_22, inertia_33),
            power_off_drag=power_off_drag,
            power_on_drag=power_on_drag,
            center_of_mass_without_motor=center_of_mass,
            coordinate_system_orientation=bottom_rocket.coordinate_system_orientation,
        )
        composed_rocket.add_motor(
            EmptyMotor() if unlit else bottom_rocket.motor,
            bottom_rocket.motor_position + bottom_offset,
        )
        self._add_rail_buttons(composed_rocket, active_stages)
        # A stage's parachutes fly only once it flies alone, payloads aboard
        # or not: a booster's drogue stays packed under the stage above it.
        if len(active_stages) == 1:
            composed_rocket.parachutes = [
                parachute._copy_for_flight() for parachute in bottom_rocket.parachutes
            ]
        for stage in active_stages:
            offset = self._stack_position_of(stage)
            for surface, position, *_ in stage.rocket.aerodynamic_surfaces:
                shifted_position = (
                    position
                    if offset == 0.0
                    else Vector([position.x, position.y, position.z + offset])
                )
                # add_surfaces, not aerodynamic_surfaces.add, so the stack
                # gets every check a Rocket makes (e.g. controllables whose
                # names clash across stages). The center of pressure, the
                # margins and surfaces_cp_to_cdm are rebuilt by the Rocket
                # itself whenever its surfaces change.
                composed_rocket.add_surfaces(surface, shifted_position)

        return composed_rocket

    def _flies_as_its_own_rocket(self, active_stages, carried_deployables, unlit):
        """Whether a single lit stage flies with nothing changed, so that
        its own Rocket serves: no deployables, no stack offset and, if it is
        the whole vehicle, no stack drag overrides.
        """
        overridden = self._is_full_stack(active_stages) and (
            self.stack_power_off_drag is not None
            or self.stack_power_on_drag is not None
        )
        return (
            len(active_stages) == 1
            and not carried_deployables
            and not unlit
            and self._stack_position_of(active_stages[0]) == 0
            and not overridden
        )

    def _is_full_stack(self, active_stages):
        """Whether ``active_stages`` is every stage of the vehicle, the
        configuration the stack drag overrides describe.
        """
        return len(active_stages) == len(self.stages)

    def _add_rail_buttons(self, composed_rocket, active_stages):
        """Give ``composed_rocket`` the rail buttons of the lowest active
        stage that has any, shifted by that stage's stack offset.

        A Rocket rides the rail on one pair of rail buttons, and the lowest
        pair is the one that decides how the stack leaves the rail: it is
        guided until its second lowest button leaves, then pivots on the
        lowest. With every stage stacked above the one below it, those are
        the two buttons of the lowest stage that has any.
        """
        rail_stages = [
            stage for stage in active_stages if len(stage.rocket.rail_buttons)
        ]
        if not rail_stages:
            return
        stage = rail_stages[0]
        offset = self._stack_position_of(stage)
        for buttons, position in stage.rocket.rail_buttons:
            composed_rocket.rail_buttons.add(buttons, position + Vector([0, 0, offset]))

    def _compose_mass_and_center_of_mass(self, active_stages, deployables, unlit=False):
        """Total structural mass and its center, without the bottom
        stage's motor (attached separately by the caller) unless the
        stack is ``unlit``. Every position is shifted by its stage's
        ``position``.
        """
        total_mass = 0.0
        weighted_com = 0.0
        if not unlit:
            bottom_rocket = active_stages[0].rocket
            bottom_offset = self._stack_position_of(active_stages[0])
            total_mass = bottom_rocket.mass
            weighted_com = bottom_rocket.mass * (
                bottom_rocket.center_of_mass_without_motor + bottom_offset
            )
        for stage in _inert_stages(active_stages, unlit):
            offset = self._stack_position_of(stage)
            stage_mass = stage.rocket.total_mass(0)
            total_mass += stage_mass
            weighted_com += stage_mass * (stage.rocket.center_of_mass(0) + offset)
        for deployable in deployables:
            offset = self._deployable_offset(deployable)
            total_mass += deployable.mass
            weighted_com += deployable.mass * (deployable.position + offset)
        return total_mass, weighted_com / total_mass

    def _compose_inertia(self, active_stages, deployables, center_of_mass, unlit=False):
        """I_11/I_22/I_33 about ``center_of_mass``, via the parallel axis
        theorem, matching the mass composition in
        ``_compose_mass_and_center_of_mass`` (including stack offsets).
        """
        inertia_11 = inertia_22 = inertia_33 = 0.0
        if not unlit:
            bottom_rocket = active_stages[0].rocket
            bottom_offset = self._stack_position_of(active_stages[0])
            bottom_distance = center_of_mass - (
                bottom_rocket.center_of_mass_without_motor + bottom_offset
            )
            inertia_11 = parallel_axis_theorem_from_com(
                bottom_rocket.I_11_without_motor, bottom_rocket.mass, bottom_distance
            )
            inertia_22 = parallel_axis_theorem_from_com(
                bottom_rocket.I_22_without_motor, bottom_rocket.mass, bottom_distance
            )
            inertia_33 = bottom_rocket.I_33_without_motor
        for stage in _inert_stages(active_stages, unlit):
            offset = self._stack_position_of(stage)
            stage_mass = stage.rocket.total_mass(0)
            distance = center_of_mass - (stage.rocket.center_of_mass(0) + offset)
            own_11, own_22, own_33 = _inertia_about_center_of_mass(stage.rocket)
            inertia_11 += parallel_axis_theorem_from_com(own_11, stage_mass, distance)
            inertia_22 += parallel_axis_theorem_from_com(own_22, stage_mass, distance)
            inertia_33 += own_33
        for deployable in deployables:
            offset = self._deployable_offset(deployable)
            distance = center_of_mass - (deployable.position + offset)
            inertia_11 += parallel_axis_theorem_from_com(
                deployable.inertia[0], deployable.mass, distance
            )
            inertia_22 += parallel_axis_theorem_from_com(
                deployable.inertia[1], deployable.mass, distance
            )
            inertia_33 += deployable.inertia[2]
        return inertia_11, inertia_22, inertia_33

    def _derive_stack_drag(self, active_stages, attr_name, stack_radius):
        """Default stack drag curve: each stage's own curve, rescaled by
        its own reference area and summed, referenced to the stack area.
        Documented approximation: ignores interstage interference.
        """
        stack_area = np.pi * stack_radius**2
        combined = None
        for stage in active_stages:
            stage_rocket = stage.rocket
            scaled = getattr(stage_rocket, attr_name) * (stage_rocket.area / stack_area)
            combined = scaled if combined is None else combined + scaled
        return combined

    def draw(self, vis_args=None, plane=None, *, filename=None):
        """Draws the stacked vehicle in a matplotlib figure: every stage's
        aerodynamic surfaces and motor, with each stage's span and each
        deployable's position marked and labeled. At least one stage must
        have an aerodynamic surface.

        Parameters
        ----------
        vis_args : dict, optional
            Determines the visual aspects when drawing the vehicle, with the
            same keys as :meth:`rocketpy.Rocket.draw`. If None, the defaults
            of ``Rocket.draw`` are used.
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


def _inertia_about_center_of_mass(rocket):
    """(I_11, I_22, I_33) of ``rocket`` at its own t=0, about its center of
    mass. ``Rocket.I_11`` and ``I_22`` are about its center of dry mass,
    which differs from its center of mass while it carries propellant."""
    mass = rocket.total_mass(0)
    shift = mass * (rocket.center_of_mass(0) - rocket.center_of_dry_mass_position) ** 2
    return rocket.I_11(0) - shift, rocket.I_22(0) - shift, rocket.I_33(0)


def _inert_stages(active_stages, unlit):
    """The stages riding along not yet ignited: all of them when the stack
    is unlit, otherwise every stage above the firing bottom one.
    """
    return active_stages if unlit else active_stages[1:]


def _check_stages(stages):
    """Raise for a stack of stages Mission could not fly as described."""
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
    if stages and stages[-1].separation is not None:
        raise ValueError(
            f"Stage {stages[-1].name!r} is the top stage, so nothing sits above "
            "it to separate from; remove its separation Event."
        )
