"""The launch vehicle that stacks stages and carries deployables."""

from rocketpy.plots.multistage_rocket_plots import _MultiStageRocketPlots
from rocketpy.prints.multistage_rocket_prints import _MultiStageRocketPrints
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
            names. Default None: no payloads.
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

    def _deployable_center_of_mass(self, deployable):
        """Center of mass of ``deployable`` aboard, at its own t=0, in the
        vehicle's coordinate system."""
        return (
            self._deployable_offset(deployable)
            + deployable.position
            + deployable.rocket.center_of_mass(0)
        )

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
        ``rocket`` as given, with no stage swapped for its ``free_rocket``,
        in the coordinate system of the bottom stage.

        A lone stage that fires with its own motor, with nothing aboard and
        nothing replacing its drag, flies as its own Rocket. Every other
        group flies as a new Rocket built from its stages' parts (see
        :mod:`rocketpy.rocket.multistage.composition`).
        """
        bottom = active_stages[0]
        lone = len(active_stages) == 1
        overrides = self._drag_overrides(active_stages)
        if (
            lone
            and not carried_deployables
            and not unlit
            and bottom._shifted_motor is None
            and overrides == (None, None)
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
        power_off_drag, power_on_drag = overrides
        return compose(
            parts,
            payloads,
            lone=lone,
            power_off_drag=power_off_drag,
            power_on_drag=power_on_drag,
        )

    def _drag_overrides(self, active_stages):
        """(power_off_drag, power_on_drag) replacing the drag of
        ``active_stages``, each None when it is not replaced. The stack drag
        overrides describe the full stack, not what is left of it after a
        separation."""
        if len(active_stages) != len(self.stages):
            return None, None
        return self.stack_power_off_drag, self.stack_power_on_drag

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
