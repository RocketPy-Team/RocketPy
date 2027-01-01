"""The launch vehicle that stacks stages, which carry payloads."""

from rocketpy.plots.multi_stage_rocket_plots import _MultiStageRocketPlots
from rocketpy.prints.multi_stage_rocket_prints import _MultiStageRocketPrints
from rocketpy.rocket.aero_surface.aero_coefficient import AeroCoefficient
from rocketpy.rocket.aero_surface.generic_surface import GenericSurface
from rocketpy.rocket.multistage._helpers import build_flight_rocket
from rocketpy.rocket.multistage.stage import Stage


class MultiStageRocket:
    """A launch vehicle made of stages stacked on top of each other, and
    the payloads they carry.

    Each stage is a complete Rocket, and a payload is put aboard the Rocket
    of the stage that carries it with ``Rocket.add_deployable``. For every
    configuration of stages and payloads that flies together during a mission,
    MultiStageRocket builds one Rocket that Flight can fly: it adds up their
    masses, centers of mass and inertias, keeps the motor of the bottom
    stage, and places every stage's aerodynamic surfaces at their position
    in the stack. A stage flying alone with every payload of its Rocket
    aboard flies as its own Rocket. The aerodynamics of any configuration can be set
    with :meth:`set_aerodynamics`, and the Rocket of a configuration is given by
    :meth:`configuration`. Mission uses it to fly each part of the mission.

    Attributes
    ----------
    MultiStageRocket.stages : list of Stage
        The stages, from the bottom of the stack to the top.
    MultiStageRocket.deployables : list of Deployable
        The payloads aboard the stages' Rockets, from the bottom stage to
        the top, each stage's in the order they were added.
    MultiStageRocket.aerodynamics : dict
        What :meth:`set_aerodynamics` was given for each configuration of stages:
        the configuration's stage names, bottom first, as a tuple, mapped to a dict
        of its ``power_off_drag``, ``power_on_drag`` and ``full_body``.
    MultiStageRocket.name : str
        Name of the vehicle.
    MultiStageRocket.plots : _MultiStageRocketPlots
        The vehicle's plots, e.g. ``vehicle.plots.draw()``.
    MultiStageRocket.prints : _MultiStageRocketPrints
        The vehicle's printed summaries, e.g. ``vehicle.prints.all()``.
    """

    def __init__(self, stages, name="MultiStageRocket"):
        """Initialize the vehicle from its stages.

        Parameters
        ----------
        stages : list of Stage
            The stages, from the bottom of the stack to the top: the first
            one ignites at liftoff and the last one never separates. Each
            stage sits at its ``position`` in the vehicle, whose coordinate
            system has the ``coordinate_system_orientation`` of the first
            stage's Rocket. The other stages' Rockets may use either one. The
            payloads are the ones aboard the stages' Rockets, so put them
            aboard before building the MultiStageRocket. A single
            Rocket, with or without payloads, needs no MultiStageRocket:
            Mission flies it as it is.
        name : str, optional
            Name of the vehicle. Default "MultiStageRocket".

        Returns
        -------
        None
        """
        self.stages = list(stages)
        self._check_stages()
        self.aerodynamics = {}
        self.name = name
        self.plots = _MultiStageRocketPlots(self)
        self.prints = _MultiStageRocketPrints(self)

    @property
    def deployables(self):
        """The payloads aboard the stages' Rockets, bottom stage first."""
        return [
            deployable
            for stage in self.stages
            for deployable, _ in stage.rocket.deployables
        ]

    def set_aerodynamics(
        self, *stage_names, power_off_drag=None, power_on_drag=None, full_body=None
    ):
        """Set the aerodynamics of one configuration of stages that flies together,
        in place of the ones worked out from its stages.

        A configuration is one stage alone, or stages next to each other in the
        stack. Which configurations fly depends on the order in which the stages
        separate. A vehicle whose stages separate from the bottom up flies
        each stage with every stage above it, and each stage that
        separated, alone. A configuration
        whose aerodynamics are not set keeps its default: a stage alone
        flies with the aerodynamics of its own Rocket, and a stack with the
        surfaces of its stages, each at its place, and the sum of their
        drag, each stage's weighted by its cross-section area relative to
        the stack's. That sum leaves out the interference between the
        stages, such as a booster's open top once the stage above it has
        separated, which this method can make up for.

        Parameters
        ----------
        *stage_names : str
            The names of the stages of the configuration, e.g.
            ``set_aerodynamics("booster", "sustainer", ...)`` for the full
            stack of a two-stage vehicle, or
            ``set_aerodynamics("booster", ...)`` for the booster falling
            alone.
        power_off_drag : int, float, callable, string, array, Function, optional
            Drag coefficient of the configuration with its motor off, in place of
            its default. Takes the same inputs as a Rocket's
            ``power_off_drag``. Default None: the default drag, or none
            with a ``full_body``.
        power_on_drag : int, float, callable, string, array, Function, optional
            The same as ``power_off_drag``, with the motor on.
        full_body : GenericSurface or list of GenericSurface, optional
            A model of the whole configuration, in place of every aerodynamic
            surface of its stages but their air brakes, and of its drag, as
            ``Rocket.add_full_body_aerodynamics(..., overwrite=True)`` does
            for a Rocket: a power-on and power-off pair, each with its own
            ``active_during``, is given as a list. It acts at the configuration's
            center of dry mass. Build it with the cross-section area and
            diameter of the configuration's widest stage as its reference area and
            length. A ``power_off_drag`` or ``power_on_drag`` given with it
            is added as the configuration's drag. The control surfaces of the
            stages do nothing while the model replaces them, unless the model
            has a surface with the same name and controls. Default None: the
            surfaces of the configuration's stages.

        Returns
        -------
        None

        Notes
        -----
        Setting the aerodynamics of a configuration again replaces what was set
        for it before. The stages' own Rockets are left as they are.
        """
        stages = self._configuration_stages(stage_names)
        names = [stage.name for stage in stages]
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
        """The Rocket that a configuration of stages flies as, e.g. to draw it or to
        plot its stability.

        It is the Rocket that Mission flies for the configuration from the moment
        it starts flying: with the motor of its bottom stage, the payloads
        its stages carry aboard and the aerodynamics set for it with
        :meth:`set_aerodynamics`. A stage alone, with nothing aboard and
        nothing set, is its own Rocket. A configuration of several stages is a new
        Rocket, in the coordinate system of its bottom stage.

        Parameters
        ----------
        *stage_names : str
            The names of the stages of the configuration, e.g.
            ``vehicle.configuration("booster", "sustainer")``.

        Returns
        -------
        Rocket
        """
        stages = self._configuration_stages(stage_names)
        aboard = tuple(
            deployable for stage in stages for deployable, _ in stage.rocket.deployables
        )
        return self._flight_rocket(stages, aboard)

    def draw(self, vis_args=None, plane=None, *, filename=None):
        """Draws the stacked vehicle in a matplotlib figure: every stage's
        aerodynamic surfaces and motor, with each stage's span and each
        payload's position marked and labeled, in the coordinate system
        of the bottom stage. At least one stage must have an aerodynamic
        surface.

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

    def _check_stages(self):
        """Raise for a stack of stages Mission could not fly as described."""
        for stage in self.stages:
            if not isinstance(stage, Stage):
                raise TypeError(
                    f"Every stage of a MultiStageRocket must be a Stage, got "
                    f"{stage!r}. A single Rocket flies with Mission as it is."
                )
        if not self.stages:
            raise ValueError("A MultiStageRocket needs at least one stage.")
        names = [body.name for body in (*self.stages, *self.deployables)]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(
                f"The names of the stages and of the payloads aboard them must be "
                f"unique, but {duplicates} appear more than once. Body names key "
                "Mission's results and place each stage in the stack."
            )
        first = self.stages[0]
        if first.ignition is not None or first.ignition_delay != 0:
            raise ValueError(
                f"Stage {first.name!r}: the first stage ignites at liftoff, so it "
                "cannot take an ignition Event or an ignition_delay."
            )

    def _configuration_stages(self, stage_names):
        """The stages ``stage_names`` names, bottom first, if they are a
        configuration that can fly: one stage, or stages next to each other.
        """
        stage_names = list(stage_names)
        if not stage_names:
            raise ValueError("A configuration of stages needs at least one stage.")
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
                f"Stages {repeated} appear more than once in {stage_names}."
            )
        indices = sorted(known.index(name) for name in stage_names)
        if indices != list(range(indices[0], indices[-1] + 1)):
            raise ValueError(
                f"Stages {stage_names} never fly together: a configuration is one "
                "stage alone, or stages next to each other in the stack."
            )
        return tuple(self.stages[index] for index in indices)

    def _flight_rocket(
        self, active_stages, carried_deployables=(), unlit=False, *, as_built=False
    ):
        """The Rocket Mission flies for one part of the mission: the configuration
        ``active_stages``, bottom first, with ``carried_deployables`` aboard
        and the aerodynamics set for the configuration, in the coordinate system of
        its bottom stage.

        A lone stage that fires with its own motor, with every payload of its
        Rocket still aboard and nothing replacing its aerodynamics, flies as
        its own Rocket. Every other configuration flies as a new Rocket built from
        its stages' parts (see :mod:`rocketpy.rocket.multistage._helpers`).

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
        as_built : bool, optional
            Whether to leave out what :meth:`set_aerodynamics` stored for
            the configuration, so that the Rocket has the surfaces and the drag
            of its stages. Default False.

        Returns
        -------
        Rocket
        """
        aerodynamics = (
            None
            if as_built
            else self.aerodynamics.get(tuple(stage.name for stage in active_stages))
        )
        bottom = active_stages[0]
        lone = len(active_stages) == 1
        own_payloads = [deployable for deployable, _ in bottom.rocket.deployables]
        all_aboard = len(carried_deployables) == len(own_payloads) and all(
            deployable in carried_deployables for deployable in own_payloads
        )
        if (
            lone
            and all_aboard
            and not unlit
            and bottom._shifted_motor is None
            and aerodynamics is None
        ):
            return bottom.rocket
        # The configuration flies in the coordinate system of its bottom stage
        positions = self._axial_positions
        origin, sign = positions[bottom.name], bottom.rocket._csys
        return build_flight_rocket(
            [
                (stage.rocket, sign * (positions[stage.name] - origin))
                for stage in active_stages
            ],
            None if unlit else bottom._motor,
            [
                (deployable, sign * (positions[deployable.name] - origin))
                for deployable in carried_deployables
            ],
            **(aerodynamics or {}),
        )

    @property
    def _axial_positions(self):
        """How far towards the nose the origin of the Rocket of each stage and
        payload sits from the origin of the first stage's Rocket, in meters,
        by the name of the stage or payload. One measure for every body,
        whichever ``coordinate_system_orientation`` its Rocket uses."""
        first = self.stages[0]
        positions = {}
        for stage in self.stages:
            # Stage positions are given in the first stage's orientation
            positions[stage.name] = first.rocket._csys * (
                stage.position - first.position
            )
            for deployable, position in stage.rocket.deployables:
                positions[deployable.name] = (
                    positions[stage.name] + stage.rocket._csys * position
                )
        return positions
