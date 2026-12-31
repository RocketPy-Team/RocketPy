"""Defines the StochasticRocket class."""

import warnings
from copy import deepcopy
from math import isclose

from rocketpy.exceptions import StochasticTypeError, StochasticValueError
from rocketpy.mathutils.vector_matrix import Vector
from rocketpy.motors.empty_motor import EmptyMotor
from rocketpy.motors.motor import GenericMotor, Motor
from rocketpy.motors.solid_motor import SolidMotor
from rocketpy.rocket.aero_surface import (
    AirBrakes,
    BodyTube,
    EllipticalFins,
    FreeFormFins,
    NoseCone,
    RailButtons,
    Tail,
    TrapezoidalFins,
)
from rocketpy.rocket.components import Components
from rocketpy.rocket.parachute import Parachute
from rocketpy.rocket.rocket import Rocket
from rocketpy.stochastic.stochastic_generic_motor import StochasticGenericMotor
from rocketpy.stochastic.stochastic_motor_model import StochasticMotorModel
from rocketpy.tools import _seed_sequence_from, _seed_sequence_to_int

from .stochastic_aero_surfaces import (
    StochasticAirBrakes,
    StochasticBodyTube,
    StochasticEllipticalFins,
    StochasticFreeFormFins,
    StochasticNoseCone,
    StochasticRailButtons,
    StochasticTail,
    StochasticTrapezoidalFins,
)
from .stochastic_model import _OMITTED, StochasticModel
from .stochastic_parachute import StochasticParachute
from .stochastic_solid_motor import StochasticSolidMotor

# TODO: Private methods of this class should be double underscored

# Surfaces with a stochastic version, which is added with the ``add_*`` methods
_DISPERSED_SURFACES = (NoseCone, TrapezoidalFins, EllipticalFins, Tail, BodyTube)


class StochasticRocket(StochasticModel):
    """A Stochastic Rocket class that inherits from StochasticModel.

    See Also
    --------
    :ref:`stochastic_model` and :class:`Rocket <rocketpy.Rocket>`

    Attributes
    ----------
    obj : Rocket
        The Rocket object to be used as a base for the Stochastic rocket.
    motors : Components
        A Components instance containing all the motors of the rocket.
    aerodynamic_surfaces : Components
        A Components instance containing all the aerodynamic surfaces of the
        rocket.
    rail_buttons : Components
        A Components instance containing all the rail buttons of the rocket.
    parachutes : list of StochasticParachute
        A list of StochasticParachute instances containing all the parachutes of
        the rocket.
    radius : tuple, list, int, float
        The radius of the rocket.
    mass : tuple, list, int, float
        The mass of the rocket.
    inertia_11 : tuple, list, int, float
        The inertia of the rocket around the x axis.
    inertia_22 : tuple, list, int, float
        The inertia of the rocket around the y axis.
    inertia_33 : tuple, list, int, float
        The inertia of the rocket around the z axis.
    inertia_12 : tuple, list, int, float
        The inertia of the rocket around the xy axis.
    inertia_13 : tuple, list, int, float
        The inertia of the rocket around the xz axis.
    inertia_23 : tuple, list, int, float
        The inertia of the rocket around the yz axis.
    power_off_drag : list
        The power off drag curves to choose from. By default, the rocket's own
        ``power_off_drag_7d``, with every variable it depends on.
    power_on_drag : list
        The power on drag curves to choose from. By default, the rocket's own
        ``power_on_drag_7d``.
    power_off_drag_factor : tuple, list, int, float
        The power off drag factor of the rocket.
    power_on_drag_factor : tuple, list, int, float
        The power on drag factor of the rocket.
    center_of_mass_without_motor : tuple, list, int, float
        The center of mass of the rocket without the motor.
    coordinate_system_orientation : list[str]
        The orientation of the coordinate system of the rocket. This attribute
        can not be a randomized.

    Notes
    -----
    The rocket's ``stability_phase`` and ``length`` are kept as they are.
    Surfaces with no stochastic version yet, the ones built from their own
    coefficients (``GenericSurface`` and its linear and controllable versions),
    the free-form fins and the individual fins, are added to every generated
    rocket unchanged, at their position. So are the rocket's effectors and
    payloads, and a copy of each of its controllers and sensors: every
    generated rocket flies the same control loop, with its own measurements.
    The rocket's ``mass`` and inertia are its structure's, without the
    payloads aboard, which count on top of them.
    """

    def __init__(
        self,
        rocket,
        radius=None,
        mass=None,
        inertia_11=None,
        inertia_22=None,
        inertia_33=None,
        inertia_12=None,
        inertia_13=None,
        inertia_23=None,
        power_off_drag=None,
        power_on_drag=None,
        power_off_drag_factor=(1, 0),
        power_on_drag_factor=(1, 0),
        center_of_mass_without_motor=None,
    ):
        """Initializes the Stochastic Rocket class.

        See Also
        --------
        :ref:`stochastic_model`

        Parameters
        ----------
        rocket : Rocket
            The Rocket object to be used as a base for the Stochastic rocket.
        radius : int, float, tuple, list, optional
            The radius of the rocket.
        mass : int, float, tuple, list, optional
            The mass of the rocket.
        inertia_11 : int, float, tuple, list, optional
            The inertia of the rocket around the x axis.
        inertia_22 : int, float, tuple, list, optional
            The inertia of the rocket around the y axis.
        inertia_33 : int, float, tuple, list, optional
            The inertia of the rocket around the z axis.
        inertia_12 : int, float, tuple, list, optional
            The inertia of the rocket around the xy axis.
        inertia_13 : int, float, tuple, list, optional
            The inertia of the rocket around the xz axis.
        inertia_23 : int, float, tuple, list, optional
            The inertia of the rocket around the yz axis.
        power_off_drag : list, optional
            Drag curves to choose from, in any form the ``Rocket`` accepts
            (CSV paths, lists of points, Functions, AeroCoefficients or
            functions). Default is the rocket's own ``power_off_drag_7d``.
        power_on_drag : list, optional
            Drag curves to choose from, as ``power_off_drag``. Default is the
            rocket's own ``power_on_drag_7d``.
        power_off_drag_factor : int, float, tuple, list, optional
            The power off drag factor of the rocket. This represents a factor
            that multiplies the power off drag curve.
        power_on_drag_factor : int, float, tuple, list, optional
            The power on drag factor of the rocket. This represents a factor
            that multiplies the power on drag curve.
        center_of_mass_without_motor : int, float, tuple, list, optional
            The center of mass of the rocket without the motor.
        """
        # TODO: mention that these factors are validated differently
        # The rocket's ``power_off_drag`` is its Mach-only view; the simulation
        # uses the full coefficient, so that is the default.
        power_off_drag = power_off_drag or [rocket.power_off_drag_7d]
        power_on_drag = power_on_drag or [rocket.power_on_drag_7d]
        self._validate_1d_array_like("power_off_drag", power_off_drag)
        self._validate_1d_array_like("power_on_drag", power_on_drag)
        self.motors = Components()
        self.aerodynamic_surfaces = Components()
        self.rail_buttons = Components()
        self.air_brakes = []
        self._air_brake_controllers = []
        self.parachutes = []
        self.__components_map = {}
        super().__init__(
            obj=rocket,
            radius=radius,
            mass=mass,
            I_11_without_motor=inertia_11,
            I_22_without_motor=inertia_22,
            I_33_without_motor=inertia_33,
            I_12_without_motor=inertia_12,
            I_13_without_motor=inertia_13,
            I_23_without_motor=inertia_23,
            power_off_drag=power_off_drag,
            power_on_drag=power_on_drag,
            power_off_drag_factor=power_off_drag_factor,
            power_on_drag_factor=power_on_drag_factor,
            center_of_mass_without_motor=center_of_mass_without_motor,
            coordinate_system_orientation=None,
        )
        # Kept from here on, as the nominal value of any other input is
        for name in self._ECCENTRICITIES:
            self._nominal(name)

    _ECCENTRICITIES = (
        "cp_eccentricity_x",
        "cp_eccentricity_y",
        "thrust_eccentricity_x",
        "thrust_eccentricity_y",
        "cm_eccentricity_x",
        "cm_eccentricity_y",
    )

    # Nested stochastic objects, in spawn order. A collection's stream is
    # addressed by where its name falls in the two tuples read end to end, so
    # appending to the first one moves every name in the second.
    _POSITIONED_COLLECTIONS = ("aerodynamic_surfaces", "motors", "rail_buttons")
    _PLAIN_COLLECTIONS = ("parachutes", "air_brakes")

    @classmethod
    def _stochastic_collections(cls):
        """The names of every attribute holding nested stochastic objects."""
        return cls._POSITIONED_COLLECTIONS + cls._PLAIN_COLLECTIONS

    def _validate_new_component(self, component):
        """Reject a stochastic wrapper that is already on this rocket.

        Stored twice, both entries draw in turn from one generator instead
        of independently (and a parachute's pressure-noise seed, derived
        from the wrapper seed and name, is identical), and a positioned
        wrapper keeps only its second position. Two components need two
        wrappers; wrapping the same deterministic object twice is fine.
        Sharing a wrapper between rockets is not enforced here.

        Raises
        ------
        StochasticValueError
            If the wrapper is already stored on this rocket.
        """
        stored = []
        for name in self._POSITIONED_COLLECTIONS:
            stored.extend(entry.component for entry in getattr(self, name))
        for name in self._PLAIN_COLLECTIONS:
            stored.extend(getattr(self, name))
        if any(component is other for other in stored):
            raise StochasticValueError(
                "This stochastic component is already added to the rocket. "
                "One stochastic wrapper belongs to one component: create a "
                "separate wrapper for the second component instead of "
                "adding the same wrapper twice."
            )

    def _set_stochastic(self, seed=None):
        """Set the stochastic attributes for Components, positions and
        inputs.

        Each component takes its own child of its collection's root, so
        components stay independent and one seed still reproduces the rocket.
        The body keeps the seed as given, and a collection has a root of its
        own, so adding a fin does not move every parachute.

        Parameters
        ----------
        seed : int, optional
            Seed for the random number generator.
        """
        super()._set_stochastic(seed)
        names = self._stochastic_collections()
        roots = dict(zip(names, _seed_sequence_from(seed).spawn(len(names))))
        for name in self._POSITIONED_COLLECTIONS:
            setattr(
                self, name, self.__reset_components(getattr(self, name), roots[name])
            )
        for name in self._PLAIN_COLLECTIONS:
            for component in getattr(self, name):
                component._set_stochastic(
                    _seed_sequence_to_int(roots[name].spawn(1)[0])
                )
                component._configured_seed = None

    def __reset_components(self, components, root):
        """Creates a new Components whose stochastic structures
        and their positions are reset.

        Parameters
        ----------
        components : Components
            The components which contains the stochastic structure that
            will be used to create the new components.
        root : numpy.random.SeedSequence
            The reseed's root. Each component takes its own spawned child.

        Returns
        -------
        new_components : Components
            A components whose stochastic structure and position match the
            input component but are reset. Ideally, it should replace the
            input component.
        """
        new_components = Components()
        for stochastic_obj, _ in components:
            stochastic_obj_position_info = self.__components_map[stochastic_obj]
            stochastic_obj._set_stochastic(_seed_sequence_to_int(root.spawn(1)[0]))
            stochastic_obj._configured_seed = None
            new_components.add(
                stochastic_obj,
                self._validate_position(stochastic_obj, stochastic_obj_position_info),
            )
        return new_components

    def add_motor(self, motor, position=None):
        """Adds a stochastic motor to the stochastic rocket. If a motor is
        already present, it will be replaced.

        Parameters
        ----------
        motor : StochasticMotor or Motor
            The motor to be added to the stochastic rocket. Only
            ``SolidMotor`` and ``GenericMotor`` are supported directly. For other
            motor types, build an approximate ``GenericMotor`` from the thrust
            curve and chamber geometry as a workaround.
        position : tuple, list, int, float, optional
            The position of the motor.

        Raises
        ------
        StochasticTypeError
            If ``motor`` is not a supported motor type, or ``position`` has an
            invalid type.
        StochasticValueError
            If ``position`` is invalid, or the input rocket has no motor to
            take the nominal position from.
        """
        # checks if input is a Motor
        if not isinstance(motor, (Motor, StochasticMotorModel)):
            raise StochasticTypeError("`motor` must be a StochasticMotor or Motor type")
        if isinstance(motor, Motor):
            # TODO implement HybridMotor and LiquidMotor stochastic models
            if isinstance(motor, SolidMotor):
                motor = StochasticSolidMotor(solid_motor=motor)
            elif isinstance(motor, GenericMotor):
                motor = StochasticGenericMotor(generic_motor=motor)
            else:
                raise StochasticTypeError(
                    f"`motor` of type {type(motor).__name__} is not supported by "
                    "StochasticRocket; the supported motor types are SolidMotor "
                    "and GenericMotor. As a workaround, build an approximate "
                    "GenericMotor from its thrust curve and chamber geometry."
                )
        validated_position = self._validate_position(motor, position)
        # reset only after the input is accepted, so a rejected add_motor keeps
        # the motor that was already present
        if len(self.motors) > 0:
            warnings.warn(
                "Only one motor can be added to the stochastic rocket. "
                "The previous motor will be replaced."
            )
            self.motors = Components()
        self.__components_map[motor] = position
        self.motors.add(motor, validated_position)

    def _add_surfaces(self, surfaces, positions, type_, stochastic_type, error_message):
        """Adds a stochastic aerodynamic surface to the stochastic rocket. If
        an aerodynamic surface is already present, it will be replaced.

        Parameters
        ----------
        surfaces : StochasticAeroSurface or AeroSurface
            The aerodynamic surface to be added to the stochastic rocket.
        positions : tuple, list, int, float, optional
            The position of the aerodynamic surface.
        type_ : type
            The type of the aerodynamic surface to be added to the stochastic
            rocket.
        stochastic_type : type
            The type of the stochastic aerodynamic surface to be added to the
            stochastic rocket.
        error_message : str
            The error message to be raised if the input is not of the correct
            type.
        """
        if not isinstance(surfaces, (type_, stochastic_type)):
            raise StochasticTypeError(error_message)
        if isinstance(surfaces, type_):
            # Positionally: the stochastic classes each name this first
            # parameter after their own surface (`nosecone`, `tail`, ...), so
            # there is no one keyword that reaches all of them.
            surfaces = stochastic_type(surfaces)
        self._validate_new_component(surfaces)
        self.__components_map[surfaces] = positions
        self.aerodynamic_surfaces.add(
            surfaces, self._validate_position(surfaces, positions)
        )

    def add_nose(self, nose, position=None):
        """Adds a stochastic nose cone to the stochastic rocket.

        Parameters
        ----------
        nose : StochasticNoseCone or NoseCone
            The nose cone to be added to the stochastic rocket.
        position : tuple, list, int, float, optional
            The position of the nose cone.

        Raises
        ------
        StochasticValueError
            If the same stochastic wrapper is already added to the rocket.
        """
        self._add_surfaces(
            surfaces=nose,
            positions=position,
            type_=NoseCone,
            stochastic_type=StochasticNoseCone,
            error_message="`nose` must be of NoseCone or StochasticNoseCone type",
        )

    def add_trapezoidal_fins(self, fins, position=None):
        """Adds a stochastic trapezoidal fins to the stochastic rocket.

        Parameters
        ----------
        fins : StochasticTrapezoidalFins or TrapezoidalFins
            The trapezoidal fins to be added to the stochastic rocket.
        position : tuple, list, int, float, optional
            The position of the trapezoidal fins.

        Raises
        ------
        StochasticValueError
            If the same stochastic wrapper is already added to the rocket.
        """
        self._add_surfaces(
            fins,
            position,
            TrapezoidalFins,
            StochasticTrapezoidalFins,
            "`fins` must be of TrapezoidalFins or StochasticTrapezoidalFins type",
        )

    def add_elliptical_fins(self, fins, position=None):
        """Adds a stochastic elliptical fins to the stochastic rocket.

        Parameters
        ----------
        fins : StochasticEllipticalFins or EllipticalFins
            The elliptical fins to be added to the stochastic rocket.
        position : tuple, list, int, float, optional
            The position of the elliptical fins.

        Raises
        ------
        StochasticValueError
            If the same stochastic wrapper is already added to the rocket.
        """
        self._add_surfaces(
            fins,
            position,
            EllipticalFins,
            StochasticEllipticalFins,
            "`fins` must be of EllipticalFins or StochasticEllipticalFins type",
        )

    def add_free_form_fins(self, fins, position=None):
        """Adds a stochastic free form fins to the stochastic rocket.

        Parameters
        ----------
        fins : StochasticFreeFormFins or FreeFormFins
            The free form fins to be added to the stochastic rocket.
        position : tuple, list, int, float, optional
            The position of the free form fins.

        Raises
        ------
        StochasticValueError
            If the same stochastic wrapper is already added to the rocket.
        """
        self._add_surfaces(
            fins,
            position,
            FreeFormFins,
            StochasticFreeFormFins,
            "`fins` must be of FreeFormFins or StochasticFreeFormFins type",
        )

    def add_tail(self, tail, position=None):
        """Adds a stochastic tail to the stochastic rocket.

        Parameters
        ----------
        tail : StochasticTail or Tail
            The tail to be added to the stochastic rocket.
        position : tuple, list, int, float, optional
            The position of the tail.

        Raises
        ------
        StochasticValueError
            If the same stochastic wrapper is already added to the rocket.
        """
        self._add_surfaces(
            tail,
            position,
            Tail,
            StochasticTail,
            "`tail` must be of Tail or StochasticTail type",
        )

    def add_body_tube(self, body_tube, position=None):
        """Adds a stochastic body tube to the stochastic rocket.

        Parameters
        ----------
        body_tube : StochasticBodyTube or BodyTube
            The body tube to be added to the stochastic rocket.
        position : tuple, list, int, float, optional
            The position of the body tube.
        """
        self._add_surfaces(
            body_tube,
            position,
            BodyTube,
            StochasticBodyTube,
            "`body_tube` must be of BodyTube or StochasticBodyTube type",
        )

    def add_parachute(self, parachute):
        """Adds a stochastic parachute to the stochastic rocket.

        Parameters
        ----------
        parachute : StochasticParachute or Parachute
            The parachute to be added to the stochastic rocket.

        Raises
        ------
        StochasticValueError
            If the same stochastic wrapper is already added to the rocket.
        """
        # checks if input is a StochasticParachute type
        if not isinstance(parachute, (Parachute, StochasticParachute)):
            raise StochasticTypeError(
                "`parachute` must be of Parachute or StochasticParachute type"
            )
        if isinstance(parachute, Parachute):
            parachute = StochasticParachute(parachute=parachute)
        self._validate_new_component(parachute)
        self.parachutes.append(parachute)

    def set_rail_buttons(
        self,
        rail_buttons,
        lower_button_position=None,
    ):
        """Sets the rail buttons of the stochastic rocket.

        Like ``Rocket.set_rail_buttons``, this is a setter: calling it
        again replaces the previous buttons, so the same wrapper can be
        set again to move them.

        Parameters
        ----------
        rail_buttons : StochasticRailButtons or RailButtons
            The rail buttons to be added to the stochastic rocket.
        lower_button_position : tuple, list, int, float, optional
            The position of the lower button.
        """
        if not isinstance(rail_buttons, (StochasticRailButtons, RailButtons)):
            raise StochasticTypeError(
                "`rail_buttons` must be of RailButtons or StochasticRailButtons type"
            )
        if isinstance(rail_buttons, RailButtons):
            rail_buttons = StochasticRailButtons(rail_buttons=rail_buttons)
        position = self._validate_position(rail_buttons, lower_button_position)
        self.__components_map[rail_buttons] = lower_button_position
        self.rail_buttons = Components()
        self.rail_buttons.add(rail_buttons, position)

    def add_air_brakes(self, air_brakes, controller):
        """Adds an air brake to the stochastic rocket.

        Parameters
        ----------
        air_brakes : StochasticAirBrakes or Airbrakes
            The air brake to be added to the stochastic rocket. Without this
            call, every sampled rocket flies the rocket's air brakes as they
            are, not dispersed.
        controller : Controller
            The controller of the air brakes. Every sampled rocket flies a
            copy of each controller of the rocket, so this one is only added
            when it is not already among them, as for air brakes that are not
            on the rocket.

        Raises
        ------
        StochasticValueError
            If the same stochastic wrapper is already added to the rocket.
        """
        if not isinstance(air_brakes, (AirBrakes, StochasticAirBrakes)):
            raise StochasticTypeError(
                "`air_brake` must be of AirBrakes or StochasticAirBrakes type"
            )
        if isinstance(air_brakes, AirBrakes):
            air_brakes = StochasticAirBrakes(air_brakes=air_brakes)
        self._validate_new_component(air_brakes)
        self.air_brakes.append(air_brakes)
        if controller is not None:
            self._air_brake_controllers.append(controller)

    def add_cp_eccentricity(self, x=_OMITTED, y=_OMITTED):
        """Moves line of action of aerodynamic forces to simulate an
        eccentricity in the position of the center of pressure relative
        to the center of dry mass of the rocket.

        Parameters
        ----------
        x : tuple, list, int, float, None, optional
            Distance in meters by which the CP is to be translated in
            the x direction relative to the center of dry mass axial line.
            The x axis is defined according to the body axes coordinate system.
        y : tuple, list, int, float, None, optional
            Distance in meters by which the CP is to be translated in
            the y direction relative to the center of dry mass axial line.
            The y axis is defined according to the body axes coordinate system.


        Calling this again replaces what was configured before. An axis left
        out keeps the setting it already had, while passing ``None`` removes
        it, so that axis is no longer randomized and stays at the value of the
        deterministic rocket.

        Returns
        -------
        self : StochasticRocket
            Object of the StochasticRocket class.
        """
        self.cp_eccentricity_x, self.cp_eccentricity_y = (
            self._reconfigure_stochastic_inputs(
                (("cp_eccentricity_x", x), ("cp_eccentricity_y", y)),
                self._validate_eccentricity,
            )
        )
        return self

    def add_thrust_eccentricity(self, x=_OMITTED, y=_OMITTED):
        """Moves line of action of thrust forces to simulate a
        misalignment of the thrust vector and the center of dry mass.

        Parameters
        ----------
        x : tuple, list, int, float, None, optional
            Distance in meters by which the line of action of the
            thrust force is to be translated in the x direction
            relative to the center of dry mass axial line. The x axis
            is defined according to the body axes coordinate system.
        y : tuple, list, int, float, None, optional
            Distance in meters by which the line of action of the
            thrust force is to be translated in the y direction
            relative to the center of dry mass axial line. The y axis
            is defined according to the body axes coordinate system.


        Calling this again replaces what was configured before. An axis left
        out keeps the setting it already had, while passing ``None`` removes
        it, so that axis is no longer randomized and stays at the value of the
        deterministic rocket.

        Returns
        -------
        self : StochasticRocket
            Object of the StochasticRocket class.
        """
        self.thrust_eccentricity_x, self.thrust_eccentricity_y = (
            self._reconfigure_stochastic_inputs(
                (("thrust_eccentricity_x", x), ("thrust_eccentricity_y", y)),
                self._validate_eccentricity,
            )
        )
        return self

    def _validate_eccentricity(self, eccentricity, position):
        """Validate the eccentricity argument.

        Parameters
        ----------
        eccentricity : str
            The eccentricity to which the position argument refers to.
        position : tuple, list, int, float
            The position argument to be validated.

        Returns
        -------
        tuple or list
            Validated position argument.

        Raises
        ------
        StochasticTypeError, StochasticValueError
            If the position argument does not conform to the specified formats.
        """
        if isinstance(position, tuple):
            return self._validate_tuple(
                eccentricity,
                position,
            )
        elif isinstance(position, (int, float)):
            return self._validate_scalar(
                eccentricity,
                position,
            )
        elif isinstance(position, list):
            return self._validate_list(
                eccentricity,
                position,
            )
        elif position is None:
            position = []
            return self._validate_list(
                eccentricity,
                position,
            )
        else:
            raise StochasticTypeError("`position` must be a tuple, list, int, or float")

    def _validate_position(self, validated_object, position):
        """Validate the position argument.

        Parameters
        ----------
        validated_object : object
            The object to which the position argument refers to.
        position : tuple, list, int, float
            The position argument to be validated.

        Returns
        -------
        tuple or list
            Validated position argument.

        Raises
        ------
        StochasticTypeError, StochasticValueError
            If the position argument does not conform to the specified formats.
        """
        if isinstance(position, tuple):
            return self._validate_tuple(
                "position",
                position,
                getattr=self._create_get_position(validated_object),
            )
        elif isinstance(position, (int, float)):
            return self._validate_scalar(
                "position",
                position,
                getattr=self._create_get_position(validated_object),
            )
        elif isinstance(position, list):
            return self._validate_list(
                "position",
                position,
                getattr=self._create_get_position(validated_object),
            )
        elif position is None:
            position = []
            return self._validate_list(
                "position",
                position,
                getattr=self._create_get_position(validated_object),
            )
        else:
            raise StochasticTypeError("`position` must be a tuple, list, int, or float")

    def _create_get_position(self, validated_object):
        """Create a function to get the nominal position from an object.

        Parameters
        ----------
        validated_object : object
            The object to which the position argument refers to.

        Returns
        -------
        function
            Function to get the nominal position from an object. The function
            must receive two arguments.
        """

        # try to get position from object
        error_msg = (
            "`position` standard deviation was provided but the rocket does "
            f"not have the same {validated_object.obj.__class__.__name__} "
            "to get the nominal position value from."
        )
        # special case for motor stochastic model
        if isinstance(validated_object, (StochasticMotorModel)):

            def get_motor_position(self_object, _):
                if isinstance(self_object.motor, EmptyMotor):
                    raise StochasticValueError(error_msg)
                return self_object.motor_position

            return get_motor_position
        else:
            if isinstance(validated_object, StochasticRailButtons):

                def get_surface_position(self_object, _):
                    surfaces = self_object.rail_buttons.get_tuple_by_type(
                        validated_object.obj.__class__
                    )
                    if len(surfaces) == 0:
                        raise StochasticValueError(error_msg)
                    for surface in surfaces:
                        if surface.component == validated_object.obj:
                            return surface.position
                        else:
                            raise StochasticValueError(error_msg)

            else:

                def get_surface_position(self_object, _):
                    surfaces = self_object.aerodynamic_surfaces.get_tuple_by_type(
                        validated_object.obj.__class__
                    )
                    if len(surfaces) == 0:
                        raise StochasticValueError(error_msg)
                    for surface in surfaces:
                        if surface.component == validated_object.obj:
                            return surface.position
                    raise StochasticValueError(error_msg)

            return get_surface_position

    def _randomize_position(self, position):
        """Randomize a position provided as a tuple or list."""
        if isinstance(position, tuple):
            if isinstance(position[0], Vector):
                # TODO implement randomization for X and Y positions
                return position[-1](position[0].z, position[1])
            return position[-1](position[0], position[1])
        elif isinstance(position, list):
            return self._choose(position)

    # pylint: disable=stop-iteration-return
    def dict_generator(self):
        """Special generator for the rocket class that yields a dictionary with
        the randomly generated input arguments. The dictionary is saved as an
        attribute of the class. The dictionary is generated by looping through
        all attributes of the class and generating a random value for each
        attribute. The random values are generated according to the format of
        each attribute. Tuples are generated using the distribution function
        specified in the tuple. Lists are generated by picking one of their
        values with this model's own seeded generator.

        Parameters
        ----------
        None

        Yields
        -------
        dict
            Dictionary with the randomly generated input arguments.
        """
        generated_dict = next(super().dict_generator())
        generated_dict["motors"] = []
        generated_dict["aerodynamic_surfaces"] = []
        generated_dict["rail_buttons"] = []
        generated_dict["air_brakes"] = []
        generated_dict["parachutes"] = []
        self._record_draw(generated_dict)
        yield generated_dict

    def _create_motor(self, component_stochastic_motor):
        stochastic_motor = component_stochastic_motor.component
        motor = stochastic_motor.create_object()
        position_rnd = self._randomize_position(component_stochastic_motor.position)
        self.last_rnd_dict["motors"].append(stochastic_motor.last_rnd_dict)
        self.last_rnd_dict["motors"][-1]["position"] = position_rnd
        return motor, position_rnd

    def _create_surface(self, component_stochastic_surface):
        stochastic_surface = component_stochastic_surface.component
        surface = stochastic_surface.create_object()
        position_rnd = self._randomize_position(component_stochastic_surface.position)
        self.last_rnd_dict["aerodynamic_surfaces"].append(
            stochastic_surface.last_rnd_dict
        )
        self.last_rnd_dict["aerodynamic_surfaces"][-1]["position"] = Vector(
            [0, 0, position_rnd]
        )
        return surface, position_rnd

    def _create_rail_buttons(self, component_stochastic_rail_buttons):
        stochastic_rail_buttons = component_stochastic_rail_buttons.component
        rail_buttons = stochastic_rail_buttons.create_object()
        lower_button_position_rnd = self._randomize_position(
            component_stochastic_rail_buttons.position
        )
        if isinstance(lower_button_position_rnd, Vector):
            lower_button_position_rnd = lower_button_position_rnd.z
        upper_button_position_rnd = (
            abs(rail_buttons.buttons_distance) * self.obj._csys
            + lower_button_position_rnd
        )
        self.last_rnd_dict["rail_buttons"].append(stochastic_rail_buttons.last_rnd_dict)
        self.last_rnd_dict["rail_buttons"][-1]["lower_button_position"] = (
            lower_button_position_rnd
        )
        self.last_rnd_dict["rail_buttons"][-1]["upper_button_position"] = (
            upper_button_position_rnd
        )
        return rail_buttons, lower_button_position_rnd, upper_button_position_rnd

    def _air_brake_position(self, air_brakes):
        """Return where ``air_brakes`` sit on the base rocket, or its center of
        dry mass when they are not on it."""
        for surface, position in self.obj.aerodynamic_surfaces:
            if surface is air_brakes:
                at_center = self.obj._is_at_center_of_dry_mass(surface)
                return None if at_center else position
        return None

    def _create_air_brake(self, stochastic_air_brake):
        air_brake = stochastic_air_brake.create_object()
        self.last_rnd_dict["air_brakes"].append(stochastic_air_brake.last_rnd_dict)
        return air_brake

    def _create_parachute(self, stochastic_parachute):
        parachute = stochastic_parachute.create_object()
        self.last_rnd_dict["parachutes"].append(stochastic_parachute.last_rnd_dict)
        return parachute

    def _create_eccentricities(self, stochastic_x, stochastic_y, eccentricity):
        # A half that was given is a declared input, so dict_generator has drawn
        # it already; drawing again would spend a second value out of the same
        # stream and move every component position that follows.
        def drawn_once(name, stochastic):
            if name not in self.last_rnd_dict:
                self.last_rnd_dict[name] = self._randomize_position(stochastic)
            return self.last_rnd_dict[name]

        x_rnd = drawn_once(eccentricity + "_x", stochastic_x)
        y_rnd = drawn_once(eccentricity + "_y", stochastic_y)
        return x_rnd, y_rnd

    def _set_eccentricities(self, rocket):
        """Sets the eccentricities of a sampled rocket. One that was not declared
        keeps the input rocket's value, and nothing is drawn for it."""
        for kind in ("cp_eccentricity", "thrust_eccentricity"):
            if hasattr(self, f"{kind}_x"):
                self._create_eccentricities(
                    getattr(self, f"{kind}_x"), getattr(self, f"{kind}_y"), kind
                )
        for name in self._ECCENTRICITIES:
            if name not in self.last_rnd_dict:
                self.last_rnd_dict[name] = self._nominal(name)

        values = [self.last_rnd_dict[name] for name in self._ECCENTRICITIES]
        # CM first: it also sets the CP and thrust eccentricities, to -x and -y
        rocket.add_cm_eccentricity(*values[4:])
        rocket.add_cp_eccentricity(*values[:2])
        rocket.add_thrust_eccentricity(*values[2:4])

    def create_object(self):
        """Creates and returns a Rocket object from the randomly generated input
        arguments.

        Returns
        -------
        rocket : Rocket
            Rocket object with the randomly generated input arguments.
        """
        generated_dict = next(self.dict_generator())
        rocket = Rocket(
            radius=generated_dict["radius"],
            mass=generated_dict["mass"],
            inertia=(
                generated_dict["I_11_without_motor"],
                generated_dict["I_22_without_motor"],
                generated_dict["I_33_without_motor"],
                generated_dict["I_12_without_motor"],
                generated_dict["I_13_without_motor"],
                generated_dict["I_23_without_motor"],
            ),
            power_off_drag=generated_dict["power_off_drag"],
            power_on_drag=generated_dict["power_on_drag"],
            center_of_mass_without_motor=generated_dict["center_of_mass_without_motor"],
            coordinate_system_orientation=generated_dict[
                "coordinate_system_orientation"
            ],
            length=self.obj._length,
        )
        rocket.power_off_drag_7d *= generated_dict["power_off_drag_factor"]
        rocket.power_on_drag_7d *= generated_dict["power_on_drag_factor"]
        rocket.stability_phase = self.obj.stability_phase
        # Sampled lengths and positions make the body parts overlap or leave
        # small gaps in every sample: no need to warn about each one
        rocket._warns_about_body_parts = False

        self._set_eccentricities(rocket)

        for component_motor in self.motors:
            motor, position_rnd = self._create_motor(component_motor)
            rocket.add_motor(motor, position_rnd)

        for component_surface in self.aerodynamic_surfaces:
            surface, position_rnd = self._create_surface(component_surface)
            rocket.add_surfaces(surface, position_rnd)

        # Surfaces with no stochastic version are carried over as they are.
        # Air brakes have one, added with add_air_brakes; when none was added,
        # the rocket's air brakes are carried over as they are too, so that
        # their controller, which is carried, finds them
        dispersed = _DISPERSED_SURFACES
        if self.air_brakes:
            dispersed = (*dispersed, AirBrakes)
        for surface, position in self.obj.aerodynamic_surfaces:
            if not isinstance(surface, dispersed):
                at_center = self.obj._is_at_center_of_dry_mass(surface)
                with warnings.catch_warnings():
                    # The rocket was already warned when its air brakes were
                    # added, if their curve and its drag disagree
                    warnings.simplefilter("ignore", UserWarning)
                    rocket.add_surfaces(surface, None if at_center else position)

        for air_brake in self.air_brakes:
            created = self._create_air_brake(air_brake)
            with warnings.catch_warnings():
                # The rocket these are sampled from was warned when its air
                # brakes were added, if their curve and its drag disagree: no
                # need to say it again at every sample
                warnings.simplefilter("ignore", UserWarning)
                rocket.add_surfaces(created, self._air_brake_position(air_brake.obj))

        # Thrust effectors and force effectors have no stochastic
        # version: they are carried over as they are, holding no state
        for effector, position in self.obj.effectors:
            rocket.add_effector(effector, position)
        for controller in self.obj.continuous_controllers:
            rocket.add_controller(controller)

        # A controller sets its controls by name and points at no object, so
        # each sampled rocket flies a copy of every controller of the rocket,
        # in the order they were added
        for controller in self.obj.controllers:
            rocket.add_controller(deepcopy(controller))
        already_added = (*self.obj.controllers, *self.obj.continuous_controllers)
        for controller in self._air_brake_controllers:
            if controller not in already_added:
                rocket.add_controller(deepcopy(controller))

        # The sensors, each sampled rocket with its own copies. A sensor
        # added in more than one position stays one sensor
        sensor_copies = {}
        for sensor, position in self.obj.sensors:
            if sensor not in sensor_copies:
                # pylint: disable-next=protected-access
                sensor_copies[sensor] = sensor._detached_copy()
            rocket.add_sensor(sensor_copies[sensor], position)

        for component_rail_buttons in self.rail_buttons:
            (
                rail_buttons,
                lower_button_position_rnd,
                upper_button_position_rnd,
            ) = self._create_rail_buttons(component_rail_buttons)
            # Buttons on the body follow its sampled radius
            radius = component_rail_buttons.component.obj.rocket_radius
            if radius is not None and isclose(radius, self._nominal("radius")):
                radius = None
            rocket.set_rail_buttons(
                upper_button_position=upper_button_position_rnd,
                lower_button_position=lower_button_position_rnd,
                angular_position=rail_buttons.angular_position,
                radius=radius,
                button_height=rail_buttons.button_height,
                name=rail_buttons.name,
            )

        for parachute in self.parachutes:
            # The sampled object itself. Passing a subset of its fields back to
            # add_parachute built a second one, which re-derived radius and
            # height from cd_s and the default drag coefficient.
            rocket.parachutes.append(self._create_parachute(parachute))

        # The payloads aboard have no stochastic version: each sampled rocket
        # carries the same ones, where the rocket carries them. Its mass and
        # inertia, sampled above, are its structure's, without them
        for deployable, position in self.obj.deployables:
            rocket.add_deployable(deployable, position)

        return rocket
