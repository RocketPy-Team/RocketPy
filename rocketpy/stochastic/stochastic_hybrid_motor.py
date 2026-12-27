"""Defines the StochasticHybridMotor class."""

from rocketpy.exceptions import StochasticValueError
from rocketpy.motors import HybridMotor

from .stochastic_motor_model import StochasticMotorModel


class StochasticHybridMotor(StochasticMotorModel):
    """A Stochastic Hybrid Motor class that inherits from StochasticModel.

    See Also
    --------
    :ref:`stochastic_model` and
    :class:`HybridMotor <rocketpy.motors.HybridMotor>`

    Notes
    -----
    Only the position of each tank can be varied. The tanks themselves (their
    fluids, geometry and mass flow) stay nominal, and so do their flux times:
    a varied burn time does not change when a tank empties.

    Attributes
    ----------
    object : HybridMotor
        HybridMotor object to be used for validation.
    thrust_source : list
        List of strings representing the thrust source to be selected.
    total_impulse : int, float, tuple, list
        Total impulse of the motor in newton seconds.
    burn_start_time : int, float, tuple, list
        Burn start time of the motor in seconds.
    burn_out_time : int, float, tuple, list
        Burn out time of the motor in seconds.
    dry_mass : int, float, tuple, list
        Dry mass of the motor in kilograms.
    dry_I_11 : int, float, tuple, list
        Dry inertia of the motor in kilograms times meters squared.
    dry_I_22 : int, float, tuple, list
        Dry inertia of the motor in kilograms times meters squared.
    dry_I_33 : int, float, tuple, list
        Dry inertia of the motor in kilograms times meters squared.
    dry_I_12 : int, float, tuple, list
        Dry inertia of the motor in kilograms times meters squared.
    dry_I_13 : int, float, tuple, list
        Dry inertia of the motor in kilograms times meters squared.
    dry_I_23 : int, float, tuple, list
        Dry inertia of the motor in kilograms times meters squared.
    nozzle_radius : int, float, tuple, list
        Nozzle radius of the motor in meters.
    grain_number : list[int]
        Number of grains in the motor. This attribute can not be randomized.
    grain_density : int, float, tuple, list
        Density of the grains in the motor in kilograms per meters cubed.
    grain_outer_radius : int, float, tuple, list
        Outer radius of the grains in the motor in meters.
    grain_initial_inner_radius : int, float, tuple, list
        Initial inner radius of the grains in the motor in meters.
    grain_initial_height : int, float, tuple, list
        Initial height of the grains in the motor in meters.
    grain_separation : int, float, tuple, list
        Separation between grains in the motor in meters.
    grains_center_of_mass_position : int, float, tuple, list
        Position of the center of mass of the grains in the motor in
        meters.
    center_of_dry_mass_position : int, float, tuple, list
        Position of the center of mass of the dry mass in the motor in
        meters.
    nozzle_position : int, float, tuple, list
        Position of the nozzle in the motor in meters.
    throat_radius : int, float, tuple, list
        Radius of the throat in the motor in meters.
    tank_0_position, tank_1_position, ... : int, float, tuple, list
        Position of each tank in the motor in meters, numbered in the order
        the tanks were added to the motor.
    """

    # pylint: disable=too-many-arguments
    def __init__(
        self,
        hybrid_motor,
        thrust_source=None,
        total_impulse=None,
        burn_start_time=None,
        burn_out_time=None,
        dry_mass=None,
        dry_inertia_11=None,
        dry_inertia_22=None,
        dry_inertia_33=None,
        dry_inertia_12=None,
        dry_inertia_13=None,
        dry_inertia_23=None,
        nozzle_radius=None,
        grain_number=None,
        grain_density=None,
        grain_outer_radius=None,
        grain_initial_inner_radius=None,
        grain_initial_height=None,
        grain_separation=None,
        grains_center_of_mass_position=None,
        center_of_dry_mass_position=None,
        nozzle_position=None,
        throat_radius=None,
        tank_position=None,
    ):
        """Initializes the Stochastic Hybrid Motor class.

        See Also
        --------
        :ref:`stochastic_model` and
        :class:`HybridMotor <rocketpy.motors.HybridMotor>`

        Parameters
        ----------
        hybrid_motor : HybridMotor
            HybridMotor object to be used for validation.
        thrust_source : list, optional
            List of strings representing the thrust source to be selected.
        total_impulse : int, float, tuple, list, optional
            Total impulse of the motor in newton seconds.
        burn_start_time : int, float, tuple, list, optional
            Burn start time of the motor in seconds.
        burn_out_time : int, float, tuple, list, optional
            Burn out time of the motor in seconds.
        dry_mass : int, float, tuple, list, optional
            Dry mass of the motor in kilograms.
        dry_I_11 : int, float, tuple, list, optional
            Dry inertia of the motor in kilograms times meters squared.
        dry_I_22 : int, float, tuple, list, optional
            Dry inertia of the motor in kilograms times meters squared.
        dry_I_33 : int, float, tuple, list, optional
            Dry inertia of the motor in kilograms times meters squared.
        dry_I_12 : int, float, tuple, list, optional
            Dry inertia of the motor in kilograms times meters squared.
        dry_I_13 : int, float, tuple, list, optional
            Dry inertia of the motor in kilograms times meters squared.
        dry_I_23 : int, float, tuple, list, optional
            Dry inertia of the motor in kilograms times meters squared.
        nozzle_radius : int, float, tuple, list, optional
            Nozzle radius of the motor in meters.
        grain_number : list[int], optional
            Single-item list with the number of grains in the motor, e.g.
            ``[5]``. This is a fixed parameter and cannot be varied.
        grain_density : int, float, tuple, list, optional
            Density of the grains in the motor in kilograms per meters cubed.
        grain_outer_radius : int, float, tuple, list, optional
            Outer radius of the grains in the motor in meters.
        grain_initial_inner_radius : int, float, tuple, list, optional
            Initial inner radius of the grains in the motor in meters.
        grain_initial_height : int, float, tuple, list, optional
            Initial height of the grains in the motor in meters.
        grain_separation : int, float, tuple, list, optional
            Separation between grains in the motor in meters.
        grains_center_of_mass_position : int, float, tuple, list, optional
            Position of the center of mass of the grains in the motor in
            meters.
        center_of_dry_mass_position : int, float, tuple, list, optional
            Position of the center of mass of the dry mass in the motor in
            meters.
        nozzle_position : int, float, tuple, list, optional
            Position of the nozzle in the motor in meters.
        throat_radius : int, float, tuple, list, optional
            Radius of the throat in the motor in meters.
        tank_position : int, float, tuple, list, CustomSampler, optional
            Position of the tanks in meters, in the coordinate system of the
            motor. The tanks are drawn independently of each other.

            - A standard deviation, alone or as ``(std, "distribution")``,
              applies to every tank, around the position each one has in
              ``hybrid_motor``.
            - A list has one entry per tank, in the order they were added to
              the motor. Each entry takes any format accepted by the other
              arguments, or None to keep that tank at its nominal position.
              This includes a list of positions to choose from, so for a motor
              with a single tank that is ``[[0.30, 0.32]]``.
            - A tuple that starts with a nominal position, such as
              ``(0.3, 0.01)``, or a ``CustomSampler`` describes a single tank.
              Outside a list, it is only accepted for a motor with one tank.

        Raises
        ------
        StochasticValueError
            If ``tank_position`` does not match the tanks of ``hybrid_motor``.
        """
        # Read here, as the nominal value of any other input is
        self._tanks = [tank["tank"] for tank in hybrid_motor.positioned_tanks]
        self._nominal_tank_positions = {
            self._tank_input_name(index): tank["position"]
            for index, tank in enumerate(hybrid_motor.positioned_tanks)
        }
        super().__init__(
            hybrid_motor,
            thrust_source=thrust_source,
            total_impulse=total_impulse,
            burn_start_time=burn_start_time,
            burn_out_time=burn_out_time,
            dry_mass=dry_mass,
            dry_I_11=dry_inertia_11,
            dry_I_22=dry_inertia_22,
            dry_I_33=dry_inertia_33,
            dry_I_12=dry_inertia_12,
            dry_I_13=dry_inertia_13,
            dry_I_23=dry_inertia_23,
            nozzle_radius=nozzle_radius,
            grain_number=grain_number,
            grain_density=grain_density,
            grain_outer_radius=grain_outer_radius,
            grain_initial_inner_radius=grain_initial_inner_radius,
            grain_initial_height=grain_initial_height,
            grain_separation=grain_separation,
            grains_center_of_mass_position=grains_center_of_mass_position,
            center_of_dry_mass_position=center_of_dry_mass_position,
            nozzle_position=nozzle_position,
            throat_radius=throat_radius,
            interpolate=None,
            coordinate_system_orientation=None,
            **self._split_tank_position(tank_position),
        )

    @staticmethod
    def _tank_input_name(index):
        """Name of the stochastic input that holds the position of one tank."""
        return f"tank_{index}_position"

    def _split_tank_position(self, tank_position):
        """Turns ``tank_position`` into one stochastic input per tank.

        Parameters
        ----------
        tank_position : int, float, tuple, list, CustomSampler or None
            The ``tank_position`` argument, as given by the user.

        Returns
        -------
        dict
            The specification of each tank position, keyed by input name.

        Raises
        ------
        StochasticValueError
            If the specification does not match the tanks of the motor.
        """
        names = list(self._nominal_tank_positions)
        if tank_position is None:
            return dict.fromkeys(names)
        if not names:
            raise StochasticValueError(
                "`tank_position` was given, but the hybrid motor has no tanks. "
                "Add the tanks to the motor before creating the stochastic motor."
            )
        if isinstance(tank_position, list):
            if len(tank_position) != len(names):
                raise StochasticValueError(
                    "`tank_position` must have one entry per tank when it is a "
                    f"list: got {len(tank_position)} for {len(names)} tank(s). "
                    "To choose between positions of one tank, use a list of "
                    "positions as the entry of that tank."
                )
            return dict(zip(names, tank_position))
        is_deviation = isinstance(tank_position, (int, float)) or (
            isinstance(tank_position, tuple)
            and len(tank_position) == 2
            and isinstance(tank_position[1], str)
        )
        if len(names) > 1 and not is_deviation:
            raise StochasticValueError(
                "`tank_position` describes the position of a single tank, but the "
                f"hybrid motor has {len(names)}. Use a list with one entry per "
                "tank, or a standard deviation to vary each around its own position."
            )
        return dict.fromkeys(names, tank_position)

    def _nominal(self, input_name, getter=getattr):
        """Returns the nominal value of an input. The tank positions are not
        attributes of the motor, so they are looked up here."""
        if input_name in self._nominal_tank_positions:
            return self._nominal_tank_positions[input_name]
        return super()._nominal(input_name, getter)

    def create_object(self):
        """Creates and returns a HybridMotor object from the randomly generated
        input arguments, with its tanks added at the generated positions.

        Returns
        -------
        HybridMotor
            HybridMotor object with the randomly generated input arguments.
        """
        generated_dict = next(self.dict_generator())
        motor = HybridMotor(
            thrust_source=generated_dict["thrust_source"],
            dry_mass=generated_dict["dry_mass"],
            dry_inertia=(
                generated_dict["dry_I_11"],
                generated_dict["dry_I_22"],
                generated_dict["dry_I_33"],
                generated_dict["dry_I_12"],
                generated_dict["dry_I_13"],
                generated_dict["dry_I_23"],
            ),
            nozzle_radius=generated_dict["nozzle_radius"],
            grain_number=generated_dict["grain_number"],
            grain_density=generated_dict["grain_density"],
            grain_outer_radius=generated_dict["grain_outer_radius"],
            grain_initial_inner_radius=generated_dict["grain_initial_inner_radius"],
            grain_initial_height=generated_dict["grain_initial_height"],
            grain_separation=generated_dict["grain_separation"],
            grains_center_of_mass_position=generated_dict[
                "grains_center_of_mass_position"
            ],
            center_of_dry_mass_position=generated_dict["center_of_dry_mass_position"],
            nozzle_position=generated_dict["nozzle_position"],
            burn_time=(
                generated_dict["burn_start_time"],
                generated_dict["burn_out_time"],
            ),
            throat_radius=generated_dict["throat_radius"],
            reshape_thrust_curve=(
                (generated_dict["burn_start_time"], generated_dict["burn_out_time"]),
                generated_dict["total_impulse"],
            ),
            coordinate_system_orientation=generated_dict[
                "coordinate_system_orientation"
            ],
            interpolation_method=generated_dict["interpolate"],
            reference_pressure=self.obj.reference_pressure,
            only_radial_burn=self.obj.solid.only_radial_burn,
        )
        for index, tank in enumerate(self._tanks):
            motor.add_tank(tank, generated_dict[self._tank_input_name(index)])
        return motor
