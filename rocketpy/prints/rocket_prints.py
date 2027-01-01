from ..tools import snake_case_key
from .controller_prints import print_controls


class _RocketPrints:
    """Class that holds prints methods for Rocket class.

    Attributes
    ----------
    _RocketPrints.rocket : rocket
        Rocket object that will be used for the prints.

    """

    def __init__(self, rocket):
        """Initializes _EnvironmentPrints class

        Parameters
        ----------
        rocket: rocketpy.rocket
            Instance of the rocket class.

        Returns
        -------
        None
        """
        self.rocket = rocket

    def inertia_details(self):
        """Print inertia details.

        Returns
        -------
        None
        """
        print("\nInertia Details\n")
        print(f"Rocket Mass: {self.rocket.mass:.3f} kg (without motor)")
        for deployable, position in getattr(self.rocket, "deployables", ()):
            print(
                f"Payload Aboard: {deployable.name}, "
                f"{deployable.rocket.total_mass(0):.3f} kg at {position:.3f} m"
            )
        print(f"Rocket Dry Mass: {self.rocket.dry_mass:.3f} kg (with unloaded motor)")
        print(f"Rocket Loaded Mass: {self.rocket.total_mass(0):.3f} kg")
        print(f"Rocket Structural Mass Ratio: {self.rocket.structural_mass_ratio:.3f}")
        print(
            f"Rocket Inertia (with unloaded motor) 11: {self.rocket.dry_I_11:.3f} kg*m2"
        )
        print(
            f"Rocket Inertia (with unloaded motor) 22: {self.rocket.dry_I_22:.3f} kg*m2"
        )
        print(
            f"Rocket Inertia (with unloaded motor) 33: {self.rocket.dry_I_33:.3f} kg*m2"
        )
        print(
            f"Rocket Inertia (with unloaded motor) 12: {self.rocket.dry_I_12:.3f} kg*m2"
        )
        print(
            f"Rocket Inertia (with unloaded motor) 13: {self.rocket.dry_I_13:.3f} kg*m2"
        )
        print(
            f"Rocket Inertia (with unloaded motor) 23: {self.rocket.dry_I_23:.3f} kg*m2"
        )

    def rocket_geometrical_parameters(self):
        """Print rocket geometrical parameters.

        Returns
        -------
        None
        """
        print("\nGeometrical Parameters\n")
        print(f"Rocket Maximum Radius: {self.rocket.radius} m")
        print(f"Rocket Frontal Area: {self.rocket.area:.6f} m2")

        print("\nRocket Distances")
        distance = abs(
            self.rocket.center_of_mass_without_motor
            - self.rocket.center_of_dry_mass_position
        )
        print(
            "Rocket Center of Dry Mass - Center of Mass without Motor: "
            f"{distance:.3f} m"
        )
        distance = abs(
            self.rocket.center_of_dry_mass_position - self.rocket.nozzle_position
        )
        print(f"Rocket Center of Dry Mass - Nozzle Exit: {distance:.3f} m")
        distance = abs(
            self.rocket.center_of_propellant_position(0)
            - self.rocket.center_of_dry_mass_position
        )
        print(
            f"Rocket Center of Dry Mass - Center of Propellant Mass: {distance:.3f} m"
        )
        distance = abs(
            self.rocket.center_of_mass(0) - self.rocket.center_of_dry_mass_position
        )
        print(
            f"Rocket Center of Mass - Rocket Loaded Center of Mass: {distance:.3f} m\n"
        )

    def rocket_aerodynamics_quantities(self):
        """Print rocket aerodynamics quantities.

        Returns
        -------
        None
        """
        print("\nAerodynamics Lift Coefficient Derivatives\n")
        for surface, _ in self.rocket.aerodynamic_surfaces:
            # The slopes at Mach 0 and zero angles, referenced to the rocket's
            # area; the yaw one is signed like the pitch one (see
            # Rocket.evaluate_center_of_pressure).
            ref_factor = surface.reference_area / self.rocket.area
            args = surface._reference_arguments()
            pitch = ref_factor * surface.cN_alpha(*args)
            yaw = -ref_factor * surface.cY_beta(*args)
            if pitch == 0 and yaw == 0:
                continue
            line = f"{surface.name} Lift Coefficient Derivative: {pitch:.3f}/rad"
            if abs(yaw - pitch) > 1e-9 * max(1.0, abs(pitch)):
                line += f" (pitch), {yaw:.3f}/rad (yaw)"
            print(line)

        print("\nCenter of Pressure\n")
        for surface, position in self.rocket.aerodynamic_surfaces:
            name = surface.name
            # Same point the rocket's center of pressure is built from (see
            # Rocket.evaluate_center_of_pressure), at Mach 0
            cpz = surface.aerodynamic_center.get_value_opt(0)
            position = self.rocket._surface_origin(surface, position)
            print(
                f"{name} Center of Pressure position: "
                f"{position.z + self.rocket._csys * cpz:.3f} m"
            )
        print("\nStability\n")
        print(
            f"Center of Mass position (time=0): {self.rocket.center_of_mass(0):.3f} m"
        )
        print(
            f"Center of Pressure position (Mach=0): "
            f"{self.rocket.aerodynamic_center(0):.3f} m"
        )
        # The static margin is reported in calibers and, when the rocket has a
        # defined overall length, also as a percentage of that length (the
        # convention often used in hobby rocketry). See Rocket.length.
        burn_out_time = self.rocket.motor.burn_out_time
        length = self.rocket.length or 0
        to_percent = 2 * self.rocket.radius / length * 100 if length > 0 else None

        def _margin(value):
            """Format a margin in calibers, appending the length percentage when
            the rocket length is known."""
            if to_percent is None:
                return f"{value:.3f} c"
            return f"{value:.3f} c ({value * to_percent:.2f}% of length)"

        if length > 0:
            print(f"Rocket Length: {length:.3f} m")
        print(
            f"Initial Static Margin (mach=0, time=0): "
            f"{_margin(self.rocket.static_margin(0))}"
        )
        print(
            f"Final Static Margin (mach=0, time=burn_out): "
            f"{_margin(self.rocket.static_margin(burn_out_time))}"
        )
        print(
            f"Rocket Center of Mass (time=0) - Center of Pressure (Mach=0): "
            f"{abs(self.rocket.center_of_mass(0) - self.rocket.aerodynamic_center(0)):.3f} m\n"
        )

        if not self.rocket.is_axisymmetric:
            print(
                "The rocket is NOT axisymmetric: the values above describe the "
                "PITCH plane. Yaw plane:\n"
            )
            print(
                f"Center of Pressure position - yaw (Mach=0): "
                f"{self.rocket.aerodynamic_center_yaw(0):.3f} m"
            )
            print(
                f"Initial Static Margin - yaw (mach=0, time=0): "
                f"{_margin(self.rocket.static_margin_yaw(0))}"
            )
            print(
                f"Final Static Margin - yaw (mach=0, time=burn_out): "
                f"{_margin(self.rocket.static_margin_yaw(burn_out_time))}\n"
            )

    def parachute_data(self):
        """Print parachute data.

        Returns
        -------
        None
        """
        for chute in self.rocket.parachutes:
            chute.all_info()

    def controls(self):
        """Print what controls the rocket: its controllers, the parts they
        can move with each control input, and its effectors.

        Returns
        -------
        None
        """
        rocket = self.rocket
        print("\nControls\n")
        for controller in rocket.controllers:
            print(controller)
        for controller in rocket.continuous_controllers:
            print(f"Continuous controller '{controller.name}'.")
            print_controls(controller)
        for controllable in rocket.controllables:
            print(
                f"{type(controllable).__name__} '{controllable.name}', written "
                f"as context.controls.{snake_case_key(controllable.name)}.<control>"
            )
            print_controls(controllable)
        for effector in rocket.motor.effectors:
            print(
                f"{type(effector).__name__} '{effector.name}', acting on the "
                "motor's thrust"
            )
        for effector in rocket.effectors.get_components():
            point = rocket._effector_points.get(effector)
            if point is None:
                where = "acting at the center of dry mass"
            else:
                where = (
                    f"at ({point.x:.3f}, {point.y:.3f}, {point.z:.3f}) m from "
                    "the center of dry mass, in the body frame"
                )
            print(f"{type(effector).__name__} '{effector.name}', {where}")

    def all(self):
        """Prints all print methods about the Environment.

        Returns
        -------
        None
        """
        self.inertia_details()
        self.rocket_geometrical_parameters()
        self.rocket_aerodynamics_quantities()
        self.parachute_data()
        rocket = self.rocket
        if (
            rocket.controllers
            or rocket.continuous_controllers
            or rocket.controllables
            or rocket.effectors.get_components()
            or rocket.motor.effectors
        ):
            self.controls()
