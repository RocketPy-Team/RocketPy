"""rocketpy/prints/stage_prints.py

This module contains the _StagePrints class, which is responsible for
printing Stage information in a user-friendly manner.

Notes
-----
- Avoid calculating values here, only print the values from the Stage class.
- The _StagePrints is a private class, it is subjected to change without
  notice.
"""

from rocketpy.motors.empty_motor import EmptyMotor


class _StagePrints:
    """Class that holds prints methods for Stage class.

    Attributes
    ----------
    _StagePrints.stage : Stage
        Stage object that will be used for the prints.
    """

    def __init__(self, stage):
        """Initializes _StagePrints class.

        Parameters
        ----------
        stage : Stage
            Instance of the Stage class.

        Returns
        -------
        None
        """
        self.stage = stage

    def staging(self):
        """Prints where the stage sits in the vehicle, when it separates and
        when its motor ignites.

        Returns
        -------
        None
        """
        stage = self.stage
        print(f"Position: {stage.position:.3f} m")
        separation = (
            "None, it never separates"
            if stage.separation is None
            else stage.separation.name
        )
        print(f"Separation Event: {separation}")
        print(f"Separation Delta V: {stage.separation_delta_v:.3f} m/s")
        if stage.ignition is not None:
            print(f"Ignition Event: {stage.ignition.name}")
        else:
            print(
                f"Ignition Delay: {stage.ignition_delay:.3f} s "
                "(after the stage below separates)"
            )

    def rocket(self):
        """Prints the mass of the stage's Rocket, when its motor burns out
        and the payloads it carries.

        Returns
        -------
        None
        """
        rocket = self.stage.rocket
        print(f"Rocket Dry Mass: {rocket.dry_mass:.3f} kg (with unloaded motor)")
        print(f"Rocket Loaded Mass: {rocket.total_mass(0):.3f} kg")
        if isinstance(rocket.motor, EmptyMotor):
            print("Motor: None")
        else:
            print(f"Motor Burn Out Time: {rocket.motor.burn_out_time:.3f} s")
        payloads = ", ".join(deployable.name for deployable, _ in rocket.deployables)
        print(f"Payloads Aboard: {payloads or 'None'}")

    def all(self):
        """Prints out all data available about the Stage.

        Returns
        -------
        None
        """
        print(f"\nStage: {self.stage.name}\n")
        self.staging()
        print()
        self.rocket()
        print()
