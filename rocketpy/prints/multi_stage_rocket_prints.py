"""rocketpy/prints/multi_stage_rocket_prints.py

This module contains the _MultiStageRocketPrints class, which is responsible
for printing MultiStageRocket information in a user-friendly manner.

Notes
-----
- Avoid calculating values here, only print the values from the
  MultiStageRocket class.
- The _MultiStageRocketPrints is a private class, it is subjected to change
  without notice.
"""

from rocketpy.motors.empty_motor import EmptyMotor


class _MultiStageRocketPrints:
    """Class that holds prints methods for MultiStageRocket class.

    Attributes
    ----------
    _MultiStageRocketPrints.vehicle : MultiStageRocket
        MultiStageRocket object that will be used for the prints.
    """

    def __init__(self, vehicle):
        """Initializes _MultiStageRocketPrints class.

        Parameters
        ----------
        vehicle : MultiStageRocket
            Instance of the MultiStageRocket class.

        Returns
        -------
        None
        """
        self.vehicle = vehicle

    def stages(self):
        """Prints every stage, bottom to top: its name, dry mass and motor
        burn out time.

        Returns
        -------
        None
        """
        print("\nStages (bottom to top)\n")
        for stage in self.vehicle.stages:
            motor = stage.rocket.motor
            burn_out = (
                "no motor"
                if isinstance(motor, EmptyMotor)
                else f"burn out at {motor.burn_out_time:.3f} s"
            )
            print(f"{stage.name}: dry mass {stage.rocket.dry_mass:.3f} kg | {burn_out}")

    def deployables(self):
        """Prints every deployable: its name, mass, the stage carrying it and
        the name of the Event that ejects it.

        Returns
        -------
        None
        """
        print("\nDeployables\n")
        if not self.vehicle.deployables:
            print("None")
            return
        for stage in self.vehicle.stages:
            for deployable, _ in stage.rocket.deployables:
                ejection = (
                    f"ejected by '{deployable.ejection.name}'"
                    if deployable.ejection is not None
                    else "never released"
                )
                print(
                    f"{deployable.name}: mass "
                    f"{deployable.rocket.total_mass(0):.3f} kg | "
                    f"carried by {stage.name} | {ejection}"
                )

    def all(self):
        """Prints out all data available about the MultiStageRocket.

        Returns
        -------
        None
        """
        print(f"\n{self.vehicle.name}")
        self.stages()
        print()

        self.deployables()
        print()
