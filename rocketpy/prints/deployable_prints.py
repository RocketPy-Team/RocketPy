"""rocketpy/prints/deployable_prints.py

This module contains the _DeployablePrints class, which is responsible for
printing Deployable information in a user-friendly manner.

Notes
-----
- Avoid calculating values here, only print the values from the Deployable
  class.
- The _DeployablePrints is a private class, it is subjected to change without
  notice.
"""


class _DeployablePrints:
    """Class that holds prints methods for Deployable class.

    Attributes
    ----------
    _DeployablePrints.deployable : Deployable
        Deployable object that will be used for the prints.
    """

    def __init__(self, deployable):
        """Initializes _DeployablePrints class.

        Parameters
        ----------
        deployable : Deployable
            Instance of the Deployable class.

        Returns
        -------
        None
        """
        self.deployable = deployable

    def ejection(self):
        """Prints when the deployable is ejected and how hard it is pushed.

        Returns
        -------
        None
        """
        deployable = self.deployable
        ejection = (
            "None, it is never released"
            if deployable.ejection is None
            else deployable.ejection.name
        )
        print(f"Ejection Event: {ejection}")
        print(f"Ejection Delta V: {deployable.ejection_delta_v:.3f} m/s")

    def rocket(self):
        """Prints the mass of the deployable's Rocket.

        Returns
        -------
        None
        """
        print(f"Rocket Loaded Mass: {self.deployable.rocket.total_mass(0):.3f} kg")

    def all(self):
        """Prints out all data available about the Deployable.

        Returns
        -------
        None
        """
        print(f"\nDeployable: {self.deployable.name}\n")
        self.ejection()
        self.rocket()
        print()
