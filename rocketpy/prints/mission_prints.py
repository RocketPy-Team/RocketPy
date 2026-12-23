"""rocketpy/prints/mission_prints.py

This module contains the _MissionPrints class, which is responsible for
printing mission information in a user-friendly manner.

Notes
-----
- This module does not have any external dependencies (avoid importing libraries).
- Avoid calculating values here, only print the values from the Mission class.
- The _MissionPrints is a private class, it is subjected to change without notice.
"""


class _MissionPrints:
    """Class that holds prints methods for Mission class.

    Attributes
    ----------
    _MissionPrints.mission : Mission
        Mission object that will be used for the prints.
    """

    def __init__(self, mission):
        """Initializes _MissionPrints class.

        Parameters
        ----------
        mission : Mission
            Instance of the Mission class.

        Returns
        -------
        None
        """
        self.mission = mission

    def timeline(self):
        """Prints every event of the mission, in time order: its time and
        its name.

        Returns
        -------
        None
        """
        print("\nMission Timeline\n")
        for time, name in self.mission.timeline:
            print(f"{time:9.3f} s | {name}")

    def flights(self):
        """Prints one line per flight of the mission, in the order they were
        simulated: its name, start and end times, and apogee above ground
        level, if it reached one of its own, as in the timeline.

        Returns
        -------
        None
        """
        print("\nFlights\n")
        elevation = self.mission.environment.elevation
        for flight in self.mission.flights:
            start_time = flight.solution[0][0]
            if self.mission._reached_own_apogee(flight):
                apogee = f"apogee {flight.apogee - elevation:.3f} m (AGL)"
            else:
                apogee = "no apogee"
            print(
                f"{flight.name}: {start_time:.3f} s to {flight.t_final:.3f} s | "
                f"{apogee}"
            )

    def all(self):
        """Prints out all data available about the Mission.

        Returns
        -------
        None
        """
        self.timeline()
        print()

        self.flights()
        print()
