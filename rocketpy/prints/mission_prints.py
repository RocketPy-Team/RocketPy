"""rocketpy/prints/mission_prints.py

This module contains the _MissionPrints class, which is responsible for
printing mission information in a user-friendly manner.

Notes
-----
- This module does not have any external dependencies (avoid importing libraries).
- Avoid calculating values here, only print the values from the Mission class.
- The _MissionPrints is a private class, it is subjected to change without notice.
"""

from math import isnan, nan

# The unit printed beside each value of Mission.summary
_SUMMARY_UNITS = {
    "apogee_agl": "m",
    "apogee_time": "s",
    "max_speed": "m/s",
    "max_mach_number": "",
    "max_dynamic_pressure": "Pa",
    "max_acceleration": "m/s²",
    "t_final": "s",
    "x_impact": "m",
    "y_impact": "m",
    "impact_velocity": "m/s",
    "ignition_time": "s",
    "burn_out_time": "s",
    "separation_time": "s",
    "ejection_time": "s",
}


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

    def summary(self):
        """Prints the values of ``mission.summary`` as a table, with one
        column per stage and payload and one row per value, under the names
        the values have in ``mission.summary``. A value that does not exist
        is printed as "-".

        Returns
        -------
        None
        """
        print("\nStages and Payloads\n")
        summary = self.mission.summary
        width = max(12, *(len(name) + 2 for name in summary))
        labels = {
            value: f"{value} ({unit})" if unit else value
            for value, unit in _SUMMARY_UNITS.items()
        }
        label_width = max(len(label) for label in labels.values())
        print(" " * label_width + "".join(f"{name:>{width}}" for name in summary))
        for value, label in labels.items():
            if not any(value in values for values in summary.values()):
                continue
            # A stage has no ejection time and a payload no separation time
            numbers = (values.get(value, nan) for values in summary.values())
            cells = ("-" if isnan(number) else f"{number:.3f}" for number in numbers)
            print(
                f"{label:<{label_width}}"
                + "".join(f"{cell:>{width}}" for cell in cells)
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

        self.summary()
        print()
