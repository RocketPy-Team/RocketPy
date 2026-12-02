"""
Exports a rocketpy.Flight object's data to external files.
"""

import json
import logging

import numpy as np
import simplekml

from rocketpy.mathutils.function import Function
from rocketpy.tools import deprecated

logger = logging.getLogger(__name__)


class FlightDataExporter:
    """Export data from a rocketpy.Flight object to various formats."""

    def __init__(self, flight, name="Flight Data"):
        """
        Parameters
        ----------
        flight : rocketpy.simulation.flight.Flight
            The Flight instance to export from.
        name : str, optional
            A label for this exporter instance.
        """
        self.name = name
        self._flight = flight

    def __repr__(self):
        return f"FlightDataExporter(name='{self.name}', flight='{type(self._flight).__name__}')"

    def pressures(self, file_name, time_step):
        """Exports the static pressure experienced by the rocket during flight
        to an external file. The '.csv' format is recommended; columns are
        separated by commas.

        The file contains 2 columns: time in seconds and static pressure in Pa.

        .. note::
            Noisy pressure signal export has been removed. To export noisy
            pressure readings, add a Barometer Sensor with the desired noise
            model to the rocket and access its data via ``flight.solution.sensors``.

        This function was created especially for the 'Projeto Jupiter'
        Electronics Subsystems team and aims to help in configuring
        micro-controllers.

        Parameters
        ----------
        file_name : string
            The final file name,
        time_step : float
            Time step desired for the final file

        Return
        ------
        None
        """
        f = self._flight
        time_points = np.arange(0, f.t_final, time_step)
        # pylint: disable=W1514
        with open(file_name, "w") as file:
            for t in time_points:
                file.write(f"{t:f}, {f.pressure.get_value_opt(t):.5f}\n")

    def _variable_function(self, variable):
        """Return the Function of one exportable variable.

        A Flight attribute wins; otherwise the variable is read from the flight
        solution by state name, which covers states that only some flight
        phases integrate.
        """
        f = self._flight
        if variable in f.__dict__:
            return f.__dict__[variable]
        try:
            return getattr(f, variable)
        except AttributeError:
            pass
        try:
            history = f.solution[variable]
        except KeyError as exc:
            raise AttributeError(
                f"Variable '{variable}' is neither a Flight attribute nor a state "
                f"of this flight's solution."
            ) from exc
        return Function(history, "Time (s)", variable, "linear", "constant")

    def data(self, file_name, *variables, time_step=None):
        """Exports flight data to a comma separated value file (.csv).

        Data is exported in columns, with the first column representing time
        steps. The first line of the file is a header line, specifying the
        meaning of each column and its units.

        Parameters
        ----------
        file_name : string
            The file name or path of the exported file. Example: flight_data.csv
            Do not use forbidden characters, such as / in Linux/Unix and
            `<, >, :, ", /, \\, | ?, *` in Windows.
        variables : strings, optional
            Names of the data variables which shall be exported. Each is a
            Flight attribute that is a Function (``'z'``, ``'angle_of_attack'``,
            ``'mach_number'``) or the name of a state stored in the flight
            solution, which is how a state only some flight phases integrate
            is exported. Usage example:
            test_flight.exports.data('test.csv', 'z', 'angle_of_attack',
            'mach_number'). With no names and no ``time_step``, the 14-column
            state table ``[t, x, y, z, vx, vy, vz, e0, e1, e2, e3, w1, w2,
            w3]`` is written at every integration time step.
        time_step : float, optional
            Time step desired for the data. If None, all integration time steps
            will be exported. Otherwise, linear interpolation is carried out to
            calculate values at the desired time steps. Example: 0.001.
        """
        f = self._flight

        # Fast evaluation for the most basic scenario
        if time_step is None and len(variables) == 0:
            np.savetxt(
                file_name,
                f.solution.canonical_array,
                fmt="%.6f",
                delimiter=",",
                header=""
                "Time (s),"
                "X (m),"
                "Y (m),"
                "Z (m),"
                "Vx (m/s),"
                "Vy (m/s),"
                "Vz (m/s),"
                "E0,"
                "E1,"
                "E2,"
                "E3,"
                "W1 (rad/s),"
                "W2 (rad/s),"
                "W3 (rad/s)",
            )
            return

        # Not so fast evaluation for general case
        if variables is None:
            variables = [
                "x",
                "y",
                "z",
                "vx",
                "vy",
                "vz",
                "e0",
                "e1",
                "e2",
                "e3",
                "w1",
                "w2",
                "w3",
            ]

        if time_step is None:
            time_points = f.time
        else:
            time_points = np.arange(f.t_initial, f.t_final, time_step)

        exported_matrix = [time_points]
        exported_header = "Time (s)"

        # Loop through variables, get points and names (for the header)
        for variable in variables:
            variable_function = self._variable_function(variable)
            variable_points = variable_function(time_points)
            exported_matrix += [variable_points]
            exported_header += f",{variable_function.__outputs__[0]}"

        exported_matrix = np.array(exported_matrix).T  # Fix matrix orientation

        np.savetxt(
            file_name,
            exported_matrix,
            fmt="%.6f",
            delimiter=",",
            header=exported_header,
            encoding="utf-8",
        )

    def sensor_data(self, file_name, sensor=None):
        """Exports sensors data to a file. The file format can be either .csv or
        .json.

        Parameters
        ----------
        file_name : str
            The file name or path of the exported file. Example: flight_data.csv
            Do not use forbidden characters, such as / in Linux/Unix and
            `<, >, :, ", /, \\, | ?, *` in Windows.
        sensor : Sensor, string, optional
            The sensor to export data from. Can be given as a Sensor object or
            as a string with the sensor name. If None, all sensors data will be
            exported. Default is None.
        """
        sensor_rows = _sensor_rows(self._flight)

        if sensor is None:
            data_dict = {}
            for used_sensor, measured_data in sensor_rows.items():
                data_dict[used_sensor.name] = measured_data
        else:
            # export data of only that sensor
            data_dict = {}

            if not isinstance(sensor, str):
                data_dict[sensor.name] = sensor_rows[sensor]
            else:  # sensor is a string
                matching_sensors = [s for s in sensor_rows if s.name == sensor]

                if len(matching_sensors) > 1:
                    data_dict[sensor] = []
                    for s in matching_sensors:
                        data_dict[s.name].append(sensor_rows[s])
                elif len(matching_sensors) == 1:
                    data_dict[sensor] = sensor_rows[matching_sensors[0]]
                else:
                    raise ValueError("Sensor not found in the flight's sensors.")

        with open(file_name, "w") as file:
            json.dump(data_dict, file)
        logger.info("Sensor data exported to: %s", file_name)

    def kml(
        self,
        file_name="trajectory.kml",
        time_step=None,
        extrude=True,
        color="641400F0",
        altitude_mode="absolute",
    ):
        """Exports flight data to a .kml file, which can be opened with Google
        Earth to display the rocket's trajectory.

        Parameters
        ----------
        file_name : string
            The file name or path of the exported file. Example: flight_data.csv
        time_step : float, optional
            Time step desired for the data. If None, all integration time steps
            will be exported. Otherwise, linear interpolation is carried out to
            calculate values at the desired time steps. Example: 0.001.
        extrude: bool, optional
            To be used if you want to project the path over ground by using an
            extruded polygon. In case False only the linestring containing the
            flight path will be created. Default is True.
        color : str, optional
            Color of your trajectory path, need to be used in specific kml
            format. Refer to http://www.zonums.com/gmaps/kml_color/ for more
            info.
        altitude_mode: str
            Select elevation values format to be used on the kml file. Use
            'relativetoground' if you want use Above Ground Level elevation, or
            'absolute' if you want to parse elevation using Above Sea Level.
            Default is 'relativetoground'. Only works properly if the ground
            level is flat. Change to 'absolute' if the terrain is to irregular
            or contains mountains.
        """
        f = self._flight

        # Define time points vector
        if time_step is None:
            time_points = f.time
        else:
            time_points = np.arange(f.t_initial, f.t_final + time_step, time_step)

        kml = simplekml.Kml(open=1)
        trajectory = kml.newlinestring(name="Rocket Trajectory - Powered by RocketPy")

        if altitude_mode == "relativetoground":
            # In this mode the elevation data will be the Above Ground Level
            # elevation. Only works properly if the ground level is similar to
            # a plane, i.e. it might not work well if the terrain has mountains
            coords = [
                (
                    f.longitude.get_value_opt(t),
                    f.latitude.get_value_opt(t),
                    f.altitude.get_value_opt(t),
                )
                for t in time_points
            ]
            trajectory.coords = coords
            trajectory.altitudemode = simplekml.AltitudeMode.relativetoground
        else:  # altitude_mode == 'absolute'
            # In this case the elevation data will be the Above Sea Level elevation
            # Ensure you use the correct value on self.env.elevation, otherwise
            # the trajectory path can be offset from ground
            coords = [
                (
                    f.longitude.get_value_opt(t),
                    f.latitude.get_value_opt(t),
                    f.z.get_value_opt(t),
                )
                for t in time_points
            ]
            trajectory.coords = coords
            trajectory.altitudemode = simplekml.AltitudeMode.absolute

        # Modify style of trajectory linestring
        trajectory.style.linestyle.color = color
        trajectory.style.polystyle.color = color
        if extrude:
            trajectory.extrude = 1

        # Save the KML
        kml.save(file_name)
        logger.info("File %s saved with success!", file_name)

    # Deprecated aliases, kept for backward compatibility with the earlier
    # ``export_*`` method names until their removal in v1.16.
    @deprecated(version="v1.16.0", alternative="pressures")
    def export_pressures(self, file_name, time_step):
        return self.pressures(file_name, time_step)

    @deprecated(version="v1.16.0", alternative="data")
    def export_data(self, file_name, *variables, time_step=None):
        return self.data(file_name, *variables, time_step=time_step)

    @deprecated(version="v1.16.0", alternative="sensor_data")
    def export_sensor_data(self, file_name, sensor=None):
        return self.sensor_data(file_name, sensor)

    @deprecated(version="v1.16.0", alternative="kml")
    def export_kml(self, *args, **kwargs):
        return self.kml(*args, **kwargs)


def _sensor_rows(flight):
    """Return what each sensor of ``flight`` read as ``(time, *reading)``
    tuples, keyed by the sensor object: one list, or one list per position
    when the sensor was added to the rocket in more than one position. The
    shape of a sensor's ``measured_data``, built from the flight's solution so
    it is the same for a flight read back from a file."""
    readings = flight.solution._sensors  # pylint: disable=protected-access
    runs = {}
    for sensor, event in flight._sensors_by_key.values():  # pylint: disable=protected-access
        channels = readings.get(event._position_name, {})
        points = [channels.get(label) for label, _ in sensor.channels]
        rows = []
        if all(channel for channel in points):
            rows = list(
                zip(
                    [t for t, _ in points[0]],
                    *([value for _, value in channel] for channel in points),
                )
            )
        runs.setdefault(sensor, []).append(rows)
    return {
        sensor: lists[0] if len(lists) == 1 else lists for sensor, lists in runs.items()
    }
