import json
import os
from unittest.mock import patch

import numpy as np
import pytest

from rocketpy.environment import Environment
from rocketpy.mathutils.vector_matrix import Matrix, Vector
from rocketpy.rocket.components import Components
from rocketpy.sensors.accelerometer import Accelerometer
from rocketpy.sensors.barometer import Barometer
from rocketpy.sensors.gnss_receiver import GnssReceiver
from rocketpy.sensors.gyroscope import Gyroscope
from rocketpy.sensors.magnetometer import Magnetometer
from rocketpy.simulation import Flight, FlightDataExporter


def test_sensor_on_rocket(calisto_with_sensors):
    """Test the sensor on the rocket.

    Parameters
    ----------
    calisto_with_sensors : Rocket
        Pytest fixture for the calisto rocket with a set of ideal sensors.
    """
    sensors = calisto_with_sensors.sensors
    assert isinstance(sensors, Components)
    assert isinstance(sensors[0].component, Accelerometer)
    assert isinstance(sensors[1].position, Vector)
    assert isinstance(sensors[2].component, Gyroscope)
    assert isinstance(sensors[2].position, Vector)
    assert isinstance(sensors[3].component, Barometer)
    assert isinstance(sensors[3].position, Vector)
    assert isinstance(sensors[4].component, GnssReceiver)
    assert isinstance(sensors[4].position, Vector)
    assert isinstance(sensors[5].component, Magnetometer)
    assert isinstance(sensors[5].position, Vector)


class TestIdealSensors:
    """Test a flight with ideal sensors on the rocket."""

    @pytest.fixture(autouse=True)
    def setup(self, flight_calisto_with_sensors):
        """Setup an flight fixture for all tests."""
        self.flight = flight_calisto_with_sensors
        self.rocket = flight_calisto_with_sensors.rocket

    def test_accelerometer(self):
        """Test an ideal accelerometer."""
        accelerometer = self.rocket.sensors[0].component
        time, ax, ay, az = zip(*accelerometer.measured_data[0])
        sim_ax = self.flight.ax_body_frame(time)
        sim_ay = self.flight.ay_body_frame(time)
        sim_az = self.flight.az_body_frame(time)

        assert np.allclose(ax, sim_ax, atol=1e-12)
        assert np.allclose(ay, sim_ay, atol=1e-12)
        assert np.allclose(az, sim_az, atol=1e-12)

        # check if both added accelerometer instances saved the same data
        assert (
            self.rocket.sensors[0].component.measured_data[0]
            == self.rocket.sensors[0].component.measured_data[1]
        )

    def test_gyroscope(self):
        """Test an ideal gyroscope."""
        gyroscope = self.rocket.sensors[2].component
        time, wx, wy, wz = zip(*gyroscope.measured_data)
        sim_wx = self.flight.w1(time)
        sim_wy = self.flight.w2(time)
        sim_wz = self.flight.w3(time)

        assert np.allclose(wx, sim_wx, atol=1e-12)
        assert np.allclose(wy, sim_wy, atol=1e-12)
        assert np.allclose(wz, sim_wz, atol=1e-12)

    def test_barometer(self):
        """Test an ideal barometer."""
        barometer = self.rocket.sensors[3].component
        time, pressure = zip(*barometer.measured_data)
        pressure = np.array(pressure)
        sim_data = self.flight.pressure(time)
        assert np.allclose(pressure, sim_data, atol=1e-12)

    def test_gnss_receiver(self):
        """Test an ideal GnssReceiver."""
        gnss = self.rocket.sensors[4].component
        time, latitude, longitude, altitude = zip(*gnss.measured_data)
        sim_latitude = self.flight.latitude(time)
        sim_longitude = self.flight.longitude(time)
        sim_altitude = self.flight.altitude(time)
        assert np.allclose(np.array(latitude), sim_latitude, atol=1e-12)
        assert np.allclose(np.array(longitude), sim_longitude, atol=1e-12)
        assert np.allclose(np.array(altitude), sim_altitude, atol=1e-12)


@pytest.mark.parametrize("plane", ["xz", "yz"])
@patch("matplotlib.pyplot.show")
def test_draw(mock_show, calisto_with_sensors, plane):  # pylint: disable=unused-argument
    """Test the drawing of the sensors."""
    calisto_with_sensors.draw(plane=plane)


def test_export_all_sensors_data(flight_calisto_with_sensors):
    """Test the export of sensor data.

    Parameters
    ----------
    flight_calisto_with_sensors : Flight
        Pytest fixture for the flight of the calisto rocket with a set of ideal
        sensors.
    """
    FlightDataExporter(flight_calisto_with_sensors).export_sensor_data(
        "test_sensor_data.json"
    )
    # read the json and parse as dict
    filename = "test_sensor_data.json"
    with open(filename, "r") as f:
        data = f.read()
        sensor_data = json.loads(data)
    # convert list of tuples into list of lists to compare with the json
    flight_calisto_with_sensors.rocket.sensors[0].component.measured_data[0] = [
        list(measurement)
        for measurement in flight_calisto_with_sensors.rocket.sensors[
            0
        ].component.measured_data[0]
    ]
    flight_calisto_with_sensors.rocket.sensors[1].component.measured_data[1] = [
        list(measurement)
        for measurement in flight_calisto_with_sensors.rocket.sensors[
            1
        ].component.measured_data[1]
    ]
    flight_calisto_with_sensors.rocket.sensors[2].component.measured_data = [
        list(measurement)
        for measurement in flight_calisto_with_sensors.rocket.sensors[
            2
        ].component.measured_data
    ]
    flight_calisto_with_sensors.rocket.sensors[3].component.measured_data = [
        list(measurement)
        for measurement in flight_calisto_with_sensors.rocket.sensors[
            3
        ].component.measured_data
    ]
    flight_calisto_with_sensors.rocket.sensors[4].component.measured_data = [
        list(measurement)
        for measurement in flight_calisto_with_sensors.rocket.sensors[
            4
        ].component.measured_data
    ]
    flight_calisto_with_sensors.rocket.sensors[5].component.measured_data = [
        list(measurement)
        for measurement in flight_calisto_with_sensors.rocket.sensors[
            5
        ].component.measured_data
    ]
    assert (
        sensor_data["Accelerometer"]
        == flight_calisto_with_sensors.rocket.sensors[0].component.measured_data
    )
    assert (
        sensor_data["Gyroscope"]
        == flight_calisto_with_sensors.rocket.sensors[2].component.measured_data
    )
    assert (
        sensor_data["Barometer"]
        == flight_calisto_with_sensors.rocket.sensors[3].component.measured_data
    )
    assert (
        sensor_data["GnssReceiver"]
        == flight_calisto_with_sensors.rocket.sensors[4].component.measured_data
    )
    assert (
        sensor_data["Magnetometer"]
        == flight_calisto_with_sensors.rocket.sensors[5].component.measured_data
    )
    os.remove(filename)


def test_export_single_sensor_data(flight_calisto_with_sensors):
    """Test the export of a single sensor data.

    Parameters
    ----------
    flight_calisto_with_sensors : Flight
        Pytest fixture for the flight of the calisto rocket with a set of ideal
        sensors.
    """
    FlightDataExporter(flight_calisto_with_sensors).export_sensor_data(
        "test_sensor_data.json", "Gyroscope"
    )
    # read the json and parse as dict
    filename = "test_sensor_data.json"
    with open(filename, "r") as f:
        data = f.read()
        sensor_data = json.loads(data)
    # convert list of tuples into list of lists to compare with the json
    flight_calisto_with_sensors.rocket.sensors[2].component.measured_data = [
        list(measurement)
        for measurement in flight_calisto_with_sensors.rocket.sensors[
            2
        ].component.measured_data
    ]
    assert (
        sensor_data["Gyroscope"]
        == flight_calisto_with_sensors.rocket.sensors[2].component.measured_data
    )
    os.remove(filename)


def test_magnetometer_with_wires_and_plates_in_flight(
    calisto_robust_with_magnetometer_wires_and_plates, example_plain_env
):
    """A magnetometer whose distortion comes from plates and wires must work
    inside a real Flight, not only when ``measure`` is called by hand.

    The distortion branches reach for ``rocket.plates``, ``rocket._ignition_wires``
    and ``rocket._communication_wires``, so they are the only part of the sensor
    that depends on what the simulation hands it. The unit tests call ``measure``
    with a Rocket directly, which never exercises that hand-off; this flies the
    rocket so the object Flight actually passes is the one under test.
    """
    flight = Flight(
        rocket=calisto_robust_with_magnetometer_wires_and_plates,
        environment=example_plain_env,
        rail_length=5.2,
        inclination=85,
        heading=0,
        time_overshoot=False,
        terminate_on_apogee=True,
    )

    magnetometer = flight.rocket.sensors[-1].component
    assert isinstance(magnetometer, Magnetometer)
    assert len(magnetometer.measured_data) > 0

    # Earth's field is tens of microtesla; anything outside this band means the
    # field, the frame changes or the distortion went wrong rather than merely
    # being imprecise.
    for _, b_x, b_y, b_z in magnetometer.measured_data:
        magnitude = (b_x**2 + b_y**2 + b_z**2) ** 0.5
        assert 1e-6 < magnitude < 1e-3

    # The plates and wires must actually have moved the reading.
    assert magnetometer._soft_iron_distortion_matrix != Matrix.identity()
    assert magnetometer.magnetic_interference != [0, 0, 0]


def test_accelerometer_gravity_in_flight(
    calisto, calisto_nose_cone, calisto_tail, calisto_trapezoidal_fins
):
    """In a Flight, ``consider_gravity`` adds exactly ``g(z(t))`` to the reading."""
    calisto.add_surfaces(calisto_nose_cone, 1.160)
    calisto.add_surfaces(calisto_tail, -1.313)
    calisto.add_surfaces(calisto_trapezoidal_fins, -1.168)
    with_gravity = Accelerometer(sampling_rate=10, consider_gravity=True)
    without_gravity = Accelerometer(sampling_rate=10, consider_gravity=False)
    calisto.add_sensor(with_gravity, -0.1180124376577797)
    calisto.add_sensor(without_gravity, -0.1180124376577797)
    # Height dependent, so reading it at the wrong state index changes the value
    env = Environment(gravity=lambda height: 9.81 - height / 1000, elevation=1000)

    flight = Flight(
        rocket=calisto,
        environment=env,
        rail_length=5.2,
        inclination=85,
        heading=0,
        terminate_on_apogee=True,
    )

    time, *reading = np.array(with_gravity.measured_data).T
    _, *reading_without = np.array(without_gravity.measured_data).T
    gravity_reading = np.linalg.norm(np.subtract(reading, reading_without), axis=0)
    expected_gravity = 9.81 - np.array(flight.z(time)) / 1000
    assert len(time) > 10
    assert np.allclose(gravity_reading, expected_gravity, atol=1e-9)
