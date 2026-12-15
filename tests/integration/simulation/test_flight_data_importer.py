"""Tests the FlightDataImporter class from rocketpy.simulation module."""

import numpy as np
import pytest

from rocketpy.simulation import FlightDataImporter


def test_flight_importer_bella_lui():
    """Tests the class using the Bella Lui flight data."""
    columns_map = {
        "time_aprox_(s)": "time",
        "z_(m)": "altitude",
        "v_(m/s)": "vz",
    }
    path = "data/rockets/EPFL_Bella_Lui/bella_lui_flight_data_filtered.csv"

    fd = FlightDataImporter(
        name="Bella Lui, EPFL Rocket Team, 2020",
        paths=path,
        columns_map=columns_map,
        units=None,
        interpolation="linear",
        extrapolation="zero",
        delimiter=",",
        encoding="utf-8",
    )
    assert fd.name == "Bella Lui, EPFL Rocket Team, 2020"
    assert "time" in fd._columns[path], "Can't find 'time' column in fd._columns"
    assert "altitude" in fd._columns[path], (
        "Can't find 'altitude' column in fd._columns"
    )
    assert "vz" in fd._columns[path], "Can't find 'vz' column in fd._columns"
    assert np.isclose(fd.altitude(0), 0.201, atol=1e-4)
    assert np.isclose(fd.vz(0), 5.028, atol=1e-4)


def test_flight_importer_ndrt():
    """Tests the class using the NDRT 2020 flight data."""
    columns_map = {
        "Time_(s)": "time",
        "Altitude_(Ft-AGL)": "altitude",
    }
    units = {"Altitude_(Ft-AGL)": "ft"}
    path = "data/rockets/NDRT_2020/ndrt_2020_flight_data.csv"

    fd = FlightDataImporter(
        name="NDRT Rocket team, 2020",
        paths=[path],
        columns_map=columns_map,
        units=units,
    )
    assert fd.name == "NDRT Rocket team, 2020"
    assert "time" in fd._columns[path], "Can't find 'time' column in fd._columns"
    assert "altitude" in fd._columns[path], (
        "Can't find 'altitude' column in fd._columns"
    )
    assert np.isclose(fd.altitude(0), 0)


def test_flight_importer_converts_imperial_and_degree_columns(tmp_path):
    """Columns logged in ft/s^2 and degrees should be converted to SI."""
    path = tmp_path / "log.csv"
    path.write_text("time,accel_ft_s2,pitch_deg\n0,32.174,90\n1,32.174,90\n")

    fd = FlightDataImporter(
        paths=str(path),
        columns_map={
            "time": "time",
            "accel_ft_s2": "az",
            "pitch_deg": "attitude_angle",
        },
        units={"accel_ft_s2": "ft/s^2", "pitch_deg": "deg"},
    )

    assert np.isclose(fd.az(0), 32.174 * 0.3048)
    assert np.isclose(fd.attitude_angle(0), np.pi / 2)


@pytest.mark.parametrize(
    "unit, value_in_si",
    [
        ("g", 1e-3),
        ("mg", 1e-6),
        ("atm", 101325),
        ("grad", np.pi / 200),
        ("degC", 274.15),
    ],
)
def test_flight_importer_converts_column_to_si(tmp_path, unit, value_in_si):
    """A column given in a non-SI unit should be converted to SI, while the
    data read from the file keeps its original values."""
    path = tmp_path / "log.csv"
    path.write_text("time,value\n0,1\n1,1\n")

    fd = FlightDataImporter(
        paths=str(path),
        columns_map={"time": "time", "value": "value"},
        units={"value": unit},
    )

    assert fd.value(0) == pytest.approx(value_in_si, rel=1e-9)
    data = next(iter(fd._data.values()))
    np.testing.assert_array_equal(data[:, 1], [1, 1])


def test_flight_importer_unsupported_unit(tmp_path):
    """An unknown unit should raise the same error as the units module."""
    path = tmp_path / "log.csv"
    path.write_text("time,value\n0,1\n1,1\n")

    with pytest.raises(ValueError, match="Unit 'furlong' is not supported."):
        FlightDataImporter(
            paths=str(path),
            columns_map={"time": "time", "value": "value"},
            units={"value": "furlong"},
        )


def test_flight_importer_converts_time_column(tmp_path):
    """A time column given in minutes should be converted to seconds, both in
    the time attribute and in the inputs of the created Functions."""
    path = tmp_path / "log.csv"
    path.write_text("t,value\n0,1\n1,3\n")

    fd = FlightDataImporter(
        paths=str(path),
        columns_map={"t": "time", "value": "value"},
        units={"t": "min"},
    )

    np.testing.assert_allclose(fd.time, [0, 60], rtol=1e-9)
    assert fd.value(30) == pytest.approx(2, rel=1e-9)


def test_flight_importer_converts_standard_gravity(tmp_path):
    """Accelerations logged in multiples of standard gravity use "gs"."""
    path = tmp_path / "log.csv"
    path.write_text("time,accel\n0,2\n1,2\n")

    fd = FlightDataImporter(
        paths=str(path),
        columns_map={"time": "time", "accel": "az"},
        units={"accel": "gs"},
    )

    assert fd.az(0) == pytest.approx(2 * 9.80665, rel=1e-9)


@pytest.mark.parametrize(
    "column, name, unit",
    [
        ("accel", "az", "g"),
        ("accel", "ax", "deg"),
        ("accel", "acceleration", "rad"),
        ("time", "time", "m"),
    ],
)
def test_flight_importer_unit_of_another_quantity(tmp_path, column, name, unit):
    """Time and acceleration columns should reject units of other quantities,
    such as "g", which is gram."""
    path = tmp_path / "log.csv"
    path.write_text("time,accel\n0,1\n1,1\n")
    columns_map = {"time": "time", "accel": "az"}
    columns_map[column] = name

    with pytest.raises(ValueError, match=f"Unit '{unit}' can't be used for '{name}'"):
        FlightDataImporter(
            paths=str(path), columns_map=columns_map, units={column: unit}
        )


def test_flight_importer_unsupported_time_unit(tmp_path):
    """An unknown unit for the time column should not be ignored."""
    path = tmp_path / "log.csv"
    path.write_text("time,value\n0,1\n1,1\n")

    with pytest.raises(ValueError, match="Unit 'furlong' is not supported."):
        FlightDataImporter(
            paths=str(path),
            columns_map={"time": "time", "value": "value"},
            units={"time": "furlong"},
        )


def test_flight_importer_second_read_keeps_first_file(tmp_path):
    """Reading another file should not convert the first one again."""
    first, second = tmp_path / "first.csv", tmp_path / "second.csv"
    first.write_text("time,first_value\n0,1\n1,3\n")
    second.write_text("time,second_value\n0,1\n1,3\n")
    columns_map = {name: name for name in ("time", "first_value", "second_value")}
    fd = FlightDataImporter(paths=str(first), columns_map=columns_map)

    fd.read_data(str(second), columns_map=columns_map, units={"time": "min"})

    assert fd.first_value(0.5) == pytest.approx(2, rel=1e-9)
    assert fd.second_value(30) == pytest.approx(2, rel=1e-9)
