import json
import os
from datetime import datetime, timedelta

import numpy as np
import numpy.testing as npt
import netCDF4
import pytest
import pytz

from rocketpy import Environment, Function
from rocketpy.environment.tools import (
    find_longitude_index,
    geodesic_to_lambert_conformal,
    geodesic_to_polar_stereographic,
    geodesic_to_utm,
    get_final_date_from_time_array,
    get_initial_date_from_time_array,
    get_interval_date_from_time_array,
    get_pressure_levels_from_file,
    pressure_unit_to_factor,
    rotate_lambert_conformal_winds,
    rotate_polar_stereographic_winds,
    utm_to_geodesic,
)
from rocketpy.environment.fetchers.windy_fetcher import WINDY_PRESSURE_LEVELS
from rocketpy.environment.weather_model_mapping import WeatherModelMapping
from rocketpy.tools import geopotential_height_to_geometric_height


def _user_defined_ensemble_profiles():
    """Return two members with a shared isobaric grid."""
    pressure = np.array([101325.0, 90000.0, 80000.0])
    member_0_height = np.array([0.0, 1000.0, 2000.0])
    member_1_height = np.array([100.0, 1100.0, 2100.0])
    return [
        {
            "pressure": np.column_stack((member_0_height, pressure)),
            "temperature": np.column_stack((member_0_height, [288.0, 281.0, 275.0])),
            "wind_u": np.column_stack((member_0_height, [1.0, 2.0, 3.0])),
            "wind_v": np.column_stack((member_0_height, [-1.0, -2.0, -3.0])),
        },
        {
            "pressure": np.column_stack((member_1_height, pressure)),
            "temperature": np.column_stack((member_1_height, [290.0, 283.0, 277.0])),
            "wind_u": np.column_stack((member_1_height, [4.0, 5.0, 6.0])),
            "wind_v": np.column_stack((member_1_height, [-4.0, -5.0, -6.0])),
        },
    ]


def test_time_array_interval_helper_accepts_a_single_time():
    """A static user ensemble has no forecast interval."""

    class SingleTimeArray:
        """Minimal single-value NetCDF-like time coordinate."""

        units = "hours since 2025-06-01 12:00:00"

        def __len__(self):
            return 1

    assert get_interval_date_from_time_array(SingleTimeArray()) == 0


def test_create_ensemble_exports_and_activates_profiles(tmp_path):
    """Export user profiles and expose each member through Environment."""
    # Arrange
    env = Environment(
        date=(2025, 6, 1, 12),
        latitude=32.99,
        longitude=-106.97,
        elevation=0,
    )
    output = tmp_path / "test_ensemble"

    # Act
    file_path = env.create_ensemble(_user_defined_ensemble_profiles(), file_name=output)

    # Assert
    assert file_path == str(output) + ".nc"
    assert env.atmospheric_model_type == "Ensemble"
    assert env.num_ensemble_members == 2
    assert env.ensemble_member == 0
    assert env.pressure(1000) == pytest.approx(90000)
    assert env.temperature(1000) == pytest.approx(281)
    assert env.wind_velocity_x(1000) == pytest.approx(2)

    env.select_ensemble_member(1)
    assert env.pressure(1100) == pytest.approx(90000)
    assert env.temperature(1100) == pytest.approx(283)
    assert env.wind_velocity_x(1100) == pytest.approx(5)
    assert env.wind_velocity_y(1100) == pytest.approx(-5)

    with netCDF4.Dataset(file_path) as dataset:
        assert dataset.Conventions == "CF-1.8"
        assert dataset.source == "RocketPy Environment.create_ensemble"
        assert dataset.variables["time"].long_name == "profile valid time"
        assert {
            name: len(dataset.dimensions[name]) for name in ("ens", "lev", "time")
        } == {"ens": 2, "lev": 3, "time": 1}
        assert dataset.variables["lev"].units == "hPa"
        assert dataset.variables["tmpprs"].standard_name == "air_temperature"
        npt.assert_allclose(dataset.variables["lev"][:], [1013.25, 900, 800])


def test_create_ensemble_file_round_trip(tmp_path):
    """Reload the exported file using the existing GEFS ensemble mapping."""
    # Arrange
    source_env = Environment(date=(2025, 6, 1, 12), latitude=32.99, longitude=-106.97)
    file_path = source_env.create_ensemble(
        _user_defined_ensemble_profiles(), file_name=tmp_path / "round_trip.nc"
    )
    loaded_env = Environment(date=(2025, 6, 1, 12), latitude=32.99, longitude=-106.97)

    # Act
    loaded_env.set_atmospheric_model(type="Ensemble", file=file_path, dictionary="GEFS")
    loaded_env.select_ensemble_member(1)

    # Assert
    assert loaded_env.num_ensemble_members == 2
    assert loaded_env.pressure(1100) == pytest.approx(90000)
    assert loaded_env.temperature(1100) == pytest.approx(283)
    assert loaded_env.wind_velocity_x(1100) == pytest.approx(5)
    assert loaded_env.wind_velocity_y(1100) == pytest.approx(-5)


def test_create_ensemble_rejects_non_overlapping_pressure_profiles(tmp_path):
    """Reject members that cannot be sampled on a common pressure grid."""
    # Arrange
    profiles = _user_defined_ensemble_profiles()
    heights = profiles[1]["pressure"][:, 0]
    profiles[1]["pressure"] = np.column_stack((heights, [70000.0, 60000.0, 50000.0]))

    env = Environment(date=(2025, 6, 1, 12), latitude=32.99, longitude=-106.97)

    # Act / Assert
    with pytest.raises(ValueError, match="no common pressure range"):
        env.create_ensemble(profiles, file_name=tmp_path / "invalid.nc")


def test_create_ensemble_does_not_overwrite_by_default(tmp_path):
    """Preserve an existing ensemble file unless overwrite is explicit."""
    # Arrange
    env = Environment(date=(2025, 6, 1, 12), latitude=32.99, longitude=-106.97)
    file_path = env.create_ensemble(
        _user_defined_ensemble_profiles(), file_name=tmp_path / "existing.nc"
    )

    # Act / Assert
    with pytest.raises(FileExistsError, match="overwrite=True"):
        env.create_ensemble(_user_defined_ensemble_profiles(), file_name=file_path)


def test_create_ensemble_writes_no_file_by_default(tmp_path, monkeypatch):
    """The ensemble is kept in memory, so running the same call again works
    and the working folder is left as it was."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "user_file.nc").write_text("not an ensemble")
    env = Environment(date=(2025, 6, 1, 12), latitude=32.99, longitude=-106.97)

    first = env.create_ensemble(_user_defined_ensemble_profiles())
    second = env.create_ensemble(_user_defined_ensemble_profiles())

    assert first is None and second is None
    assert [file.name for file in tmp_path.iterdir()] == ["user_file.nc"]
    assert (tmp_path / "user_file.nc").read_text() == "not an ensemble"
    assert env.atmospheric_model_type == "Ensemble"
    assert env.atmospheric_model_file == ""
    assert env.num_ensemble_members == 2
    env.select_ensemble_member(1)
    assert env.temperature(1100) == pytest.approx(283)
    assert env.wind_velocity_x(1100) == pytest.approx(5)


@pytest.mark.parametrize("save", [False, True])
def test_create_ensemble_does_not_need_a_launch_date(tmp_path, save):
    """The profiles have no date, so neither does the Environment need one."""
    env = Environment(latitude=32.99, longitude=-106.97)
    file_name = tmp_path / "no_date.nc" if save else None

    env.create_ensemble(_user_defined_ensemble_profiles(), file_name=file_name)

    assert env.num_ensemble_members == 2
    assert env.wind_velocity_x(1000) == pytest.approx(2)


@pytest.mark.parametrize("date", [(2025, 6, 1, 13), (2031, 1, 5, 3), None])
def test_create_ensemble_file_loads_for_any_launch_date(tmp_path, date):
    """A saved ensemble is not tied to the date it was created with."""
    source_env = Environment(date=(2025, 6, 1, 12), latitude=32.99, longitude=-106.97)
    file_path = source_env.create_ensemble(
        _user_defined_ensemble_profiles(), file_name=tmp_path / "any_date.nc"
    )
    loaded_env = Environment(date=date, latitude=32.99, longitude=-106.97)

    loaded_env.set_atmospheric_model(type="Ensemble", file=file_path, dictionary="GEFS")
    loaded_env.select_ensemble_member(1)

    assert loaded_env.temperature(1100) == pytest.approx(283)
    assert loaded_env.wind_velocity_y(1100) == pytest.approx(-5)


def test_ensemble_file_from_elsewhere_still_checks_the_launch_date(tmp_path):
    """Only the ensembles created from profiles are free of a date."""
    source_env = Environment(date=(2025, 6, 1, 12), latitude=32.99, longitude=-106.97)
    file_path = source_env.create_ensemble(
        _user_defined_ensemble_profiles(), file_name=tmp_path / "forecast.nc"
    )
    with netCDF4.Dataset(file_path, "a") as dataset:
        dataset.source = "A weather service"

    later = Environment(date=(2025, 6, 1, 13), latitude=32.99, longitude=-106.97)
    with pytest.raises(ValueError, match="not available in the provided file"):
        later.set_atmospheric_model(type="Ensemble", file=file_path, dictionary="GEFS")

    no_date = Environment(latitude=32.99, longitude=-106.97)
    with pytest.raises(ValueError, match="specify the launch date"):
        no_date.set_atmospheric_model(
            type="Ensemble", file=file_path, dictionary="GEFS"
        )


def test_ensemble_file_is_closed_when_the_launch_date_is_missing(tmp_path, monkeypatch):
    """A file that needs a launch date is closed again when none is set."""
    # Arrange
    source_env = Environment(date=(2025, 6, 1, 12), latitude=32.99, longitude=-106.97)
    file_path = source_env.create_ensemble(
        _user_defined_ensemble_profiles(), file_name=tmp_path / "forecast.nc"
    )
    with netCDF4.Dataset(file_path, "a") as dataset:
        dataset.source = "A weather service"
    opened = []
    real_dataset = netCDF4.Dataset

    def open_and_keep(*args, **kwargs):
        dataset = real_dataset(*args, **kwargs)
        opened.append(dataset)
        return dataset

    monkeypatch.setattr(netCDF4, "Dataset", open_and_keep)
    no_date = Environment(latitude=32.99, longitude=-106.97)

    # Act
    with pytest.raises(ValueError, match="specify the launch date"):
        no_date.set_atmospheric_model(
            type="Ensemble", file=str(file_path), dictionary="GEFS"
        )

    # Assert
    assert opened and not any(dataset.isopen() for dataset in opened)


def test_ensemble_from_profiles_stays_when_the_date_or_place_change():
    """The ensemble and the selected member are kept when the launch date or
    place is changed."""
    # Arrange
    env = Environment(latitude=32.99, longitude=-106.97)
    env.create_ensemble(_user_defined_ensemble_profiles())
    env.select_ensemble_member(1)

    # Act
    env.set_date((2030, 3, 4, 5))
    env.set_location(-21.96, -47.48)

    # Assert
    assert env.num_ensemble_members == 2
    assert env.ensemble_member == 1
    assert env.wind_velocity_x(1100) == pytest.approx(5)


def test_ensemble_from_profiles_stays_after_saving_and_loading():
    """An ensemble created from profiles is kept when the Environment is saved
    and loaded, and still needs no date."""
    # Arrange
    env = Environment(latitude=32.99, longitude=-106.97)
    env.create_ensemble(_user_defined_ensemble_profiles())

    # Act
    loaded = Environment.from_dict(env.to_dict())
    loaded.set_date((2030, 3, 4, 5))

    # Assert
    assert loaded.num_ensemble_members == 2
    assert loaded.wind_velocity_x(1000) == pytest.approx(2)


def test_ensemble_from_profiles_is_printed_without_a_time_period(capsys):
    """The prints of an ensemble created from profiles leave out the time
    period and the model grid, which it does not have."""
    # Arrange
    env = Environment(latitude=32.99, longitude=-106.97)
    env.create_ensemble(_user_defined_ensemble_profiles())

    # Act
    env.prints.all()

    # Assert
    printed = capsys.readouterr().out
    assert "Time Period" not in printed
    assert "Latitude Range" not in printed
    assert "Longitude Range" not in printed
    assert "Number of Ensemble Members: 2" in printed


def test_create_ensemble_accepts_array_functions_and_explicit_levels(tmp_path):
    """Accept array-backed Functions and sort explicit pressure levels."""
    # Arrange
    profiles = _user_defined_ensemble_profiles()
    for member in profiles:
        for variable, source in member.items():
            member[variable] = Function(source)
    env = Environment(date=(2025, 6, 1, 12), latitude=32.99, longitude=-106.97)

    # Act
    file_path = env.create_ensemble(
        profiles,
        file_name=tmp_path / "function_profiles.nc",
        pressure_levels=[80000, 101325, 90000],
    )

    # Assert
    with netCDF4.Dataset(file_path) as dataset:
        npt.assert_allclose(dataset.variables["lev"][:], [1013.25, 900, 800])


@pytest.mark.parametrize(
    "source, error, match",
    [
        (Function(lambda height: height), TypeError, "array-backed Function"),
        (object(), TypeError, "two-column numeric array"),
        (np.array([0.0, 1.0]), ValueError, "at least two"),
        (np.array([[0.0, 1.0], [1.0, np.inf]]), ValueError, "non-finite"),
        (np.array([[0.0, 1.0], [0.0, 2.0]]), ValueError, "heights must be unique"),
    ],
)
def test_create_ensemble_rejects_invalid_profile_sources(
    tmp_path, source, error, match
):
    """Reject profile sources that cannot define a finite height-value curve."""
    # Arrange
    profiles = _user_defined_ensemble_profiles()
    profiles[0]["wind_u"] = source
    env = Environment(date=(2025, 6, 1, 12), latitude=32.99, longitude=-106.97)

    # Act / Assert
    with pytest.raises(error, match=match):
        env.create_ensemble(profiles, file_name=tmp_path / "invalid_source.nc")


def test_create_ensemble_rejects_invalid_profile_collections(tmp_path):
    """Reject invalid ensemble containers and incomplete members."""
    # Arrange
    env = Environment(date=(2025, 6, 1, 12), latitude=32.99, longitude=-106.97)
    profiles = _user_defined_ensemble_profiles()
    output = tmp_path / "invalid_collection.nc"

    # Act / Assert
    with pytest.raises(TypeError, match="sequence of member mappings"):
        env.create_ensemble(profiles[0], file_name=output)
    with pytest.raises(TypeError, match="sequence of member mappings"):
        env.create_ensemble(1, file_name=output)
    with pytest.raises(ValueError, match="At least two"):
        env.create_ensemble(profiles[:1], file_name=output)
    with pytest.raises(TypeError, match="Member 1 must be a mapping"):
        env.create_ensemble([profiles[0], None], file_name=output)

    incomplete_profiles = _user_defined_ensemble_profiles()
    incomplete_profiles[1].pop("wind_v")
    with pytest.raises(ValueError, match="missing required profile.*wind_v"):
        env.create_ensemble(incomplete_profiles, file_name=output)


@pytest.mark.parametrize(
    "variable, values, match",
    [
        ("pressure", [101325.0, 0.0, 80000.0], "pressure values must be positive"),
        (
            "pressure",
            [101325.0, 80000.0, 90000.0],
            "pressure must decrease strictly",
        ),
        ("temperature", [288.0, 0.0, 275.0], "temperature values must be positive"),
    ],
)
def test_create_ensemble_rejects_invalid_profile_values(
    tmp_path, variable, values, match
):
    """Reject nonphysical pressure and temperature profile values."""
    # Arrange
    profiles = _user_defined_ensemble_profiles()
    profiles[0][variable][:, 1] = values
    env = Environment(date=(2025, 6, 1, 12), latitude=32.99, longitude=-106.97)

    # Act / Assert
    with pytest.raises(ValueError, match=match):
        env.create_ensemble(profiles, file_name=tmp_path / "invalid_values.nc")


@pytest.mark.parametrize(
    "pressure_levels, error, match",
    [
        (["invalid", "values"], TypeError, "numeric array"),
        ([[101325.0, 90000.0]], ValueError, "one-dimensional"),
        ([101325.0, np.nan], ValueError, "finite, positive"),
        ([101325.0, 101325.0], ValueError, "duplicates"),
        ([90000.0], ValueError, "At least two pressure levels"),
        ([110000.0, 90000.0], ValueError, "inside the pressure range"),
    ],
)
def test_create_ensemble_rejects_invalid_pressure_levels(
    tmp_path, pressure_levels, error, match
):
    """Reject explicit pressure grids that cannot be shared by all members."""
    # Arrange
    env = Environment(date=(2025, 6, 1, 12), latitude=32.99, longitude=-106.97)

    # Act / Assert
    with pytest.raises(error, match=match):
        env.create_ensemble(
            _user_defined_ensemble_profiles(),
            file_name=tmp_path / "invalid_levels.nc",
            pressure_levels=pressure_levels,
        )


def test_create_ensemble_rejects_profiles_without_height_coverage(tmp_path):
    """Require every variable to span the common pressure-grid heights."""
    # Arrange
    profiles = _user_defined_ensemble_profiles()
    profiles[0]["temperature"] = profiles[0]["temperature"][1:]
    env = Environment(date=(2025, 6, 1, 12), latitude=32.99, longitude=-106.97)

    # Act / Assert
    with pytest.raises(ValueError, match="temperature.*does not cover all heights"):
        env.create_ensemble(profiles, file_name=tmp_path / "incomplete_height.nc")


def test_create_ensemble_rejects_heights_below_earth_center(tmp_path):
    """Reject geometric heights at or below the coordinate singularity."""
    # Arrange
    env = Environment(date=(2025, 6, 1, 12), latitude=32.99, longitude=-106.97)
    profiles = _user_defined_ensemble_profiles()
    invalid_heights = np.array(
        [-env.earth_radius - 2000, -env.earth_radius - 1000, -env.earth_radius - 1]
    )
    for member in profiles:
        for source in member.values():
            source[:, 0] = invalid_heights

    # Act / Assert
    with pytest.raises(ValueError, match="greater than -Earth's radius"):
        env.create_ensemble(profiles, file_name=tmp_path / "invalid_height.nc")


def test_create_ensemble_rejects_invalid_file_name():
    """Require the NetCDF output name to implement the path protocol."""
    # Arrange
    env = Environment(date=(2025, 6, 1, 12), latitude=32.99, longitude=-106.97)

    # Act / Assert
    with pytest.raises(TypeError, match="string or path-like"):
        env.create_ensemble(_user_defined_ensemble_profiles(), file_name=object())


class DummyLambertProjection:
    """Minimal projection metadata container for unit tests."""

    latitude_of_projection_origin = 40.0
    longitude_of_central_meridian = 263.0
    standard_parallel = np.array([30.0, 60.0])
    earth_radius = 6371229.0


@pytest.mark.parametrize(
    "date_helper", [get_initial_date_from_time_array, get_final_date_from_time_array]
)
def test_time_array_date_helpers_convert_cftime_dates(
    monkeypatch, date_helper, dummy_time_array, dummy_cftime_date
):
    """Convert NetCDF/cftime date objects to JSON-serializable datetimes."""

    # Arrange
    def fake_num2date(*_args, **_kwargs):
        return dummy_cftime_date

    monkeypatch.setattr("rocketpy.environment.tools.netCDF4.num2date", fake_num2date)

    # Act
    converted_date = date_helper(dummy_time_array)

    # Assert
    assert converted_date == datetime(2023, 6, 24, 9, 30, 15, 123456)


@pytest.mark.parametrize(
    "latitude, longitude", [(-21.960641, -47.482122), (0, 0), (21.960641, 47.482122)]
)
def test_location_set_location_saves_location(latitude, longitude, example_plain_env):
    """Tests location is saved correctly in the environment obj.

    Parameters
    ----------
    example_plain_env : rocketpy.Environment
    latitude: float
        The latitude in decimal degrees.
    longitude: float
        The longitude in decimal degrees.
    """
    example_plain_env.set_location(latitude, longitude)
    assert example_plain_env.latitude == latitude
    assert example_plain_env.longitude == longitude


@pytest.mark.parametrize("elevation", [(0), (100), (1000), (100000)])
def test_elevation_set_elevation_saves_elevation(elevation, example_plain_env):
    """Tests the wether the 'set_elevation' method within the Environment class
    sets the elevation correctly.

    Parameters
    ----------
    example_plain_env : rocketpy.Environment
    """

    example_plain_env.set_elevation(elevation=elevation)
    assert example_plain_env.elevation == elevation


@pytest.mark.parametrize(
    "latitude, longitude, theoretical_elevation",
    [(46.90479, 8.07575, 1565), (46.00001, 8.00001, 2562), (46.99999, 8.99999, 2832)],
)
def test_location_set_topographic_profile_computes_elevation(
    latitude, longitude, theoretical_elevation, example_plain_env
):
    """Tests elevation computation given topographic profile in the environment obj.

    Parameters
    ----------
    example_plain_env : rocketpy.Environment
    latitude: float
        The latitude in decimal degrees.
    longitude: float
        The longitude in decimal degrees.
    """
    example_plain_env.set_topographic_profile(
        type="NASADEM_HGT",
        file="data/sites/switzerland/NASADEM_NC_n46e008.nc",
        dictionary="netCDF4",
    )
    computed_elevation = example_plain_env.get_elevation_from_topographic_profile(
        latitude, longitude
    )
    assert computed_elevation == theoretical_elevation


def test_geodesic_coordinate_geodesic_to_utm_converts_coordinate():
    """Tests the conversion from geodesic to UTM coordinates."""
    (
        x,
        y,
        utm_zone,
        utm_letter,
        north_south_hemis,
        east_west_hemis,
    ) = geodesic_to_utm(
        lat=32.990254,
        lon=-106.974998,
        semi_major_axis=6378137.0,  # WGS84
        flattening=1 / 298.257223563,  # WGS84
    )
    assert np.isclose(x, 315468.64, atol=1e-5)
    assert np.isclose(y, 3651938.65, atol=1e-5)
    assert utm_zone == 13
    assert utm_letter == "S"
    assert north_south_hemis == "N"
    assert east_west_hemis == "W"


def test_utm_to_geodesic_converts_coordinates():
    """Tests the utm_to_geodesic method within the Environment
    class and checks the conversion results from UTM to geodesic
    coordinates.
    """

    lat, lon = utm_to_geodesic(
        x=315468.64,
        y=3651938.65,
        utm_zone=13,
        hemis="N",
        semi_major_axis=6378137.0,  # WGS84
        flattening=1 / 298.257223563,  # WGS84
    )
    assert np.isclose(lat, 32.99025, atol=1e-5)
    assert np.isclose(lon, -106.9750, atol=1e-5)


def test_geodesic_to_lambert_conformal_projection_origin_maps_to_zero():
    """Tests wrapped central meridian maps to coordinate origin in Lambert conformal."""
    projection = DummyLambertProjection()

    x, y = geodesic_to_lambert_conformal(
        lat=projection.latitude_of_projection_origin,
        lon=projection.longitude_of_central_meridian % 360,
        projection_variable=projection,
        x_units="m",
    )

    assert np.isclose(x, 0.0, atol=1e-8)
    assert np.isclose(y, 0.0, atol=1e-8)


def test_geodesic_to_lambert_conformal_km_units_scale_from_meters():
    """Tests Lambert conformal conversion scales outputs from meters to km."""
    projection = DummyLambertProjection()

    x_meters, y_meters = geodesic_to_lambert_conformal(
        lat=39.0,
        lon=-96.0,
        projection_variable=projection,
        x_units="m",
    )
    x_km, y_km = geodesic_to_lambert_conformal(
        lat=39.0,
        lon=-96.0,
        projection_variable=projection,
        x_units="km",
    )

    assert np.isclose(x_km, x_meters / 1000.0, atol=1e-8)
    assert np.isclose(y_km, y_meters / 1000.0, atol=1e-8)


@pytest.mark.parametrize("central_meridian", [263.0, -97.0])
def test_lambert_conformal_winds_are_unchanged_on_the_central_meridian(
    monkeypatch, central_meridian
):
    """The grid points to true north on its central meridian, which datasets
    give either from 0 to 360 or from -180 to 180 degrees."""
    monkeypatch.setattr(
        DummyLambertProjection, "longitude_of_central_meridian", central_meridian
    )

    wind = rotate_lambert_conformal_winds(3.0, 4.0, -97.0, DummyLambertProjection())

    npt.assert_allclose(wind, (3.0, 4.0), atol=1e-12)


def _write_rap_like_file(path, longitude):
    """Write a forecast on the RAP grid, around a site at 40 degrees north, with
    a wind of 10 m/s along the y axis of the grid."""
    with netCDF4.Dataset(path, "w") as data:
        projection = data.createVariable("LambertConformal_Projection", "i4")
        projection.latitude_of_projection_origin = 25.0
        projection.longitude_of_central_meridian = 265.0
        projection.standard_parallel = 25.0
        projection.earth_radius = 6371229.0
        x, y = geodesic_to_lambert_conformal(40.0, longitude, projection, "km")
        coordinates = {
            "time": ("Hour since 2026-01-01T00:00:00Z", [0.0, 24.0]),
            "isobaric": ("Pa", [50000.0, 70000.0, 100000.0]),
            "y": ("km", [y - 20, y - 5, y + 10]),
            "x": ("km", [x - 20, x - 5, x + 10]),
        }
        for name, (units, values) in coordinates.items():
            data.createDimension(name, len(values))
            variable = data.createVariable(name, "f8", (name,))
            variable.units = units
            variable[:] = values
        for name, profile in {
            "Temperature_isobaric": [253.0, 268.0, 288.0],
            "Geopotential_height_isobaric": [5600.0, 3000.0, 100.0],
            "u-component_of_wind_isobaric": [0.0, 0.0, 0.0],
            "v-component_of_wind_isobaric": [10.0, 10.0, 10.0],
        }.items():
            variable = data.createVariable(name, "f8", tuple(coordinates))
            variable[:] = np.array(profile)[None, :, None, None]


@pytest.mark.parametrize("atmosphere_type", ["forecast", "ensemble"])
@pytest.mark.parametrize(
    "longitude, expected_heading",
    [
        (-119.0, 349.857),  # west of the central meridian, at 95 degrees west
        (-95.0, 0.0),
        (-71.0, 10.143),
    ],
)
def test_lambert_conformal_forecast_wind_is_relative_to_true_north(
    tmp_path, atmosphere_type, longitude, expected_heading
):
    """A wind along the y axis of the RAP grid blows to true north only on the
    central meridian. Its speed does not change."""
    path = str(tmp_path / "rap.nc")
    _write_rap_like_file(path, longitude)
    env = Environment(date=(2026, 1, 1, 12), latitude=40.0, longitude=longitude)

    env.set_atmospheric_model(type=atmosphere_type, file=path, dictionary="RAP")

    heading = np.degrees(
        np.arctan2(env.wind_velocity_x(3000), env.wind_velocity_y(3000))
    )
    assert (heading - expected_heading + 180) % 360 - 180 == pytest.approx(0, abs=1e-3)
    assert env.wind_speed(3000) == pytest.approx(10)


class DummyPolarStereographicProjection:
    """Projection of the RRFS 13 km grid."""

    latitude_of_projection_origin = 90.0
    longitude_of_projection_origin = 248.0
    scale_factor_at_projection_origin = 0.9330127018922193
    earth_radius = 6371229.0


@pytest.mark.parametrize(
    "lat, lon, expected_x, expected_y",
    [
        # On the y axis, where the scale is true at 60 degrees north, the
        # distance to the pole is exactly half the Earth radius
        (60.0, 248.0, 0.0, -3185614.5),
        (60.0, -112.0, 0.0, -3185614.5),
        # Computed with pyproj 3, +proj=stere +lat_0=90 +lon_0=248
        # +k_0=0.9330127018922193 +R=6371229
        (28.5, -80.6, 3685172.739, -6037282.110),
        (35.35, -117.8, -620776.401, -6111429.797),
    ],
)
def test_geodesic_to_polar_stereographic(lat, lon, expected_x, expected_y):
    """Tests the projection against known coordinates, in m and in km."""
    projection = DummyPolarStereographicProjection()

    x, y = geodesic_to_polar_stereographic(lat, lon, projection)
    x_km, y_km = geodesic_to_polar_stereographic(lat, lon, projection, "km")

    npt.assert_allclose((x, y), (expected_x, expected_y), atol=0.01)
    npt.assert_allclose((x_km, y_km), (x / 1000, y / 1000))


def test_polar_stereographic_rejects_projections_away_from_the_north_pole(monkeypatch):
    """Only grids centered on the north pole are supported."""
    monkeypatch.setattr(
        DummyPolarStereographicProjection, "latitude_of_projection_origin", -90.0
    )
    projection = DummyPolarStereographicProjection()

    with pytest.raises(ValueError, match="north pole"):
        geodesic_to_polar_stereographic(-60.0, 0.0, projection)
    with pytest.raises(ValueError, match="north pole"):
        rotate_polar_stereographic_winds(3.0, 4.0, 0.0, projection)


def _write_rrfs_like_file(path, x, y):
    """Write a forecast on the RRFS grid, around the given point in km, with a
    wind of 10 m/s along the y axis of the grid."""
    with netCDF4.Dataset(path, "w") as data:
        projection = data.createVariable("PolarStereographic_Projection", "i4")
        for name in (
            "latitude_of_projection_origin",
            "longitude_of_projection_origin",
            "scale_factor_at_projection_origin",
            "earth_radius",
        ):
            setattr(projection, name, getattr(DummyPolarStereographicProjection, name))
        coordinates = {
            "time": ("Hour since 2026-12-01T00:00:00Z", [0.0, 24.0]),
            "isobaric": ("Pa", [50000.0, 70000.0, 100000.0]),
            "y": ("km", [y - 20, y - 5, y + 10]),
            "x": ("km", [x - 20, x - 5, x + 10]),
        }
        for name, (units, values) in coordinates.items():
            data.createDimension(name, len(values))
            variable = data.createVariable(name, "f8", (name,))
            variable.units = units
            variable[:] = values
        for name, profile in {
            "Temperature_isobaric": [253.0, 268.0, 288.0],
            "Geopotential_height_isobaric": [5600.0, 3000.0, 100.0],
            "u-component_of_wind_isobaric": [0.0, 0.0, 0.0],
            "v-component_of_wind_isobaric": [10.0, 10.0, 10.0],
        }.items():
            variable = data.createVariable(name, "f8", tuple(coordinates))
            variable[:] = np.array(profile)[None, :, None, None]


@pytest.mark.parametrize("atmosphere_type", ["forecast", "ensemble"])
@pytest.mark.parametrize(
    "latitude, longitude, x, y, expected_heading",
    [
        (28.5, -80.6, 3685172.739 / 1000, -6037282.110 / 1000, 31.4),
        (60.0, -112.0, 0.0, -3185.6145, 0.0),
        (35.35, -117.8, -620776.401 / 1000, -6111429.797 / 1000, 354.2),
    ],
)
def test_polar_stereographic_forecast_wind_is_relative_to_true_north(
    tmp_path, atmosphere_type, latitude, longitude, x, y, expected_heading
):  # pylint: disable=too-many-arguments
    """A wind along the y axis of the RRFS grid blows to true north only at 112
    degrees west. Its speed does not change."""
    path = str(tmp_path / "rrfs.nc")
    _write_rrfs_like_file(path, x, y)
    env = Environment(date=(2026, 12, 1, 12), latitude=latitude, longitude=longitude)

    env.set_atmospheric_model(type=atmosphere_type, file=path, dictionary="RRFS")

    heading = np.degrees(
        np.arctan2(env.wind_velocity_x(3000), env.wind_velocity_y(3000))
    )
    assert (heading - expected_heading + 180) % 360 - 180 == pytest.approx(0, abs=1e-3)
    assert env.wind_speed(3000) == pytest.approx(10)


def test_find_longitude_index_accepts_lower_grid_boundary():
    """Tests longitude equal to first grid value is accepted as in-range."""
    lon_list = [0.0, 0.25, 0.5]

    lon, lon_index = find_longitude_index(0.0, lon_list)

    assert lon == 0.0
    assert lon_index == 1


@pytest.mark.parametrize(
    "latitude, theoretical_radius",
    [(0, 6378137.0), (90, 6356752.31424518), (-90, 6356752.31424518)],
)
def test_latitude_calculate_earth_radius_computes_radius(latitude, theoretical_radius):
    """Tests earth radius calculation.

    Parameters
    ----------
    latitude : float
        The latitude in decimal degrees.
    theoretical_radius : float
        The expected radius in meters at the given latitude.
    """
    semi_major_axis = 6378137.0  # WGS84
    flattening = 1 / 298.257223563  # WGS84
    computed_radius = Environment.calculate_earth_radius(
        latitude, semi_major_axis, flattening
    )
    assert pytest.approx(computed_radius, abs=1e-8) == theoretical_radius


@pytest.mark.parametrize(
    "angle, theoretical_degree, theoretical_arc_minutes, theoretical_arc_seconds",
    [
        (-106.974998, -106.0, 58, 29.9928),
        (32.990254, 32, 59, 24.9144),
        (90.0, 90, 0, 0),
    ],
)
def test_decimal_degrees_to_arc_seconds_computes_correct_values(
    angle, theoretical_degree, theoretical_arc_minutes, theoretical_arc_seconds
):
    """Tests the conversion from decimal degrees to arc minutes and arc seconds.

    Parameters
    ----------
    angle : float
        Angle in decimal degrees.
    theoretical_degree : int
        Expected computed integer degrees.
    theoretical_arc_minutes : int
        Expected computed arc minutes.
    theoretical_arc_seconds : float
        Expected computed arc seconds.
    """
    computed_data = Environment.decimal_degrees_to_arc_seconds(angle)

    assert pytest.approx(computed_data[0], abs=1e-8) == theoretical_degree
    assert pytest.approx(computed_data[1], abs=1e-8) == theoretical_arc_minutes
    assert pytest.approx(computed_data[2], abs=1e-8) == theoretical_arc_seconds


def test_date_naive_set_date_saves_utc_timezone_by_default(
    example_plain_env, example_date_naive
):
    """Tests environment.set_date sets timezone to UTC by default

    Parameters
    ----------
    example_plain_env: rocketpy.Environment
    example_date_naive: datetime.datetime
    """
    example_plain_env.set_date(example_date_naive)
    assert example_plain_env.datetime_date == pytz.utc.localize(example_date_naive)


def test_date_aware_set_date_saves_custom_timezone(
    example_plain_env, example_date_naive
):
    """Tests time zone is set accordingly in environment obj given a date_aware input

    Parameters
    ----------
    example_plain_env: rocketpy.Environment
    example_date_naive: datetime.datetime
    """
    example_plain_env.set_date(example_date_naive, timezone="America/New_York")
    example_date_aware = pytz.timezone("America/New_York").localize(example_date_naive)
    assert example_plain_env.datetime_date == example_date_aware


@pytest.mark.parametrize("env_name", ["example_spaceport_env", "example_euroc_env"])
def test_environment_export_environment_exports_valid_environment_json(
    request, env_name
):
    """Tests the export_environment() method of the Environment class.

    Parameters
    ----------
    env_name : str
        The name of the environment fixture to be tested.
    """
    # get the fixture with the name in the string
    env = request.getfixturevalue(env_name)
    # Check file creation
    assert env.export_environment(filename="environment") is None
    with open("environment.json", "r") as json_file:
        exported_env = json.load(json_file)
    assert os.path.isfile("environment.json")

    # Check file content
    assert exported_env["gravity"] == env.gravity(env.elevation)
    assert exported_env["date"] == [
        env.datetime_date.year,
        env.datetime_date.month,
        env.datetime_date.day,
        env.datetime_date.hour,
    ]
    assert exported_env["latitude"] == env.latitude
    assert exported_env["longitude"] == env.longitude
    assert exported_env["elevation"] == env.elevation
    assert exported_env["datum"] == env.datum
    assert exported_env["timezone"] == env.timezone
    assert exported_env["max_expected_height"] == float(env.max_expected_height)
    assert exported_env["atmospheric_model_type"] == env.atmospheric_model_type
    assert exported_env["atmospheric_model_file"] is None
    assert exported_env["atmospheric_model_dict"] is None
    assert str(exported_env["atmospheric_model_pressure_profile"]) == str(
        env.pressure.get_source()
    )
    assert str(exported_env["atmospheric_model_temperature_profile"]) == str(
        env.temperature.get_source()
    )
    assert str(exported_env["atmospheric_model_wind_velocity_x_profile"]) == str(
        env.wind_velocity_x.get_source()
    )
    assert str(exported_env["atmospheric_model_wind_velocity_y_profile"]) == str(
        env.wind_velocity_y.get_source()
    )

    os.remove("environment.json")


@pytest.mark.parametrize(
    "atmospheric_model_type",
    ["windy", "meteomatics", "forecast", "reanalysis", "ensemble"],
)
def test_environment_to_dict_from_dict_round_trip_preserves_weather_metadata(
    example_plain_env, atmospheric_model_type
):
    """Round-trip weather-model environments without losing metadata.

    Parameters
    ----------
    example_plain_env : rocketpy.Environment
        Baseline environment used to build the serialized state.
    atmospheric_model_type : str
        Weather-model label stored in the serialized payload.
    """
    # Arrange
    env = example_plain_env

    weather_metadata = {
        "atmospheric_model_type": atmospheric_model_type,
        "atmospheric_model_file": None,
        "atmospheric_model_dict": {"time": "time"},
        "atmospheric_model_init_date": datetime(2024, 1, 1, 0),
        "atmospheric_model_end_date": datetime(2024, 1, 1, 6),
        "atmospheric_model_interval": 6,
        "atmospheric_model_init_lat": -10.0,
        "atmospheric_model_end_lat": 10.0,
        "atmospheric_model_init_lon": -20.0,
        "atmospheric_model_end_lon": 20.0,
    }

    ensemble_metadata = {
        "level_ensemble": None,
        "height_ensemble": None,
        "temperature_ensemble": None,
        "wind_u_ensemble": None,
        "wind_v_ensemble": None,
        "wind_heading_ensemble": None,
        "wind_direction_ensemble": None,
        "wind_speed_ensemble": None,
        "num_ensemble_members": None,
    }

    if atmospheric_model_type == "ensemble":
        ensemble_metadata.update(
            {
                "level_ensemble": np.array([1000.0, 900.0]),
                "height_ensemble": np.array([[0.0, 1000.0], [0.0, 1000.0]]),
                "temperature_ensemble": np.array([[288.15, 281.15], [288.15, 281.15]]),
                "wind_u_ensemble": np.array([[2.0, 3.0], [2.0, 3.0]]),
                "wind_v_ensemble": np.array([[4.0, 5.0], [4.0, 5.0]]),
                "wind_heading_ensemble": np.array(
                    [[26.565051, 30.963757], [26.565051, 30.963757]]
                ),
                "wind_direction_ensemble": np.array(
                    [[206.565051, 210.963757], [206.565051, 210.963757]]
                ),
                "wind_speed_ensemble": np.array(
                    [[4.472136, 5.830952], [4.472136, 5.830952]]
                ),
                "num_ensemble_members": 2,
                "ensemble_member": 1,
            }
        )

    for metadata in (weather_metadata, ensemble_metadata):
        for attribute, value in metadata.items():
            setattr(env, attribute, value)

    env_dict = env.to_dict()

    # The serialized payload should be self-contained and not depend on files.
    assert "atmospheric_model_file" not in env_dict
    assert "atmospheric_model_dict" not in env_dict

    # Act
    restored_env = Environment.from_dict(env_dict)

    # Assert
    assert restored_env.atmospheric_model_type == atmospheric_model_type
    assert restored_env.atmospheric_model_init_date == env.atmospheric_model_init_date
    assert restored_env.atmospheric_model_end_date == env.atmospheric_model_end_date
    assert restored_env.atmospheric_model_interval == env.atmospheric_model_interval
    assert restored_env.atmospheric_model_init_lat == env.atmospheric_model_init_lat
    assert restored_env.atmospheric_model_end_lat == env.atmospheric_model_end_lat
    assert restored_env.atmospheric_model_init_lon == env.atmospheric_model_init_lon
    assert restored_env.atmospheric_model_end_lon == env.atmospheric_model_end_lon

    if atmospheric_model_type == "ensemble":
        npt.assert_allclose(restored_env.level_ensemble, env.level_ensemble)
        npt.assert_allclose(restored_env.height_ensemble, env.height_ensemble)
        assert restored_env.num_ensemble_members == env.num_ensemble_members
        assert restored_env.ensemble_member == env.ensemble_member == 1


_METEOMATICS_FAKE_PROFILES = {
    "temperature": {0: 288.15, 1000: 281.65, 5000: 255.65},
    "pressure": {0: 101325.0, 1000: 89876.0, 5000: 54048.0},
    "wind_u": {0: 1.0, 1000: 3.0, 5000: 8.0},
    "wind_v": {0: -1.0, 1000: -2.0, 5000: -4.0},
}


def _patch_meteomatics_fetcher(monkeypatch, profiles=None, recorder=None):
    """Replace the Meteomatics fetcher with an offline fake (no API calls)."""
    profiles = _METEOMATICS_FAKE_PROFILES if profiles is None else profiles

    def fake_fetch(**kwargs):
        if recorder is not None:
            recorder.update(kwargs)
        return profiles

    monkeypatch.setattr(
        "rocketpy.environment.environment.fetch_atmospheric_data_from_meteomatics",
        fake_fetch,
    )


def test_meteomatics_atmosphere_sets_profiles(example_euroc_env, monkeypatch):
    """Build pressure, temperature and wind profiles from Meteomatics data.

    The fake profiles are indexed by height above ground level, so the
    Environment elevation (100 m for the EuRoC fixture) must be added to obtain
    heights above sea level.
    """
    recorder = {}
    _patch_meteomatics_fetcher(monkeypatch, recorder=recorder)

    example_euroc_env.set_atmospheric_model(
        type="Meteomatics", file="mix", username="user", password="pass"
    )

    assert example_euroc_env.atmospheric_model_type == "Meteomatics"
    # AGL 0 m -> ASL 100 m (the fixture elevation)
    assert pytest.approx(101325.0, rel=1e-6) == example_euroc_env.pressure(100)
    assert pytest.approx(288.15, rel=1e-6) == example_euroc_env.temperature(100)
    assert pytest.approx(1.0) == example_euroc_env.wind_velocity_x(100)
    assert pytest.approx(-1.0) == example_euroc_env.wind_velocity_y(100)
    assert pytest.approx(np.sqrt(2.0)) == example_euroc_env.wind_speed(100)
    assert example_euroc_env.max_expected_height == pytest.approx(5100.0)
    # Credentials and model are forwarded to the fetcher.
    assert recorder["username"] == "user"
    assert recorder["password"] == "pass"
    assert recorder["model"] == "mix"


def test_meteomatics_non_string_model_raises(example_euroc_env, monkeypatch):
    """Reject a non-string model instead of silently querying the default.

    Passing a Dataset or a path as ``file`` by accident must not be coerced to
    ``"mix"``, which would quietly query (and charge for) the wrong model.
    """
    _patch_meteomatics_fetcher(monkeypatch)

    with pytest.raises(ValueError, match="Invalid Meteomatics model"):
        example_euroc_env.set_atmospheric_model(
            type="Meteomatics", file=123, username="user", password="pass"
        )


def test_meteomatics_reads_credentials_from_environment(example_euroc_env, monkeypatch):
    """Fall back to the METEOMATICS_* environment variables for credentials."""
    recorder = {}
    _patch_meteomatics_fetcher(monkeypatch, recorder=recorder)
    monkeypatch.setenv("METEOMATICS_USERNAME", "env-user")
    monkeypatch.setenv("METEOMATICS_PASSWORD", "env-pass")

    example_euroc_env.set_atmospheric_model(type="Meteomatics")

    assert recorder["username"] == "env-user"
    assert recorder["password"] == "env-pass"
    assert recorder["model"] == "mix"  # default model when file is omitted
    assert pytest.approx(288.15, rel=1e-6) == example_euroc_env.temperature(100)


def test_meteomatics_missing_credentials_raises(example_euroc_env, monkeypatch):
    """Raise a clear error when no credentials are available."""
    _patch_meteomatics_fetcher(monkeypatch)
    monkeypatch.delenv("METEOMATICS_USERNAME", raising=False)
    monkeypatch.delenv("METEOMATICS_PASSWORD", raising=False)

    with pytest.raises(ValueError, match="username and password"):
        example_euroc_env.set_atmospheric_model(type="Meteomatics")


def test_meteomatics_missing_date_raises(example_plain_env, monkeypatch):
    """Raise when the Environment has no launch date set."""
    _patch_meteomatics_fetcher(monkeypatch)

    with pytest.raises(ValueError, match="launch date"):
        example_plain_env.set_atmospheric_model(
            type="Meteomatics", username="user", password="pass"
        )


def test_meteomatics_drops_missing_values_and_intersects_wind_grid(
    example_euroc_env, monkeypatch
):
    """Drop ``None`` values and keep only wind levels present in both u and v.

    Temperature at 1000 m is ``None`` (dropped), and the wind grids disagree at
    5000 m (only ``wind_u`` has it), so the wind profile must keep only the
    common, non-null levels {0, 1000} m AGL.
    """
    profiles = {
        "temperature": {0: 288.15, 1000: None, 5000: 255.65},
        "pressure": {0: 101325.0, 5000: 54048.0},
        "wind_u": {0: 1.0, 1000: 3.0, 5000: 8.0},
        "wind_v": {0: -1.0, 1000: -2.0},  # missing 5000 -> intersection drops it
    }
    _patch_meteomatics_fetcher(monkeypatch, profiles=profiles)

    example_euroc_env.set_atmospheric_model(
        type="Meteomatics", username="user", password="pass"
    )

    # Wind kept only the two common non-null AGL levels {0, 1000} -> ASL {100, 1100}.
    npt.assert_array_equal(example_euroc_env.height, [100.0, 1100.0])
    assert len(example_euroc_env.wind_us) == 2
    # Temperature dropped the None level: {0, 5000} AGL -> ASL {100, 5100}.
    assert len(example_euroc_env.temperatures) == 2
    assert pytest.approx(255.65, rel=1e-6) == example_euroc_env.temperature(5100)
    assert example_euroc_env.max_expected_height == pytest.approx(5100.0)


def test_meteomatics_no_usable_data_raises(example_euroc_env, monkeypatch):
    """Raise a clear error when the API returns no usable wind data."""
    profiles = {
        "temperature": {0: 288.15},
        "pressure": {0: 101325.0},
        "wind_u": {},
        "wind_v": {},
    }
    _patch_meteomatics_fetcher(monkeypatch, profiles=profiles)

    with pytest.raises(ValueError, match="usable atmospheric data"):
        example_euroc_env.set_atmospheric_model(
            type="Meteomatics", username="user", password="pass"
        )


def test_meteomatics_single_level_profile_raises(example_euroc_env, monkeypatch):
    """Reject a collapsed grid (one level per profile) up front.

    A single altitude level builds a Function that cannot be evaluated at its
    own node, so ``set_atmospheric_model`` must fail immediately with a clear
    message rather than succeed and crash later at ``pressure``/``density``.
    """
    profiles = {
        "temperature": {0: 288.15},
        "pressure": {0: 101325.0},
        "wind_u": {0: 1.0},
        "wind_v": {0: -1.0},
    }
    _patch_meteomatics_fetcher(monkeypatch, profiles=profiles)

    with pytest.raises(ValueError, match="at least two valid altitude levels"):
        example_euroc_env.set_atmospheric_model(
            type="Meteomatics", username="user", password="pass"
        )


class _DummyDataset:
    """Small test double that mimics a netCDF dataset variables mapping."""

    def __init__(self, variable_names):
        self.variables = {name: object() for name in variable_names}


def test_resolve_dictionary_keeps_compatible_mapping(example_plain_env):
    """Keep the user-selected mapping when it already matches dataset keys."""
    gfs_mapping = example_plain_env._Environment__weather_model_map.get("GFS")
    dataset = _DummyDataset(
        [
            "time",
            "lat",
            "lon",
            "isobaric",
            "Temperature_isobaric",
            "Geopotential_height_isobaric",
            "u-component_of_wind_isobaric",
            "v-component_of_wind_isobaric",
        ]
    )

    resolved = example_plain_env._Environment__resolve_dictionary_for_dataset(
        gfs_mapping, dataset
    )

    assert resolved is gfs_mapping


def test_resolve_dictionary_falls_back_to_first_compatible_mapping(example_plain_env):
    """Fallback to the first compatible built-in mapping for legacy-style files."""
    thredds_gfs_mapping = example_plain_env._Environment__weather_model_map.get("GFS")
    dataset = _DummyDataset(
        [
            "time",
            "lat",
            "lon",
            "lev",
            "tmpprs",
            "hgtprs",
            "ugrdprs",
            "vgrdprs",
        ]
    )

    resolved = example_plain_env._Environment__resolve_dictionary_for_dataset(
        thredds_gfs_mapping, dataset
    )

    assert resolved == example_plain_env._Environment__weather_model_map.get(
        "GFS_LEGACY"
    )
    assert resolved["level"] == "lev"
    assert resolved["temperature"] == "tmpprs"
    assert resolved["geopotential_height"] == "hgtprs"


def test_weather_model_mapping_exposes_legacy_aliases():
    """Legacy mapping names should be available and case-insensitive."""
    mapping = WeatherModelMapping()

    assert mapping.get("GFS_LEGACY")["temperature"] == "tmpprs"
    assert mapping.get("gfs_legacy")["temperature"] == "tmpprs"


def test_dictionary_matches_dataset_rejects_missing_projection(example_plain_env):
    """Reject mapping when projection key is declared but variable is missing."""
    # Arrange
    mapping = {
        "time": "time",
        "latitude": "y",
        "longitude": "x",
        "projection": "LambertConformal_Projection",
        "level": "isobaric",
        "temperature": "Temperature_isobaric",
        "geopotential_height": "Geopotential_height_isobaric",
        "geopotential": None,
        "u_wind": "u-component_of_wind_isobaric",
        "v_wind": "v-component_of_wind_isobaric",
    }
    dataset = _DummyDataset(
        [
            "time",
            "y",
            "x",
            "isobaric",
            "Temperature_isobaric",
            "Geopotential_height_isobaric",
            "u-component_of_wind_isobaric",
            "v-component_of_wind_isobaric",
        ]
    )

    # Act
    is_compatible = example_plain_env._Environment__dictionary_matches_dataset(
        mapping, dataset
    )

    # Assert
    assert not is_compatible


def test_dictionary_matches_dataset_accepts_geopotential_only(example_plain_env):
    """Accept mapping when geopotential exists and geopotential height is absent."""
    # Arrange
    mapping = {
        "time": "time",
        "latitude": "latitude",
        "longitude": "longitude",
        "level": "level",
        "temperature": "t",
        "geopotential_height": None,
        "geopotential": "z",
        "u_wind": "u",
        "v_wind": "v",
    }
    dataset = _DummyDataset(
        [
            "time",
            "latitude",
            "longitude",
            "level",
            "t",
            "z",
            "u",
            "v",
        ]
    )

    # Act
    is_compatible = example_plain_env._Environment__dictionary_matches_dataset(
        mapping, dataset
    )

    # Assert
    assert is_compatible


def test_resolve_dictionary_warns_when_falling_back(example_plain_env):
    """Emit warning and return a built-in mapping when fallback is required."""
    # Arrange
    incompatible_mapping = {
        "time": "bad_time",
        "latitude": "bad_lat",
        "longitude": "bad_lon",
        "level": "bad_level",
        "temperature": "bad_temp",
        "geopotential_height": "bad_height",
        "geopotential": None,
        "u_wind": "bad_u",
        "v_wind": "bad_v",
    }
    dataset = _DummyDataset(
        [
            "time",
            "lat",
            "lon",
            "isobaric",
            "Temperature_isobaric",
            "Geopotential_height_isobaric",
            "u-component_of_wind_isobaric",
            "v-component_of_wind_isobaric",
        ]
    )

    # Act
    with pytest.warns(UserWarning, match="Falling back to built-in mapping"):
        resolved = example_plain_env._Environment__resolve_dictionary_for_dataset(
            incompatible_mapping, dataset
        )

    # Assert
    assert resolved == example_plain_env._Environment__weather_model_map.get("GFS")


def test_resolve_dictionary_returns_original_when_no_compatible_builtin(
    example_plain_env,
):
    """Return original mapping unchanged when no built-in mapping can match."""
    # Arrange
    original_mapping = {
        "time": "a",
        "latitude": "b",
        "longitude": "c",
        "level": "d",
        "temperature": "e",
        "geopotential_height": "f",
        "geopotential": None,
        "u_wind": "g",
        "v_wind": "h",
    }
    dataset = _DummyDataset(["foo", "bar"])

    # Act
    resolved = example_plain_env._Environment__resolve_dictionary_for_dataset(
        original_mapping, dataset
    )

    # Assert
    assert resolved is original_mapping


@pytest.mark.parametrize(
    "model_type,file_name,error_message",
    [
        (
            "Forecast",
            "hiresw",
            "HIRESW latest-model shortcut is currently unavailable",
        ),
        (
            "Forecast",
            "nam",
            "NAM latest-model shortcut is no longer available",
        ),
        (
            "Ensemble",
            "gefs",
            "GEFS latest-model shortcut is currently unavailable",
        ),
    ],
)
def test_set_atmospheric_model_blocks_deactivated_shortcuts_case_insensitive(
    example_plain_env,
    model_type,
    file_name,
    error_message,
):
    """Reject deactivated shortcut aliases regardless of input string case."""
    # Arrange
    environment = example_plain_env

    # Act / Assert
    with pytest.raises(ValueError, match=error_message):
        environment.set_atmospheric_model(type=model_type, file=file_name)


def test_validate_dictionary_uses_case_insensitive_file_shortcut(example_plain_env):
    """Infer built-in mapping from file shortcut even when shortcut is lowercase."""
    # Arrange
    environment = example_plain_env

    # Act
    mapping = environment._Environment__validate_dictionary("gfs", None)

    # Assert
    assert mapping == environment._Environment__weather_model_map.get("GFS")


def test_validate_dictionary_raises_type_error_for_invalid_dictionary(
    example_plain_env,
):
    """Raise TypeError when no valid dictionary can be inferred."""
    # Arrange
    environment = example_plain_env

    # Act / Assert
    with pytest.raises(TypeError, match="Please specify a dictionary"):
        environment._Environment__validate_dictionary("not_a_model", None)


def test_set_atmospheric_model_normalizes_shortcut_case_for_forecast(example_plain_env):
    """Normalize shortcut name before lookup and process forecast data."""
    # Arrange
    environment = example_plain_env

    environment._Environment__atm_type_file_to_function_map = {
        "forecast": {
            "GFS": lambda: "fake-dataset",
        },
        "ensemble": {},
    }

    called_arguments = {}

    def fake_process_forecast_reanalysis(dataset, dictionary, conversion_factor):
        called_arguments["dataset"] = dataset
        called_arguments["dictionary"] = dictionary
        called_arguments["conversion_factr"] = conversion_factor

    environment.process_forecast_reanalysis = fake_process_forecast_reanalysis

    # Act
    environment.set_atmospheric_model(type="Forecast", file="gfs")

    # Assert
    assert called_arguments["dataset"] == "fake-dataset"
    assert called_arguments[
        "dictionary"
    ] == environment._Environment__weather_model_map.get("GFS")


def test_set_atmospheric_model_raises_for_unknown_model_type(example_plain_env):
    """Raise ValueError for unknown atmospheric model selector."""
    # Arrange
    environment = example_plain_env

    # Act / Assert
    with pytest.raises(ValueError, match="Unknown model type"):
        environment.set_atmospheric_model(type="unknown_type")


def test_wind_heading_direction_wraparound_interpolation(example_plain_env):
    """Test that wind heading and direction interpolation wraps around correctly
    across the 360°/0° boundary when initialized with a 2D array.
    """
    # Create discrete points at 1000m and 1100m
    # 350 deg at 1000m, 10 deg at 1100m.
    # Midpoint should be 360 deg or 0 deg, NOT 180 deg.
    heading_data = np.array([[1000, 350], [1100, 10]])
    direction_data = np.array([[1000, 350], [1100, 10]])

    example_plain_env._Environment__set_wind_heading_function(heading_data)
    example_plain_env._Environment__set_wind_direction_function(direction_data)

    # Evaluate at midpoint (1050m)
    mid_heading = example_plain_env.wind_heading(1050)
    mid_direction = example_plain_env.wind_direction(1050)

    # Check that it's close to 0 or 360 (which is also 0 modulo 360)
    assert np.isclose(mid_heading, 0.0) or np.isclose(mid_heading, 360.0)
    assert np.isclose(mid_direction, 0.0) or np.isclose(mid_direction, 360.0)

    # Also test another wrap-around case, e.g. 10 to 350
    heading_data2 = np.array([[1000, 10], [1100, 350]])
    example_plain_env._Environment__set_wind_heading_function(heading_data2)
    mid_heading2 = example_plain_env.wind_heading(1050)
    assert np.isclose(mid_heading2, 0.0) or np.isclose(mid_heading2, 360.0)


@pytest.mark.parametrize("shortcut_name", ["AIGFS", "HRRR", "RRFS"])
def test_forecast_shortcut_and_dictionary_are_case_insensitive(
    monkeypatch, shortcut_name
):
    """Ensure forecast shortcuts and built-in dictionaries ignore input casing."""
    # Arrange
    env = Environment(date=(2026, 3, 17, 12), latitude=32.99, longitude=-106.97)

    sentinel_dataset = object()
    env._Environment__atm_type_file_to_function_map["forecast"][shortcut_name] = (
        lambda: sentinel_dataset
    )

    captured = {}

    def fake_process_forecast_reanalysis(file, dictionary, conversion_factor):
        captured["file"] = file
        captured["dictionary"] = dictionary
        captured["conversion_factor"] = conversion_factor

    monkeypatch.setattr(
        env, "process_forecast_reanalysis", fake_process_forecast_reanalysis
    )
    monkeypatch.setattr(env, "calculate_density_profile", lambda: None)
    monkeypatch.setattr(env, "calculate_speed_of_sound_profile", lambda: None)
    monkeypatch.setattr(env, "calculate_dynamic_viscosity", lambda: None)

    # Act
    env.set_atmospheric_model(
        type="forecast",
        file=shortcut_name.lower(),
        dictionary=shortcut_name.lower(),
    )

    # Assert
    expected_dictionary = env._Environment__weather_model_map.get(shortcut_name)
    assert captured["file"] is sentinel_dataset
    assert captured["dictionary"] == expected_dictionary
    assert env.atmospheric_model_file == shortcut_name
    assert env.atmospheric_model_dict == expected_dictionary


def test_weather_model_mapping_get_is_case_insensitive():
    """Ensure built-in mapping names are resolved regardless of casing."""
    mapping = WeatherModelMapping()
    assert mapping.get("aigfs") == mapping.get("AIGFS")
    assert mapping.get("ecmwf_v0") == mapping.get("ECMWF_v0")


@pytest.mark.parametrize(
    "model, expected_factor",
    [
        # NOMADS-GrADS models expose pressure on the 'lev' coordinate in hPa
        # and MUST be scaled by 100 (regression: they were forced to factor 1).
        ("GEFS", 100),
        ("HIRESW", 100),
        # THREDDS (UCAR) models expose pressure on 'isobaric' already in Pa.
        ("GFS", 1),
        ("NAM", 1),
        ("RAP", 1),
        ("HRRR", 1),
        ("RRFS", 1),
        ("AIGFS", 1),
    ],
)
def test_pressure_conversion_factor_autodetect_by_model(
    example_plain_env, model, expected_factor
):
    """Regression test for the GEFS/HIRESW pressure-unit bug: NOMADS-GrADS
    models report pressure in hPa (factor 100), THREDDS models in Pa (factor 1).
    A wrong factor silently corrupts the whole atmospheric profile (100x)."""
    factor = example_plain_env._Environment__determine_pressure_conversion_factor(
        None, None, model
    )
    assert factor == expected_factor


def test_pressure_isa_discretization_bounds(example_plain_env):
    """The pressure_ISA discretization must span the full range of the
    Standard Atmosphere model: from the lowest geopotential layer (-2000 m) up
    to the highest (80000 m), both converted to geometric height. It must also
    be a physically sane pressure curve: altitude strictly increasing, pressure
    strictly decreasing, and sea level (0 m) sampled exactly.
    """

    # Act
    pressure_isa_function = example_plain_env.pressure_ISA
    source_array = pressure_isa_function.source
    altitudes = source_array[:, 0]
    pressures = source_array[:, 1]

    # Expected min/max geometric heights
    earth_radius = example_plain_env.earth_radius
    expected_min_height = geopotential_height_to_geometric_height(-2000, earth_radius)
    expected_max_height = geopotential_height_to_geometric_height(80000, earth_radius)

    # Assert
    assert len(altitudes) == 100
    assert np.isclose(altitudes[0], expected_min_height)
    assert np.isclose(altitudes[-1], expected_max_height)
    assert expected_min_height < 0 < expected_max_height
    # Sea level must be one of the sampled points (split boundary)
    assert np.any(np.isclose(altitudes, 0.0))
    # Physical sanity: altitude increasing, pressure decreasing monotonically
    assert np.all(np.diff(altitudes) > 0)
    assert np.all(np.diff(pressures) < 0)


def test_pressure_isa_base_values_follow_each_layer_formula(example_plain_env):
    """Each base temperature and pressure of the Standard Atmosphere table must
    follow from the layer below it, so a mistyped entry fails here.
    """

    # Arrange
    layers = example_plain_env._Environment__standard_atmosphere_layers
    base_height = layers["geopotential_height"]
    base_pressure = layers["pressure"]
    base_temperature = layers["temperature"]
    beta = layers["beta"]
    g = example_plain_env.standard_g
    r = example_plain_env.air_gas_constant

    # Act and assert
    for i in range(len(base_height) - 1):
        npt.assert_allclose(
            base_temperature[i + 1],
            base_temperature[i] + beta[i] * (base_height[i + 1] - base_height[i]),
            err_msg=f"base temperature at {base_height[i + 1]} m geopotential",
        )
        if beta[i] != 0:
            expected = base_pressure[i] * (
                1
                + beta[i] / base_temperature[i] * (base_height[i + 1] - base_height[i])
            ) ** (-g / (beta[i] * r))
        else:
            expected = base_pressure[i] * np.exp(
                -(base_height[i + 1] - base_height[i]) * (g / (r * base_temperature[i]))
            )
        npt.assert_allclose(
            base_pressure[i + 1],
            expected,
            rtol=1e-5,
            err_msg=f"base pressure at {base_height[i + 1]} m geopotential",
        )


def test_pressure_isa_between_80_and_81_km_matches_closed_form(example_plain_env):
    """The pressure spline passes through the 80 km base knot, so a mistyped
    base value also shows up between 80 and 81 km: compare `env.pressure` with
    the closed form of the layer that holds that height.
    """

    # Arrange
    env = example_plain_env
    height = 80_500  # geometric, m; the knot sits at 81 016 m
    geopotential = env.earth_radius * height / (env.earth_radius + height)
    layers = env._Environment__standard_atmosphere_layers
    base_height = layers["geopotential_height"]
    base_temperature = layers["temperature"]
    base_pressure = layers["pressure"]
    beta = layers["beta"]
    i = max(j for j, h in enumerate(base_height[:-1]) if h <= geopotential)

    # Act
    if beta[i] != 0:
        closed_form = base_pressure[i] * (
            1 + beta[i] / base_temperature[i] * (geopotential - base_height[i])
        ) ** (-env.standard_g / (beta[i] * env.air_gas_constant))
    else:
        closed_form = base_pressure[i] * np.exp(
            -(geopotential - base_height[i])
            * env.standard_g
            / (env.air_gas_constant * base_temperature[i])
        )
    pressure = float(env.pressure(height))

    # Assert: rtol leaves room for the spline interpolation error
    npt.assert_allclose(pressure, closed_form, rtol=1e-2)


# Published values of the U.S. Standard Atmosphere, 1976 (NOAA-S/T 76-1562),
# at geopotential altitude, transcribed from public copies of the standard's
# tables (SI units); the rows marked below come from the layer formulas of the
# standard instead. Every layer base of the model, down to -2 km and up to the
# top of the table. (h_geopotential [m], T [K], p [Pa])
_USSA_1976_LAYER_BASES = [
    (-2e3, 301.15, 1.27774e5),
    (0.0, 288.15, 1.01325e5),
    (11e3, 216.65, 2.26321e4),
    (20e3, 216.65, 5.47489e3),
    (32e3, 228.65, 8.68019e2),
    (47e3, 270.65, 1.10906e2),
    (51e3, 270.65, 6.69389e1),
    (71e3, 214.65, 3.95642),
    (80e3, 196.65, 8.86280e-1),
]

# One mid-layer point per layer, plus -0.5 km and 75 km. Between the layer
# bases the spline of `pressure_ISA` stays within 1.3e-4 of the standard up to
# 71 km (within 2e-5 at the points below) and reaches about 1e-3 near 80 km,
# so the pressure tolerance can be tight enough down there to catch a 1 %
# error in the lapse rate `beta` of the layer.
# (h_geopotential [m], T [K], p [Pa], relative tolerance on p, on rho)
_USSA_1976_MID_LAYER = [
    (-1e3, 294.65, 1.13929e5, 2e-5, 5e-4),  # -2 to 0 km
    (-0.5e3, 291.4, 1.07478e5, 2e-5, 5e-4),  # -2 to 0 km, from the formulas
    (5e3, 255.65, 5.40199e4, 2e-5, 5e-4),  # 0 to 11 km
    (15e3, 216.65, 1.20446e4, 2e-5, 5e-4),  # 11 to 20 km
    (25e3, 221.65, 2.51102e3, 2e-5, 5e-4),  # 20 to 32 km
    (30e3, 226.65, 1.17187e3, 2e-5, 5e-4),  # 20 to 32 km
    (40e3, 251.05, 2.77522e2, 2e-5, 5e-4),  # 32 to 47 km
    (60e3, 245.45, 2.03143e1, 2e-5, 5e-4),  # 51 to 71 km
    (75e3, 206.65, 2.06792, 2e-5, 5e-4),  # 71 to 80 km, from the formulas
    # Same layer, from the formulas. The natural end condition of the
    # `pressure_ISA` spline leaves a residual of 8.5e-4 here, hence the 1e-3.
    (79.5e3, 197.65, 0.96649, 1e-3, 1e-3),
]

_USSA_1976_GAS_CONSTANT = 287.05287  # J/(kg K), ISO 2533 (USSA 1976: 287.0531)


def _at_geopotential_height(env, h_geopotential):
    """Geometric height that corresponds to a geopotential height."""
    return geopotential_height_to_geometric_height(h_geopotential, env.earth_radius)


def _assert_published_pressure_and_density(
    env, geometric_height, t_ref, p_ref, ptol, rtol
):
    """Check `env` against a published value of the standard: pressure to
    `ptol` relative, density to `rtol` relative, with density checked as
    p / (R_specific T).
    """
    assert abs(env.pressure(geometric_height) / p_ref - 1.0) <= ptol
    rho_ref = p_ref / (_USSA_1976_GAS_CONSTANT * t_ref)
    assert abs(env.density(geometric_height) / rho_ref - 1.0) <= rtol


@pytest.mark.parametrize("h_geopotential, t_ref, p_ref", _USSA_1976_LAYER_BASES)
def test_standard_atmosphere_layer_bases_match_published_values(
    example_plain_env, h_geopotential, t_ref, p_ref
):
    """The default atmosphere must reproduce the published U.S. Standard
    Atmosphere, 1976 (NOAA-S/T 76-1562) at every layer base: temperature to
    1e-3 K, pressure and density to 5e-4 relative, with the height converted
    from geopotential to geometric altitude.
    """
    geometric_height = _at_geopotential_height(example_plain_env, h_geopotential)
    # Temperature is piecewise linear, so the base values are exact up to
    # rounding.
    assert abs(example_plain_env.temperature(geometric_height) - t_ref) <= 1e-3
    _assert_published_pressure_and_density(
        example_plain_env, geometric_height, t_ref, p_ref, 5e-4, 5e-4
    )


@pytest.mark.parametrize(
    "h_geopotential, t_ref, p_ref, ptol, rtol", _USSA_1976_MID_LAYER
)
def test_standard_atmosphere_mid_layer_matches_published_values(
    example_plain_env, h_geopotential, t_ref, p_ref, ptol, rtol
):
    """The default atmosphere must match the published U.S. Standard
    Atmosphere, 1976 (NOAA-S/T 76-1562) between the layer bases: pressure to
    2e-5 relative, density to 5e-4, temperature to 0.05 K, and 1e-3 on
    pressure and density at 79.5 km (see the table above).

    Mid-layer temperature differs from the standard by a few hundredths of a
    kelvin, because the model is linear in geometric height and the standard
    in geopotential height.
    """
    geometric_height = _at_geopotential_height(example_plain_env, h_geopotential)
    assert abs(example_plain_env.temperature(geometric_height) - t_ref) <= 0.05
    _assert_published_pressure_and_density(
        example_plain_env, geometric_height, t_ref, p_ref, ptol, rtol
    )


@pytest.mark.parametrize("height", [82_000, 90_000, 100_000, 120_000, 200_000])
def test_pressure_isa_above_the_top_knot_is_the_top_knot_value(
    example_plain_env, height
):
    """Above the top knot of the spline (81 km ASL) `env.pressure` must keep
    the value of that knot, the 80 km base pressure. Extrapolating the spline
    naturally there used to return a negative pressure and then a growing one.
    """

    # Arrange
    env = example_plain_env
    top_knot = env.pressure_ISA.source[-1]

    # Act
    pressure = float(env.pressure(height))

    # Assert
    assert pressure > 0
    npt.assert_allclose(pressure, top_knot[1], rtol=1e-9)


def test_barometric_height_does_not_come_back_down(example_plain_env):
    """`barometric_height` is the inverse of `pressure_ISA`. Below the top
    knot pressure it must keep the height of that knot (81 km ASL); the natural
    extrapolation used to return decreasing heights for decreasing pressures.
    """

    # Arrange
    env = example_plain_env
    top_knot = env.pressure_ISA.source[-1]
    pressures = top_knot[1] * np.array([0.5, 0.2, 0.1, 0.02, 0.01, 1e-3, 1e-4])

    # Act
    heights = np.array([float(env.barometric_height(p)) for p in pressures])

    # Assert
    assert np.all(np.diff(heights) >= 0)
    npt.assert_allclose(heights, top_knot[0], rtol=1e-9)


@pytest.mark.parametrize("height", [-3_000, -5_000, -10_000])
def test_pressure_isa_below_the_bottom_knot_is_the_bottom_knot_value(
    example_plain_env, height
):
    """Below the bottom knot of the spline (-2 km ASL) `env.pressure` must keep
    the value of that knot. The natural extrapolation used to return a pressure
    that grew as the height fell, negative by -10 km.
    """

    # Arrange
    env = example_plain_env
    bottom_knot = env.pressure_ISA.source[0]

    # Act
    pressure = float(env.pressure(height))

    # Assert
    assert pressure > 0
    npt.assert_allclose(pressure, bottom_knot[1], rtol=1e-9)


def test_barometric_height_above_the_bottom_knot_pressure(example_plain_env):
    """`barometric_height` must keep the height of the bottom knot (-2 km ASL)
    for pressures above its value. The natural extrapolation used to return
    heights that fell as the pressure rose.
    """

    # Arrange
    env = example_plain_env
    bottom_knot = env.pressure_ISA.source[0]
    pressures = bottom_knot[1] * np.array([1.2, 2, 5, 10])

    # Act
    heights = np.array([float(env.barometric_height(p)) for p in pressures])

    # Assert
    assert np.all(np.diff(heights) <= 0)
    npt.assert_allclose(heights, bottom_knot[0], rtol=1e-9)


@pytest.mark.parametrize(
    "model, expected_factor",
    [("GEFS", 100), ("HIRESW", 100), ("GFS", 1), ("AIGFS", 1)],
)
def test_pressure_conversion_factor_autodetect_by_dictionary(
    example_plain_env, model, expected_factor
):
    """Model shortcuts arriving via ``dictionary`` (the realistic download
    path) must map to the same factor as when they arrive via ``file``."""
    factor = example_plain_env._Environment__determine_pressure_conversion_factor(
        None, model, None
    )
    assert factor == expected_factor


@pytest.mark.parametrize(
    "units, expected_levels",
    [
        ("mb", [100000.0, 85000.0]),
        ("millibar", [100000.0, 85000.0]),
        ("millibars", [100000.0, 85000.0]),
        ("hPa", [100000.0, 85000.0]),
        ("mbar", [100000.0, 85000.0]),
        ("Pa", [1000.0, 850.0]),
    ],
)
def test_get_pressure_levels_from_file_unit_synonyms(units, expected_levels):
    """hPa/millibar unit synonyms auto-scale by 100; Pa by 1."""

    class _Var:
        def __init__(self, values, units):
            self._values = np.asarray(values)
            self.units = units

        def __getitem__(self, key):
            return self._values[key]

    class _DS:
        def __init__(self, var):
            self.variables = {"lev": var}

    dataset = _DS(_Var([1000.0, 850.0], units))
    levels = get_pressure_levels_from_file(dataset, {"level": "lev"}, None)
    npt.assert_allclose(levels, expected_levels)


@pytest.mark.parametrize(
    "unit, expected",
    [
        ("mbar", 100),
        ("mb", 100),
        ("hPa", 100),
        ("millibar", 100),
        ("millibars", 100),
        ("hectopascal", 100),
        ("Pa", 1),
        ("pascal", 1),
        ("parsecs", None),
        ("", None),
    ],
)
def test_pressure_unit_to_factor(unit, expected):
    """The shared unit->factor helper: hPa synonyms ->100, Pa ->1, else None."""

    assert pressure_unit_to_factor(unit) == expected


@pytest.mark.parametrize("unit, expected", [("mb", 100), ("millibar", 100), ("Pa", 1)])
def test_pressure_conversion_factor_explicit_unit_synonyms(
    example_plain_env, unit, expected
):
    """An explicit string ``pressure_conversion_factor`` accepts the same unit
    synonyms as file auto-detection (Copilot review consistency fix)."""
    factor = example_plain_env._Environment__determine_pressure_conversion_factor(
        unit, None, None
    )
    assert factor == expected


def test_set_atmospheric_model_rejects_unknown_pressure_unit(example_plain_env):
    """An unrecognized ``pressure_conversion_factor`` unit is rejected during
    validation, before any file access."""
    with pytest.raises(ValueError, match="pressure_conversion_factor"):
        example_plain_env.set_atmospheric_model(
            type="Forecast", file="dummy", pressure_conversion_factor="parsecs"
        )


@pytest.mark.parametrize(
    ("file", "model"), [(None, "gfs"), ("GFS", "gfs"), ("ICONEU", "iconEu")]
)
def test_windy_uses_its_default_model_when_none_is_given(
    example_plain_env, monkeypatch, file, model
):
    asked = []

    def fetch(latitude, longitude, model, api_key):  # pylint: disable=unused-argument
        asked.append((model, api_key))
        raise RuntimeError("stop before any download")

    monkeypatch.setattr(
        "rocketpy.environment.environment.fetch_atmospheric_data_from_windy", fetch
    )
    monkeypatch.setenv("WINDY_API_KEY", "from-env")

    with pytest.raises(RuntimeError, match="stop before any download"):
        example_plain_env.set_atmospheric_model(type="windy", file=file)
    assert asked == [(model, "from-env")]


def test_windy_without_an_api_key_raises_before_any_request(
    example_plain_env, monkeypatch
):
    monkeypatch.delenv("WINDY_API_KEY", raising=False)
    monkeypatch.setattr(
        "rocketpy.environment.environment.fetch_atmospheric_data_from_windy",
        lambda *_: pytest.fail("no request should be made without a key"),
    )

    with pytest.raises(ValueError, match="WINDY_API_KEY"):
        example_plain_env.set_atmospheric_model(type="windy", file="GFS")


@pytest.mark.parametrize("model", ["ECMWF", "ICON"])
def test_windy_models_missing_from_the_official_api_point_to_open_meteo(
    example_plain_env, model
):
    with pytest.raises(ValueError, match="open_meteo"):
        example_plain_env.set_atmospheric_model(type="windy", file=model, api_key="k")


def _windy_point_forecast(launch_ms, surface_pressure=99000.0, null_profile=False):
    """A Point Forecast API response with an ISA-like profile at ``launch_ms``.

    The steps before and after the launch carry a 50 m/s wind, so a wrong time
    index shows up in the wind.
    """
    response = {"ts": [launch_ms - 3 * 3600e3, launch_ms, launch_ms + 3 * 3600e3]}
    units = {"pressure-surface": "Pa"}
    response["pressure-surface"] = [None, surface_pressure, None]
    for level in WINDY_PRESSURE_LEVELS:
        gh = 44330.8 * (1 - (level / 1013.25) ** 0.190263)
        values = {
            "gh": gh,
            "temp": max(288.15 - 0.0065 * gh, 216.65),
            "wind_u": 5.0,
            "wind_v": -3.0,
        }
        for name, value in values.items():
            key = f"{name}-{level}h"
            if null_profile:
                response[key] = [None, None, None]
            elif name.startswith("wind"):
                response[key] = [50.0, value, 50.0]
            else:
                response[key] = [value, value, value]
            units[key] = {"gh": "m", "temp": "K"}.get(name, "m*s-1")
    response["units"] = units
    return response


def test_windy_builds_the_profile_from_the_point_forecast_response(
    example_euroc_env, monkeypatch
):
    launch_ms = netCDF4.date2num(
        example_euroc_env.datetime_date, "milliseconds since 1970-01-01 00:00:00"
    )
    monkeypatch.setattr(
        "rocketpy.environment.environment.fetch_atmospheric_data_from_windy",
        lambda *_: _windy_point_forecast(launch_ms),
    )

    example_euroc_env.set_atmospheric_model(type="Windy", file="GFS", api_key="k")

    height_850 = example_euroc_env.barometric_height(85000)
    assert height_850 == pytest.approx(1457, abs=5)
    assert example_euroc_env.temperature(height_850) == pytest.approx(278.7, abs=0.5)
    assert example_euroc_env.wind_velocity_x(1000) == pytest.approx(5.0)
    assert example_euroc_env.wind_velocity_y(1000) == pytest.approx(-3.0)
    # 990 hPa lies between the 1000 hPa (111 m) and 950 hPa (540 m) levels.
    assert example_euroc_env.elevation == pytest.approx(197, abs=5)


def test_windy_without_data_at_the_launch_site_raises_value_error(
    example_euroc_env, monkeypatch
):
    launch_ms = netCDF4.date2num(
        example_euroc_env.datetime_date, "milliseconds since 1970-01-01 00:00:00"
    )
    monkeypatch.setattr(
        "rocketpy.environment.environment.fetch_atmospheric_data_from_windy",
        lambda *_: _windy_point_forecast(launch_ms, null_profile=True),
    )

    with pytest.warns(UserWarning), pytest.raises(ValueError, match="ICON-EU"):
        example_euroc_env.set_atmospheric_model(
            type="Windy", file="ICONEU", api_key="k"
        )


def _launch_ms(env):
    return netCDF4.date2num(env.datetime_date, "milliseconds since 1970-01-01 00:00:00")


def test_windy_keeps_the_elevation_when_the_surface_pressure_is_null(
    example_euroc_env, monkeypatch
):
    monkeypatch.setattr(
        "rocketpy.environment.environment.fetch_atmospheric_data_from_windy",
        lambda *_: _windy_point_forecast(
            _launch_ms(example_euroc_env), surface_pressure=None
        ),
    )

    example_euroc_env.set_atmospheric_model(type="Windy", file="GFS", api_key="k")

    assert example_euroc_env.elevation == 100


def test_windy_unknown_unit_raises_value_error(example_euroc_env, monkeypatch):
    response = _windy_point_forecast(_launch_ms(example_euroc_env))
    response["units"]["temp-850h"] = "°F"
    monkeypatch.setattr(
        "rocketpy.environment.environment.fetch_atmospheric_data_from_windy",
        lambda *_: response,
    )

    with pytest.raises(ValueError, match="unknown unit"):
        example_euroc_env.set_atmospheric_model(type="Windy", file="GFS", api_key="k")


@pytest.mark.parametrize("days", [-2, 20])
def test_windy_launch_outside_the_forecast_raises_value_error(
    example_euroc_env, monkeypatch, days
):
    response = _windy_point_forecast(_launch_ms(example_euroc_env))
    monkeypatch.setattr(
        "rocketpy.environment.environment.fetch_atmospheric_data_from_windy",
        lambda *_: response,
    )
    example_euroc_env.set_date(example_euroc_env.datetime_date + timedelta(days=days))

    with pytest.raises(ValueError, match="outside the Windy"):
        example_euroc_env.set_atmospheric_model(type="Windy", file="GFS", api_key="k")


def _hydrostatic_pressure_and_temperature(env, height, base_height, base_p, base_t):
    """Closed-form ISA troposphere hydrostatic continuation below ``base_height``."""
    lapse_rate = -6.5e-3
    temperature = base_t + lapse_rate * (height - base_height)
    exponent = -env.standard_g / (lapse_rate * env.air_gas_constant)
    pressure = base_p * (temperature / base_t) ** exponent
    return pressure, temperature


def test_reanalysis_extrapolates_below_lowest_pressure_level():
    """Continue pressure, temperature and derived profiles hydrostatically below
    the lowest weather level while keeping constant extrapolation above the top.
    """
    # Arrange
    env = Environment(
        date=(2023, 10, 14, 14), latitude=39.39, longitude=-8.2895, elevation=107
    )

    # Act
    env.set_atmospheric_model(
        type="Reanalysis",
        file="data/weather/euroc_2023_all_windows.nc",
        dictionary="ECMWF",
    )

    # Assert
    base_height = float(np.min(env.height))
    lowest_idx = int(np.argmin(env.height))
    base_pressure = float(env.levels[lowest_idx])
    base_temperature = float(env.temperature(base_height))
    assert base_height > env.elevation

    expected_p, expected_t = _hydrostatic_pressure_and_temperature(
        env, 107.0, base_height, base_pressure, base_temperature
    )
    assert float(env.pressure(107.0)) == pytest.approx(expected_p, abs=0.5)
    assert float(env.pressure(107.0)) == pytest.approx(100683.0, abs=1.0)
    assert float(env.temperature(107.0)) == pytest.approx(expected_t, abs=1e-6)

    expected_density = float(env.pressure(107.0)) / (
        env.air_gas_constant * float(env.temperature(107.0))
    )
    assert env.density.is_array_source()
    assert float(env.density(107.0)) == pytest.approx(expected_density, rel=1e-5)
    assert float(env.speed_of_sound(107.0)) == pytest.approx(
        (1.4 * env.air_gas_constant * float(env.temperature(107.0))) ** 0.5, rel=1e-6
    )
    assert float(env.dynamic_viscosity(107.0)) > float(
        env.dynamic_viscosity(base_height)
    )

    # barometric_height must invert pressure accurately below and above base_height
    for height in (-400.0, 0.0, 107.0, 140.0, 170.0, 200.0):
        assert float(env.barometric_height(env.pressure(height))) == pytest.approx(
            height, abs=1e-6
        )

    # Wind stays constant below the lowest weather level
    assert float(env.wind_velocity_x(107.0)) == pytest.approx(
        float(env.wind_velocity_x(base_height)), rel=1e-9
    )

    # Constant extrapolation above the top level is preserved (never negative)
    top_height = float(np.max(env.height))
    top_pressure = float(env.pressure(top_height))
    top_temperature = float(env.temperature(top_height))
    for high_alt in (top_height + 10_000.0, top_height + 50_000.0):
        assert float(env.pressure(high_alt)) == pytest.approx(top_pressure, rel=1e-9)
        assert float(env.pressure(high_alt)) > 0.0
        assert float(env.temperature(high_alt)) == pytest.approx(
            top_temperature, rel=1e-9
        )


def test_reanalysis_extrapolation_survives_late_elevation_and_serialization():
    """Lower-atmosphere extrapolation does not depend on initial elevation and
    is preserved across ``to_dict`` / ``from_dict`` round-trips.
    """
    # Arrange
    env = Environment(
        date=(2023, 10, 14, 14), latitude=39.39, longitude=-8.2895, elevation=1400
    )

    # Act
    env.set_atmospheric_model(
        type="Reanalysis",
        file="data/weather/euroc_2023_all_windows.nc",
        dictionary="ECMWF",
    )
    env.set_elevation(107)
    restored = Environment.from_dict(env.to_dict())

    # Assert
    assert float(env.pressure(107.0)) == pytest.approx(100683.0, abs=1.0)
    assert float(restored.pressure(107.0)) == pytest.approx(
        float(env.pressure(107.0)), rel=1e-9
    )
    assert float(restored.temperature(107.0)) == pytest.approx(
        float(env.temperature(107.0)), rel=1e-9
    )
    assert float(restored.density(107.0)) == pytest.approx(
        float(env.density(107.0)), rel=1e-9
    )
    assert float(restored.barometric_height(restored.pressure(107.0))) == pytest.approx(
        107.0, abs=1e-6
    )


def test_windy_extrapolates_below_lowest_level_for_high_surface_pressure(
    example_euroc_env, monkeypatch
):
    """Windy profiles continue hydrostatically below 1000 hPa so high surface
    pressures yield consistent pad elevation and pressure.
    """
    # Arrange
    monkeypatch.setattr(
        "rocketpy.environment.environment.fetch_atmospheric_data_from_windy",
        lambda *_: _windy_point_forecast(
            _launch_ms(example_euroc_env), surface_pressure=101325.0
        ),
    )

    # Act
    example_euroc_env.set_atmospheric_model(type="Windy", file="GFS", api_key="k")

    # Assert
    assert example_euroc_env.elevation == pytest.approx(0.0, abs=1.0)
    assert float(example_euroc_env.pressure(example_euroc_env.elevation)) == (
        pytest.approx(101325.0, abs=1.0)
    )
    assert float(
        example_euroc_env.barometric_height(example_euroc_env.pressure(0.0))
    ) == pytest.approx(0.0, abs=1e-6)


def test_ensemble_extrapolates_below_lowest_member_level():
    """Ensemble members continue pressure and temperature hydrostatically below
    their lowest level.
    """
    # Arrange
    env = Environment(latitude=32.99, longitude=-106.97, elevation=0.0)
    env.create_ensemble(_user_defined_ensemble_profiles())

    # Act: member 1 starts at 100 m ASL (101325 Pa, 290 K)
    env.select_ensemble_member(1)

    # Assert
    expected_p, expected_t = _hydrostatic_pressure_and_temperature(
        env, 0.0, 100.0, 101325.0, 290.0
    )
    assert float(env.pressure(0.0)) == pytest.approx(expected_p, abs=0.5)
    assert float(env.temperature(0.0)) == pytest.approx(expected_t, abs=1e-6)
    assert float(env.barometric_height(env.pressure(0.0))) == pytest.approx(
        0.0, abs=1e-6
    )


def test_open_meteo_extrapolates_below_lowest_level(example_euroc_env, monkeypatch):
    """Open-Meteo profiles continue hydrostatically below the 1000 hPa level."""
    # Arrange
    response = {
        "latitude": 39.4,
        "longitude": -8.3,
        "elevation": 50.0,
        "hourly": {
            "time": [int(example_euroc_env.datetime_date.timestamp())],
            "geopotential_height_1000hPa": [200.0],
            "temperature_1000hPa": [20.0],
            "wind_speed_1000hPa": [5.0],
            "wind_direction_1000hPa": [270.0],
            "geopotential_height_850hPa": [1600.0],
            "temperature_850hPa": [10.0],
            "wind_speed_850hPa": [10.0],
            "wind_direction_850hPa": [270.0],
        },
    }
    monkeypatch.setattr(
        "rocketpy.environment.environment.fetch_open_meteo_forecast",
        lambda *_args, **_kwargs: response,
    )

    # Act
    example_euroc_env.set_atmospheric_model(type="open_meteo")

    # Assert
    base_height = float(example_euroc_env.height[0])
    expected_p, expected_t = _hydrostatic_pressure_and_temperature(
        example_euroc_env, 50.0, base_height, 100_000.0, 293.15
    )
    assert float(example_euroc_env.pressure(50.0)) == pytest.approx(expected_p, abs=0.5)
    assert float(example_euroc_env.temperature(50.0)) == pytest.approx(
        expected_t, abs=1e-6
    )
    assert float(
        example_euroc_env.barometric_height(example_euroc_env.pressure(50.0))
    ) == pytest.approx(50.0, abs=1e-6)


def test_lower_atmosphere_extrapolation_is_independent_of_level_order(
    example_plain_env,
):
    """Ascending and descending pressure-level orderings yield the same
    hydrostatic lower-atmosphere extension.
    """
    # Arrange
    heights = np.array([200.0, 1500.0, 5500.0])
    pressures = np.array([100_000.0, 85_000.0, 50_000.0])
    temperatures = np.array([295.0, 285.0, 255.0])

    # Act
    asc_h, asc_p, asc_t = example_plain_env._Environment__extrapolate_lower_atmosphere(
        heights, pressures, temperatures
    )
    desc_h, desc_p, desc_t = (
        example_plain_env._Environment__extrapolate_lower_atmosphere(
            heights[::-1], pressures[::-1], temperatures[::-1]
        )
    )

    # Assert
    asc_order = np.argsort(asc_h)
    desc_order = np.argsort(desc_h)
    npt.assert_allclose(asc_h[asc_order], desc_h[desc_order])
    npt.assert_allclose(asc_p[asc_order], desc_p[desc_order])
    npt.assert_allclose(asc_t[asc_order], desc_t[desc_order])


@pytest.mark.parametrize(
    "heights, pressures, temperatures",
    [
        (
            [-2000.0, 0.0, 1000.0],
            [127_000.0, 101_325.0, 90_000.0],
            [301.0, 288.0, 281.0],
        ),
        (
            [-2500.0, 0.0, 1000.0],
            [134_000.0, 101_325.0, 90_000.0],
            [304.0, 288.0, 281.0],
        ),
        ([200.0, 1500.0], [0.0, 85_000.0], [295.0, 285.0]),
        ([200.0, 1500.0], [100_000.0, 85_000.0], [0.0, 285.0]),
    ],
)
def test_lower_atmosphere_extrapolation_skips_boundary_and_invalid_inputs(
    example_plain_env, heights, pressures, temperatures
):
    """Leave profiles unchanged when already at/below the lower floor or when
    the lowest pressure or temperature is non-positive.
    """
    # Act
    out_h, out_p, out_t = example_plain_env._Environment__extrapolate_lower_atmosphere(
        heights, pressures, temperatures
    )

    # Assert
    npt.assert_allclose(out_h, heights)
    npt.assert_allclose(out_p, pressures)
    npt.assert_allclose(out_t, temperatures)


def test_create_ensemble_from_reanalysis_environment_functions():
    """Environments loaded from weather files share a common lower height across
    pressure, temperature and wind Functions so ``create_ensemble`` accepts them.
    """
    # Arrange
    members = []
    envs = []
    for day in (13, 14):
        env = Environment(
            date=(2023, 10, day, 14),
            latitude=39.39,
            longitude=-8.2895,
            elevation=107,
        )
        env.set_atmospheric_model(
            type="Reanalysis",
            file="data/weather/euroc_2023_all_windows.nc",
            dictionary="ECMWF",
        )
        envs.append(env)
        members.append(
            {
                "pressure": env.pressure,
                "temperature": env.temperature,
                "wind_u": env.wind_velocity_x,
                "wind_v": env.wind_velocity_y,
            }
        )

    # Act
    ensemble = Environment(latitude=39.39, longitude=-8.2895, elevation=107)
    ensemble.create_ensemble(members)

    # Assert
    for idx, src in enumerate(envs):
        ensemble.select_ensemble_member(idx)
        base_height = float(np.min(src.height))
        assert src.wind_velocity_x.source[0, 0] == pytest.approx(
            src.pressure.source[0, 0]
        )
        assert src.wind_velocity_y.source[0, 0] == pytest.approx(
            src.pressure.source[0, 0]
        )
        for height in (-1000.0, 107.0):
            assert float(ensemble.pressure(height)) == pytest.approx(
                float(src.pressure(height)), abs=0.5
            )
            assert float(ensemble.temperature(height)) == pytest.approx(
                float(src.temperature(height)), abs=1e-4
            )
            assert float(ensemble.wind_velocity_x(height)) == pytest.approx(
                float(src.wind_velocity_x(base_height)), abs=1e-6
            )
            assert float(ensemble.wind_velocity_y(height)) == pytest.approx(
                float(src.wind_velocity_y(base_height)), abs=1e-6
            )
