import json
import os
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import patch

import matplotlib as plt
import netCDF4
import numpy as np
import pytest
from matplotlib import pyplot

from rocketpy import EnvironmentAnalysis, Function
from rocketpy.plots.environment_analysis_plots import _EnvironmentAnalysisPlots
from rocketpy.tools import import_optional_dependency
from rocketpy.units import convert_units

plt.rcParams.update({"figure.max_open_warning": 0})


@patch("rocketpy.environment.environment_analysis._EnvironmentAnalysisPlots")
@patch("rocketpy.environment.environment_analysis._EnvironmentAnalysisPrints")
@patch.object(
    EnvironmentAnalysis,
    "_EnvironmentAnalysis__check_requirements",
)
@patch(
    "rocketpy.environment.environment_analysis.import_optional_dependency",
    side_effect=ImportError("timezonefinder is not installed"),
)
def test_missing_timezonefinder_defaults_to_utc(
    _mock_import_optional_dependency,
    _mock_check_requirements,
    _mock_prints,
    _mock_plots,
):
    """Use UTC when automatic timezone detection is unavailable."""
    # Arrange
    start_date = datetime(2026, 1, 1)
    end_date = datetime(2026, 1, 2)

    # Act
    with pytest.warns(UserWarning, match="defaulting to UTC"):
        analysis = EnvironmentAnalysis(
            start_date=start_date,
            end_date=end_date,
            latitude=0,
            longitude=0,
            timezone=None,
        )

    # Assert
    assert analysis.preferred_timezone.zone == "UTC"
    assert analysis.start_date.tzinfo is not None
    assert analysis.end_date.tzinfo is not None


@pytest.mark.parametrize(
    "unit_system, standard_gravity",
    [("metric", 1), ("imperial", 9.80665 / 0.3048), ("SI", 9.80665)],
)
@patch("rocketpy.environment.environment_analysis._EnvironmentAnalysisPlots")
@patch("rocketpy.environment.environment_analysis._EnvironmentAnalysisPrints")
@patch.object(
    EnvironmentAnalysis,
    "_EnvironmentAnalysis__check_requirements",
)
def test_unit_system_acceleration_is_an_acceleration_unit(
    _mock_check_requirements,
    _mock_prints,
    _mock_plots,
    unit_system,
    standard_gravity,
):
    """The acceleration unit of each unit system should convert standard
    gravity as an acceleration, not as a mass ("g" is gram in the table)."""
    analysis = EnvironmentAnalysis(
        start_date=datetime(2026, 1, 1),
        end_date=datetime(2026, 1, 2),
        latitude=0,
        longitude=0,
        timezone="UTC",
        unit_system=unit_system,
    )

    converted = convert_units(9.80665, "m/s^2", analysis.unit_system["acceleration"])

    assert converted == pytest.approx(standard_gravity, rel=1e-9)


def test_average_wind_speed_profile_sigma_curves_are_symmetric():
    """For evenly spread wind speeds, each pair of sigma curves should be
    centered on the mean."""
    # Arrange
    mean = np.array([10.0, 20.0])
    plots = object.__new__(_EnvironmentAnalysisPlots)
    plots.env_analysis = SimpleNamespace(
        average_wind_speed_profile=mean,
        wind_speed_profiles_list=[mean + offset for offset in np.linspace(-5, 5, 101)],
        altitude_list=np.array([0.0, 10000.0]),
        unit_system={"length": "m", "wind_speed": "m/s"},
    )

    # Act
    try:
        with patch("rocketpy.plots.environment_analysis_plots.show_or_save_plot"):
            plots.average_wind_speed_profile()
            curves = [line.get_xdata() for line in pyplot.gca().lines[1:5]]
    finally:
        pyplot.close("all")

    # Assert
    lower_1sigma, upper_1sigma, lower_2sigma, upper_2sigma = curves
    assert (lower_1sigma + upper_1sigma) / 2 == pytest.approx(mean)
    assert (lower_2sigma + upper_2sigma) / 2 == pytest.approx(mean)


def _analysis_with_synthetic_data(unit_system):
    """EnvironmentAnalysis whose weather files were already parsed, with one
    sounding from 0 to 12 km above a launch site at 100 m."""
    heights = np.linspace(0, 12000, 25)
    profiles = {
        "pressure": 1000 * np.exp(-heights / 8000),
        "temperature": 290 - 0.0065 * heights,
        "wind_speed": 5 + heights / 1000,
        "wind_velocity_x": 5 + heights / 1000,
        "wind_velocity_y": 0 * heights,
    }
    sounding = {
        key: Function(
            np.column_stack((heights, values)),
            inputs="Height Above Ground Level (m)",
            outputs=key,
            extrapolation="constant",
        )
        for key, values in profiles.items()
    }
    with (
        patch("rocketpy.environment.environment_analysis._EnvironmentAnalysisPlots"),
        patch("rocketpy.environment.environment_analysis._EnvironmentAnalysisPrints"),
        patch.object(EnvironmentAnalysis, "_EnvironmentAnalysis__check_requirements"),
    ):
        analysis = EnvironmentAnalysis(
            start_date=datetime(2026, 1, 1),
            end_date=datetime(2026, 1, 2),
            latitude=0,
            longitude=0,
            timezone="UTC",
            unit_system=unit_system,
        )
    vars(analysis)["_EnvironmentAnalysis__parse_pressure_level_data"] = (
        {"2026 01 01": {"12": sounding}},
    )
    vars(analysis)["_EnvironmentAnalysis__parse_surface_data"] = (*[None] * 5, 100)
    return analysis


@pytest.mark.parametrize("unit_system", ["SI", "metric", "imperial"])
def test_environment_object_uses_heights_above_sea_level(unit_system):
    """The profiles start at the launch site, 100 m above sea level."""
    analysis = _analysis_with_synthetic_data(unit_system)
    sounding = analysis.original_pressure_level_data["2026 01 01"]["12"]

    env = analysis.create_environment_object()

    for height in (0, 1000, 5000):
        assert env.pressure(env.elevation + height) == pytest.approx(
            100 * sounding["pressure"](height), rel=1e-4
        )
        assert env.temperature(env.elevation + height) == pytest.approx(
            sounding["temperature"](height), rel=1e-4
        )
        assert env.wind_velocity_x(env.elevation + height) == pytest.approx(
            sounding["wind_velocity_x"](height), rel=1e-4
        )


@pytest.mark.parametrize("unit_system", ["SI", "metric", "imperial"])
def test_exported_profile_heights_are_above_sea_level(unit_system, tmp_path):
    """The exported heights start at the site elevation, in the analysis units."""
    analysis = _analysis_with_synthetic_data(unit_system)
    vars(analysis)["hours"] = [12]

    analysis.export_mean_profiles(str(tmp_path / "profiles"))
    with open(tmp_path / "profiles.json", encoding="utf-8") as file:
        exported = json.load(file)

    for name in ("pressure", "temperature", "wind_velocity_x", "wind_velocity_y"):
        heights = np.array(exported[f"atmospheric_model_{name}_profile"]["12"])[:, 0]
        assert heights == pytest.approx(
            exported["elevation"] + analysis.altitude_list, rel=1e-9
        )


def _forecast_plot_with_imperial_heights():
    """Create an hourly forecast plot input with keys and heights in their
    respective source units."""
    heights_agl_ft = np.array([0.0, 1000.0, 2000.0])
    profile = np.array([1.0, 2.0, 3.0])
    hours = (0, 6, 12, 18)
    wind_speed = Function(
        np.array([[0.0, 0.0], [5000.0, 5.0]]),
        inputs="Height Above Sea Level (m)",
        outputs="Wind Speed (m/s)",
    )
    forecast = {str(hour): SimpleNamespace(wind_speed=wind_speed) for hour in hours}
    analysis = SimpleNamespace(
        hours=list(hours),
        average_wind_speed_profile_by_hour={
            hour: [profile, heights_agl_ft] for hour in hours
        },
        forecast=forecast,
        unit_system={"length": "ft", "wind_speed": "m/s"},
        original_elevation=100,
    )
    plots = object.__new__(_EnvironmentAnalysisPlots)
    plots.env_analysis = analysis
    return plots, wind_speed, heights_agl_ft


@pytest.mark.parametrize(
    "method, variable",
    [
        ("average_surface_temperature_evolution", "surface_temperature"),
        ("average_surface10m_wind_speed_evolution", "surface10m_wind_velocity_x"),
        ("average_surface100m_wind_speed_evolution", "surface100m_wind_velocity_x"),
    ],
)
def test_surface_evolution_when_the_first_date_has_fewer_hours(method, variable):
    """Each date and the mean should be plotted at their own hours."""
    # Arrange
    entries = {
        str(hour): {
            "surface_temperature": 0.0,
            "surface10m_wind_velocity_x": 0.0,
            "surface10m_wind_velocity_y": 0.0,
            "surface100m_wind_velocity_x": 0.0,
            "surface100m_wind_velocity_y": 0.0,
            variable: hour + 1.0,
        }
        for hour in (0, 6, 12, 18)
    }
    analysis = _analysis_with_synthetic_data("SI")
    vars(analysis)["_EnvironmentAnalysis__parse_surface_data"] = (
        {
            "2026 01 01": {hour: entries[hour] for hour in ("12", "18")},
            "2026 01 02": entries,
        },
        *[None] * 4,
        100,
    )

    # Act
    try:
        with patch("rocketpy.plots.environment_analysis_plots.show_or_save_plot"):
            getattr(_EnvironmentAnalysisPlots(analysis), method)()
            first_date, second_date, mean = pyplot.gca().lines[:3]
    finally:
        pyplot.close("all")

    # Assert
    assert mean.get_label() == "$\\mu$"
    for line, hours in (
        (first_date, [12, 18]),
        (second_date, [0, 6, 12, 18]),
        (mean, [0, 6, 12, 18]),
    ):
        assert list(line.get_xdata()) == hours
        assert list(line.get_ydata()) == pytest.approx([hour + 1 for hour in hours])


def _write_weather_file(path, times=(0.0, 6.0)):
    """Writes a weather file whose time variable takes *times* hours since
    2020-01-01 00:00 UTC."""
    with netCDF4.Dataset(path, "w") as dataset:
        dataset.createDimension("time", len(times) or None)
        dataset.createDimension("level", 1)
        dataset.createDimension("latitude", 3)
        dataset.createDimension("longitude", 3)
        time = dataset.createVariable("time", "f8", ("time",))
        time.units = "hours since 2020-01-01 00:00:00"
        time[:] = np.array(times, dtype=float)
        dataset.createVariable("level", "f8", ("level",))[:] = [1000.0]
        dataset.createVariable("latitude", "f8", ("latitude",))[:] = [
            31.0,
            33.0,
            35.0,
        ]
        dataset.createVariable("longitude", "f8", ("longitude",))[:] = [
            -109.0,
            -107.0,
            -105.0,
        ]
    return str(path)


@pytest.mark.parametrize(
    "start_date, end_date, start_hour, end_hour, requested",
    [
        (
            datetime(2030, 6, 1),
            datetime(2030, 6, 30),
            6,
            18,
            "[2030-06-01 00:00:00+00:00, 2030-06-30 00:00:00+00:00) "
            "and hour range [6, 18)",
        ),
        (
            datetime(2020, 1, 1),
            datetime(2020, 1, 2),
            6,
            6,
            "[2020-01-01 00:00:00+00:00, 2020-01-02 00:00:00+00:00) "
            "and hour range [6, 6)",
        ),
    ],
)
def test_no_time_in_requested_range_raises_value_error(
    tmp_path, start_date, end_date, start_hour, end_hour, requested
):
    """A range outside the file, or an hour range with no hour in it, raises
    a ValueError naming the requested range, the file, and its first and last
    times."""
    # Arrange
    weather_file = _write_weather_file(tmp_path / "weather.nc")

    # Act
    with pytest.raises(ValueError) as exc_info:
        EnvironmentAnalysis(
            start_date=start_date,
            end_date=end_date,
            start_hour=start_hour,
            end_hour=end_hour,
            latitude=32.990254,
            longitude=-106.974998,
            timezone="UTC",
            surface_data_file=weather_file,
            pressure_level_data_file=weather_file,
        )

    # Assert
    message = str(exc_info.value)
    assert requested in message
    assert weather_file in message
    assert (
        "A time matches only when both its date and its hour are in range, and the "
        "file's time steps may have gaps. Its first and last times are "
        "2020-01-01 00:00:00+00:00 and 2020-01-01 06:00:00+00:00." in message
    )
    if start_hour >= end_hour:
        assert "The hour range [6, 6) is empty." in message
    else:
        assert "is empty." not in message


def test_unsorted_file_reports_earliest_and_latest_time(tmp_path):
    """The coverage message uses the earliest and latest times even when the
    file's times are not in ascending order."""
    # Arrange
    weather_file = _write_weather_file(tmp_path / "weather.nc", times=(6.0, 0.0))

    # Act
    with pytest.raises(ValueError) as exc_info:
        EnvironmentAnalysis(
            start_date=datetime(2030, 6, 1),
            end_date=datetime(2030, 6, 30),
            start_hour=6,
            end_hour=18,
            latitude=32.990254,
            longitude=-106.974998,
            timezone="UTC",
            surface_data_file=weather_file,
            pressure_level_data_file=weather_file,
        )

    # Assert
    assert (
        "Its first and last times are 2020-01-01 00:00:00+00:00 and "
        "2020-01-01 06:00:00+00:00." in str(exc_info.value)
    )


def test_weather_file_without_time_steps_raises_value_error(tmp_path):
    """A weather file with no time steps raises a ValueError naming the file,
    not an IndexError."""
    # Arrange
    weather_file = _write_weather_file(tmp_path / "empty.nc", times=())

    # Act
    with pytest.raises(ValueError) as exc_info:
        EnvironmentAnalysis(
            start_date=datetime(2030, 6, 1),
            end_date=datetime(2030, 6, 30),
            start_hour=6,
            end_hour=18,
            latitude=32.990254,
            longitude=-106.974998,
            timezone="UTC",
            surface_data_file=weather_file,
            pressure_level_data_file=weather_file,
        )

    # Assert
    message = str(exc_info.value)
    assert weather_file in message
    assert "has no time steps" in message


@patch("rocketpy.environment.environment_analysis._EnvironmentAnalysisPlots")
@patch("rocketpy.environment.environment_analysis._EnvironmentAnalysisPrints")
def test_pressure_level_data_without_time_in_range_raises_value_error(
    _mock_prints, _mock_plots, tmp_path
):
    """The pressure level parser raises the same ValueError when no time of
    the file is in the requested range, naming the pressure level file."""
    # Arrange
    surface_file = _write_weather_file(tmp_path / "surface.nc")
    pressure_file = _write_weather_file(tmp_path / "pressure_levels.nc")
    analysis = EnvironmentAnalysis(
        start_date=datetime(2030, 6, 1),
        end_date=datetime(2030, 6, 30),
        start_hour=6,
        end_hour=18,
        latitude=32.990254,
        longitude=-106.974998,
        timezone="UTC",
        surface_data_file=surface_file,
        pressure_level_data_file=pressure_file,
    )

    # Act
    with pytest.raises(ValueError) as exc_info:
        _ = analysis.original_pressure_level_data

    # Assert
    message = str(exc_info.value)
    assert (
        "[2030-06-01 00:00:00+00:00, 2030-06-30 00:00:00+00:00) "
        "and hour range [6, 18)" in message
    )
    assert (
        "Its first and last times are 2020-01-01 00:00:00+00:00 and "
        "2020-01-01 06:00:00+00:00." in message
    )
    assert pressure_file in message
    assert surface_file not in message


def test_average_temperature_profile_shows_the_coldest_altitude():
    """The mean and sigma curves should be inside the axes at every altitude."""
    # Arrange
    plots = object.__new__(_EnvironmentAnalysisPlots)
    plots.env_analysis = SimpleNamespace(
        temperature_profiles_list=[
            np.array([20.0, -50.0]) + offset for offset in np.linspace(-10, 10, 21)
        ],
        altitude_list=np.array([0.0, 10000.0]),
        unit_system={"length": "m", "temperature": "degC"},
    )

    # Act
    try:
        with patch("rocketpy.plots.environment_analysis_plots.show_or_save_plot"):
            plots.average_temperature_profile()
            ax = pyplot.gca()
            lower, upper = ax.get_xlim()
            curves = [line.get_xdata() for line in ax.lines[:5]]
    finally:
        pyplot.close("all")

    # Assert
    assert lower < np.min(curves)
    assert np.max(curves) < upper


def _write_complete_weather_file(path, *, kind, times=(0.0, 6.0)):
    """Write a synthetic surface or pressure-level weather file.

    Times are hours since 2020-01-01 00:00 UTC; every variable is constant so
    that no interpolation detail affects the parsed profiles.
    """
    with netCDF4.Dataset(path, "w") as dataset:
        dataset.createDimension("time", len(times))
        if kind == "pressure":
            dataset.createDimension("level", 2)
        dataset.createDimension("latitude", 3)
        dataset.createDimension("longitude", 3)
        time = dataset.createVariable("time", "f8", ("time",))
        time.units = "hours since 2020-01-01 00:00:00"
        time[:] = np.array(times, dtype=float)
        if kind == "pressure":
            dataset.createVariable("level", "f8", ("level",))[:] = [1000.0, 500.0]
        dataset.createVariable("latitude", "f8", ("latitude",))[:] = [
            31.0,
            33.0,
            35.0,
        ]
        dataset.createVariable("longitude", "f8", ("longitude",))[:] = [
            -109.0,
            -107.0,
            -105.0,
        ]
        if kind == "pressure":
            shape = (len(times), 2, 3, 3)
            for name in ("z", "u", "v", "t"):
                dataset.createVariable(
                    name, "f8", ("time", "level", "longitude", "latitude")
                )[:] = np.full(shape, 100.0)
        else:
            shape = (len(times), 3, 3)
            for name in (
                "z",
                "u100",
                "v100",
                "u10",
                "v10",
                "t2m",
                "cbh",
                "i10fg",
                "sp",
                "tp",
            ):
                dataset.createVariable(name, "f8", ("time", "longitude", "latitude"))[
                    :
                ] = np.full(shape, 100.0)
    return str(path)


@patch("rocketpy.environment.environment_analysis._EnvironmentAnalysisPlots")
@patch("rocketpy.environment.environment_analysis._EnvironmentAnalysisPrints")
@patch.object(
    EnvironmentAnalysis,
    "_EnvironmentAnalysis__check_requirements",
)
def test_parses_all_time_entries_in_range(
    _mock_check_requirements, _mock_prints, _mock_plots, tmp_path
):
    """Both parsers build profiles for every accepted time entry, and surface
    elevation is taken from the last accepted time."""
    surface_file = _write_complete_weather_file(
        tmp_path / "surface.nc", kind="surface", times=(0.0, 6.0, 12.0)
    )
    pressure_file = _write_complete_weather_file(
        tmp_path / "pressure_levels.nc", kind="pressure", times=(0.0, 6.0, 12.0)
    )
    analysis = EnvironmentAnalysis(
        start_date=datetime(2020, 1, 1),
        end_date=datetime(2020, 1, 2),
        start_hour=6,
        end_hour=18,
        latitude=32.990254,
        longitude=-106.974998,
        timezone="UTC",
        surface_data_file=surface_file,
        pressure_level_data_file=pressure_file,
    )

    surface_data = analysis.original_surface_data
    pressure_data = analysis.original_pressure_level_data

    assert sorted(surface_data.keys()) == ["2020.1.1"]
    assert sorted(surface_data["2020.1.1"].keys()) == ["12", "6"]
    assert sorted(pressure_data["2020.1.1"].keys()) == ["12", "6"]
    assert analysis.original_elevation > 0


def test_wind_speed_profile_grid_handles_string_forecast_keys():
    """Forecasts keyed by string hours should plot against integer analysis hours."""
    plots, _, _ = _forecast_plot_with_imperial_heights()

    try:
        with patch("rocketpy.plots.environment_analysis_plots.show_or_save_plot"):
            plots.wind_speed_profile_grid()
            assert len(pyplot.gcf().axes) == 4
    finally:
        pyplot.close("all")


def test_wind_speed_profile_grid_converts_agl_heights_to_asl_metres():
    """Forecast profiles use ASL metres, unlike the plotted imperial AGL heights."""
    plots, wind_speed, heights_agl_ft = _forecast_plot_with_imperial_heights()
    expected_asl_m = convert_units(heights_agl_ft, "ft", "m") + 100
    expected_wind_speed = wind_speed.get_value_opt(expected_asl_m)

    try:
        with patch("rocketpy.plots.environment_analysis_plots.show_or_save_plot"):
            plots.wind_speed_profile_grid()
            forecast_line = pyplot.gcf().axes[0].lines[1]
    finally:
        pyplot.close("all")

    np.testing.assert_allclose(forecast_line.get_xdata(), expected_wind_speed)


@patch("rocketpy.environment.environment_analysis._EnvironmentAnalysisPlots")
@patch("rocketpy.environment.environment_analysis._EnvironmentAnalysisPrints")
@patch("rocketpy.environment.environment_analysis.Environment")
@patch.object(EnvironmentAnalysis, "_EnvironmentAnalysis__check_requirements")
@patch.object(EnvironmentAnalysis, "original_elevation", 100)
@patch.object(
    EnvironmentAnalysis, "original_pressure_level_data", {"2026 01 01": {"12": {}}}
)
def test_forecast_elevation_is_in_metres(
    _mock_check_requirements, mock_environment, _mock_prints, _mock_plots
):
    """Environment takes the elevation in metres for every unit system."""
    EnvironmentAnalysis(
        start_date=datetime(2026, 1, 1),
        end_date=datetime(2026, 1, 2),
        latitude=0,
        longitude=0,
        timezone="UTC",
        unit_system="imperial",
        forecast_date=datetime(2026, 1, 1),
    )

    assert mock_environment.call_args.kwargs["elevation"] == 100


def test_imperial_pressure_level_heights_are_in_feet():
    """Converted heights, the altitude range and the pressures at fixed heights
    should all use feet, and the original data should stay in metres."""
    analysis = _analysis_with_synthetic_data("imperial")
    original = analysis.original_pressure_level_data["2026 01 01"]["12"]["pressure"]

    converted = analysis.converted_pressure_level_data["2026 01 01"]["12"]["pressure"]

    assert converted.source[-1, 0] == pytest.approx(12000 / 0.3048, rel=1e-9)
    assert converted.__inputs__ == ["Height Above Ground Level (ft)"]
    assert original.source[-1, 0] == 12000
    assert analysis.altitude_AGL_range == pytest.approx((0, 12000 / 0.3048), rel=1e-9)
    for height, values in (
        (1000, analysis.pressure_at_1000ft_list),
        (10000, analysis.pressure_at_10000ft_list),
        (30000, analysis.pressure_at_30000ft_list),
    ):
        expected = convert_units(original(height * 0.3048), "hPa", "inHg")
        assert values == pytest.approx([expected], rel=1e-9)


@pytest.mark.parametrize("unit_system", ["metric", "imperial"])
@pytest.mark.parametrize("read_data_first", [False, True])
def test_environment_object_does_not_depend_on_unit_system(
    unit_system, read_data_first
):
    """The Environment should be the same for every unit system, whether or not
    the converted data was read before creating it."""
    reference = _analysis_with_synthetic_data("SI").create_environment_object()
    analysis = _analysis_with_synthetic_data(unit_system)
    if read_data_first:
        _ = analysis.converted_pressure_level_data

    env = analysis.create_environment_object()

    assert env.elevation == pytest.approx(reference.elevation, rel=1e-9)
    for height in (100, 1000, 5000, 11000):
        for name in ("pressure", "temperature", "wind_velocity_x"):
            assert getattr(env, name)(height) == pytest.approx(
                getattr(reference, name)(height), rel=1e-6
            )


CLEAR_RANGE_PLOTS = [
    "average_wind_speed_profile",
    "average_wind_velocity_xy_profile",
    "average_wind_heading_profile",
    "average_pressure_profile",
    "average_temperature_profile",
    "wind_speed_profile_grid",
    "wind_heading_profile_grid",
    "animate_wind_speed_profile",
    "animate_wind_heading_profile",
]
WIND_SPEED_LIMIT_PLOTS = [
    "surface10m_wind_speed_distribution",
    "average_surface10m_wind_speed_evolution",
    "surface_wind_speed_distribution_grid",
    "animate_surface_wind_speed_distribution",
]


def _draw_limits_plot(method, unit_system="metric", **kwargs):
    """Call a plot method on synthetic data with four hours in each of five days
    and return the figure it draws."""
    analysis = _analysis_with_synthetic_data(unit_system)
    sounding = analysis.original_pressure_level_data["2026 01 01"]["12"]
    dates = [f"2026 01 0{day}" for day in range(1, 6)]
    hours = ["0", "6", "12", "18"]
    surface = {
        date: {
            hour: {
                "surface10m_wind_velocity_x": 2.0 + i + 0.5 * j,
                "surface10m_wind_velocity_y": 1.0,
            }
            for j, hour in enumerate(hours)
        }
        for i, date in enumerate(dates)
    }
    vars(analysis)["_EnvironmentAnalysis__parse_pressure_level_data"] = (
        {date: dict.fromkeys(hours, sounding) for date in dates},
    )
    vars(analysis)["_EnvironmentAnalysis__parse_surface_data"] = (
        surface,
        *[None] * 4,
        100,
    )
    module = "rocketpy.plots.environment_analysis_plots"
    try:
        with (
            patch(f"{module}.show_or_save_plot"),
            patch(f"{module}.FuncAnimation") as animation,
        ):
            animation.return_value.to_jshtml.return_value = ""
            getattr(_EnvironmentAnalysisPlots(analysis), method)(**kwargs)
            if not animation.called:
                return pyplot.gcf()
            animation.call_args.kwargs["init_func"]()
            return animation.call_args.args[0]
    finally:
        pyplot.close("all")


def _drawn_bands(ax):
    """Label, lower and upper altitude of each clear range band in the axes."""
    bands = []
    for band in ax.collections:
        altitudes = band.get_paths()[0].vertices[:, 1]
        bands.append((band.get_label(), altitudes.min(), altitudes.max()))
    return bands


def _drawn_wind_speed_limits(ax, method):
    """Wind speed of each limit line in the axes."""
    axis = 1 if method == "average_surface10m_wind_speed_evolution" else 0
    return [
        segment[0][axis] for lines in ax.collections for segment in lines.get_segments()
    ]


@pytest.mark.parametrize(
    "unit_system, limits, expected",
    [
        ("metric", True, {"3,048 m ± 30%": 3048, "9,144 m ± 30%": 9144}),
        ("imperial", True, {"10,000 ft ± 30%": 10000, "30,000 ft ± 30%": 30000}),
        ("metric", (3000, 9000), {"3,000 m ± 30%": 3000, "9,000 m ± 30%": 9000}),
        ("imperial", (4500.5,), {"4,500.5 ft ± 30%": 4500.5}),
        ("metric", 1, {"1 m ± 30%": 1}),
    ],
)
@pytest.mark.parametrize("method", CLEAR_RANGE_PLOTS)
def test_clear_range_limits_labels_match_drawn_bands(
    method, unit_system, limits, expected
):
    """Each band should span ±30% of the altitude written in its label, both for
    the default limits and for numbers in the analysis unit system."""
    fig = _draw_limits_plot(method, unit_system, clear_range_limits=limits)

    for ax in fig.axes:
        bands = _drawn_bands(ax)
        assert [label for label, _, _ in bands] == list(expected)
        for label, lower, upper in bands:
            assert (lower, upper) == pytest.approx(
                (0.7 * expected[label], 1.3 * expected[label])
            )

    # The grids have no legend, only labelled bands
    legends = fig.legends + [ax.get_legend() for ax in fig.axes if ax.get_legend()]
    assert len(legends) == (0 if method.endswith("_grid") else 1)
    for legend in legends:
        texts = [text.get_text() for text in legend.get_texts()]
        assert [text for text in texts if "30%" in text] == list(expected)


@pytest.mark.parametrize(
    "unit_system, limit, expected",
    [
        ("metric", True, 20 * 0.44704),
        ("imperial", True, 20),
        ("metric", 8.9, 8.9),
        ("imperial", 15, 15),
        ("metric", 1, 1),
    ],
)
@pytest.mark.parametrize("method", WIND_SPEED_LIMIT_PLOTS)
def test_wind_speed_limit_is_drawn_at_given_value(method, unit_system, limit, expected):
    """True should draw the default of 20 mph, and a number should be drawn where
    given, in the analysis unit system."""
    fig = _draw_limits_plot(method, unit_system, wind_speed_limit=limit)

    for ax in fig.axes:
        assert _drawn_wind_speed_limits(ax, method) == pytest.approx([expected])


@pytest.mark.parametrize("limit", [True, 8.9, 50])
@pytest.mark.parametrize("method", WIND_SPEED_LIMIT_PLOTS)
def test_wind_speed_limit_above_the_data_is_inside_the_axes(method, limit):
    """The highest wind speed in the synthetic data is below all of these."""
    fig = _draw_limits_plot(method, wind_speed_limit=limit)

    for ax in fig.axes:
        evolution = method == "average_surface10m_wind_speed_evolution"
        lower, upper = ax.get_ylim() if evolution else ax.get_xlim()
        (drawn,) = _drawn_wind_speed_limits(ax, method)
        assert lower < drawn < upper


def test_wind_heading_animation_bands_span_the_whole_axis():
    """The heading axis goes from 0 to 360 degrees, whatever the wind speed."""
    fig = _draw_limits_plot("animate_wind_heading_profile", clear_range_limits=True)

    (ax,) = fig.axes
    assert ax.collections
    for band in ax.collections:
        headings = band.get_paths()[0].vertices[:, 0]
        assert (headings.min(), headings.max()) == ax.get_xlim() == (0, 360)


@pytest.mark.parametrize(
    "method, parameter",
    [(method, "clear_range_limits") for method in CLEAR_RANGE_PLOTS]
    + [(method, "wind_speed_limit") for method in WIND_SPEED_LIMIT_PLOTS],
)
def test_limits_are_not_drawn_when_false(method, parameter):
    """False should draw no limit at all."""
    fig = _draw_limits_plot(method, **{parameter: False})

    assert fig.axes
    assert not any(ax.collections for ax in fig.axes)
    assert not fig.legends or parameter == "wind_speed_limit"


@pytest.mark.slow
@patch("matplotlib.pyplot.show")
def test_distribution_plots(mock_show, env_analysis):  # pylint: disable=unused-argument
    """Tests the distribution plots method of the EnvironmentAnalysis class. It
    only checks if the method runs without errors. It does not check if the
    plots are correct, as this would require a lot of work and would be
    difficult to maintain.

    Parameters
    ----------
    env_analysis : rocketpy.EnvironmentAnalysis
        A simple object of the EnvironmentAnalysis class.

    Returns
    -------
    None
    """

    # Check distribution plots
    assert env_analysis.plots.wind_gust_distribution() is None
    assert (
        env_analysis.plots.surface10m_wind_speed_distribution(wind_speed_limit=True)
        is None
    )
    assert env_analysis.plots.wind_gust_distribution_grid() is None
    assert (
        env_analysis.plots.surface_wind_speed_distribution_grid(wind_speed_limit=True)
        is None
    )


@pytest.mark.slow
@patch("matplotlib.pyplot.show")
def test_average_plots(mock_show, env_analysis):  # pylint: disable=unused-argument
    """Tests the average plots method of the EnvironmentAnalysis class. It
    only checks if the method runs without errors. It does not check if the
    plots are correct, as this would require a lot of work and would be
    difficult to maintain.

    Parameters
    ----------
    env_analysis : rocketpy.EnvironmentAnalysis
        A simple object of the EnvironmentAnalysis class.

    Returns
    -------
    None
    """
    pytest.importorskip("windrose")
    # Check "average" plots
    assert env_analysis.plots.average_surface_temperature_evolution() is None
    assert env_analysis.plots.average_surface10m_wind_speed_evolution(False) is None
    assert env_analysis.plots.average_surface10m_wind_speed_evolution(True) is None
    assert env_analysis.plots.average_surface100m_wind_speed_evolution() is None
    assert env_analysis.plots.average_wind_rose_grid() is None
    assert env_analysis.plots.average_wind_rose_specific_hour(12) is None


@pytest.mark.slow
@patch("matplotlib.pyplot.show")
def test_profile_plots(mock_show, env_analysis):  # pylint: disable=unused-argument
    """Check the profile plots method of the EnvironmentAnalysis class. It
    only checks if the method runs without errors. It does not check if the
    plots are correct, as this would require a lot of work and would be
    difficult to maintain.

    Parameters
    ----------
    mock_show : Mock
        Mock of the matplotlib.pyplot.show() method
    env_analysis : rocketpy.EnvironmentAnalysis
        A simple object of the EnvironmentAnalysis class.
    """
    # Check profile plots
    assert env_analysis.plots.wind_heading_profile_grid(clear_range_limits=True) is None
    assert (
        env_analysis.plots.average_wind_heading_profile(clear_range_limits=False)
        is None
    )
    assert (
        env_analysis.plots.average_wind_heading_profile(clear_range_limits=True) is None
    )
    assert (
        env_analysis.plots.average_wind_speed_profile(clear_range_limits=False) is None
    )
    assert (
        env_analysis.plots.average_wind_speed_profile(clear_range_limits=True) is None
    )
    assert env_analysis.plots.average_pressure_profile(clear_range_limits=False) is None
    assert env_analysis.plots.average_pressure_profile(clear_range_limits=True) is None
    assert env_analysis.plots.wind_speed_profile_grid(clear_range_limits=True) is None
    assert (
        env_analysis.plots.average_wind_velocity_xy_profile(clear_range_limits=True)
        is None
    )
    assert (
        env_analysis.plots.average_temperature_profile(clear_range_limits=True) is None
    )


@pytest.mark.slow
def test_values(env_analysis):
    """Check the numeric properties of the EnvironmentAnalysis class. It computes
    a few values and compares them to the expected values. Not all the values are
    tested since the most of them were already invoke in the previous tests.

    Parameters
    ----------
    env_analysis : EnvironmentAnalysis
        A simple object of the EnvironmentAnalysis class.
    """
    assert pytest.approx(0.1266490, 1e-2) == env_analysis.record_min_surface_wind_speed
    assert (
        pytest.approx(env_analysis.max_average_temperature_at_altitude, 1e-6)
        == 24.12287
    )
    assert (
        pytest.approx(env_analysis.min_average_temperature_at_altitude, 1e-6)
        == -63.14410
    )
    assert pytest.approx(env_analysis.std_pressure_at_10000ft, 1e-6) == 5.338055
    assert pytest.approx(env_analysis.std_pressure_at_30000ft, 1e-6) == 42.94889


@pytest.mark.slow
@patch("matplotlib.pyplot.show")
def test_animation_plots(mock_show, env_analysis):  # pylint: disable=unused-argument
    """Check the animation plots method of the EnvironmentAnalysis class. It
    only checks if the method runs without errors. It does not check if the
    plots are correct, as this would require a lot of work and would be
    difficult to maintain.

    Parameters
    ----------
    mock_show : Mock
        Mock of the matplotlib.pyplot.show() method
    env_analysis : EnvironmentAnalysis
        A simple object of the EnvironmentAnalysis class.
    """
    pytest.importorskip("windrose")
    pytest.importorskip("ipywidgets")
    pytest.importorskip("IPython")
    # import dependencies
    widgets = import_optional_dependency("ipywidgets")
    HTML = import_optional_dependency("IPython.display").HTML

    # Check animation plots
    assert isinstance(env_analysis.plots.animate_average_wind_rose(), widgets.Image)
    assert isinstance(env_analysis.plots.animate_wind_gust_distribution(), HTML)
    assert isinstance(env_analysis.plots.animate_wind_heading_profile(), HTML)
    assert isinstance(env_analysis.plots.animate_wind_speed_profile(), HTML)
    assert isinstance(
        env_analysis.plots.animate_surface_wind_speed_distribution(),
        HTML,
    )
    os.remove("wind_rose.gif")  # remove the files created by the method


@pytest.mark.slow
def test_pressure_level_wind_profile_uses_velocity_components(env_analysis):
    """Regression for PR #1041: the redundant per-level ``wind_heading`` and
    ``wind_direction`` functions were removed from the pressure-level data.

    The surviving wind profile is expressed through ``wind_velocity_x`` /
    ``wind_velocity_y`` (and ``wind_speed``), from which heading/direction are
    derivable. This guards against re-introducing the removed entries and
    checks that the surviving API is internally consistent.
    """
    data = env_analysis.original_pressure_level_data
    first_date = next(iter(data))
    first_hour = next(iter(data[first_date]))
    hour_data = data[first_date][first_hour]

    # Removed, redundant entries must not come back.
    assert "wind_heading" not in hour_data
    assert "wind_direction" not in hour_data

    # Surviving, non-redundant wind-profile entries.
    assert "wind_velocity_x" in hour_data
    assert "wind_velocity_y" in hour_data
    assert "wind_speed" in hour_data

    # wind_speed must remain derivable from the velocity components. Sample at
    # an actual grid node so interpolation and the sqrt() commute exactly.
    grid_heights = hour_data["wind_speed"].x_array
    height = float(grid_heights[len(grid_heights) // 2])
    vx = hour_data["wind_velocity_x"](height)
    vy = hour_data["wind_velocity_y"](height)
    speed = hour_data["wind_speed"](height)
    assert speed == pytest.approx((vx**2 + vy**2) ** 0.5, rel=1e-6)


@pytest.mark.parametrize("file_offset", [0, 360])
def test_weather_file_values_are_interpolated_at_the_launch_site(tmp_path, file_offset):
    """The files store latitude before longitude. On a grid with fewer latitudes
    than longitudes, swapping them reads other points or runs out of the grid.
    The longitudes of a file range from -180 to 180 or from 0 to 360."""
    latitudes = np.array([40.0, 39.0, 38.0])
    longitudes = np.array([-10.0, -9.0, -8.0, -7.0, -6.0]) + file_offset
    levels = np.array([1000.0, 900.0, 800.0])
    latitude, longitude = 38.25, -6.5

    def value(level, lat, lon):
        # Linear in lat and lon, so bilinear interpolation is exact
        return 1000 * (level + 1) + 10 * lat + lon

    def write(path, names, dimensions, values):
        with netCDF4.Dataset(path, "w") as data:
            for name, axis in dimensions.items():
                data.createDimension(name, len(axis))
                data.createVariable(name, "f8", (name,))[:] = axis
            data["time"].units = "hours since 2026-01-01 00:00:00"
            for name in names:
                data.createVariable(name, "f8", tuple(dimensions))[:] = values

    surface_file = str(tmp_path / "surface.nc")
    write(
        surface_file,
        ["u100", "v100", "u10", "v10", "t2m", "cbh", "i10fg", "sp", "tp", "z"],
        {"time": [12.0], "latitude": latitudes, "longitude": longitudes},
        value(0, latitudes[:, None], longitudes)[None],
    )
    pressure_level_file = str(tmp_path / "pressure_levels.nc")
    write(
        pressure_level_file,
        ["z", "u", "v", "t"],
        {
            "time": [12.0],
            "level": levels,
            "latitude": latitudes,
            "longitude": longitudes,
        },
        value(np.arange(3)[:, None, None], latitudes[:, None], longitudes)[None],
    )
    with (
        patch("rocketpy.environment.environment_analysis._EnvironmentAnalysisPlots"),
        patch("rocketpy.environment.environment_analysis._EnvironmentAnalysisPrints"),
        patch.object(EnvironmentAnalysis, "_EnvironmentAnalysis__check_requirements"),
    ):
        analysis = EnvironmentAnalysis(
            start_date=datetime(2026, 1, 1),
            end_date=datetime(2026, 1, 2),
            latitude=latitude,
            longitude=longitude,
            timezone="UTC",
            surface_data_file=surface_file,
            pressure_level_data_file=pressure_level_file,
        )

    surface = analysis.original_surface_data["2026.1.1"]["12"]
    sounding = analysis.original_pressure_level_data["2026.1.1"]["12"]

    expected = [value(level, latitude, longitude + file_offset) for level in range(3)]
    assert surface["surface_temperature"] == pytest.approx(expected[0])
    np.testing.assert_allclose(sounding["temperature"].source[:, 1], expected)
