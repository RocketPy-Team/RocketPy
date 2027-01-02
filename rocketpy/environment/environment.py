# pylint: disable=too-many-public-methods, too-many-instance-attributes, too-many-lines
import bisect
import json
import logging
import os
import re
import uuid
import warnings
from collections.abc import Mapping
from collections import namedtuple
from copy import deepcopy
from datetime import datetime

import netCDF4
import numpy as np
import pytz

from rocketpy.environment.fetchers import (
    fetch_aigfs_file_return_dataset,
    fetch_atmospheric_data_from_meteomatics,
    fetch_atmospheric_data_from_windy,
    fetch_gefs_ensemble,
    fetch_gfs_file_return_dataset,
    fetch_hiresw_file_return_dataset,
    fetch_hrrr_file_return_dataset,
    fetch_nam_file_return_dataset,
    fetch_open_elevation,
    fetch_open_meteo_ensemble,
    fetch_open_meteo_forecast,
    fetch_rap_file_return_dataset,
    fetch_wyoming_sounding,
)
from rocketpy.environment.fetchers.open_meteo_fetcher import (
    OPEN_METEO_PRESSURE_LEVELS,
)
from rocketpy.environment.fetchers.windy_fetcher import (
    WINDY_MODELS,
    WINDY_PRESSURE_LEVELS,
)
from rocketpy.environment.tools import (
    atmosphere_cache_path,
    calculate_wind_heading,
    calculate_wind_speed,
    convert_wind_heading_to_direction,
    convert_wind_speed_direction_to_components,
    find_latitude_index,
    find_longitude_index,
    find_time_index,
    geodesic_to_lambert_conformal,
    geodesic_to_utm,
    get_elevation_data_from_dataset,
    get_final_date_from_time_array,
    get_initial_date_from_time_array,
    get_interval_date_from_time_array,
    get_model_run,
    get_pressure_levels_from_file,
    load_atmosphere,
    mask_and_clean_dataset,
    pressure_unit_to_factor,
    save_atmosphere,
)
from rocketpy.environment.weather_model_mapping import WeatherModelMapping
from rocketpy.mathutils.function import NUMERICAL_TYPES, Function, funcify_method
from rocketpy.plots.environment_plots import _EnvironmentPlots
from rocketpy.prints.environment_prints import _EnvironmentPrints
from rocketpy.tools import (
    bilinear_interpolation,
    geopotential_height_to_geometric_height,
)

# Written in the datasets of Environment.create_ensemble. It tells the loader
# that the ensemble comes from profiles given by the user, which have no date.
_USER_DEFINED_ENSEMBLE_SOURCE = "RocketPy Environment.create_ensemble"

# Maximum vertical step (m) for hydrostatic extrapolation below the lowest
# weather pressure level; keeps piecewise-linear pressure error below 0.5 Pa.
_LOWER_ATMOSPHERE_STEP = 50.0

logger = logging.getLogger(__name__)

# Forecasts downloaded in this Python session, kept in memory. Each
# request (model, place, launch time and so on) maps to the model run that
# supplied the launch time and to what processing it set on the Environment.
_FORECASTS_IN_MEMORY = {}
# One forecast takes about 50 kB. Past this number the oldest one is dropped.
_MAX_FORECASTS_IN_MEMORY = 100
# Format version included in atmosphere cache keys; bump whenever processed
# profiles or cached attributes change so stale entries on disk are bypassed.
_ATMOSPHERE_CACHE_VERSION = 2
# What process_forecast_reanalysis always sets on the Environment. Kept apart:
# the elevation, set only when the model has a surface height, and
# wind_heading and wind_direction, which are built from their unwrapped
# versions listed here.
_FORECAST_ATTRIBUTES = (
    "pressure",
    "barometric_height",
    "temperature",
    "wind_velocity_x",
    "wind_velocity_y",
    "wind_speed",
    "wind_heading_unwrapped",
    "wind_direction_unwrapped",
    "_max_expected_height",
    "atmospheric_model_init_date",
    "atmospheric_model_end_date",
    "atmospheric_model_interval",
    "atmospheric_model_init_lat",
    "atmospheric_model_end_lat",
    "atmospheric_model_init_lon",
    "atmospheric_model_end_lon",
    "lat_array",
    "lon_array",
    "lat_index",
    "lon_index",
    "geopotentials",
    "wind_us",
    "wind_vs",
    "levels",
    "temperatures",
    "time_array",
    "height",
)


_WINDY_RETIRED_MODELS = {
    "ecmwf": 'type="open_meteo", file="ecmwf_ifs025"',
    "icon": 'type="open_meteo", file="icon_seamless"',
}
# Windy unit string -> (scale, offset) that converts it to SI.
_WINDY_UNITS_TO_SI = {
    "K": (1, 0),
    "°C": (1, 273.15),
    "m": (1, 0),
    "m*s-1": (1, 0),
    "Pa": (1, 0),
    "hPa": (100, 0),
}


def _windy_values(response, parameter, levels, time_index):
    """Values of one Windy ``parameter`` at ``levels``, in SI units.

    Missing keys and ``null`` values come back masked.
    """
    values = []
    for level in levels:
        key = f"{parameter}-{level}"
        if key not in response or response[key][time_index] is None:
            values.append(np.nan)
            continue
        unit = response.get("units", {}).get(key)
        if unit not in _WINDY_UNITS_TO_SI:
            raise ValueError(f"Windy returned '{key}' in an unknown unit: '{unit}'.")
        scale, offset = _WINDY_UNITS_TO_SI[unit]
        values.append(scale * response[key][time_index] + offset)
    return np.ma.masked_invalid(np.array(values, dtype=float))


def _is_web_address(file):
    """Whether ``file`` is the web address of a dataset, not a local file."""
    return isinstance(file, str) and file.lower().startswith(("http://", "https://"))


class Environment:
    """Keeps all environment information stored, such as wind and temperature
    conditions, as well as gravity.

    Attributes
    ----------
    Environment.earth_radius : float
        Value of Earth's Radius as 6.3781e6 m.
    Environment.air_gas_constant : float
        Value of Air's Gas Constant as 287.05287 J/K/Kg
    Environment.gravity : Function
        Gravitational acceleration. Positive values point the
        acceleration down. See :meth:`Environment.set_gravity_model` for more
        information.
    Environment.latitude : float
        Launch site latitude.
    Environment.longitude : float
        Launch site longitude.
    Environment.datum : string
        The desired reference ellipsoid model, the following options are
        available: ``SAD69``, ``WGS84``, ``NAD83``, and ``SIRGAS2000``.
    Environment.initial_east : float
        Launch site East UTM coordinate
    Environment.initial_north :  float
        Launch site North UTM coordinate
    Environment.initial_utm_zone : int
        Launch site UTM zone number
    Environment.initial_utm_letter : string
        Launch site UTM letter, to keep the latitude band and describe the
        UTM Zone
    Environment.initial_hemisphere : string
        Launch site South/North hemisphere
    Environment.initial_ew : string
        Launch site East/West hemisphere
    Environment.elevation : float
        Launch site elevation.
    Environment.datetime_date : datetime
        Date time of launch in UTC time zone using the ``datetime`` object.
    Environment.local_date : datetime
        Date time of launch in the local time zone, defined by the
        ``Environment.timezone`` parameter.
    Environment.timezone : string
        Local time zone specification. See `pytz`_. for time zone information.

        .. _pytz: https://pytz.sourceforge.net/

    Environment.elev_lon_array : array
        Unidimensional array containing the longitude coordinates.
    Environment.elev_lat_array : array
        Unidimensional array containing the latitude coordinates.
    Environment.elev_array : array
        Two-dimensional Array containing the elevation information.
    Environment.topographic_profile_activated : bool
        True if the user already set a topographic profile. False otherwise.
    Environment.max_expected_height : float
        Maximum altitude in meters to keep weather data. The altitude must be
        Above Sea Level (ASL). Especially useful for controlling plots.
        Can be altered as desired by running ``max_expected_height = number``.
    Environment.pressure_ISA : Function
        Air pressure in Pa as a function of altitude as defined by the
        International Standard Atmosphere ISO 2533.
    Environment.temperature_ISA : Function
        Air temperature in K as a function of altitude as defined by the
        International Standard Atmosphere ISO 2533
    Environment.pressure : Function
        Air pressure in Pa as a function of altitude.
    Environment.barometric_height : Function
        Geometric height above sea level in m as a function of pressure.
    Environment.temperature : Function
        Air temperature in K as a function of altitude.
    Environment.speed_of_sound : Function
        Speed of sound in air in m/s as a function of altitude.
    Environment.density : Function
        Air density in kg/m³ as a function of altitude.
    Environment.dynamic_viscosity : Function
        Air dynamic viscosity in Pa*s as a function of altitude.
    Environment.wind_speed : Function
        Wind speed in m/s as a function of altitude.
    Environment.wind_direction : Function
        Wind direction (from which the wind blows) in degrees relative to north
        (positive clockwise) as a function of altitude.
    Environment.wind_heading : Function
        Wind heading (direction towards which the wind blows) in degrees
        relative to north (positive clockwise) as a function of altitude.
    Environment.wind_velocity_x : Function
        Wind U, or X (east) component of wind velocity in m/s as a function of
        altitude.
    Environment.wind_velocity_y : Function
        Wind V, or Y (north) component of wind velocity in m/s as a function of
        altitude.
    Environment.atmospheric_model_type : string
        Describes the atmospheric model which is being used. Can only assume the
        following values: ``standard_atmosphere``, ``custom_atmosphere``,
        ``wyoming_sounding``, ``windy``, ``meteomatics``, ``forecast``,
        ``reanalysis``, ``ensemble``.
    Environment.atmospheric_model_file : string
        Address of the file used for the atmospheric model being used. Only
        defined for ``wyoming_sounding``, ``windy``, ``forecast``,
        ``reanalysis``, ``ensemble``. An empty string for an ensemble created
        from profiles with :meth:`Environment.create_ensemble` and kept only
        in memory.
    Environment.atmospheric_model_dict : dictionary
        Dictionary used to properly interpret ``netCDF`` and ``OPeNDAP`` files.
        Only defined for ``forecast``, ``reanalysis``, ``ensemble``.
    Environment.atmospheric_model_init_date : datetime
        Datetime object instance of first available date in ``netCDF``
        and ``OPeNDAP`` files when using ``Forecast``, ``Reanalysis`` or
        ``Ensemble``. ``None`` for an ensemble created from profiles, which
        has no date.
    Environment.atmospheric_model_end_date : datetime
        Datetime object instance of last available date in ``netCDF`` and
        ``OPeNDAP`` files when using ``Forecast``, ``Reanalysis`` or
        ``Ensemble``. ``None`` for an ensemble created from profiles.
    Environment.atmospheric_model_interval : int
        Hour step between weather condition used in ``netCDF`` and
        ``OPeNDAP`` files when using ``Forecast``, ``Reanalysis`` or
        ``Ensemble``. ``0`` for an ensemble created from profiles.
    Environment.atmospheric_model_init_lat : float
        Latitude of vertex just before the launch site in ``netCDF``
        and ``OPeNDAP`` files when using ``Forecast``, ``Reanalysis`` or
        ``Ensemble``.
    Environment.atmospheric_model_end_lat : float
        Latitude of vertex just after the launch site in ``netCDF``
        and ``OPeNDAP`` files when using ``Forecast``, ``Reanalysis`` or
        ``Ensemble``.
    Environment.atmospheric_model_init_lon : float
        Longitude of vertex just before the launch site in ``netCDF``
        and ``OPeNDAP`` files when using ``Forecast``, ``Reanalysis`` or
        ``Ensemble``.
    Environment.atmospheric_model_end_lon : float
        Longitude of vertex just after the launch site in ``netCDF``
        and ``OPeNDAP`` files when using ``Forecast``, ``Reanalysis`` or
        ``Ensemble``.
    Environment.lat_array : array
        Defined if ``netCDF`` or ``OPeNDAP`` file is used, for Forecasts,
        Reanalysis and Ensembles. Two-element list ``[x1, x2]`` containing
        the latitude coordinates of the grid-cell vertices that bracket the
        launch site and are used in bilinear interpolation.
    Environment.lon_array : array
        Defined if ``netCDF`` or ``OPeNDAP`` file is used, for Forecasts,
        Reanalysis and Ensembles. Two-element list ``[y1, y2]`` containing
        the longitude coordinates of the grid-cell vertices that bracket the
        launch site and are used in bilinear interpolation.
    Environment.lon_index : int
        Defined if ``netCDF`` or ``OPeNDAP`` file is used, for Forecasts,
        Reanalysis and Ensembles. Index to a grid longitude which
        is just over the launch site longitude, while ``lon_index`` - 1
        points to a grid longitude which is just under the launch
        site longitude.
    Environment.lat_index : int
        Defined if ``netCDF`` or ``OPeNDAP`` file is used, for Forecasts,
        Reanalysis and Ensembles. Index to a grid latitude which
        is just over the launch site latitude, while ``lat_index`` - 1
        points to a grid latitude which is just under the launch
        site latitude.
    Environment.geopotentials : array
        Defined if ``netCDF`` or ``OPeNDAP`` file is used, for Forecasts,
        Reanalysis and Ensembles. 2x2 matrix for each pressure level of
        geopotential heights corresponding to the vertices of the grid cell
        which surrounds the launch site.
    Environment.wind_us : array
        Defined if ``netCDF`` or ``OPeNDAP`` file is used, for Forecasts,
        Reanalysis and Ensembles. 2x2 matrix for each pressure level of
        wind U (east) component corresponding to the vertices of the grid
        cell which surrounds the launch site.
    Environment.wind_vs : array
        Defined if ``netCDF`` or ``OPeNDAP`` file is used, for Forecasts,
        Reanalysis and Ensembles. 2x2 matrix for each pressure level of
        wind V (north) component corresponding to the vertices of the grid
        cell which surrounds the launch site.
    Environment.levels : array
        Defined if ``netCDF`` or ``OPeNDAP`` file is used, for Forecasts,
        Reanalysis and Ensembles. List of pressure levels available in the file.
    Environment.temperatures : array
        Defined if ``netCDF`` or ``OPeNDAP`` file is used, for Forecasts,
        Reanalysis and Ensembles. 2x2 matrix for each pressure level of
        temperatures corresponding to the vertices of the grid cell which
        surrounds the launch site.
    Environment.time_array : array
        Defined if ``netCDF`` or ``OPeNDAP`` file is used, for Forecasts,
        Reanalysis and Ensembles. Two-element list with the first and last
        values from the dataset time variable in the dataset native units.
    Environment.height : array
        Defined if ``netCDF`` or ``OPeNDAP`` file is used, for Forecasts,
        Reanalysis and Ensembles. List of geometric height corresponding to
        launch site location.
    Environment.level_ensemble : array
        Only defined when using Ensembles.
    Environment.height_ensemble : array
        Only defined when using Ensembles.
    Environment.temperature_ensemble : array
        Only defined when using Ensembles.
    Environment.wind_u_ensemble : array
        Only defined when using Ensembles.
    Environment.wind_v_ensemble : array
        Only defined when using Ensembles.
    Environment.wind_heading_ensemble : array
        Only defined when using Ensembles.
    Environment.wind_direction_ensemble : array
        Only defined when using Ensembles.
    Environment.wind_speed_ensemble : array
        Only defined when using Ensembles.
    Environment.num_ensemble_members : int
        Number of ensemble members. Only defined when using Ensembles.
    Environment.ensemble_member : int
        Current selected ensemble member. Only defined when using Ensembles.
    Environment.earth_rotation_vector : list[float]
        Earth's angular velocity vector in the Flight Coordinate System.

    Notes
    -----
    All the attributes listed as Function objects can be accessed as
    regular arrays, or called as a Function. See :class:`rocketpy.Function`
    for more information.
    """

    def __init__(
        self,
        gravity=None,
        date=None,
        latitude=0.0,
        longitude=0.0,
        elevation=0.0,
        datum="SIRGAS2000",
        timezone="UTC",
        max_expected_height=80000.0,
    ):
        """Initializes the Environment class, capturing essential parameters of
        the launch site, including the launch date, geographical coordinates,
        and elevation. This class is designed to calculate crucial variables
        for the Flight simulation, such as atmospheric air pressure, density,
        and gravitational acceleration.

        Note that the default atmospheric model is the International Standard
        Atmosphere as defined by ISO 2533 unless specified otherwise in
        :meth:`Environment.set_atmospheric_model`.

        Parameters
        ----------
        gravity : int, float, callable, string, array, optional
            Surface gravitational acceleration. Positive values point the
            acceleration down. If None, the Somigliana formula is used.
            See :meth:`Environment.set_gravity_model` for more information.
        date : list or tuple, optional
            List or tuple of length 4, stating (year, month, day, hour) in the
            time zone of the parameter ``timezone``.
            Alternatively, can be a ``datetime`` object specifying launch
            date and time. The dates are stored as follows:

            - :attr:`Environment.local_date`: Local time of launch in
              the time zone specified by the parameter ``timezone``.

            - :attr:`Environment.datetime_date`: UTC time of launch.

            Must be given if a ``windy``, ``forecast``, ``reanalysis``
            or ``ensemble`` atmospheric model will be used.
            Default is None.
            See :meth:`Environment.set_date` for more information.
        latitude : float, optional
            Latitude in degrees (ranging from -90 to 90) of rocket
            launch location. Must be given if a ``windy``, ``forecast``,
            ``reanalysis`` or ``ensemble`` atmospheric model will be used or if
            Open-Elevation will be used to compute elevation. Positive
            values correspond to the North. Default value is 0, which
            corresponds to the equator.
        longitude : float, optional
            Longitude in degrees (ranging from -180 to 180) of rocket
            launch location. Must be given if a ``windy``, ``forecast``,
            ``reanalysis`` or ``ensemble`` atmospheric model will be used or if
            Open-Elevation will be used to compute elevation. Positive
            values correspond to the East. Default value is 0, which
            corresponds to the Greenwich Meridian.
        elevation : float, optional
            Elevation of launch site measured as height above sea
            level in meters. Alternatively, can be set as
            ``Open-Elevation`` which uses the Open-Elevation API to
            find elevation data. For this option, latitude and
            longitude must also be specified. Default value is 0.
        datum : string, optional
            The desired reference ellipsoidal model, the following options are
            available: "SAD69", "WGS84", "NAD83", and "SIRGAS2000". The default
            is "SIRGAS2000".
        timezone : string, optional
            Name of the time zone. To see all time zones, import pytz and run
            ``print(pytz.all_timezones)``. Default time zone is "UTC".
        max_expected_height : float, optional
            Maximum altitude in meters to keep weather data. The altitude must
            be above sea level (ASL). Especially useful for visualization. Can
            be altered as desired by running ``max_expected_height = number``.
            Depending on the atmospheric model, this value may be automatically
            modified.

        Returns
        -------
        None
        """
        # Initialize constants and atmospheric variables
        self.__initialize_empty_variables()
        self.__initialize_constants()
        self.__initialize_elevation_and_max_height(elevation, max_expected_height)

        # Initialize plots and prints objects
        self.prints = _EnvironmentPrints(self)
        self.plots = _EnvironmentPlots(self)

        # Set the atmosphere model to the standard atmosphere
        self.set_atmospheric_model("standard_atmosphere")

        # Initialize date, latitude, longitude, and Earth geometry
        self.__initialize_date(date, timezone)
        self.set_location(latitude, longitude)
        self.__initialize_earth_geometry(datum)
        self.__initialize_utm_coordinates()
        self.__set_earth_rotation_vector()

        # Set the gravity model. Remember whether the user chose it, because the
        # default gravity depends on the location and set_location updates it.
        self._user_defined_gravity = gravity is not None
        self.gravity = self.set_gravity_model(gravity)

    def __initialize_constants(self):
        """Sets some important constants and atmospheric variables."""
        self.earth_radius = 6.3781 * (10**6)
        self.air_gas_constant = 287.05287  # in J/K/kg
        self.standard_g = 9.80665
        self.__weather_model_map = WeatherModelMapping()
        self.__atm_type_file_to_function_map = {
            "forecast": {
                "AIGFS": fetch_aigfs_file_return_dataset,
                "GFS": fetch_gfs_file_return_dataset,
                "NAM": fetch_nam_file_return_dataset,
                "RAP": fetch_rap_file_return_dataset,
                "HRRR": fetch_hrrr_file_return_dataset,
                "HIRESW": fetch_hiresw_file_return_dataset,
            },
            "ensemble": {
                "GEFS": fetch_gefs_ensemble,
            },
        }
        self.__standard_atmosphere_layers = {
            "geopotential_height": [  # in geopotential m
                -2e3,
                0,
                11e3,
                20e3,
                32e3,
                47e3,
                51e3,
                71e3,
                80e3,
            ],
            "temperature": [  # in K
                301.15,
                288.15,
                216.65,
                216.65,
                228.65,
                270.65,
                270.65,
                214.65,
                196.65,
            ],
            "beta": [-6.5e-3, -6.5e-3, 0, 1e-3, 2.8e-3, 0, -2.8e-3, -2e-3, 0],  # in K/m
            "pressure": [  # in Pa
                1.27774e5,
                1.01325e5,
                2.26320e4,
                5.47487e3,
                8.680164e2,
                1.10906e2,
                6.69384e1,
                3.95639e0,
                8.86272e-1,
            ],
        }

    def __initialize_empty_variables(self):
        self.atmospheric_model_file = str()
        self.atmospheric_model_dict = {}

    def __initialize_elevation_and_max_height(self, elevation, max_expected_height):
        """Saves the elevation and the maximum expected height."""
        self.elevation = elevation
        self.set_elevation(elevation)
        self._max_expected_height = max_expected_height

    def __initialize_date(self, date, timezone):
        """Saves the date and configure timezone."""
        if date is not None:
            self.set_date(date, timezone)
        else:
            self.date = None
            self.datetime_date = None
            self.local_date = None
            self.timezone = None

    def __initialize_earth_geometry(self, datum):
        """Initialize Earth geometry, save datum and Recalculate Earth Radius"""
        self.datum = datum
        self.ellipsoid = self.set_earth_geometry(datum)
        self.earth_radius = self.calculate_earth_radius(
            lat=self.latitude,
            semi_major_axis=self.ellipsoid.semi_major_axis,
            flattening=self.ellipsoid.flattening,
        )

    def __update_location_dependent_attributes(self):
        """Recomputes the values that depend on the launch site: Earth geometry
        and radius, UTM coordinates, Earth rotation vector and, unless the user
        gave a gravity model, the default gravity model."""
        self.__initialize_earth_geometry(self.datum)
        self.__initialize_utm_coordinates()
        self.__set_earth_rotation_vector()
        if not self._user_defined_gravity:
            # The default gravity is cached as a Function, drop it so it is
            # rebuilt for the new latitude.
            self.__dict__.pop("somigliana_gravity", None)
            self.gravity = self.set_gravity_model(None)

    def __initialize_utm_coordinates(self):
        """Store launch site coordinates referenced to UTM projection system."""
        if -80 < self.latitude < 84:
            (
                self.initial_east,
                self.initial_north,
                self.initial_utm_zone,
                self.initial_utm_letter,
                self.initial_hemisphere,
                self.initial_ew,
            ) = geodesic_to_utm(
                lat=self.latitude,
                lon=self.longitude,
                flattening=self.ellipsoid.flattening,
                semi_major_axis=self.ellipsoid.semi_major_axis,
            )
        else:  # pragma: no cover
            warnings.warn(
                "UTM coordinates are not available for latitudes "
                "above 84 or below -80 degrees. The UTM conversions will fail."
            )
            self.initial_north = None
            self.initial_east = None
            self.initial_utm_zone = None
            self.initial_utm_letter = None
            self.initial_hemisphere = None
            self.initial_ew = None

    # Auxiliary private setters.

    def __set_pressure_function(self, source):
        self.pressure = Function(
            source,
            inputs="Height Above Sea Level (m)",
            outputs="Pressure (Pa)",
            interpolation="linear",
        )

    def __set_barometric_height_function(self, source):
        if not callable(source):
            # Source rows are (pressure, height).
            source = self.__drop_repeated_pressure_levels(
                np.asarray(source, dtype=float)[:, (1, 0)]
            )[:, (1, 0)]
        self.barometric_height = Function(
            source,
            inputs="Pressure (Pa)",
            outputs="Height Above Sea Level (m)",
            interpolation="linear",
            extrapolation="natural",
        )
        if not self.barometric_height.is_array_source():
            # discretize to speed up flight simulation
            self.barometric_height.set_discrete(
                0,
                self.max_expected_height,
                100,
                extrapolation="constant",
                mutate_self=True,
            )

    def __set_temperature_function(self, source):
        self.temperature = Function(
            source,
            inputs="Height Above Sea Level (m)",
            outputs="Temperature (K)",
            interpolation="linear",
        )

    def __set_wind_velocity_x_function(self, source):
        self.wind_velocity_x = Function(
            source,
            inputs="Height Above Sea Level (m)",
            outputs="Wind Velocity X (m/s)",
            interpolation="linear",
        )

    def __set_wind_velocity_y_function(self, source):
        self.wind_velocity_y = Function(
            source,
            inputs="Height Above Sea Level (m)",
            outputs="Wind Velocity Y (m/s)",
            interpolation="linear",
        )

    def __set_wind_speed_function(self, source):
        self.wind_speed = Function(
            source,
            inputs="Height Above Sea Level (m)",
            outputs="Wind Speed (m/s)",
            interpolation="linear",
        )

    def __extrapolate_lower_atmosphere(self, heights, pressures, temperatures):
        """Continue pressure and temperature hydrostatically below the lowest
        weather level down to the ISA lower altitude floor (-2000 m ASL) using
        the standard troposphere lapse rate (-6.5 K/km).
        """
        heights = np.asarray(heights, dtype=float)
        pressures = np.asarray(pressures, dtype=float)
        temperatures = np.asarray(temperatures, dtype=float)

        lowest_idx = int(np.argmin(heights))
        lowest_height = heights[lowest_idx]
        lowest_pressure = pressures[lowest_idx]
        lowest_temperature = temperatures[lowest_idx]

        min_height = self.__standard_atmosphere_layers["geopotential_height"][0]
        if (
            lowest_height <= min_height
            or lowest_temperature <= 0
            or lowest_pressure <= 0
        ):
            return heights, pressures, temperatures

        lapse_rate = self.__standard_atmosphere_layers["beta"][0]
        n_steps = max(
            1, int(np.ceil((lowest_height - min_height) / _LOWER_ATMOSPHERE_STEP))
        )
        extra_heights = np.linspace(min_height, lowest_height, n_steps, endpoint=False)
        extra_temperatures = lowest_temperature + lapse_rate * (
            extra_heights - lowest_height
        )
        exponent = -self.standard_g / (lapse_rate * self.air_gas_constant)
        extra_pressures = (
            lowest_pressure * (extra_temperatures / lowest_temperature) ** exponent
        )

        return (
            np.concatenate((extra_heights, heights)),
            np.concatenate((extra_pressures, pressures)),
            np.concatenate((extra_temperatures, temperatures)),
        )

    def __set_weather_profile_functions(self, data_array):
        """Set pressure, barometric height, temperature and wind Functions from
        an 8-column weather dataset array, continuing pressure and temperature
        hydrostatically and holding wind constant below the lowest pressure
        level.
        """
        heights, pressures, temperatures = self.__extrapolate_lower_atmosphere(
            data_array[:, 1], data_array[:, 0], data_array[:, 2]
        )
        self.__set_pressure_function(np.column_stack((heights, pressures)))
        self.__set_barometric_height_function(np.column_stack((pressures, heights)))
        self.__set_temperature_function(np.column_stack((heights, temperatures)))
        wind_data = np.asarray(data_array, dtype=float)
        wind_data = wind_data[np.argsort(wind_data[:, 1])]
        bottom_height = float(np.min(heights))
        if bottom_height < wind_data[0, 1]:
            bottom_row = wind_data[0:1].copy()
            bottom_row[0, 1] = bottom_height
            wind_data = np.vstack((bottom_row, wind_data))
        self.__set_wind_velocity_x_function(wind_data[:, (1, 3)])
        self.__set_wind_velocity_y_function(wind_data[:, (1, 4)])
        self.__set_wind_heading_function(wind_data[:, (1, 5)])
        self.__set_wind_direction_function(wind_data[:, (1, 6)])
        self.__set_wind_speed_function(wind_data[:, (1, 7)])

    def __set_wind_angle_function(self, source, attribute, output):
        """Set ``attribute`` (e.g. ``wind_direction``) as a Function of height.
        For 2D-array sources the angles are unwrapped across the 360/0 boundary
        before linear interpolation, avoiding spurious spikes near the wrap."""
        if isinstance(source, (np.ndarray, list, tuple)) and np.ndim(source) == 2:
            array = np.asarray(source)
            unwrapped_deg = np.rad2deg(np.unwrap(np.deg2rad(array[:, 1])))
            unwrapped = Function(
                np.column_stack((array[:, 0], unwrapped_deg)),
                inputs="Height Above Sea Level (m)",
                outputs=output,
                interpolation="linear",
            )
            setattr(self, f"{attribute}_unwrapped", unwrapped)
            source = self.__wrapped_wind_angle(unwrapped)
        else:
            source = Function(
                source,
                inputs="Height Above Sea Level (m)",
                outputs=output,
                interpolation="linear",
            )
        setattr(self, attribute, source)

    @staticmethod
    def __wrapped_wind_angle(unwrapped):
        """Wind angle from 0 to 360 degrees as a Function of height, read from
        the Function that holds the same angle unwrapped."""
        return Function(
            lambda h: unwrapped(h) % 360,
            inputs="Height Above Sea Level (m)",
            outputs=unwrapped.get_outputs()[0],
        )

    def __set_wind_direction_function(self, source):
        self.__set_wind_angle_function(
            source, "wind_direction", "Wind Direction (Deg True)"
        )

    def __set_wind_heading_function(self, source):
        self.__set_wind_angle_function(
            source, "wind_heading", "Wind Heading (Deg True)"
        )

    def __reset_barometric_height_function(self):
        # NOTE: this assumes self.pressure and max_expected_height are already set.
        pressure = self.pressure
        if pressure.is_array_source():
            levels = self.__drop_repeated_pressure_levels(pressure.source)
            if len(levels) < len(pressure.source):
                pressure = Function(
                    levels,
                    inputs=pressure.__inputs__,
                    outputs=pressure.__outputs__,
                    interpolation=pressure.__interpolation__,
                    extrapolation=pressure.__extrapolation__,
                )
        self.barometric_height = pressure.inverse_function()
        if not self.barometric_height.is_array_source():
            # discretize to speed up flight simulation, over the pressures
            # between the ground and the maximum expected height
            pressure_range = sorted(
                (self.pressure(0), self.pressure(self.max_expected_height))
            )
            if pressure_range[0] == pressure_range[1]:
                # constant pressure: there is no range of pressures to cover
                pressure_range = [0, self.max_expected_height]
            self.barometric_height.set_discrete(
                *pressure_range,
                100,
                extrapolation="constant",
                mutate_self=True,
            )
        self.barometric_height.set_inputs("Pressure (Pa)")
        self.barometric_height.set_outputs("Height Above Sea Level (m)")

    @staticmethod
    def __drop_repeated_pressure_levels(levels):
        """Keeps only the lowest level of each run of equal pressures, so that
        the height can be computed from the pressure. Soundings often repeat a
        pressure at consecutive heights, and the height at such a pressure is
        ambiguous.

        Parameters
        ----------
        levels : numpy.ndarray
            Array of (height, pressure) rows.

        Returns
        -------
        numpy.ndarray
            The rows sorted by height, without the repeated levels.

        Raises
        ------
        ValueError
            If the pressure is the same at every height.
        """
        levels = levels[np.argsort(levels[:, 0], kind="stable")]
        keep = np.concatenate(([True], np.diff(levels[:, 1]) != 0))
        if len(levels) > 1 and np.count_nonzero(keep) < 2:
            raise ValueError(
                "The pressure profile has the same pressure at every height, "
                "so the height cannot be computed from the pressure."
            )
        return levels[keep]

    def __reset_wind_speed_function(self):
        # NOTE: assume wind_velocity_x and wind_velocity_y as Function objects
        self.wind_speed = (self.wind_velocity_x**2 + self.wind_velocity_y**2) ** 0.5
        self.wind_speed.set_inputs("Height Above Sea Level (m)")
        self.wind_speed.set_outputs("Wind Speed (m/s)")
        self.wind_speed.set_title("Wind Speed Profile")

    # commented because I never finished, leave it for future implementation
    # def __reset_wind_heading_function(self):
    # NOTE: this assumes wind_u and wind_v as numpy arrays with same length.
    # TODO: should we implement arctan2 in the Function class?
    # self.wind_heading = calculate_wind_heading(
    #     self.wind_velocity_x, self.wind_velocity_y
    # )
    # self.wind_heading.set_inputs("Height Above Sea Level (m)")
    # self.wind_heading.set_outputs("Wind Heading (Deg True)")
    # self.wind_heading.set_title("Wind Heading Profile")

    def __reset_wind_direction_function(self):
        self.wind_direction = convert_wind_heading_to_direction(self.wind_heading)
        self.wind_direction.set_inputs("Height Above Sea Level (m)")
        self.wind_direction.set_outputs("Wind Direction (Deg True)")
        self.wind_direction.set_title("Wind Direction Profile")

    def __set_earth_rotation_vector(self):
        """Calculates and stores the Earth's angular velocity vector in the Flight
        Coordinate System, which is essential for evaluating inertial forces.
        """
        # Sidereal day
        T = 86164.1  # seconds

        # Earth's angular velocity magnitude
        w_earth = 2 * np.pi / T

        # Vector in the Flight Coordinate System
        lat = np.radians(self.latitude)
        w_local = [0, w_earth * np.cos(lat), w_earth * np.sin(lat)]

        # Store the attribute
        self.earth_rotation_vector = w_local

    # Validators (used to verify an attribute is being set correctly.)

    @staticmethod
    def __dictionary_matches_dataset(dictionary, dataset):
        """Check whether a mapping dictionary is compatible with a dataset."""
        variables = dataset.variables
        required_keys = (
            "time",
            "latitude",
            "longitude",
            "level",
            "temperature",
            "u_wind",
            "v_wind",
        )

        for key in required_keys:
            variable_name = dictionary.get(key)
            if variable_name is None or variable_name not in variables:
                return False

        projection_name = dictionary.get("projection")
        if projection_name is not None and projection_name not in variables:
            return False

        geopotential_height_name = dictionary.get("geopotential_height")
        geopotential_name = dictionary.get("geopotential")
        has_geopotential_height = (
            geopotential_height_name is not None
            and geopotential_height_name in variables
        )
        has_geopotential = (
            geopotential_name is not None and geopotential_name in variables
        )

        return has_geopotential_height or has_geopotential

    def __resolve_dictionary_for_dataset(self, dictionary, dataset):
        """Resolve a compatible mapping dictionary for the loaded dataset.

        If the provided mapping is incompatible with the dataset variables,
        this method tries built-in mappings and falls back to the first
        compatible one.
        """
        if self.__dictionary_matches_dataset(dictionary, dataset):
            return dictionary

        for model_name, candidate in self.__weather_model_map.all_dictionaries.items():
            if self.__dictionary_matches_dataset(candidate, dataset):
                warnings.warn(
                    "Provided weather mapping does not match dataset variables. "
                    f"Falling back to built-in mapping '{model_name}'."
                )
                return candidate

        return dictionary

    def __process_or_reuse_forecast(
        self, file, fetch_function, dictionary, conversion_factor, cache
    ):
        """Download and process the forecast of one of the latest-forecast
        shortcuts, or reuse one already obtained for the same request from the
        same model run: kept in memory by an earlier Environment of this Python
        session or, when ``cache`` is True, saved on disk.

        The server is asked which model run supplies the launch time and which
        times the forecast covers. The data is downloaded and processed again
        whenever that differs from what was kept, or cannot be identified. A
        forecast saved on disk is also used, with a warning, when the server
        cannot be reached.

        Parameters
        ----------
        file : str
            Name of the shortcut, such as ``"GFS"``.
        fetch_function : callable
            Function that opens the dataset of the shortcut on the server.
        dictionary : dict
            Names of the variables in the dataset.
        conversion_factor : float
            Factor that converts the pressure levels of the dataset to Pa.
        cache : bool
            Whether forecasts are read from and saved on disk.
        """
        request = self.__atmosphere_request(
            "forecast", file, dictionary, conversion_factor
        )
        path = atmosphere_cache_path("forecast", request) if cache else None
        saved = load_atmosphere(path) if cache else None
        try:
            # A saved forecast can stand in for the server, so one attempt is
            # made instead of retrying for minutes
            dataset = (
                fetch_function() if saved is None else fetch_function(max_attempts=1)
            )
        except RuntimeError:
            if saved is None:
                raise
            self.__apply_forecast_results(
                saved["results"],
                f"The {file} forecast server could not be reached. Using the "
                "forecast saved on disk from the model run of "
                f"{saved['model_run'][1]}, which may not be the latest one.",
            )
            return

        model_run = get_model_run(dataset, dictionary.get("time"), self.datetime_date)
        if model_run is None:
            self.process_forecast_reanalysis(
                dataset, dictionary, conversion_factor=conversion_factor
            )
            return
        kept = _FORECASTS_IN_MEMORY.get(request)
        if kept is not None and kept[0] == model_run:
            dataset.close()
            self.__apply_forecast_results(deepcopy(kept[1]))
            return
        if saved is not None and tuple(saved["model_run"]) == model_run:
            dataset.close()
            self.__keep_forecast_in_memory(request, model_run, saved["results"])
            self.__apply_forecast_results(
                saved["results"],
                f"Using the {file} forecast saved on disk, from the model run of "
                f"{model_run[1]}, which is still the latest one.",
            )
            return

        results = self.__process_and_collect(dataset, dictionary, conversion_factor)
        self.__keep_forecast_in_memory(request, model_run, results)
        if cache:
            save_atmosphere(path, {"model_run": model_run, "results": results})

    def __process_or_reuse_reanalysis(self, file, dictionary, conversion_factor):
        """Download and process a reanalysis given by a web address, or use the
        one saved on disk for the same request. Its data never changes, so a
        saved reanalysis is always used.

        Parameters
        ----------
        file : str
            Web address of the reanalysis dataset.
        dictionary : dict
            Names of the variables in the dataset.
        conversion_factor : float
            Factor that converts the pressure levels of the dataset to Pa.
        """
        request = self.__atmosphere_request(
            "reanalysis", file, dictionary, conversion_factor
        )
        path = atmosphere_cache_path("reanalysis", request)
        saved = load_atmosphere(path)
        if saved is not None:
            self.__apply_forecast_results(
                saved["results"],
                "Using the reanalysis saved on disk instead of downloading it "
                f"again from '{file}'.",
            )
            return
        results = self.__process_and_collect(file, dictionary, conversion_factor)
        save_atmosphere(path, {"model_run": None, "results": results})

    def __atmosphere_request(self, kind, file, dictionary, conversion_factor):
        """What identifies a download: the cache format version, the model,
        how it is read, and the launch site and time."""
        return (
            _ATMOSPHERE_CACHE_VERSION,
            kind,
            file,
            self.latitude,
            self.longitude,
            self.datetime_date,
            conversion_factor,
            tuple(sorted(dictionary.items(), key=str)),
        )

    def __process_and_collect(self, dataset, dictionary, conversion_factor):
        """Process a forecast or reanalysis dataset and return what the
        processing set on this Environment."""
        # The processing sets the elevation only when the model has a surface
        # height, and never reads it. A placeholder tells which case this is.
        elevation = self.elevation
        self.elevation = placeholder = object()
        try:
            self.process_forecast_reanalysis(
                dataset, dictionary, conversion_factor=conversion_factor
            )
        finally:
            sets_elevation = self.elevation is not placeholder
            if not sets_elevation:
                self.elevation = elevation
        results = {name: getattr(self, name) for name in _FORECAST_ATTRIBUTES}
        if sets_elevation:
            results["elevation"] = self.elevation
        return results

    def __apply_forecast_results(self, results, warning=None):
        """Set on this Environment what an earlier processing set, giving
        ``warning`` first if there is one."""
        if warning is not None:
            warnings.warn(warning)
        self.__dict__.update(results)
        # Built here, so they read the values this Environment now owns
        self.wind_heading = self.__wrapped_wind_angle(self.wind_heading_unwrapped)
        self.wind_direction = self.__wrapped_wind_angle(self.wind_direction_unwrapped)

    @staticmethod
    def __keep_forecast_in_memory(request, model_run, results):
        """Keep a copy of a forecast for the rest of the Python session."""
        _FORECASTS_IN_MEMORY.pop(request, None)
        _FORECASTS_IN_MEMORY[request] = (model_run, deepcopy(results))
        while len(_FORECASTS_IN_MEMORY) > _MAX_FORECASTS_IN_MEMORY:
            del _FORECASTS_IN_MEMORY[next(iter(_FORECASTS_IN_MEMORY))]

    def __validate_dictionary(self, file, dictionary):
        # removed CMC until it is fixed.
        available_models = [
            "AIGFS",
            "GFS",
            "NAM",
            "RAP",
            "HRRR",
            "HIRESW",
            "GEFS",
            "MERRA2",
        ]
        if isinstance(dictionary, str):
            dictionary = self.__weather_model_map.get(dictionary)
        elif isinstance(file, str):
            matching_model = next(
                (model for model in available_models if model.lower() == file.lower()),
                None,
            )
            if matching_model is not None:
                dictionary = self.__weather_model_map.get(matching_model)
        if not isinstance(dictionary, dict):
            raise TypeError(
                "Please specify a dictionary or choose a valid model from the "
                f"following list: {available_models}"
            )

        return dictionary

    @staticmethod
    def __validate_pressure_conversion_factor(pressure_conversion_factor):
        """Validates a user-supplied pressure conversion factor.

        Does nothing when the value is None, in which case the factor is
        auto-detected later from the dataset or the model name.

        Raises
        ------
        ValueError
            If the value is neither a strictly positive number nor a standard
            pressure unit ('mbar', 'hPa', 'Pa').
        """
        if pressure_conversion_factor is None:
            return

        if not isinstance(pressure_conversion_factor, (float, int, str)):
            raise ValueError(
                "Argument 'pressure_conversion_factor' must be numeric or a standard pressure unit ('mbar', 'hPa', 'Pa')!"
            )
        if (
            isinstance(pressure_conversion_factor, (float, int))
            and pressure_conversion_factor <= 0
        ):
            raise ValueError(
                "Argument 'pressure_conversion_factor' must be strictly positive!"
            )
        if (
            isinstance(pressure_conversion_factor, str)
            and pressure_unit_to_factor(pressure_conversion_factor) is None
        ):
            raise ValueError(
                "Argument 'pressure_conversion_factor' unit must be a standard pressure unit ('mbar', 'hPa', 'Pa')!"
            )

    def __validate_datetime(self):
        if self.datetime_date is None:
            raise ValueError(
                "Please specify the launch date and time using the "
                "Environment.set_date() method."
            )

    # Define setters

    def set_date(self, date, timezone="UTC"):
        """Set date and time of launch and update weather conditions if
        date dependent atmospheric model is used.

        Parameters
        ----------
        date : list, tuple, datetime
            List or tuple of length 4, stating (year, month, day, hour) in the
            time zone of the parameter ``timezone``. See Notes for more
            information. Alternatively, can be a ``datetime`` object specifying
            launch date and time.
        timezone : string, optional
            Name of the time zone. To see all time zones, import pytz and run
            ``print(pytz.all_timezones)``. Default time zone is "UTC".

        Returns
        -------
        None

        Notes
        -----
        - If the ``date`` is given as a list or tuple, it should be in the same
          time zone as specified by the ``timezone`` parameter. This local
          time will be available in the attribute :attr:`Environment.local_date`
          while the UTC time will be available in the attribute
          :attr:`Environment.datetime_date`.

        - If the ``date`` is given as a ``datetime`` object without a time zone,
          it will be assumed to be in the same time zone as specified by the
          ``timezone`` parameter. However, if the ``datetime`` object has a time
          zone specified in its ``tzinfo`` attribute, the ``timezone``
          parameter will be ignored.

        Examples
        --------

        Let's set the launch date as an list:

        >>> date = [2000, 1, 1, 13] # January 1st, 2000 at 13:00 UTC+1
        >>> env = Environment()
        >>> env.set_date(date, timezone="Europe/Rome")
        >>> print(env.datetime_date) # Get UTC time
        2000-01-01 12:00:00+00:00
        >>> print(env.local_date)
        2000-01-01 13:00:00+01:00

        Now let's set the launch date as a ``datetime`` object:

        >>> from datetime import datetime
        >>> date = datetime(2000, 1, 1, 13, 0, 0)
        >>> env = Environment()
        >>> env.set_date(date, timezone="Europe/Rome")
        >>> print(env.datetime_date) # Get UTC time
        2000-01-01 12:00:00+00:00
        >>> print(env.local_date)
        2000-01-01 13:00:00+01:00
        """
        # Store date and configure time zone
        self.timezone = timezone
        tz = pytz.timezone(self.timezone)
        if not isinstance(date, datetime):
            local_date = datetime(*date)
        else:
            local_date = date
        if local_date.tzinfo is None:
            local_date = tz.localize(local_date)
        self.date = date
        self.local_date = local_date
        self.datetime_date = self.local_date.astimezone(pytz.UTC)

        # Update atmospheric conditions if atmosphere type is Forecast,
        # Reanalysis or Ensemble
        if (
            hasattr(self, "atmospheric_model_type")
            and self.atmospheric_model_type in ["Forecast", "Reanalysis", "Ensemble"]
            and not getattr(self, "_ensemble_from_profiles", False)
        ):
            self.set_atmospheric_model(
                type=self.atmospheric_model_type,
                file=self.atmospheric_model_file,
                dictionary=self.atmospheric_model_dict,
            )

    def set_location(self, latitude, longitude):
        """Set latitude and longitude of launch and update atmospheric
        conditions if location dependent model is being used.

        Parameters
        ----------
        latitude : float
            Latitude of launch site. May range from -90 to 90 degrees.
        longitude : float
            Longitude of launch site. Either from 0 to 360 degrees or from -180
            to 180 degrees.

        Returns
        -------
        None

        Notes
        -----
        The Earth geometry, UTM coordinates, Earth rotation vector and the
        default gravity model are updated to the new location. A gravity model
        given by the user in the constructor is kept.
        """

        if not isinstance(latitude, NUMERICAL_TYPES) and isinstance(
            longitude, NUMERICAL_TYPES
        ):  # pragma: no cover
            raise TypeError("Latitude and Longitude must be numbers!")

        # Store latitude and longitude
        self.latitude = latitude
        self.longitude = longitude

        # Update the location dependent values before the atmosphere is reloaded,
        # since the Earth radius is used to convert heights. During __init__ these
        # are computed afterwards, so they are skipped here.
        if hasattr(self, "ellipsoid"):
            self.__update_location_dependent_attributes()

        # Update atmospheric conditions if atmosphere type is Forecast,
        # Reanalysis or Ensemble
        if (
            hasattr(self, "atmospheric_model_type")
            and self.atmospheric_model_type in ["Forecast", "Reanalysis", "Ensemble"]
            and not getattr(self, "_ensemble_from_profiles", False)
        ):
            self.set_atmospheric_model(
                type=self.atmospheric_model_type,
                file=self.atmospheric_model_file,
                dictionary=self.atmospheric_model_dict,
            )

    def set_gravity_model(self, gravity=None):
        """Defines the gravity model based on the given user input to the
        gravity parameter. The gravity model is responsible for computing the
        gravity acceleration at a given height above sea level in meters.

        Parameters
        ----------
        gravity : int, float, callable, string, list, optional
            The gravitational acceleration in m/s² to be used in the
            simulation, this value is positive when pointing downwards.
            The input type can be one of the following:

            - ``int`` or ``float``: The gravity acceleration is set as a\
              constant function with respect to height;

            - ``callable``: This callable should receive the height above\
              sea level in meters and return the gravity acceleration;

            - ``list``: The datapoints should be structured as\
              ``[(h_i,g_i), ...]`` where ``h_i`` is the height above sea\
              level in meters and ``g_i`` is the gravity acceleration in m/s²;

            - ``string``: The string should correspond to a path to a CSV file\
              containing the gravity acceleration data;

            - ``None``: The Somigliana formula is used to compute the gravity\
              acceleration.

            This parameter is used as a :class:`Function` object source, check\
            out the available input types for a more detailed explanation.

        Returns
        -------
        Function
            Function object representing the gravity model.

        Notes
        -----
        This method **does not** set the gravity acceleration, it only returns
        a :class:`Function` object representing the gravity model.

        Examples
        --------
        Let's prepare a `Environment` object with a constant gravity
        acceleration:

        >>> g_0 = 9.80665
        >>> env_cte_g = Environment(gravity=g_0)
        >>> env_cte_g.gravity([0, 100, 1000])
        array([9.80665, 9.80665, 9.80665])

        It's also possible to variate the gravity acceleration by defining
        its function of height:

        >>> R_t = 6371000
        >>> g_func = lambda h : g_0 * (R_t / (R_t + h))**2
        >>> env_var_g = Environment(gravity=g_func)
        >>> g = env_var_g.gravity(1000)
        >>> print(f"{g:.6f}")
        9.803572
        """
        if gravity is None:
            return self.somigliana_gravity.set_discrete(
                0, self.max_expected_height, 100
            )
        else:
            return Function(gravity, "height (m)", "gravity (m/s²)").set_discrete(
                0, self.max_expected_height, 100
            )

    @property
    def max_expected_height(self):
        return self._max_expected_height

    @max_expected_height.setter
    def max_expected_height(self, value):
        if value < self.elevation:  # pragma: no cover
            raise ValueError(
                "Max expected height cannot be lower than the surface elevation"
            )
        self._max_expected_height = value
        self.plots.grid = np.linspace(self.elevation, self.max_expected_height)

    @funcify_method("height (m)", "gravity (m/s²)")
    def somigliana_gravity(self, height):
        """Computes the gravity acceleration with the Somigliana formula [1]_.
        An height correction is applied to the normal gravity that is
        accurate for heights used in aviation. The formula is based on the
        WGS84 ellipsoid, but is accurate for other reference ellipsoids.

        Parameters
        ----------
        height : float
            Height above the reference ellipsoid in meters.

        Returns
        -------
        Function
            Function object representing the gravity model.

        References
        ----------
        .. [1] https://en.wikipedia.org/wiki/Theoretical_gravity#Somigliana_equation
        """
        a = 6378137.0  # semi_major_axis
        f = 1 / 298.257223563  # flattening_factor
        m_rot = 3.449786506841e-3  # rotation_factor
        g_e = 9.7803253359  # normal gravity at equator
        k_somgl = 1.931852652458e-3  # normal gravity formula const.
        first_ecc_sqrd = 6.694379990141e-3  # square of first eccentricity

        # Compute quantities
        sin_lat_sqrd = (np.sin(self.latitude * np.pi / 180)) ** 2

        gravity_somgl = g_e * (
            (1 + k_somgl * sin_lat_sqrd) / (np.sqrt(1 - first_ecc_sqrd * sin_lat_sqrd))
        )
        height_correction = (
            1
            - height * 2 / a * (1 + f + m_rot - 2 * f * sin_lat_sqrd)
            + 3 * height**2 / a**2
        )

        return height_correction * gravity_somgl

    def set_elevation(self, elevation="Open-Elevation"):
        """Set elevation of launch site given user input or using the
        Open-Elevation API.

        Parameters
        ----------
        elevation : float, string, optional
            Elevation of launch site measured as height above sea level in
            meters. Alternatively, can be set as ``Open-Elevation`` which uses
            the Open-Elevation API to find elevation data. For this option,
            latitude and longitude must have already been specified.

            See Also
            --------
            :meth:`rocketpy.Environment.set_location`

        Returns
        -------
        None
        """
        if elevation not in ["Open-Elevation", "SRTM"]:
            # NOTE: this is assuming the elevation is a number (i.e. float, int, etc.)
            self.elevation = elevation
        else:
            self.elevation = fetch_open_elevation(self.latitude, self.longitude)
            logger.info("Elevation received: %.2f m", self.elevation)

    def set_topographic_profile(  # pylint: disable=redefined-builtin, unused-argument
        self, type, file, dictionary="netCDF4", crs=None
    ):
        """[UNDER CONSTRUCTION] Defines the Topographic profile, importing data
        from previous downloaded files. Mainly data from the Shuttle Radar
        Topography Mission (SRTM) and NASA Digital Elevation Model will be used
        but other models and methods can be implemented in the future.
        So far, this function can only handle data from NASADEM, available at:
        https://cmr.earthdata.nasa.gov/search/concepts/C1546314436-LPDAAC_ECS.html

        Parameters
        ----------
        type : string
            Defines the topographic model to be used, usually 'NASADEM Merged
            DEM Global 1 arc second nc' can be used. To download this kind of
            data, access 'https://search.earthdata.nasa.gov/search'.
            NASADEM data products were derived from original telemetry data from
            the Shuttle Radar Topography Mission (SRTM).
        file : string
            The path/name of the topographic file. Usually .nc provided by
        dictionary : string, optional
            Dictionary which helps to read the specified file. By default
            'netCDF4' which works well with .nc files will be used.
        crs : string, optional
            Coordinate reference system, by default None, which will use the crs
            provided by the file.
        """

        if type == "NASADEM_HGT":
            if dictionary == "netCDF4":
                nasa_dem = netCDF4.Dataset(file, "r", format="NETCDF4")
                self.elev_lon_array = nasa_dem.variables["lon"][:].tolist()
                self.elev_lat_array = nasa_dem.variables["lat"][:].tolist()
                self.elev_array = nasa_dem.variables["NASADEM_HGT"][:].tolist()
                # crsArray = nasa_dem.variables['crs'][:].tolist().
                self.topographic_profile_activated = True

                logger.debug(
                    "Topographical file coverage: lat [%.6f°, %.6f°], "
                    "lon [%.6f°, %.6f°]",
                    self.elev_lat_array[-1],
                    self.elev_lat_array[0],
                    self.elev_lon_array[0],
                    self.elev_lon_array[-1],
                )

    def get_elevation_from_topographic_profile(self, lat, lon):
        """Function which receives as inputs the coordinates of a point and
        finds its elevation in the provided Topographic Profile.

        Parameters
        ----------
        lat : float
            latitude of the point.
        lon : float
            longitude of the point.

        Returns
        -------
        elevation : float | int
            Elevation provided by the topographic data, in meters.
        """
        # TODO: refactor this method.  pylint: disable=too-many-statements
        if self.topographic_profile_activated is False:  # pragma: no cover
            raise ValueError(
                "You must define a Topographic profile first, please use the "
                "Environment.set_topographic_profile() method first."
            )

        # Find latitude index
        # Check if reversed or sorted
        if self.elev_lat_array[0] < self.elev_lat_array[-1]:
            # Deal with sorted self.elev_lat_array
            lat_index = bisect.bisect(self.elev_lat_array, lat)
        else:
            # Deal with reversed self.elev_lat_array
            self.elev_lat_array.reverse()
            lat_index = len(self.elev_lat_array) - bisect.bisect_left(
                self.elev_lat_array, lat
            )
            self.elev_lat_array.reverse()
        # Take care of latitude value equal to maximum longitude in the grid
        if (
            lat_index == len(self.elev_lat_array)
            and self.elev_lat_array[lat_index - 1] == lat
        ):
            lat_index = lat_index - 1
        # Check if latitude value is inside the grid
        if lat_index == 0 or lat_index == len(self.elev_lat_array):
            raise ValueError(
                f"Latitude {lat} not inside region covered by file, which is from "
                f"{self.elev_lat_array[0]} to {self.elev_lat_array[-1]}."
            )

        # Find longitude index
        # Determine if file uses -180 to 180 or 0 to 360
        if self.elev_lon_array[0] < 0 or self.elev_lon_array[-1] < 0:
            # Convert input to -180 - 180
            lon = lon if lon < 180 else -180 + lon % 180
        else:
            # Convert input to 0 - 360
            lon = lon % 360
        # Check if reversed or sorted
        if self.elev_lon_array[0] < self.elev_lon_array[-1]:
            # Deal with sorted self.elev_lon_array
            lon_index = bisect.bisect(self.elev_lon_array, lon)
        else:
            # Deal with reversed self.elev_lon_array
            self.elev_lon_array.reverse()
            lon_index = len(self.elev_lon_array) - bisect.bisect_left(
                self.elev_lon_array, lon
            )
            self.elev_lon_array.reverse()
        # Take care of longitude value equal to maximum longitude in the grid
        if (
            lon_index == len(self.elev_lon_array)
            and self.elev_lon_array[lon_index - 1] == lon
        ):
            lon_index = lon_index - 1
        # Check if longitude value is inside the grid
        if lon_index == 0 or lon_index == len(self.elev_lon_array):
            raise ValueError(
                f"Longitude {lon} not inside region covered by file, which is from "
                f"{self.elev_lon_array[0]} to {self.elev_lon_array[-1]}."
            )

        # Get the elevation
        elevation = self.elev_array[lat_index][lon_index]

        return elevation

    def __determine_pressure_conversion_factor(
        self, pressure_conversion_factor, input_dict, input_file
    ):
        """Determine the numeric conversion factor (pressure -> Pa) based on
        either the user's explicit input or auto-detection.

        Parameters
        ----------
        pressure_conversion_factor : string, int, float or None
            The user-supplied pressure conversion factor.
        input_dict : string or None
            The upper-case string name of the dictionary.
        input_file : string or None
            The upper-case string name of the file/model shortcut.

        Returns
        -------
        conversion_factor : float, int or None
            The numeric conversion factor to Pascal, or None if it needs to be
            read from the file's units attribute.
        """
        if pressure_conversion_factor is not None:
            # User explicitly supplied a value — honour it.
            if isinstance(pressure_conversion_factor, str):
                return pressure_unit_to_factor(pressure_conversion_factor)
            return pressure_conversion_factor

        # Auto-detect. Primary source: known-model lookup table.
        # Fallback: units attribute inside the file.
        # THREDDS (UCAR) models expose pressure on the 'isobaric' coordinate in
        # Pa; NOMADS-GrADS models (GEFS, HIRESW) expose it on the 'lev'
        # coordinate in hPa/millibars and must be scaled by 100.
        _hpa_dicts = {"ECMWF", "ECMWF_V0", "MERRA2"}
        _hpa_files = {"GEFS", "HIRESW"}
        _pa_files = {"GFS", "NAM", "RAP", "HRRR", "AIGFS"}
        if input_dict in _hpa_dicts or input_file in _hpa_dicts:
            return 100
        if input_dict in _hpa_files or input_file in _hpa_files:
            return 100
        if input_dict in _pa_files or input_file in _pa_files:
            return 1
        return None

    def set_atmospheric_model(  # pylint: disable=too-many-statements
        self,
        type,  # pylint: disable=redefined-builtin
        file=None,
        dictionary=None,
        pressure=None,
        temperature=None,
        wind_u=0,
        wind_v=0,
        pressure_conversion_factor=None,
        username=None,
        password=None,
        cache=False,
        api_key=None,
    ):
        """Define the atmospheric model for this Environment.

        Parameters
        ----------
        type : string
            Atmospheric model selector (case-insensitive). Accepted values are
            ``"standard_atmosphere"``, ``"wyoming_sounding"``, ``"windy"``,
            ``"open_meteo"``, ``"open_meteo_ensemble"``, ``"forecast"``,
            ``"reanalysis"``, ``"ensemble"``, ``"custom_atmosphere"`` and
            ``"meteomatics"``.
        file : string | netCDF4.Dataset, optional
            Data source or model shortcut. Meaning depends on ``type``:

            - ``"standard_atmosphere"`` and ``"custom_atmosphere"``: ignored.
            - ``"wyoming_sounding"``: URL of the sounding text page.
            - ``"windy"``: ``"GFS"`` (the default when omitted) or
              ``"ICONEU"``.
            - ``"open_meteo"``: the Open-Meteo model to query, such as
              ``"best_match"`` (the default when omitted), ``"gfs_seamless"``,
              ``"ecmwf_ifs025"`` or ``"icon_seamless"``. See the Open-Meteo
              documentation for the full list.
            - ``"open_meteo_ensemble"``: either ``"gfs05"`` (the default when
              omitted) or ``"ecmwf_ifs025"``.
            - ``"meteomatics"``: the Meteomatics weather model to query, such
              as ``"mix"`` (the default when omitted). See the Meteomatics
              documentation for the models available to your account.
            - ``"forecast"``: local path, OPeNDAP URL, open
              ``netCDF4.Dataset``, or one of ``"AIGFS"``, ``"GFS"``,
              ``"RAP"`` or ``"HRRR"`` for the latest available forecast.
            - ``"reanalysis"``: local path, OPeNDAP URL, or open
              ``netCDF4.Dataset``.
            - ``"ensemble"``: local path, OPeNDAP URL, open
              ``netCDF4.Dataset``, or ``"GEFS"`` for the latest available
              forecast.
        dictionary : dict | str, optional
            A dictionary mapping variables in the netCDF4 file to standard
            names. Meaning depends on ``type``:

            - ``"standard_atmosphere"``, ``"custom_atmosphere"`` and
              ``"wyoming_sounding"``: ignored.
            - ``"windy"``: ignored.
            - ``"forecast"``, ``"reanalysis"`` and ``"ensemble"``: local
              dictionary, or one of the built-in mappings (e.g. ``"ECMWF"``,
              ``"GFS"``, ``"MERRA2"``, ``"RAP"``, ``"HRRR"``, etc.) corresponding
              to the file structure.
        pressure : float, string, array, callable, optional
            This defines the atmospheric pressure profile. Should be given if
            the type parameter is ``custom_atmosphere``. If not, than the the
            ``Standard Atmosphere`` pressure will be used. If a float is given,
            it will define a constant pressure profile. The float should be in
            units of Pa. If a string is given, it should point to a `.CSV` file
            containing at most one header line and two columns of data. The first
            column must be the geometric height above sea level in meters while
            the second column must be the pressure in Pa. If an array is given,
            it is expected to be a list or array of coordinates (height in
            meters, pressure in Pa). Finally, a callable or function is also
            accepted. The function should take one argument, the height above
            sea level in meters and return a corresponding pressure in Pa.
        temperature : float, string, array, callable, optional
            This defines the atmospheric temperature profile. Should be given
            if the type parameter is ``custom_atmosphere``. If not, than the the
            ``Standard Atmosphere`` temperature will be used. If a float is
            given, it will define a constant temperature profile. The float
            should be in units of K. If a string is given, it should point to a
            `.CSV` file containing at most one header line and two columns of
            data. The first column must be the geometric height above sea level
            in meters while the second column must be the temperature in K.
            If an array is given, it is expected to be a list or array of
            coordinates (height in meters, temperature in K). Finally, a
            callable or function is also accepted. The function should take one
            argument, the height above sea level in meters and return a
            corresponding temperature in K.
        wind_u : float, string, array, callable, optional
            This defines the atmospheric wind-u profile, corresponding the
            magnitude of the wind speed heading East. Should be given if the
            type parameter is ``custom_atmosphere``. If not, it will be assumed
            to be constant and equal to 0. If a float is given, it will define
            a constant wind-u profile. The float should be in units of m/s. If a
            string is given, it should point to a .CSV file containing at most
            one header line and two columns of data. The first column must be
            the geometric height above sea level in meters while the second
            column must be the wind-u in m/s. If an array is given, it is
            expected to be an array of coordinates (height in meters,
            wind-u in m/s). Finally, a callable or function is also accepted.
            The function should take one argument, the height above sea level in
            meters and return a corresponding wind-u in m/s.
        wind_v : float, string, array, callable, optional
            This defines the atmospheric wind-v profile, corresponding the
            magnitude of the wind speed heading North. Should be given if the
            type parameter is ``custom_atmosphere``. If not, it will be assumed
            to be constant and equal to 0. If a float is given, it will define a
            constant wind-v profile. The float should be in units of m/s. If a
            string is given, it should point to a .CSV file containing at most
            one header line and two columns of data. The first column must be
            the geometric height above sea level in meters while the second
            column must be the wind-v in m/s. If an array is given, it is
            expected to be an array of coordinates (height in meters, wind-v in
            m/s). Finally, a callable or function is also accepted. The function
            should take one argument, the height above sea level in meters and
            return a corresponding wind-v in m/s.
        pressure_conversion_factor : string, int, float, optional
            This defines the pressure conversion factor to Pa when type is
            ``forecast``, ``reanalysis``, or ``ensemble``. The pressure unit
            from the data may not be in Pascal, so the correction is necessary.
            Valid strings are ``"mbar"``, ``"hPa"``, or ``"Pa"``, or a strictly
            positive number if using a custom pressure unit. If None (the default),
            the conversion factor will be automatically detected based on the
            model name (e.g. ERA5/ECMWF/MERRA2 reanalysis files commonly use hPa,
            while online GFS/NAM/RAP/HRRR forecast models use Pa) or, if
            unavailable, by reading the pressure unit attribute from the file.
        username : string, optional
            Meteomatics account username. Only used when ``type`` is
            ``"meteomatics"``. If None (the default), the value is read from the
            ``METEOMATICS_USERNAME`` environment variable.
        password : string, optional
            Meteomatics account password. Only used when ``type`` is
            ``"meteomatics"``. If None (the default), the value is read from the
            ``METEOMATICS_PASSWORD`` environment variable.
        cache : bool, optional
            If True, save the downloaded data on disk, in the cache folder of
            the system (``~/.cache/rocketpy`` on Linux), and use it again in
            later Python sessions instead of downloading it again. Only used
            for the latest forecast shortcuts (``type="Forecast"`` with
            ``file="GFS"``, ``"RAP"``, ``"HRRR"`` or ``"AIGFS"``) and
            for a reanalysis given by a web address. A saved forecast is used
            only while the server says its model run is still the latest one,
            or, with a warning, when the server cannot be reached. A saved
            reanalysis is always used, since its data never changes. A
            warning tells every time saved data is used. Forecasts saved more
            than 7 days ago are deleted. Default is False, which saves nothing
            on disk.
        api_key : string, optional
            Windy Point Forecast API key, from https://api.windy.com/keys. Only
            used when ``type`` is ``"windy"``. If None (the default), the value
            is read from the ``WINDY_API_KEY`` environment variable.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If ``type`` is unknown, if required launch date/time information is
            missing for date-dependent models, if Windy model names are invalid,
            or if required atmospheric variables cannot be read from the input
            dataset.
        TypeError
            If ``dictionary`` is invalid for ``"forecast"``, ``"reanalysis"``
            or ``"ensemble"``.
        KeyError
            If a built-in mapping name passed in ``dictionary`` is unknown.

        See Also
        --------
        :ref:`atmospheric_models`
            Overview of all atmospheric-model workflows in the user guide.
        :ref:`forecast`
            Forecast and Windy usage details, including latest-model shortcuts.
        :ref:`reanalysis`
            Reanalysis and MERRA-2 examples.
        :ref:`soundings`
            Wyoming sounding workflow and RUC migration notes.
        :ref:`custom_atmosphere`
            Defining pressure, temperature and wind profiles directly.
        :ref:`ensemble_atmosphere`
            Ensemble forecasts and member-selection workflow.
        :ref:`environment_other_apis`
            Building custom mapping dictionaries for NetCDF/OPeNDAP APIs.
        """
        # Save atmospheric model type
        self.atmospheric_model_type = type
        self._ensemble_from_profiles = False
        type = type.lower()

        match type:
            case "standard_atmosphere":
                self.process_standard_atmosphere()
            case "wyoming_sounding":
                self.process_wyoming_sounding(file)
            case "custom_atmosphere":
                self.process_custom_atmosphere(pressure, temperature, wind_u, wind_v)
            case "windy":
                self.process_windy_atmosphere(
                    **({} if file is None else {"model": file}), api_key=api_key
                )
            case "open_meteo":
                self.process_open_meteo_atmosphere(
                    **({} if file is None else {"model": file})
                )
            case "open_meteo_ensemble":
                self.process_open_meteo_ensemble(
                    **({} if file is None else {"model": file})
                )
            case "meteomatics":
                self.process_meteomatics_atmosphere(
                    model=file, username=username, password=password
                )
            case "forecast" | "reanalysis" | "ensemble":
                # Capture the user-supplied names before __validate_dictionary
                # converts them to dicts, so they can drive auto-detection.
                _input_dict = (
                    dictionary.upper() if isinstance(dictionary, str) else None
                )
                _input_file = file.upper() if isinstance(file, str) else None

                # Validate format of user-supplied value (if any).
                # When None, auto-detection runs after dictionary resolution.
                self.__validate_pressure_conversion_factor(pressure_conversion_factor)

                if isinstance(file, str):
                    shortcut_map = self.__atm_type_file_to_function_map.get(type, {})
                    matching_shortcut = next(
                        (
                            shortcut
                            for shortcut in shortcut_map
                            if shortcut.lower() == file.lower()
                        ),
                        None,
                    )
                    if matching_shortcut is not None:
                        file = matching_shortcut

                if isinstance(file, str):
                    file_upper = file.upper()
                    if type == "forecast" and file_upper == "HIRESW":
                        raise ValueError(
                            "The HIRESW latest-model shortcut is currently "
                            "unavailable because NOMADS OPeNDAP is deactivated. "
                            "Please use another forecast source or provide a "
                            "compatible dataset path/URL explicitly."
                        )
                    if type == "forecast" and file_upper == "NAM":
                        raise ValueError(
                            "The NAM latest-model shortcut is no longer "
                            "available because UCAR THREDDS stopped publishing "
                            "NAM on 2026-11-03. Please use 'HRRR', 'RAP' or "
                            "'GFS', or provide a NAM dataset path/URL explicitly."
                        )
                    if type == "ensemble" and file_upper == "GEFS":
                        raise ValueError(
                            "The GEFS latest-model shortcut is currently "
                            "unavailable because NOMADS OPeNDAP is deactivated. "
                            "Please use another ensemble source or provide a "
                            "compatible dataset path/URL explicitly."
                        )

                dictionary = self.__validate_dictionary(file, dictionary)

                # Determine the numeric conversion factor (pressure → Pa).
                conversion_factor = self.__determine_pressure_conversion_factor(
                    pressure_conversion_factor, _input_dict, _input_file
                )

                try:
                    fetch_function = self.__atm_type_file_to_function_map[type][file]
                except KeyError:
                    fetch_function = None

                if fetch_function is not None and type == "forecast":
                    self.__process_or_reuse_forecast(
                        file, fetch_function, dictionary, conversion_factor, cache
                    )
                elif cache and type == "reanalysis" and _is_web_address(file):
                    self.__process_or_reuse_reanalysis(
                        file, dictionary, conversion_factor
                    )
                else:
                    # Fetches the dataset using OpenDAP protocol or uses the
                    # file path
                    dataset = fetch_function() if fetch_function is not None else file
                    if type in ["forecast", "reanalysis"]:
                        process = self.process_forecast_reanalysis
                    else:
                        process = self.process_ensemble
                    process(dataset, dictionary, conversion_factor=conversion_factor)

                ground_pressure = self.pressure(self.elevation)
                if not 30000 <= ground_pressure <= 120_000:
                    if pressure_conversion_factor is None:
                        hint = (
                            "The unit was auto-detected from the file's pressure "
                            "level variable or model name, but the result is still out of range. "
                            "Override by passing pressure_conversion_factor explicitly "
                            "('hPa' for ERA5/ECMWF/MERRA2 files, 'Pa' for online "
                            "forecast models such as GFS, NAM, RAP, HRRR)."
                        )
                    else:
                        hint = (
                            f"pressure_conversion_factor='{pressure_conversion_factor}' "
                            f"may be wrong. ERA5/ECMWF/MERRA2 reanalysis files store pressure "
                            f"in hPa — use 'hPa'. Online forecast models "
                            f"(GFS, NAM, RAP, HRRR) store pressure in Pa — use 'Pa'."
                        )
                    warnings.warn(
                        f"Ground-level pressure is {ground_pressure:.0f} Pa, which is "
                        f"outside the expected range [30 000 Pa, 120 000 Pa]. {hint}",
                        UserWarning,
                        stacklevel=2,
                    )
            case _:  # pragma: no cover
                raise ValueError(f"Unknown model type '{type}'.")

        if type not in ["ensemble", "open_meteo_ensemble"]:
            # Ensemble already computed these values
            self.calculate_density_profile()
            self.calculate_speed_of_sound_profile()
            self.calculate_dynamic_viscosity()

        # Save dictionary and file
        self.atmospheric_model_file = file
        self.atmospheric_model_dict = dictionary

    # Atmospheric model processing methods

    def process_standard_atmosphere(self):
        """Sets pressure and temperature profiles corresponding to the
        International Standard Atmosphere defined by ISO 2533 and
        ranging from -2 km to 80 km of altitude above sea level. Note
        that the wind profiles are set to zero.

        Returns
        -------
        None
        """
        # Save temperature, pressure and wind profiles
        self.pressure = self.pressure_ISA
        self.barometric_height = self.barometric_height_ISA
        self.temperature = self.temperature_ISA

        # Set wind profiles to zero
        self.__set_wind_direction_function(0)
        self.__set_wind_heading_function(0)
        self.__set_wind_velocity_x_function(0)
        self.__set_wind_velocity_y_function(0)
        self.__set_wind_speed_function(0)

        # 80k meters is the limit of the standard atmosphere
        self._max_expected_height = 80000

    def process_custom_atmosphere(
        self, pressure=None, temperature=None, wind_u=0, wind_v=0
    ):
        """Import pressure, temperature and wind profile given by user.

        Parameters
        ----------
        pressure : float, string, array, callable, optional
            This defines the atmospheric pressure profile.
            Should be given if the type parameter is ``custom_atmosphere``.
            If not, than the the Standard Atmosphere pressure will be used.
            If a float is given, it will define a constant pressure
            profile. The float should be in units of Pa.
            If a string is given, it should point to a .CSV file
            containing at most one header line and two columns of data.
            The first column must be the geometric height above sea level in
            meters while the second column must be the pressure in Pa.
            If an array is given, it is expected to be a list or array
            of coordinates (height in meters, pressure in Pa).
            Finally, a callable or function is also accepted. The
            function should take one argument, the height above sea
            level in meters and return a corresponding pressure in Pa.
        temperature : float, string, array, callable, optional
            This defines the atmospheric temperature profile.
            Should be given if the type parameter is ``custom_atmosphere``.
            If not, than the the Standard Atmosphere temperature will be used.
            If a float is given, it will define a constant temperature
            profile. The float should be in units of K.
            If a string is given, it should point to a .CSV file
            containing at most one header line and two columns of data.
            The first column must be the geometric height above sea level in
            meters while the second column must be the temperature in K.
            If an array is given, it is expected to be a list or array
            of coordinates (height in meters, temperature in K).
            Finally, a callable or function is also accepted. The
            function should take one argument, the height above sea
            level in meters and return a corresponding temperature in K.
        wind_u : float, string, array, callable, optional
            This defines the atmospheric wind-u profile, corresponding
            the the magnitude of the wind speed heading East.
            Should be given if the type parameter is ``custom_atmosphere``.
            If not, it will be assumed constant and 0.
            If a float is given, it will define a constant wind-u
            profile. The float should be in units of m/s.
            If a string is given, it should point to a .CSV file
            containing at most one header line and two columns of data.
            The first column must be the geometric height above sea level in
            meters while the second column must be the wind-u in m/s.
            If an array is given, it is expected to be an array of
            coordinates (height in meters, wind-u in m/s).
            Finally, a callable or function is also accepted. The
            function should take one argument, the height above sea
            level in meters and return a corresponding wind-u in m/s.
        wind_v : float, string, array, callable, optional
            This defines the atmospheric wind-v profile, corresponding
            the the magnitude of the wind speed heading North.
            Should be given if the type parameter is ``custom_atmosphere``.
            If not, it will be assumed constant and 0.
            If a float is given, it will define a constant wind-v
            profile. The float should be in units of m/s.
            If a string is given, it should point to a .CSV file
            containing at most one header line and two columns of data.
            The first column must be the geometric height above sea level in
            meters while the second column must be the wind-v in m/s.
            If an array is given, it is expected to be an array of
            coordinates (height in meters, wind-v in m/s).
            Finally, a callable or function is also accepted. The
            function should take one argument, the height above sea
            level in meters and return a corresponding wind-v in m/s.

        Return
        ------
        None
        """
        # Initialize an estimate of the maximum expected atmospheric model height
        max_expected_height = self.max_expected_height or 1000

        # Save pressure profile
        if pressure is None:
            # Use standard atmosphere
            self.pressure = self.pressure_ISA
            self.barometric_height = self.barometric_height_ISA
        else:
            # Use custom input
            self.__set_pressure_function(pressure)
            self.__reset_barometric_height_function()

            # Check maximum height of custom pressure input
            if self.pressure.is_array_source():
                max_expected_height = max(self.pressure[-1, 0], max_expected_height)

        # Save temperature profile
        if temperature is None:
            # Use standard atmosphere
            self.temperature = self.temperature_ISA
        else:
            self.__set_temperature_function(temperature)
            # Check maximum height of custom temperature input
            if self.temperature.is_array_source():
                max_expected_height = max(self.temperature[-1, 0], max_expected_height)

        # Save wind profile
        self.__set_wind_velocity_x_function(wind_u)
        self.__set_wind_velocity_y_function(wind_v)
        # Check maximum height of custom wind input
        if self.wind_velocity_x.is_array_source():
            max_expected_height = max(self.wind_velocity_x[-1, 0], max_expected_height)

        def wind_heading_func(h):  # TODO: create another custom reset for heading
            return calculate_wind_heading(
                self.wind_velocity_x.get_value_opt(h),
                self.wind_velocity_y.get_value_opt(h),
            )

        self.__set_wind_heading_function(wind_heading_func)

        self.__reset_wind_direction_function()
        self.__reset_wind_speed_function()

        self._max_expected_height = max_expected_height

    def process_windy_atmosphere(self, model="GFS", api_key=None):  # pylint: disable=too-many-statements
        """Process data from the Windy.com Point Forecast API to retrieve
        atmospheric forecast data.

        Parameters
        ----------
        model : string, optional
            The atmospheric model to use. Default is ``GFS``. Options are
            ``GFS`` for the `GFS` model or ``ICONEU`` for the `ICON-EU` model,
            which covers only Europe.
        api_key : string, optional
            Windy Point Forecast API key, from https://api.windy.com/keys.
            Defaults to the ``WINDY_API_KEY`` environment variable.

        Raises
        ------
        ValueError
            If ``model`` is not ``GFS`` or ``ICONEU``, if no API key is given,
            if Windy rejects the request, if it has no data for the launch
            site or if the launch date is outside the forecast.
        """
        model_key = model.lower()
        if model_key in _WINDY_RETIRED_MODELS:
            raise ValueError(
                f"Windy's Point Forecast API does not provide the '{model}' "
                "pressure-level forecast RocketPy needs. Use "
                f"{_WINDY_RETIRED_MODELS[model_key]} instead."
            )
        if model_key not in WINDY_MODELS:
            raise ValueError(
                f"Invalid model '{model}'. Valid options are 'GFS' or 'ICONEU'."
            )
        api_key = api_key or os.environ.get("WINDY_API_KEY")
        if not api_key:
            raise ValueError(
                "Windy requires a Point Forecast API key. Pass it via "
                "set_atmospheric_model(type='Windy', api_key=...) or set the "
                "WINDY_API_KEY environment variable. Get one at "
                "https://api.windy.com/keys."
            )

        response = fetch_atmospheric_data_from_windy(
            self.latitude, self.longitude, WINDY_MODELS[model_key], api_key
        )

        # Determine time index from model
        time_array = np.array(response["ts"])
        time_units = "milliseconds since 1970-01-01 00:00:00"
        launch_time_in_units = netCDF4.date2num(self.datetime_date, time_units)
        if not time_array[0] <= launch_time_in_units <= time_array[-1]:
            first, last = (netCDF4.num2date(time_array[i], time_units) for i in (0, -1))
            raise ValueError(
                f"The launch date {self.datetime_date} is outside the Windy "
                f"'{model}' forecast, which runs from {first} to {last} UTC."
            )
        # Find the index of the closest time in time_array to the launch time
        time_index = (np.abs(time_array - launch_time_in_units)).argmin()

        pressure_levels = np.array(WINDY_PRESSURE_LEVELS)

        # Process geopotential height array
        (
            geopotential_height_array,
            altitude_array,
            temperature_array,
            wind_u_array,
            wind_v_array,
        ) = self.__parse_windy_file(response, time_index, pressure_levels)

        # Determine wind speed, heading and direction
        wind_speed_array = calculate_wind_speed(wind_u_array, wind_v_array)
        wind_heading_array = calculate_wind_heading(wind_u_array, wind_v_array)
        wind_direction_array = convert_wind_heading_to_direction(wind_heading_array)

        # Combine all data into big array
        data_array = mask_and_clean_dataset(
            100 * pressure_levels,  # Convert hPa to Pa
            altitude_array,
            temperature_array,
            wind_u_array,
            wind_v_array,
            wind_heading_array,
            wind_direction_array,
            wind_speed_array,
        )
        if len(data_array) < 2:
            raise ValueError(
                f"Windy returned no '{model}' forecast for latitude "
                f"{self.latitude} and longitude {self.longitude}. Check that "
                "the launch site is inside the model's domain (ICON-EU covers "
                "only Europe)."
            )

        # Save atmospheric data
        self.__set_weather_profile_functions(data_array)

        # Save maximum expected height
        self._max_expected_height = float(data_array[:, 1].max())

        # The API returns no terrain elevation: take the height of the model's
        # surface pressure in the profile just set.
        surface_pressure = _windy_values(response, "pressure", ["surface"], time_index)[
            0
        ]
        if surface_pressure is not np.ma.masked:
            self.elevation = float(self.barometric_height(surface_pressure))

        # Compute info data
        self.atmospheric_model_init_date = get_initial_date_from_time_array(
            time_array, time_units
        )
        self.atmospheric_model_end_date = get_final_date_from_time_array(
            time_array, time_units
        )
        self.atmospheric_model_interval = get_interval_date_from_time_array(
            time_array, time_units
        )
        self.atmospheric_model_init_lat = self.latitude
        self.atmospheric_model_end_lat = self.latitude
        self.atmospheric_model_init_lon = self.longitude
        self.atmospheric_model_end_lon = self.longitude

        # Save debugging data
        self.geopotentials = geopotential_height_array
        self.wind_us = wind_u_array
        self.wind_vs = wind_v_array
        self.levels = pressure_levels
        self.temperatures = temperature_array
        self.time_array = time_array
        self.height = altitude_array

    def __parse_windy_file(self, response, time_index, pressure_levels):
        levels = [f"{level}h" for level in pressure_levels]
        geopotential_height_array = _windy_values(response, "gh", levels, time_index)
        # Convert geopotential height to geometric altitude (ASL)
        altitude_array = geopotential_height_to_geometric_height(
            geopotential_height_array, self.earth_radius
        )
        temperature_array = _windy_values(response, "temp", levels, time_index)
        wind_u_array = _windy_values(response, "wind_u", levels, time_index)
        wind_v_array = _windy_values(response, "wind_v", levels, time_index)

        return (
            geopotential_height_array,
            altitude_array,
            temperature_array,
            wind_u_array,
            wind_v_array,
        )

    def __parse_open_meteo_levels(self, hourly, time_index, member_suffix=""):
        """Extracts one vertical profile from an Open-Meteo ``hourly`` payload.

        Levels whose variables are missing (either absent from the response or
        ``None`` at the requested hour) are skipped, since Open-Meteo publishes
        the same set of level keys for every model but only fills the ones the
        model actually resolves.

        Parameters
        ----------
        hourly : dict
            The ``hourly`` section of the Open-Meteo JSON response.
        time_index : int
            Index of the hour to extract.
        member_suffix : str, optional
            Suffix identifying an ensemble member (e.g. ``"_member01"``). Empty
            for deterministic forecasts.

        Returns
        -------
        tuple of numpy.ndarray
            The pressure levels (hPa), geopotential heights (m), temperatures
            (K), wind-u and wind-v components (m/s), all sorted by ascending
            altitude.
        """
        levels = []
        geopotential_heights = []
        temperatures = []
        wind_speeds = []
        wind_directions = []

        for level in OPEN_METEO_PRESSURE_LEVELS:
            keys = {
                name: f"{name}_{level}hPa{member_suffix}"
                for name in (
                    "temperature",
                    "geopotential_height",
                    "wind_speed",
                    "wind_direction",
                )
            }
            if any(key not in hourly for key in keys.values()):
                continue
            values = {name: hourly[key][time_index] for name, key in keys.items()}
            if any(value is None for value in values.values()):
                continue

            levels.append(level)
            geopotential_heights.append(values["geopotential_height"])
            temperatures.append(values["temperature"])
            wind_speeds.append(values["wind_speed"])
            wind_directions.append(values["wind_direction"])

        if len(levels) < 2:
            raise ValueError(
                "Open-Meteo returned fewer than two usable pressure levels for "
                "this location and time, which is not enough to build an "
                "atmospheric profile. Check the requested model: not every "
                "Open-Meteo model publishes pressure-level data."
            )

        levels = np.array(levels, dtype=float)
        geopotential_heights = np.array(geopotential_heights, dtype=float)
        # Temperatures come in degrees Celsius; RocketPy works in Kelvin.
        temperatures = np.array(temperatures, dtype=float) + 273.15
        wind_u, wind_v = convert_wind_speed_direction_to_components(
            np.array(wind_speeds, dtype=float),
            np.array(wind_directions, dtype=float),
        )

        # Open-Meteo lists levels from the ground up (1000 hPa first), but sort
        # explicitly so the profile is monotonic in altitude even if a model
        # reports levels out of order.
        order = np.argsort(geopotential_heights)

        return (
            levels[order],
            geopotential_heights[order],
            temperatures[order],
            wind_u[order],
            wind_v[order],
        )

    def __store_open_meteo_functions(
        self, pressure_levels, altitude_array, temperature_array, wind_u, wind_v
    ):
        """Sets the atmospheric functions from a single Open-Meteo profile.

        Parameters
        ----------
        pressure_levels : numpy.ndarray
            The pressure levels, in hPa.
        altitude_array : numpy.ndarray
            Geometric altitudes above sea level, in m.
        temperature_array : numpy.ndarray
            Temperatures, in K.
        wind_u, wind_v : numpy.ndarray
            The East and North wind components, in m/s.
        """
        wind_speed_array = calculate_wind_speed(wind_u, wind_v)
        wind_heading_array = calculate_wind_heading(wind_u, wind_v)
        wind_direction_array = convert_wind_heading_to_direction(wind_heading_array)

        data_array = mask_and_clean_dataset(
            100 * pressure_levels,  # Convert hPa to Pa
            altitude_array,
            temperature_array,
            wind_u,
            wind_v,
            wind_heading_array,
            wind_direction_array,
            wind_speed_array,
        )

        # Save atmospheric data
        self.__set_weather_profile_functions(data_array)

        # Save maximum expected height
        self._max_expected_height = float(max(altitude_array[0], altitude_array[-1]))

    def __find_open_meteo_time_index(self, hourly):
        """Returns the index of the hour closest to the launch date."""
        # 'timeformat=unixtime' is requested, so times are seconds since epoch.
        time_array = np.array(hourly["time"], dtype=float)
        launch_time = self.datetime_date.timestamp()
        return int(np.abs(time_array - launch_time).argmin()), time_array

    def __store_open_meteo_metadata(self, response, time_array):
        """Sets the metadata attributes shared by both Open-Meteo processors."""
        time_units = "seconds since 1970-01-01 00:00:00"
        self.atmospheric_model_init_date = get_initial_date_from_time_array(
            time_array, time_units
        )
        self.atmospheric_model_end_date = get_final_date_from_time_array(
            time_array, time_units
        )
        self.atmospheric_model_interval = get_interval_date_from_time_array(
            time_array, time_units
        )
        # Open-Meteo answers for the single grid cell nearest the request.
        self.atmospheric_model_init_lat = float(response["latitude"])
        self.atmospheric_model_end_lat = float(response["latitude"])
        self.atmospheric_model_init_lon = float(response["longitude"])
        self.atmospheric_model_end_lon = float(response["longitude"])
        self.time_array = time_array

        if response.get("elevation") is not None:
            self.elevation = float(response["elevation"])

    def process_open_meteo_atmosphere(self, model="best_match"):
        """Process data from the Open-Meteo API to retrieve atmospheric forecast
        data.

        Open-Meteo serves pressure-level data as plain JSON over HTTPS, without
        an API key and without requiring netCDF/OPeNDAP libraries. When the
        launch date lies in the past, the request is routed to Open-Meteo's
        historical-forecast archive instead of the live forecast.

        Parameters
        ----------
        model : str, optional
            The Open-Meteo weather model to query. Default is ``"best_match"``,
            which lets Open-Meteo pick the highest-resolution model available
            for the location. Other useful values are ``"gfs_seamless"``,
            ``"ecmwf_ifs025"``, ``"icon_seamless"`` and
            ``"meteofrance_seamless"``. See https://open-meteo.com/en/docs for
            the full list.

        Raises
        ------
        ValueError
            If no launch date is set, or if the API returns fewer than two
            usable pressure levels.
        RuntimeError
            If the Open-Meteo API cannot be reached or returns no usable data.

        Notes
        -----
        Open-Meteo's historical data comes from its own past forecast runs and
        only covers pressure levels from around March 2021 onwards; a warning is
        issued for earlier dates, which the API answers with no data. Its ERA5
        archive endpoint is not used because it serves surface variables only,
        with no pressure-level data.
        """
        self.__validate_datetime()

        response = fetch_open_meteo_forecast(
            self.latitude, self.longitude, model=model, date=self.datetime_date
        )
        hourly = response["hourly"]
        time_index, time_array = self.__find_open_meteo_time_index(hourly)

        (
            pressure_levels,
            geopotential_height_array,
            temperature_array,
            wind_u_array,
            wind_v_array,
        ) = self.__parse_open_meteo_levels(hourly, time_index)

        altitude_array = geopotential_height_to_geometric_height(
            geopotential_height_array, self.earth_radius
        )

        self.__store_open_meteo_functions(
            pressure_levels,
            altitude_array,
            temperature_array,
            wind_u_array,
            wind_v_array,
        )

        self.__store_open_meteo_metadata(response, time_array)

        # Save debugging data
        self.geopotentials = geopotential_height_array
        self.wind_us = wind_u_array
        self.wind_vs = wind_v_array
        self.levels = pressure_levels
        self.temperatures = temperature_array
        self.height = altitude_array

    def __stack_open_meteo_members(self, hourly, time_index, member_suffixes):
        """Stacks each ensemble member's profile into regular 2D arrays.

        All members share one list of pressure levels, so only the levels that
        every member has data for are kept. Members can miss different levels,
        and each row of the stacked arrays must be the same pressure level for
        every member.

        Parameters
        ----------
        hourly : dict
            The ``hourly`` section of the Open-Meteo JSON response.
        time_index : int
            Index of the hour to extract.
        member_suffixes : list of str
            Member suffixes to stack, in the order they should be exposed.

        Returns
        -------
        tuple
            The pressure levels (hPa) plus the geometric heights, temperatures
            and wind components, each as an array of shape
            ``(members, levels)``.

        Raises
        ------
        ValueError
            If the members have fewer than two pressure levels in common.
        """
        profiles = [
            self.__parse_open_meteo_levels(hourly, time_index, suffix)
            for suffix in member_suffixes
        ]

        shared_levels = set(profiles[0][0]).intersection(
            *(member_levels for member_levels, *_ in profiles[1:])
        )
        levels = np.array([level for level in profiles[0][0] if level in shared_levels])
        if len(levels) < 2:
            raise ValueError(
                "The Open-Meteo ensemble members have fewer than two pressure "
                "levels in common for this location and time, which is not "
                "enough to build an atmospheric profile."
            )

        heights = []
        temperatures = []
        wind_us = []
        wind_vs = []

        for (
            member_levels,
            geopotential_heights,
            member_temperatures,
            member_wind_u,
            member_wind_v,
        ) in profiles:
            # Rows of this member that hold the shared levels, in the same order
            rows = [np.flatnonzero(member_levels == level)[0] for level in levels]
            heights.append(
                geopotential_height_to_geometric_height(
                    geopotential_heights[rows], self.earth_radius
                )
            )
            temperatures.append(member_temperatures[rows])
            wind_us.append(member_wind_u[rows])
            wind_vs.append(member_wind_v[rows])

        return (
            levels,
            np.array(heights),
            np.array(temperatures),
            np.array(wind_us),
            np.array(wind_vs),
        )

    def process_open_meteo_ensemble(self, model="gfs05"):
        """Process ensemble forecast data from the Open-Meteo API.

        Every ensemble member is stored so that
        :meth:`Environment.select_ensemble_member` can switch between them, in
        the same way as the netCDF-based ensemble models.

        Parameters
        ----------
        model : str, optional
            The Open-Meteo ensemble model to query. Default is ``"gfs05"``
            (31 members, counting the control run). Also available is
            ``"ecmwf_ifs025"`` (51 members). These are the only Open-Meteo
            ensemble models that publish the complete set of pressure-level
            variables RocketPy needs; the others either return nulls at every
            level or omit the winds entirely.

        Raises
        ------
        ValueError
            If ``model`` does not publish complete pressure-level data, if no
            launch date is set, or if the API returns fewer than two usable
            pressure levels.
        RuntimeError
            If the Open-Meteo API cannot be reached or returns no usable data.
        """
        self.__validate_datetime()

        response = fetch_open_meteo_ensemble(
            self.latitude, self.longitude, model=model, date=self.datetime_date
        )
        hourly = response["hourly"]
        time_index, time_array = self.__find_open_meteo_time_index(hourly)

        member_suffixes = self.__find_open_meteo_members(hourly)

        (
            levels,
            height,
            temperature,
            wind_u,
            wind_v,
        ) = self.__stack_open_meteo_members(hourly, time_index, member_suffixes)

        self.__store_open_meteo_ensemble_data(
            levels, height, temperature, wind_u, wind_v, len(member_suffixes)
        )

        # Activate default ensemble
        self.select_ensemble_member()

        self.__store_open_meteo_metadata(response, time_array)

    def __store_open_meteo_ensemble_data(
        self, levels, height, temperature, wind_u, wind_v, num_members
    ):
        """Stores every ensemble member so members can be selected later.

        Parameters
        ----------
        levels : numpy.ndarray
            The pressure levels, in hPa.
        height : numpy.ndarray
            Geometric altitudes above sea level, in m, shaped
            ``(members, levels)``.
        temperature : numpy.ndarray
            Temperatures, in K, shaped ``(members, levels)``.
        wind_u, wind_v : numpy.ndarray
            The East and North wind components, in m/s, shaped
            ``(members, levels)``.
        num_members : int
            Number of members stored, including the control run.
        """
        wind_speed = calculate_wind_speed(wind_u, wind_v)
        wind_heading = calculate_wind_heading(wind_u, wind_v)
        wind_direction = convert_wind_heading_to_direction(wind_heading)

        # Save ensemble data
        self.level_ensemble = 100 * levels  # Convert hPa to Pa
        self.height_ensemble = height
        self.temperature_ensemble = temperature
        self.wind_u_ensemble = wind_u
        self.wind_v_ensemble = wind_v
        self.wind_heading_ensemble = wind_heading
        self.wind_direction_ensemble = wind_direction
        self.wind_speed_ensemble = wind_speed
        self.num_ensemble_members = num_members

        # Save debugging data
        self.levels = self.level_ensemble
        self.geopotentials = height
        self.wind_us = wind_u
        self.wind_vs = wind_v
        self.temperatures = temperature
        self.height = height

    @staticmethod
    def __find_open_meteo_members(hourly):
        """Returns the sorted member suffixes present in an ensemble payload.

        Open-Meteo names ensemble members ``<variable>_memberNN``, alongside an
        unsuffixed control run. The control run is kept as the first member so
        that ``select_ensemble_member(0)`` selects it, matching the behaviour
        documented for the netCDF-based ensembles.
        """
        suffixes = sorted(
            {
                match.group(1)
                for key in hourly
                if (match := re.search(r"(_member\d+)$", key))
            }
        )
        if not suffixes:
            raise ValueError(
                "The Open-Meteo ensemble response did not contain any ensemble "
                "members. Please try again later or choose another model."
            )
        return [""] + suffixes

    @staticmethod
    def _validate_meteomatics_credentials_and_model(model, username, password):
        """Validates model and credentials for Meteomatics requests."""
        if model is None:
            model = "mix"
        elif not isinstance(model, str):
            # Coercing silently would hide a mistake such as passing a Dataset
            # or a file path as 'file', and would query the wrong model.
            raise ValueError(
                f"Invalid Meteomatics model {model!r}: expected the model name as "
                "a string (e.g. 'mix'), or None to use the default."
            )
        username = username or os.environ.get("METEOMATICS_USERNAME")
        password = password or os.environ.get("METEOMATICS_PASSWORD")
        if not username or not password:
            raise ValueError(
                "Meteomatics requires a username and password. Provide them via "
                "the 'username' and 'password' arguments of set_atmospheric_model, "
                "or set the METEOMATICS_USERNAME and METEOMATICS_PASSWORD "
                "environment variables."
            )
        return model, username, password

    def _store_meteomatics_functions(
        self, pressure_array, temperature_array, wind_array
    ):
        """Sets internal atmospheric functions for Meteomatics."""
        wind_asl_heights = wind_array[:, 0]
        wind_u_values = wind_array[:, 1]
        wind_v_values = wind_array[:, 2]

        wind_speed_array = calculate_wind_speed(wind_u_values, wind_v_values)
        wind_heading_array = calculate_wind_heading(wind_u_values, wind_v_values)
        wind_direction_array = convert_wind_heading_to_direction(wind_heading_array)

        # Save atmospheric data
        self.__set_pressure_function(pressure_array)
        self.__set_barometric_height_function(pressure_array[:, (1, 0)])
        self.__set_temperature_function(temperature_array)
        self.__set_wind_velocity_x_function(wind_array[:, (0, 1)])
        self.__set_wind_velocity_y_function(wind_array[:, (0, 2)])
        self.__set_wind_heading_function(
            np.column_stack((wind_asl_heights, wind_heading_array))
        )
        self.__set_wind_direction_function(
            np.column_stack((wind_asl_heights, wind_direction_array))
        )
        self.__set_wind_speed_function(
            np.column_stack((wind_asl_heights, wind_speed_array))
        )

        # Save maximum expected height
        self._max_expected_height = float(
            max(pressure_array[-1, 0], temperature_array[-1, 0], wind_asl_heights[-1])
        )

    def _store_meteomatics_metadata(
        self, pressure_array, temperature_array, wind_array
    ):
        """Sets metadata attributes and debug data for Meteomatics."""
        wind_asl_heights = wind_array[:, 0]
        self.atmospheric_model_init_date = self.datetime_date
        self.atmospheric_model_end_date = self.datetime_date
        self.atmospheric_model_interval = 0
        self.atmospheric_model_init_lat = self.latitude
        self.atmospheric_model_end_lat = self.latitude
        self.atmospheric_model_init_lon = self.longitude
        self.atmospheric_model_end_lon = self.longitude

        # Save debugging data
        self.wind_us = wind_array[:, 1]
        self.wind_vs = wind_array[:, 2]
        self.temperatures = temperature_array[:, 1]
        self.pressures = pressure_array[:, 1]
        self.height = wind_asl_heights

    def _process_meteomatics_profiles(self, profiles):
        """Converts retrieved height-AGL profiles to ASL arrays and configures
        the Environment atmospheric functions."""

        def to_profile_array(*names):
            common_heights = set.intersection(*(set(profiles[n]) for n in names))
            heights = sorted(
                h
                for h in common_heights
                if all(profiles[n][h] is not None for n in names)
            )
            return np.array(
                [
                    (h + self.elevation, *(profiles[n][h] for n in names))
                    for h in heights
                ],
                dtype=float,
            )

        pressure_array = to_profile_array("pressure")
        temperature_array = to_profile_array("temperature")
        # Wind u and v share the same altitude grid; keep only common levels.
        wind_array = to_profile_array("wind_u", "wind_v")

        # Each profile needs at least two levels: a single-point Function cannot
        # be evaluated at its own node (it raises IndexError downstream), so a
        # collapsed grid must fail here with an actionable message instead.
        if min(len(pressure_array), len(temperature_array), len(wind_array)) < 2:
            raise ValueError(
                "Meteomatics did not return enough usable atmospheric data: at "
                "least two valid altitude levels are required for pressure, "
                "temperature and wind. Check the requested model, the altitude "
                "range (min_altitude and max_altitude must be far enough apart "
                "that the sampled levels do not collapse to a single height), "
                "and your account permissions."
            )

        self._store_meteomatics_functions(pressure_array, temperature_array, wind_array)
        self._store_meteomatics_metadata(pressure_array, temperature_array, wind_array)

    def process_meteomatics_atmosphere(
        self,
        model="mix",
        username=None,
        password=None,
        min_altitude=10,
        max_altitude=12000,
        wind_resolution=20,
        temperature_pressure_resolution=10,
        query_limit=10,
    ):
        """Process data from the Meteomatics API to retrieve a vertical
        atmospheric profile at the launch site.

        The Meteomatics API is queried for temperature, pressure and both wind
        components at several altitudes above ground level, which are then
        converted to profiles above sea level using the ``Environment``
        elevation. Authentication uses a personal username and password; when
        not provided, they are read from the ``METEOMATICS_USERNAME`` and
        ``METEOMATICS_PASSWORD`` environment variables.

        Parameters
        ----------
        model : str, optional
            The Meteomatics weather model to query. Default is ``"mix"``. Your
            account may not have access to every model.
        username : str, optional
            Meteomatics account username. Defaults to the
            ``METEOMATICS_USERNAME`` environment variable.
        password : str, optional
            Meteomatics account password. Defaults to the
            ``METEOMATICS_PASSWORD`` environment variable.
        min_altitude : float, optional
            Lowest altitude above ground level (in meters) to query. Default is
            10.
        max_altitude : float, optional
            Highest altitude above ground level (in meters) to query. Default
            is 12000. The API errors if it lies outside the model's supported
            range.
        wind_resolution : int, optional
            Number of altitude levels used for the wind components. Default is
            20.
        temperature_pressure_resolution : int, optional
            Number of altitude levels used for temperature and pressure.
            Default is 10.
        query_limit : int, optional
            Maximum number of parameters requested at once. Parameters are
            grouped accordingly to respect the account's per-request limit.
            Default is 10.

        Raises
        ------
        ValueError
            If ``model`` is not a string, if credentials are missing, if no
            launch date is set, or if the API returns no usable data.
        """
        model, username, password = self._validate_meteomatics_credentials_and_model(
            model, username, password
        )
        self.__validate_datetime()

        if self.elevation == 0:
            warnings.warn(
                "The Environment elevation is 0 m (possibly unset), so Meteomatics "
                "heights above ground level are being treated as heights above sea "
                "level. Set the elevation before this call if the launch site is "
                "not at sea level.",
                UserWarning,
                stacklevel=2,
            )

        profiles = fetch_atmospheric_data_from_meteomatics(
            username=username,
            password=password,
            latitude=self.latitude,
            longitude=self.longitude,
            date=self.datetime_date,
            model=model,
            min_altitude=min_altitude,
            max_altitude=max_altitude,
            wind_resolution=wind_resolution,
            temperature_pressure_resolution=temperature_pressure_resolution,
            query_limit=query_limit,
        )

        self._process_meteomatics_profiles(profiles)

    def process_wyoming_sounding(self, file):  # pylint: disable=too-many-statements
        """Import and process the upper air sounding data from `Wyoming
        Upper Air Soundings` database given by the url in file. Sets
        pressure, temperature, wind-u, wind-v profiles and surface elevation.

        Parameters
        ----------
        file : string
            URL of an upper air sounding data output from `Wyoming
            Upper Air Soundings` database.

            Example:

            https://weather.uwyo.edu/wsgi/sounding?datetime=2019-02-05%2012:00:00&id=83779&type=TEXT:LIST

        Notes
        -----
        More can be found at: https://weather.uwyo.edu/upperair/sounding.shtml.

        Returns
        -------
        None
        """
        # Request Wyoming Sounding from file url
        response = fetch_wyoming_sounding(file)

        # Process Wyoming Sounding by finding data table and station info
        response_split_text = re.split("(<.{0,1}PRE>)", response.text)
        data_table = response_split_text[2]
        # Legacy CGI pages had extra <PRE> blocks with station information;
        # current WSGI pages have a single block with the data table only.
        station_info = response_split_text[6] if len(response_split_text) > 6 else None

        # Transform data table into np array
        data_array = []
        for line in data_table.split("\n")[5:-1]:
            # Split data table into lines and remove header and footer
            columns = re.split(" +", line)  # Split line into columns
            # 12 is the number of column entries when all entries are given
            if len(columns) == 12:
                data_array.append(columns[1:])
        data_array = np.array(data_array, dtype=float)

        # Retrieve pressure from data array
        data_array[:, 0] = 100 * data_array[:, 0]  # Converts hPa to Pa
        self.__set_pressure_function(data_array[:, (1, 0)])
        self.__set_barometric_height_function(data_array[:, (0, 1)])

        # Retrieve temperature from data array
        data_array[:, 2] = data_array[:, 2] + 273.15  # Converts C to K
        self.__set_temperature_function(data_array[:, (1, 2)])

        # Retrieve wind-u and wind-v from data array
        ## Legacy pages report wind speed as SKNT (knots); current WSGI pages
        ## report it as SPED (m/s) and need no conversion.
        if "SKNT" in data_table.split("\n")[2]:
            data_array[:, 7] = data_array[:, 7] * 1.852 / 3.6  # Knots to m/s
        ## Convert wind direction to wind heading
        data_array[:, 5] = (data_array[:, 6] + 180) % 360
        data_array[:, 3] = data_array[:, 7] * np.sin(data_array[:, 5] * np.pi / 180)
        data_array[:, 4] = data_array[:, 7] * np.cos(data_array[:, 5] * np.pi / 180)

        # Convert geopotential height to geometric height
        data_array[:, 1] = geopotential_height_to_geometric_height(
            data_array[:, 1], self.earth_radius
        )

        # Save atmospheric data
        self.__set_wind_velocity_x_function(data_array[:, (1, 3)])
        self.__set_wind_velocity_y_function(data_array[:, (1, 4)])
        self.__set_wind_heading_function(data_array[:, (1, 5)])
        self.__set_wind_direction_function(data_array[:, (1, 6)])
        self.__set_wind_speed_function(data_array[:, (1, 7)])

        # Retrieve station elevation
        if station_info is not None:
            # Legacy pages: read it from the station information block
            station_elevation_text = station_info.split("\n")[6]
            self.elevation = float(
                re.findall(r"[0-9]+\.[0-9]+|[0-9]+", station_elevation_text)[0]
            )
        else:
            # Current WSGI pages: use the surface (first) level height
            self.elevation = float(data_array[0, 1])

        # Save maximum expected height
        self._max_expected_height = data_array[-1, 1]

    def process_forecast_reanalysis(self, file, dictionary, conversion_factor):  # pylint: disable=too-many-locals,too-many-statements
        """Import and process atmospheric data from weather forecasts
        and reanalysis given as ``netCDF`` or ``OPeNDAP`` files.
        Sets pressure, temperature, wind-u and wind-v
        profiles and surface elevation obtained from a weather
        file in ``netCDF`` format or from an ``OPeNDAP`` URL, both
        given through the file parameter. The date and location of the launch
        should already have been set through the date and
        location parameters when initializing the Environment.
        The ``netCDF`` and ``OPeNDAP`` datasets must contain at least
        geopotential height or geopotential, temperature,
        wind-u and wind-v profiles as a function of pressure levels.
        If surface geopotential or geopotential height is given,
        elevation is also set. Otherwise, elevation is not changed.
        Profiles are interpolated bi-linearly using supplied
        latitude and longitude. The date used is the nearest one
        to the date supplied. Furthermore, a dictionary must be
        supplied through the dictionary parameter in order for the
        dataset to be accurately read. Lastly, the dataset must use
        a rectangular grid sorted in either ascending or descending
        order of latitude and longitude.

        Parameters
        ----------
        file : string
            String containing path to local ``netCDF`` file or URL of an
            ``OPeNDAP`` file, such as NOAA's NOMAD or UCAR TRHEDDS server.
        dictionary : dictionary
            Specifies the dictionary to be used when reading ``netCDF`` and
            ``OPeNDAP`` files, allowing for the correct retrieval of data.
            The dictionary structure should specify the short names
            used for time, latitude, longitude, pressure levels,
            temperature profile, geopotential or geopotential height
            profile, wind-u and wind-v profiles in the dataset given in
            the file parameter. An example is the following dictionary,
            generally used to read ``OPeNDAP`` files from NOAA's NOMAD
            server:

            .. code-block:: python

                dictionary = {
                    "time": "time",
                    "latitude": "lat",
                    "longitude": "lon",
                    "level": "lev",
                    "temperature": "tmpprs",
                    "surface_geopotential_height": "hgtsfc",
                    "geopotential_height": "hgtprs",
                    "geopotential": None,
                    "u_wind": "ugrdprs",
                    "v_wind": "vgrdprs",
                }
        conversion_factor : float, int
            Specifies the factor by which the pressure will be multiplied
            in order to transform it to Pascal.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If launch date/time was not set before loading date-dependent data,
            or if required geopotential/geopotential-height, temperature,
            wind-u, or wind-v variables cannot be read from the dataset.
        """
        # Check if date, lat and lon are known
        self.__validate_datetime()

        # Read weather file
        if isinstance(file, str):
            data = netCDF4.Dataset(file)
        else:
            data = file

        dictionary = self.__resolve_dictionary_for_dataset(dictionary, data)

        # Get time, latitude and longitude data from file
        time_array = data.variables[dictionary["time"]]
        lon_array = data.variables[dictionary["longitude"]]
        lat_array = data.variables[dictionary["latitude"]]

        # Some THREDDS datasets use projected x/y coordinates.
        if dictionary.get("projection") is not None:
            projection_variable = data.variables[dictionary["projection"]]
            if dictionary.get("projection") == "LambertConformal_Projection":
                x_units = getattr(lon_array, "units", "m")
                target_lon, target_lat = geodesic_to_lambert_conformal(
                    self.latitude,
                    self.longitude,
                    projection_variable,
                    x_units=x_units,
                )
            else:
                target_lon = self.longitude
                target_lat = self.latitude
        else:
            target_lon = self.longitude
            target_lat = self.latitude

        # Find time, latitude and longitude indexes
        time_index = find_time_index(self.datetime_date, time_array)
        lon, lon_index = find_longitude_index(target_lon, lon_array)
        _, lat_index = find_latitude_index(target_lat, lat_array)

        # Get pressure level data from file
        levels = get_pressure_levels_from_file(data, dictionary, conversion_factor)

        # Get geopotential data from file
        try:
            geopotentials = data.variables[dictionary["geopotential_height"]][
                time_index, :, (lat_index - 1, lat_index), (lon_index - 1, lon_index)
            ]
        except KeyError:
            try:
                geopotentials = (
                    data.variables[dictionary["geopotential"]][
                        time_index,
                        :,
                        (lat_index - 1, lat_index),
                        (lon_index - 1, lon_index),
                    ]
                    / self.standard_g
                )
            except KeyError as e:
                raise ValueError(
                    "Unable to read geopotential height"
                    " nor geopotential from file. At least"
                    " one of them is necessary. Check "
                    " file and dictionary."
                ) from e

        # Get temperature from file
        try:
            temperatures = data.variables[dictionary["temperature"]][
                time_index, :, (lat_index - 1, lat_index), (lon_index - 1, lon_index)
            ]
        except Exception as e:
            raise ValueError(
                "Unable to read temperature from file. Check file and dictionary."
            ) from e

        # Get wind data from file
        try:
            wind_us = data.variables[dictionary["u_wind"]][
                time_index, :, (lat_index - 1, lat_index), (lon_index - 1, lon_index)
            ]
        except KeyError as e:
            raise ValueError(
                "Unable to read wind-u component. Check file and dictionary."
            ) from e
        try:
            wind_vs = data.variables[dictionary["v_wind"]][
                time_index, :, (lat_index - 1, lat_index), (lon_index - 1, lon_index)
            ]
        except KeyError as e:
            raise ValueError(
                "Unable to read wind-v component. Check file and dictionary."
            ) from e

        # Prepare for bilinear interpolation
        x, y = target_lat, lon
        x1, y1 = float(lat_array[lat_index - 1]), float(lon_array[lon_index - 1])
        x2, y2 = float(lat_array[lat_index]), float(lon_array[lon_index])

        # Determine properties in lat, lon
        height = bilinear_interpolation(
            x,
            y,
            x1,
            x2,
            y1,
            y2,
            geopotentials[:, 0, 0],
            geopotentials[:, 0, 1],
            geopotentials[:, 1, 0],
            geopotentials[:, 1, 1],
        )
        temper = bilinear_interpolation(
            x,
            y,
            x1,
            x2,
            y1,
            y2,
            temperatures[:, 0, 0],
            temperatures[:, 0, 1],
            temperatures[:, 1, 0],
            temperatures[:, 1, 1],
        )
        wind_u = bilinear_interpolation(
            x,
            y,
            x1,
            x2,
            y1,
            y2,
            wind_us[:, 0, 0],
            wind_us[:, 0, 1],
            wind_us[:, 1, 0],
            wind_us[:, 1, 1],
        )
        wind_v = bilinear_interpolation(
            x,
            y,
            x1,
            x2,
            y1,
            y2,
            wind_vs[:, 0, 0],
            wind_vs[:, 0, 1],
            wind_vs[:, 1, 0],
            wind_vs[:, 1, 1],
        )

        # Some datasets expose different level counts between fields
        # (e.g., temperature on isobaric1 and geopotential on isobaric).
        min_profile_length = min(
            len(levels), len(height), len(temper), len(wind_u), len(wind_v)
        )
        levels = levels[:min_profile_length]
        height = height[:min_profile_length]
        temper = temper[:min_profile_length]
        wind_u = wind_u[:min_profile_length]
        wind_v = wind_v[:min_profile_length]

        # Determine wind speed, heading and direction
        wind_speed = calculate_wind_speed(wind_u, wind_v)
        wind_heading = calculate_wind_heading(wind_u, wind_v)
        wind_direction = convert_wind_heading_to_direction(wind_heading)

        # Convert geopotential height to geometric height
        height = geopotential_height_to_geometric_height(height, self.earth_radius)

        # Combine all data into big array
        data_array = mask_and_clean_dataset(
            levels,
            height,
            temper,
            wind_u,
            wind_v,
            wind_heading,
            wind_direction,
            wind_speed,
        )
        # Save atmospheric data
        self.__set_weather_profile_functions(data_array)

        # Save maximum expected height
        self._max_expected_height = max(height[0], height[-1])

        # Get elevation data from file
        if dictionary.get("surface_geopotential_height") is not None:
            self.elevation = get_elevation_data_from_dataset(
                dictionary, data, time_index, lat_index, lon_index, x, y, x1, x2, y1, y2
            )
        # 2. If not found, try Geopotential (m^2/s^2) and convert
        elif dictionary.get("surface_geopotential") is not None:
            temp_dict = dictionary.copy()
            temp_dict["surface_geopotential_height"] = dictionary[
                "surface_geopotential"
            ]
            surface_geopotential_value = get_elevation_data_from_dataset(
                temp_dict, data, time_index, lat_index, lon_index, x, y, x1, x2, y1, y2
            )
            self.elevation = surface_geopotential_value / self.standard_g

        # Compute info data
        self.atmospheric_model_init_date = get_initial_date_from_time_array(time_array)
        self.atmospheric_model_end_date = get_final_date_from_time_array(time_array)
        if self.atmospheric_model_init_date != self.atmospheric_model_end_date:
            self.atmospheric_model_interval = get_interval_date_from_time_array(
                time_array
            )
        else:
            self.atmospheric_model_interval = 0
        self.atmospheric_model_init_lat = float(lat_array[0])
        self.atmospheric_model_end_lat = float(lat_array[len(lat_array) - 1])
        self.atmospheric_model_init_lon = float(lon_array[0])
        self.atmospheric_model_end_lon = float(lon_array[len(lon_array) - 1])

        # Save debugging data
        self.lat_array = [x1, x2]
        self.lon_array = [y1, y2]
        self.lon_index = lon_index
        self.lat_index = lat_index
        self.geopotentials = geopotentials
        self.wind_us = wind_us
        self.wind_vs = wind_vs
        self.levels = levels
        self.temperatures = temperatures
        self.time_array = [
            float(time_array[0]),
            float(time_array[time_array.shape[0] - 1]),
        ]
        self.height = height

        # Close weather data
        data.close()

    @staticmethod
    def _prepare_ensemble_profile_source(source, variable, member):
        """Validate and normalize a user-defined atmospheric profile."""
        if isinstance(source, Function):
            if not source.is_array_source():
                raise TypeError(
                    f"Member {member} '{variable}' must be an array-backed "
                    "Function or a two-column array."
                )
            source = source.source

        try:
            profile = np.asarray(source, dtype=float)
        except (TypeError, ValueError) as exc:
            raise TypeError(
                f"Member {member} '{variable}' must be a two-column numeric array."
            ) from exc

        if profile.ndim != 2 or profile.shape[1] != 2 or len(profile) < 2:
            raise ValueError(
                f"Member {member} '{variable}' must contain at least two "
                "[height, value] rows."
            )
        if not np.all(np.isfinite(profile)):
            raise ValueError(
                f"Member {member} '{variable}' contains non-finite values."
            )

        profile = profile[np.argsort(profile[:, 0])]
        if np.any(np.diff(profile[:, 0]) <= 0):
            raise ValueError(f"Member {member} '{variable}' heights must be unique.")
        return profile

    def _prepare_ensemble_profiles(self, profiles):
        """Validate and normalize every user-defined ensemble member."""
        if isinstance(profiles, (str, bytes, Mapping)):
            raise TypeError("'profiles' must be a sequence of member mappings.")
        try:
            profiles = list(profiles)
        except TypeError as exc:
            raise TypeError(
                "'profiles' must be a sequence of member mappings."
            ) from exc
        if len(profiles) < 2:
            raise ValueError("At least two atmospheric profiles are required.")

        required_variables = ("pressure", "temperature", "wind_u", "wind_v")
        members = []
        for member_index, member in enumerate(profiles):
            if not isinstance(member, Mapping):
                raise TypeError(
                    f"Member {member_index} must be a mapping of profile names "
                    "to two-column arrays."
                )
            missing = [name for name in required_variables if name not in member]
            if missing:
                raise ValueError(
                    f"Member {member_index} is missing required profile(s): "
                    f"{', '.join(missing)}."
                )

            prepared = {
                variable: self._prepare_ensemble_profile_source(
                    member[variable], variable, member_index
                )
                for variable in required_variables
            }
            pressure = prepared["pressure"][:, 1]
            if np.any(pressure <= 0):
                raise ValueError(
                    f"Member {member_index} pressure values must be positive."
                )
            if np.any(np.diff(pressure) >= 0):
                raise ValueError(
                    f"Member {member_index} pressure must decrease strictly "
                    "with increasing height."
                )
            if np.any(prepared["temperature"][:, 1] <= 0):
                raise ValueError(
                    f"Member {member_index} temperature values must be positive."
                )
            members.append(prepared)
        return members

    @staticmethod
    def _prepare_ensemble_pressure_levels(members, pressure_levels):
        """Return a valid pressure grid shared by every ensemble member."""
        common_min_pressure = max(member["pressure"][-1, 1] for member in members)
        common_max_pressure = min(member["pressure"][0, 1] for member in members)
        if common_min_pressure >= common_max_pressure:
            raise ValueError("Ensemble members have no common pressure range.")

        if pressure_levels is None:
            common_levels = np.concatenate(
                [member["pressure"][:, 1] for member in members]
            )
            common_levels = common_levels[
                (common_levels >= common_min_pressure)
                & (common_levels <= common_max_pressure)
            ]
            pressure_levels = np.unique(common_levels)[::-1]
        else:
            try:
                pressure_levels = np.asarray(pressure_levels, dtype=float)
            except (TypeError, ValueError) as exc:
                raise TypeError("'pressure_levels' must be a numeric array.") from exc
            if pressure_levels.ndim != 1:
                raise ValueError("'pressure_levels' must be one-dimensional.")
            if not np.all(np.isfinite(pressure_levels)) or np.any(pressure_levels <= 0):
                raise ValueError(
                    "'pressure_levels' must contain only finite, positive values."
                )
            if len(np.unique(pressure_levels)) != len(pressure_levels):
                raise ValueError("'pressure_levels' must not contain duplicates.")
            pressure_levels = np.sort(pressure_levels)[::-1]

        if len(pressure_levels) < 2:
            raise ValueError(
                "At least two pressure levels inside the common range are required."
            )
        if (
            pressure_levels[-1] < common_min_pressure
            or pressure_levels[0] > common_max_pressure
        ):
            raise ValueError(
                "'pressure_levels' must stay inside the pressure range shared "
                "by every member."
            )
        return pressure_levels

    def _interpolate_ensemble_profiles(self, members, pressure_levels):
        """Interpolate ensemble members onto their common pressure grid."""
        value_variables = ("temperature", "wind_u", "wind_v")
        member_heights = []
        member_values = {name: [] for name in value_variables}
        for member_index, member in enumerate(members):
            pressure_profile = member["pressure"]
            heights = np.interp(
                pressure_levels,
                pressure_profile[::-1, 1],
                pressure_profile[::-1, 0],
            )
            member_heights.append(heights)

            for variable in value_variables:
                profile = member[variable]
                if heights[0] < profile[0, 0] or heights[-1] > profile[-1, 0]:
                    raise ValueError(
                        f"Member {member_index} '{variable}' does not cover all "
                        "heights in the common pressure range."
                    )
                member_values[variable].append(
                    np.interp(heights, profile[:, 0], profile[:, 1])
                )

        geometric_heights = np.asarray(member_heights)
        if np.any(geometric_heights <= -self.earth_radius):
            raise ValueError("Profile heights must be greater than -Earth's radius.")
        geopotential_heights = (
            self.earth_radius
            * geometric_heights
            / (self.earth_radius + geometric_heights)
        )
        return geopotential_heights, member_values

    @staticmethod
    def _prepare_ensemble_file_path(file_name, overwrite):
        """Normalize the output path and protect existing files."""
        try:
            file_path = os.fspath(file_name)
        except TypeError as exc:
            raise TypeError(
                "'file_name' must be a string or path-like object."
            ) from exc
        if not file_path.lower().endswith(".nc"):
            file_path += ".nc"
        file_path = os.path.abspath(file_path)
        if os.path.exists(file_path) and not overwrite:
            raise FileExistsError(
                f"'{file_path}' already exists. Pass overwrite=True to replace it."
            )
        return file_path

    def _create_ensemble_time_coordinate(self, dataset):
        """Create the valid-time coordinate for an ensemble dataset."""
        time = dataset.createVariable("time", "f8", ("time",))
        time.long_name = "profile valid time"
        time.standard_name = "time"
        # The profiles have no date of their own and the loader does not check
        # this one. The launch date is used when the Environment has one.
        reference = self.datetime_date or datetime(1970, 1, 1)
        time.units = f"hours since {reference.strftime('%Y-%m-%d %H:%M:%S')} UTC"
        time.calendar = "gregorian"
        time.axis = "T"
        time[:] = [0]

    @staticmethod
    def _create_ensemble_member_and_level_coordinates(
        dataset, member_count, pressure_levels
    ):
        """Create the ensemble-member and pressure-level coordinates."""
        ensemble = dataset.createVariable("ens", "i4", ("ens",))
        ensemble.long_name = "ensemble member"
        ensemble.units = "1"
        ensemble[:] = np.arange(member_count)

        level = dataset.createVariable("lev", "f8", ("lev",))
        level.long_name = "pressure level"
        level.standard_name = "air_pressure"
        level.units = "hPa"
        level.positive = "down"
        level.axis = "Z"
        level[:] = pressure_levels / 100

    @staticmethod
    def _create_ensemble_spatial_coordinates(
        dataset, latitude_bounds, longitude_bounds
    ):
        """Create latitude and longitude coordinates for an ensemble dataset."""
        latitude = dataset.createVariable("lat", "f8", ("lat",))
        latitude.long_name = "latitude"
        latitude.standard_name = "latitude"
        latitude.units = "degrees_north"
        latitude.axis = "Y"
        latitude[:] = latitude_bounds

        longitude = dataset.createVariable("lon", "f8", ("lon",))
        longitude.long_name = "longitude"
        longitude.standard_name = "longitude"
        longitude.units = "degrees_east"
        longitude.axis = "X"
        longitude[:] = longitude_bounds

    def _create_ensemble_coordinates(self, dataset, member_count, pressure_levels):
        """Create dimensions and coordinate variables for an ensemble dataset."""
        latitude_bounds = np.array(
            [max(-90, self.latitude - 0.01), min(90, self.latitude + 0.01)]
        )
        grid_longitude = 0 if self.longitude == 360 else self.longitude
        longitude_bounds = np.array(
            [
                max(-180, grid_longitude - 0.01),
                min(360, grid_longitude + 0.01),
            ]
        )

        dataset.createDimension("time", 1)
        dataset.createDimension("ens", member_count)
        dataset.createDimension("lev", len(pressure_levels))
        dataset.createDimension("lat", len(latitude_bounds))
        dataset.createDimension("lon", len(longitude_bounds))

        self._create_ensemble_time_coordinate(dataset)
        self._create_ensemble_member_and_level_coordinates(
            dataset, member_count, pressure_levels
        )
        self._create_ensemble_spatial_coordinates(
            dataset, latitude_bounds, longitude_bounds
        )

        return (
            1,
            member_count,
            len(pressure_levels),
            len(latitude_bounds),
            len(longitude_bounds),
        )

    @staticmethod
    def _create_ensemble_data_variables(
        dataset, data_shape, geopotential_heights, member_values
    ):
        """Create and populate the atmospheric variables in an ensemble dataset."""
        variables = {
            "hgtprs": (
                geopotential_heights,
                "geopotential height",
                "geopotential_height",
                "m",
            ),
            "tmpprs": (
                np.asarray(member_values["temperature"]),
                "air temperature",
                "air_temperature",
                "K",
            ),
            "ugrdprs": (
                np.asarray(member_values["wind_u"]),
                "eastward wind",
                "eastward_wind",
                "m s-1",
            ),
            "vgrdprs": (
                np.asarray(member_values["wind_v"]),
                "northward wind",
                "northward_wind",
                "m s-1",
            ),
        }
        dimensions = ("time", "ens", "lev", "lat", "lon")
        for name, (values, long_name, standard_name, units) in variables.items():
            variable = dataset.createVariable(
                name, "f8", dimensions, zlib=True, complevel=4
            )
            variable.long_name = long_name
            variable.standard_name = standard_name
            variable.units = units
            variable.coordinates = "time ens lev lat lon"
            variable[:] = np.broadcast_to(values[None, :, :, None, None], data_shape)

    def _fill_ensemble_dataset(
        self, dataset, pressure_levels, geopotential_heights, member_values
    ):
        """Write prepared ensemble data to an open GEFS-compatible dataset."""
        dataset.Conventions = "CF-1.8"
        dataset.title = "RocketPy user-defined atmospheric ensemble"
        dataset.source = _USER_DEFINED_ENSEMBLE_SOURCE
        dataset.history = f"Created {datetime.now(tz=pytz.UTC).isoformat()} by RocketPy"
        dataset.comment = (
            "Profiles are spatially constant across the 2 x 2 grid "
            "surrounding the launch coordinates."
        )
        dataset.launch_latitude = self.latitude
        dataset.launch_longitude = self.longitude

        data_shape = self._create_ensemble_coordinates(
            dataset, len(geopotential_heights), pressure_levels
        )
        self._create_ensemble_data_variables(
            dataset, data_shape, geopotential_heights, member_values
        )

    def create_ensemble(
        self,
        profiles,
        file_name=None,
        pressure_levels=None,
        overwrite=False,
    ):
        """Create and activate an ensemble from user-defined profiles.

        The profiles are not tied to a date, so the Environment does not need
        one and the ensemble stays the same when the launch date changes. By
        default nothing is written to disk. Pass ``file_name`` to also save
        the ensemble: RocketPy writes the profiles with GEFS-compatible
        variable names, and any other Environment, whatever its date, can load
        the file by passing ``type="Ensemble"`` and ``dictionary="GEFS"`` to
        :meth:`Environment.set_atmospheric_model`.

        Parameters
        ----------
        profiles : sequence of mappings
            Atmospheric profiles for each ensemble member. Every mapping must
            define ``pressure``, ``temperature``, ``wind_u`` and ``wind_v``.
            Each value must be a two-column array whose first column is
            geometric height above sea level in meters. The second column uses
            Pa for pressure, K for temperature and m/s for either wind
            component. Array-backed :class:`rocketpy.Function` objects are also
            accepted. Pressure must decrease strictly with increasing height.
            Every profile is cut to the pressure range shared by all of them;
            below that range, pressure and temperature are extrapolated
            hydrostatically while wind is held at its bottom value. Start all
            profiles at the same pressure, at or below the ground level of the
            launch site, so the values near the ground are the ones you gave.
        file_name : str or os.PathLike, optional
            Path of a NetCDF file to save the ensemble in. The ``.nc`` suffix
            is appended when omitted. Default is ``None``, which keeps the
            ensemble in memory and writes no file.
        pressure_levels : array-like, optional
            Common pressure levels in Pa. By default, the union of sampled
            pressure levels inside the range shared by every member is used.
        overwrite : bool, optional
            Whether an existing file may be replaced. Only used when
            ``file_name`` is given. Default is ``False``.

        Returns
        -------
        str or None
            Absolute path of the created NetCDF file, or None when no file was
            asked for.

        Raises
        ------
        TypeError
            If profiles or profile values have invalid types.
        ValueError
            If fewer than two members are supplied, required variables are
            missing, profiles are invalid, or the members have no usable common
            pressure range.
        FileExistsError
            If ``file_name`` exists and ``overwrite`` is ``False``.

        Notes
        -----
        The first member is activated. Use
        :meth:`Environment.select_ensemble_member` to activate another member.
        """
        members = self._prepare_ensemble_profiles(profiles)
        pressure_levels = self._prepare_ensemble_pressure_levels(
            members, pressure_levels
        )
        geopotential_heights, member_values = self._interpolate_ensemble_profiles(
            members, pressure_levels
        )
        ensemble = (pressure_levels, geopotential_heights, member_values)

        if file_name is None:
            # A dataset that only exists in memory: nothing is written to disk.
            # The name is unique so two such datasets never share one.
            dataset = netCDF4.Dataset(
                f"rocketpy_ensemble_{uuid.uuid4().hex}.nc",
                "w",
                format="NETCDF4",
                diskless=True,
                persist=False,
            )
            try:
                self._fill_ensemble_dataset(dataset, *ensemble)
                self.set_atmospheric_model(
                    type="Ensemble", file=dataset, dictionary="GEFS"
                )
            finally:
                if dataset.isopen():
                    dataset.close()
            # There is no file to load the ensemble from again
            self.atmospheric_model_file = str()
            return None

        file_path = self._prepare_ensemble_file_path(file_name, overwrite)
        with netCDF4.Dataset(file_path, "w", format="NETCDF4") as dataset:
            self._fill_ensemble_dataset(dataset, *ensemble)
        self.set_atmospheric_model(type="Ensemble", file=file_path, dictionary="GEFS")
        logger.info("Atmospheric ensemble saved at '%s'.", file_path)
        return file_path

    def process_ensemble(self, file, dictionary, conversion_factor):  # pylint: disable=too-many-locals,too-many-statements
        """Import and process atmospheric data from weather ensembles
        given as ``netCDF`` or ``OPeNDAP`` files. Sets pressure, temperature,
        wind-u and wind-v profiles and surface elevation obtained from a weather
        ensemble file in ``netCDF`` format or from an ``OPeNDAP`` URL, both
        given through the file parameter. The date and location of the launch
        should already have been set through the date and location parameters
        when initializing the Environment. The ``netCDF`` and ``OPeNDAP``
        datasets must contain at least geopotential height or geopotential,
        temperature, wind-u and wind-v profiles as a function of pressure
        levels. If surface geopotential or geopotential height is given,
        elevation is also set. Otherwise, elevation is not changed. Profiles are
        interpolated bi-linearly using supplied latitude and longitude. The date
        used is the nearest one to the date supplied. Furthermore, a dictionary
        must be supplied through the dictionary parameter in order for the
        dataset to be accurately read. Lastly, the dataset must use a
        rectangular grid sorted in either ascending or descending order of
        latitude and longitude. By default the first ensemble forecast is
        activated. To activate other ensemble forecasts see
        :meth:`Environment.select_ensemble_member()`.

        Parameters
        ----------
        file : string
            String containing path to local ``.nc`` file or URL of an
            ``OPeNDAP`` file, such as NOAA's NOMAD or UCAR TRHEDDS server.
        dictionary : dictionary
            Specifies the dictionary to be used when reading ``netCDF`` and
            ``OPeNDAP`` files, allowing for the correct retrieval of data.
            The dictionary structure should specify the short names
            used for time, latitude, longitude, pressure levels,
            temperature profile, geopotential or geopotential height
            profile, wind-u and wind-v profiles in the dataset given in
            the file parameter. An example is the following dictionary,
            generally used to read ``OPeNDAP`` files from NOAA's NOMAD
            server:

            .. code-block:: python

                dictionary = {
                    "time": "time",
                    "latitude": "lat",
                    "longitude": "lon",
                    "level": "lev",
                    "ensemble": "ens",
                    "surface_geopotential_height": "hgtsfc",
                    "geopotential_height": "hgtprs",
                    "geopotential": None,
                    "u_wind": "ugrdprs",
                    "v_wind": "vgrdprs",
                }
        conversion_factor : float, int
            Specifies the factor by which the pressure will be multiplied
            in order to transform it to Pascal.

        See also
        --------
        See the :class:`rocketpy.environment.weather_model_mapping.WeatherModelMapping`
        class for some dictionary examples.

        Raises
        ------
        ValueError
            If launch date/time was not set before loading date-dependent data,
            or if required geopotential/geopotential-height, temperature,
            wind-u, or wind-v variables cannot be read from the dataset.
        """
        # Read weather file
        if isinstance(file, str):
            data = netCDF4.Dataset(file)
        else:
            data = file

        # Profiles given by the user have no date, so the Environment does not
        # need one and the time written in their dataset is not checked.
        from_profiles = getattr(data, "source", None) == _USER_DEFINED_ENSEMBLE_SOURCE
        self._ensemble_from_profiles = from_profiles
        if not from_profiles:
            try:
                self.__validate_datetime()
            except ValueError:
                if isinstance(file, str):
                    data.close()
                raise

        dictionary = self.__resolve_dictionary_for_dataset(dictionary, data)

        # Get time, latitude and longitude data from file
        time_array = data.variables[dictionary["time"]]
        lon_array = data.variables[dictionary["longitude"]]
        lat_array = data.variables[dictionary["latitude"]]

        # Some THREDDS datasets use projected x/y coordinates. When a
        # "projection" variable is provided in the mapping dictionary, convert
        # the launch site's geodesic coordinates to the model's projected
        # coordinate system before locating the nearest grid cell.
        if dictionary.get("projection") is not None:
            projection_variable = data.variables[dictionary["projection"]]
            if dictionary.get("projection") == "LambertConformal_Projection":
                x_units = getattr(lon_array, "units", "m")
                target_lon, target_lat = geodesic_to_lambert_conformal(
                    self.latitude,
                    self.longitude,
                    projection_variable,
                    x_units=x_units,
                )
            else:
                target_lon = self.longitude
                target_lat = self.latitude
        else:
            target_lon = self.longitude
            target_lat = self.latitude

        # Find time, latitude and longitude indexes
        if from_profiles:
            time_index = 0
        else:
            time_index = find_time_index(self.datetime_date, time_array)
        lon, lon_index = find_longitude_index(target_lon, lon_array)
        _, lat_index = find_latitude_index(target_lat, lat_array)

        # Get ensemble data from file
        has_ensemble_dimension = True
        try:
            num_members = len(data.variables[dictionary["ensemble"]][:])
        except KeyError:
            has_ensemble_dimension = False
            num_members = 1

        # Get pressure level data from file
        levels = get_pressure_levels_from_file(data, dictionary, conversion_factor)

        inverse_dictionary = {v: k for k, v in dictionary.items()}
        param_dictionary = {
            "time": time_index,
            "ensemble": range(num_members),
            "level": range(len(levels)),
            "latitude": (lat_index - 1, lat_index),
            "longitude": (lon_index - 1, lon_index),
        }

        # Get dimensions
        try:
            dimensions = data.variables[dictionary["geopotential_height"]].dimensions[:]
        except KeyError:
            dimensions = data.variables[dictionary["geopotential"]].dimensions[:]

        # Get params
        params = tuple(param_dictionary[inverse_dictionary[dim]] for dim in dimensions)

        # Get geopotential data from file
        try:
            geopotentials = data.variables[dictionary["geopotential_height"]][params]
        except KeyError:
            try:
                geopotentials = (
                    data.variables[dictionary["geopotential"]][params] / self.standard_g
                )
            except KeyError as e:
                raise ValueError(
                    "Unable to read geopotential height nor geopotential from file. "
                    "At least one of them is necessary. Check file and dictionary."
                ) from e

        # Get temperature from file
        try:
            temperatures = data.variables[dictionary["temperature"]][params]
        except KeyError as e:
            raise ValueError(
                "Unable to read temperature from file. Check file and dictionary."
            ) from e

        # Get wind data from file
        try:
            wind_us = data.variables[dictionary["u_wind"]][params]
        except KeyError as e:
            raise ValueError(
                "Unable to read wind-u component. Check file and dictionary."
            ) from e
        try:
            wind_vs = data.variables[dictionary["v_wind"]][params]
        except KeyError as e:
            raise ValueError(
                "Unable to read wind-v component. Check file and dictionary."
            ) from e

        if not has_ensemble_dimension:
            geopotentials = np.expand_dims(geopotentials, axis=0)
            temperatures = np.expand_dims(temperatures, axis=0)
            wind_us = np.expand_dims(wind_us, axis=0)
            wind_vs = np.expand_dims(wind_vs, axis=0)

        # Prepare for bilinear interpolation
        x, y = target_lat, lon
        x1, y1 = float(lat_array[lat_index - 1]), float(lon_array[lon_index - 1])
        x2, y2 = float(lat_array[lat_index]), float(lon_array[lon_index])

        # Determine properties in lat, lon
        height = bilinear_interpolation(
            x,
            y,
            x1,
            x2,
            y1,
            y2,
            geopotentials[:, :, 0, 0],
            geopotentials[:, :, 0, 1],
            geopotentials[:, :, 1, 0],
            geopotentials[:, :, 1, 1],
        )
        temper = bilinear_interpolation(
            x,
            y,
            x1,
            x2,
            y1,
            y2,
            temperatures[:, :, 0, 0],
            temperatures[:, :, 0, 1],
            temperatures[:, :, 1, 0],
            temperatures[:, :, 1, 1],
        )
        wind_u = bilinear_interpolation(
            x,
            y,
            x1,
            x2,
            y1,
            y2,
            wind_us[:, :, 0, 0],
            wind_us[:, :, 0, 1],
            wind_us[:, :, 1, 0],
            wind_us[:, :, 1, 1],
        )
        wind_v = bilinear_interpolation(
            x,
            y,
            x1,
            x2,
            y1,
            y2,
            wind_vs[:, :, 0, 0],
            wind_vs[:, :, 0, 1],
            wind_vs[:, :, 1, 0],
            wind_vs[:, :, 1, 1],
        )

        min_profile_length = min(
            len(levels),
            height.shape[1],
            temper.shape[1],
            wind_u.shape[1],
            wind_v.shape[1],
        )
        levels = levels[:min_profile_length]
        height = height[:, :min_profile_length]
        temper = temper[:, :min_profile_length]
        wind_u = wind_u[:, :min_profile_length]
        wind_v = wind_v[:, :min_profile_length]

        # Determine wind speed, heading and direction
        wind_speed = calculate_wind_speed(wind_u, wind_v)
        wind_heading = calculate_wind_heading(wind_u, wind_v)
        wind_direction = convert_wind_heading_to_direction(wind_heading)

        # Convert geopotential height to geometric height
        height = geopotential_height_to_geometric_height(height, self.earth_radius)

        # Save ensemble data
        self.level_ensemble = levels
        self.height_ensemble = height
        self.temperature_ensemble = temper
        self.wind_u_ensemble = wind_u
        self.wind_v_ensemble = wind_v
        self.wind_heading_ensemble = wind_heading
        self.wind_direction_ensemble = wind_direction
        self.wind_speed_ensemble = wind_speed
        self.num_ensemble_members = num_members

        # Activate default ensemble
        self.select_ensemble_member()

        # Get elevation data from file
        if dictionary["surface_geopotential_height"] is not None:
            self.elevation = get_elevation_data_from_dataset(
                dictionary, data, time_index, lat_index, lon_index, x, y, x1, x2, y1, y2
            )

        # Compute info data
        if from_profiles:
            self.atmospheric_model_init_date = None
            self.atmospheric_model_end_date = None
            self.atmospheric_model_interval = 0
        else:
            self.atmospheric_model_init_date = get_initial_date_from_time_array(
                time_array
            )
            self.atmospheric_model_end_date = get_final_date_from_time_array(time_array)
            self.atmospheric_model_interval = get_interval_date_from_time_array(
                time_array
            )
        self.atmospheric_model_init_lat = float(lat_array[0])
        self.atmospheric_model_end_lat = float(lat_array[len(lat_array) - 1])
        self.atmospheric_model_init_lon = float(lon_array[0])
        self.atmospheric_model_end_lon = float(lon_array[len(lon_array) - 1])

        # Save debugging data
        self.lat_array = [x1, x2]
        self.lon_array = [y1, y2]
        self.lon_index = lon_index
        self.lat_index = lat_index
        self.geopotentials = geopotentials
        self.wind_us = wind_us
        self.wind_vs = wind_vs
        self.levels = levels
        self.temperatures = temperatures
        self.time_array = [
            float(time_array[0]),
            float(time_array[time_array.shape[0] - 1]),
        ]
        self.height = height

        # Close weather data
        data.close()

    def select_ensemble_member(self, member=0):
        """Activates the specified ensemble member, ensuring all atmospheric
        variables read from the Environment instance correspond to the selected
        ensemble member.

        Parameters
        ----------
        member : int, optional
            The ensemble member to activate. Index starts from 0. Default is 0.

        Raises
        ------
        ValueError
            If the specified ensemble member index is out of range.

        Notes
        -----
        The first ensemble member (index 0) is activated by default when loading
        an ensemble model. This member typically represents a control member
        that is generated without perturbations. Other ensemble members are
        generated by perturbing the control member.
        """
        # Verify ensemble member
        if member >= self.num_ensemble_members:
            raise ValueError(
                f"Please choose member from 0 to {self.num_ensemble_members - 1}"
            )

        # Read ensemble member
        levels = self.level_ensemble[:]
        height = self.height_ensemble[member, :]
        temperature = self.temperature_ensemble[member, :]
        wind_u = self.wind_u_ensemble[member, :]
        wind_v = self.wind_v_ensemble[member, :]
        wind_heading = self.wind_heading_ensemble[member, :]
        wind_direction = self.wind_direction_ensemble[member, :]
        wind_speed = self.wind_speed_ensemble[member, :]

        # Combine all data into big array
        data_array = mask_and_clean_dataset(
            levels,
            height,
            temperature,
            wind_u,
            wind_v,
            wind_heading,
            wind_direction,
            wind_speed,
        )

        # Save atmospheric data
        self.__set_weather_profile_functions(data_array)

        # Save other attributes
        self._max_expected_height = max(height[0], height[-1])
        self.ensemble_member = member

        # Update air density, speed of sound and dynamic viscosity
        self.calculate_density_profile()
        self.calculate_speed_of_sound_profile()
        self.calculate_dynamic_viscosity()

    @funcify_method("Height Above Sea Level (m)", "Pressure (Pa)", "spline", "constant")
    def pressure_ISA(self):
        """Pressure, in Pa, as a function of height above sea level as defined
        by the `International Standard Atmosphere ISO 2533`."""
        # Retrieve lists
        pressure = self.__standard_atmosphere_layers["pressure"]
        geopotential_height = self.__standard_atmosphere_layers["geopotential_height"]
        temperature = self.__standard_atmosphere_layers["temperature"]
        beta = self.__standard_atmosphere_layers["beta"]

        # Get constants
        earth_radius = self.earth_radius
        g = self.standard_g
        R = self.air_gas_constant

        # Create function to compute pressure at a given geometric height
        def pressure_function(h):
            """Computes the pressure at a given geometric height h using the
            International Standard Atmosphere model."""
            # Convert geometric to geopotential height
            H = earth_radius * h / (earth_radius + h)

            # Check if height is within bounds, return extrapolated value if not
            if H < -2000:
                return pressure[0]
            elif H > 80000:
                return pressure[-1]

            # Find layer that contains height h
            layer = bisect.bisect(geopotential_height, H) - 1

            # Retrieve layer base geopotential height, temp, beta and pressure
            base_geopotential_height = geopotential_height[layer]
            base_temperature = temperature[layer]
            base_pressure = pressure[layer]
            B = beta[layer]

            # Compute pressure
            if B != 0:
                P = base_pressure * (
                    1 + (B / base_temperature) * (H - base_geopotential_height)
                ) ** (-g / (B * R))
            else:
                T = base_temperature + B * (H - base_geopotential_height)
                P = base_pressure * np.exp(
                    -(H - base_geopotential_height) * (g / (R * T))
                )
            return P

        # Discretize across the full ISA range (geopotential layers -> geometric
        # height), keeping 0 m as a knot and now covering below sea level too.
        gph_to_geo = geopotential_height_to_geometric_height
        min_h = gph_to_geo(geopotential_height[0], earth_radius)
        altitudes = np.append(
            np.linspace(min_h, 0, 10, endpoint=False),
            np.linspace(0, gph_to_geo(geopotential_height[-1], earth_radius), 90),
        )
        pressures = [pressure_function(h) for h in altitudes]

        return np.column_stack([altitudes, pressures])

    @funcify_method("Pressure (Pa)", "Height Above Sea Level (m)")
    def barometric_height_ISA(self):
        """Returns the inverse function of the ``pressure_ISA`` function."""
        return self.pressure_ISA.inverse_function()

    @funcify_method("Height Above Sea Level (m)", "Temperature (K)", "linear")
    def temperature_ISA(self):
        """Air temperature, in K, as a function of altitude as defined by the
        `International Standard Atmosphere ISO 2533`."""
        temperature = self.__standard_atmosphere_layers["temperature"]
        geopotential_height = self.__standard_atmosphere_layers["geopotential_height"]
        altitude_asl = [
            geopotential_height_to_geometric_height(h, self.earth_radius)
            for h in geopotential_height
        ]
        return np.column_stack([altitude_asl, temperature])

    def calculate_density_profile(self):
        r"""Compute the density of the atmosphere as a function of
        height. This function is automatically called whenever a new atmospheric
        model is set.

        Notes
        -----
        1. The density is calculated as:
            .. math:: \rho = \frac{P}{RT}

        Examples
        --------
        Creating an Environment object and calculating the density
        at Sea Level:

        >>> env = Environment()
        >>> env.calculate_density_profile()
        >>> float(env.density(0))
        1.225000018124288

        Creating an Environment object and calculating the density
        at 1000m above Sea Level:

        >>> env = Environment()
        >>> env.calculate_density_profile()
        >>> float(env.density(1000))
        1.1116196671683787
        """
        # Retrieve pressure P, gas constant R and temperature T
        P = self.pressure
        R = self.air_gas_constant
        T = self.temperature

        # Compute density using P/RT
        D = P / (R * T)

        # Set new output for the calculated density
        D.set_outputs("Air Density (kg/m³)")

        # Save calculated density
        self.density = D

    def calculate_speed_of_sound_profile(self):
        r"""Compute the speed of sound in the atmosphere as a function
        of height. This function is automatically called whenever a new
        atmospheric model is set.

        Notes
        -----
        1. The speed of sound is calculated as:
            .. math:: a = \sqrt{\gamma \cdot R \cdot T}
        """
        # Retrieve gas constant R and temperature T
        R = self.air_gas_constant
        T = self.temperature
        G = 1.4

        # Compute speed of sound using sqrt(gamma*R*T)
        a = (G * R * T) ** 0.5

        # Set new output for the calculated speed of sound
        a.set_outputs("Speed of Sound (m/s)")

        # Save calculated speed of sound
        self.speed_of_sound = a

    def calculate_dynamic_viscosity(self):
        r"""Compute the dynamic viscosity of the atmosphere as a function of
        height by using the formula given in ISO 2533. This function is
        automatically called whenever a new atmospheric model is set.

        Notes
        -----
        1. The dynamic viscosity is calculated as:
            .. math::
                \mu = \frac{B \cdot T^{1.5}}{(T + S)}

            where `B` and `S` are constants, and `T` is the temperature.
        2. This equation is invalid for very high or very low temperatures.
        3. Also invalid under conditions occurring at altitudes above 90 km.
        """
        # Retrieve temperature T and set constants
        T = self.temperature
        B = 1.458e-6  # Kg/m/s/K^0.5
        S = 110.4  # K

        # Compute dynamic viscosity using u = B*T^(1.4)/(T+S) (See ISO2533)
        u = (B * T ** (1.5)) / (T + S)

        # Set new output for the calculated density
        u.set_outputs("Dynamic Viscosity (Pa s)")

        # Save calculated density
        self.dynamic_viscosity = u

    def add_wind_gust(self, wind_gust_x, wind_gust_y):
        """Adds a function to the current stored wind profile, in order to
        simulate a wind gust.

        Parameters
        ----------
        wind_gust_x : float, callable
            Callable, function of altitude, which will be added to the
            x velocity of the current stored wind profile. If float is given,
            it will be considered as a constant function in altitude.
        wind_gust_y : float, callable
            Callable, function of altitude, which will be added to the
            y velocity of the current stored wind profile. If float is given,
            it will be considered as a constant function in altitude.
        """
        # Recalculate wind_velocity_x and wind_velocity_y
        self.__set_wind_velocity_x_function(self.wind_velocity_x + wind_gust_x)
        self.__set_wind_velocity_y_function(self.wind_velocity_y + wind_gust_y)

        # Reset wind heading and velocity magnitude
        self.wind_heading = Function(
            lambda h: (
                (180 / np.pi)
                * np.arctan2(
                    self.wind_velocity_x.get_value_opt(h),
                    self.wind_velocity_y.get_value_opt(h),
                )
                % 360
            ),
            "Height (m)",
            "Wind Heading (degrees)",
            extrapolation="constant",
        )
        self.wind_speed = Function(
            lambda h: (
                (
                    self.wind_velocity_x.get_value_opt(h) ** 2
                    + self.wind_velocity_y.get_value_opt(h) ** 2
                )
                ** 0.5
            ),
            "Height (m)",
            "Wind Speed (m/s)",
            extrapolation="constant",
        )

    def info(self):
        """Prints important data and graphs available about the Environment."""
        self.prints.all()
        self.plots.info()

    def all_info(self):
        """Prints out all data and graphs available about the Environment."""
        self.prints.all()
        self.plots.all()

    # TODO: Create a better .json format and allow loading a class from it.
    def export_environment(self, filename="environment"):
        """Export important attributes of Environment class to a ``.json`` file,
        saving the information needed to recreate the same environment using
        the ``custom_atmosphere`` model.

        Parameters
        ----------
        filename : string
            The name of the file to be saved, without the extension.
        """
        pressure = self.pressure.source
        temperature = self.temperature.source
        wind_x = self.wind_velocity_x.source
        wind_y = self.wind_velocity_y.source

        export_env_dictionary = {
            "gravity": self.gravity(self.elevation),
            "date": [
                self.datetime_date.year,
                self.datetime_date.month,
                self.datetime_date.day,
                self.datetime_date.hour,
            ],
            "latitude": self.latitude,
            "longitude": self.longitude,
            "elevation": self.elevation,
            "datum": self.datum,
            "timezone": self.timezone,
            "max_expected_height": float(self.max_expected_height),
            "atmospheric_model_type": self.atmospheric_model_type,
            "atmospheric_model_file": self.atmospheric_model_file,
            "atmospheric_model_dict": self.atmospheric_model_dict,
            "atmospheric_model_pressure_profile": pressure,
            "atmospheric_model_temperature_profile": temperature,
            "atmospheric_model_wind_velocity_x_profile": wind_x,
            "atmospheric_model_wind_velocity_y_profile": wind_y,
        }

        with open(filename + ".json", "w") as f:
            json.dump(export_env_dictionary, f, sort_keys=False, indent=4, default=str)
        logger.info(
            "Your Environment file was saved at '%s.json'. "
            "You can use it in the future by using the custom_atmosphere atmospheric model.",
            filename,
        )

    def set_earth_geometry(self, datum):
        """Sets the Earth geometry for the ``Environment`` class based on the
        provided datum.

        Parameters
        ----------
        datum : str
            The datum to be used for the Earth geometry. The following options
            are supported: 'SIRGAS2000', 'SAD69', 'NAD83', 'WGS84'.

        Returns
        -------
        earth_geometry : namedtuple
            The namedtuple containing the Earth geometry.
        """
        geodesy = namedtuple("earth_geometry", "semi_major_axis flattening")
        ellipsoid = {
            "SIRGAS2000": geodesy(6378137.0, 1 / 298.257223563),
            "SAD69": geodesy(6378160.0, 1 / 298.25),
            "NAD83": geodesy(6378137.0, 1 / 298.257024899),
            "WGS84": geodesy(6378137.0, 1 / 298.257223563),
        }
        try:
            return ellipsoid[datum]
        except KeyError as e:  # pragma: no cover
            available_datums = ", ".join(ellipsoid.keys())
            raise AttributeError(
                f"The reference system '{datum}' is not recognized. Please use one of "
                f"the following recognized datum: {available_datums}"
            ) from e

    # Auxiliary functions

    @staticmethod
    def calculate_earth_radius(
        lat, semi_major_axis=6378137.0, flattening=1 / 298.257223563
    ):
        """Function to calculate the Earth's radius at a specific latitude
        based on ellipsoidal reference model. The Earth radius here is
        assumed as the distance between the ellipsoid's center of gravity and a
        point on ellipsoid surface at the desired latitude.

        Parameters
        ----------
        lat : float
            latitude at which the Earth radius will be calculated
        semi_major_axis : float
            The semi-major axis of the ellipsoid used to represent the Earth,
            must be given in meters (default is 6,378,137.0 m, which corresponds
            to the WGS84 ellipsoid)
        flattening : float
            The flattening of the ellipsoid used to represent the Earth, usually
            between 1/250 and 1/150 (default is 1/298.257223563, which
            corresponds to the WGS84 ellipsoid)

        Returns
        -------
        radius : float
            Earth radius at the desired latitude, in meters

        Notes
        -----
        The ellipsoid is an approximation for the Earth model and
        will result in an estimate of the perfect distance between
        Earth's relief and its center of gravity.
        """
        semi_minor_axis = semi_major_axis * (1 - flattening)

        # Numpy trigonometric functions work with radians, so convert to radians
        lat = lat * np.pi / 180

        # Calculate the Earth Radius in meters
        e_radius = np.sqrt(
            (
                (np.cos(lat) * (semi_major_axis**2)) ** 2
                + (np.sin(lat) * (semi_minor_axis**2)) ** 2
            )
            / (
                (np.cos(lat) * semi_major_axis) ** 2
                + (np.sin(lat) * semi_minor_axis) ** 2
            )
        )

        return e_radius

    @staticmethod
    def decimal_degrees_to_arc_seconds(angle):
        """Function to convert an angle in decimal degrees to degrees, arc
        minutes and arc seconds.

        Parameters
        ----------
        angle : float
            The angle that you need convert. Must be given in decimal degrees.

        Returns
        -------
        degrees : int
            The degrees.
        arc_minutes : int
            The arc minutes. 1 arc-minute = (1/60)*degree
        arc_seconds : float
            The arc Seconds. 1 arc-second = (1/3600)*degree

        Examples
        --------
        Convert 45.5 degrees to degrees, arc minutes and arc seconds:

        >>> from rocketpy import Environment
        >>> Environment.decimal_degrees_to_arc_seconds(45.5)
        (45, 30, 0.0)
        """
        sign = -1 if angle < 0 else 1
        degrees = int(abs(angle)) * sign
        remainder = abs(angle) - abs(degrees)
        arc_minutes = int(remainder * 60)
        arc_seconds = (remainder * 60 - arc_minutes) * 60
        return degrees, arc_minutes, arc_seconds

    def to_dict(self, **kwargs):
        wind_velocity_x = self.wind_velocity_x
        wind_velocity_y = self.wind_velocity_y
        wind_heading = self.wind_heading
        wind_direction = self.wind_direction
        wind_speed = self.wind_speed
        density = self.density
        if kwargs.get("discretize", False):
            wind_velocity_x = wind_velocity_x.set_discrete(0, self.max_expected_height)
            wind_velocity_y = wind_velocity_y.set_discrete(0, self.max_expected_height)
            wind_heading = wind_heading.set_discrete(0, self.max_expected_height)
            wind_direction = wind_direction.set_discrete(0, self.max_expected_height)
            wind_speed = wind_speed.set_discrete(0, self.max_expected_height)
            density = density.set_discrete(0, self.max_expected_height)

        env_dict = {
            "gravity": self.gravity,
            "date": self.date,
            "latitude": self.latitude,
            "longitude": self.longitude,
            "elevation": self.elevation,
            "datum": self.datum,
            "timezone": self.timezone,
            "max_expected_height": self.max_expected_height,
            "atmospheric_model_type": self.atmospheric_model_type,
            "atmospheric_model_init_date": getattr(
                self, "atmospheric_model_init_date", None
            ),
            "atmospheric_model_end_date": getattr(
                self, "atmospheric_model_end_date", None
            ),
            "atmospheric_model_interval": getattr(
                self, "atmospheric_model_interval", None
            ),
            "atmospheric_model_init_lat": getattr(
                self, "atmospheric_model_init_lat", None
            ),
            "atmospheric_model_end_lat": getattr(
                self, "atmospheric_model_end_lat", None
            ),
            "atmospheric_model_init_lon": getattr(
                self, "atmospheric_model_init_lon", None
            ),
            "atmospheric_model_end_lon": getattr(
                self, "atmospheric_model_end_lon", None
            ),
            "pressure": self.pressure,
            "temperature": self.temperature,
            "wind_velocity_x": wind_velocity_x,
            "wind_velocity_y": wind_velocity_y,
            "wind_heading": wind_heading,
            "wind_direction": wind_direction,
            "wind_speed": wind_speed,
            "level_ensemble": getattr(self, "level_ensemble", None),
            "height_ensemble": getattr(self, "height_ensemble", None),
            "temperature_ensemble": getattr(self, "temperature_ensemble", None),
            "wind_u_ensemble": getattr(self, "wind_u_ensemble", None),
            "wind_v_ensemble": getattr(self, "wind_v_ensemble", None),
            "wind_heading_ensemble": getattr(self, "wind_heading_ensemble", None),
            "wind_direction_ensemble": getattr(self, "wind_direction_ensemble", None),
            "wind_speed_ensemble": getattr(self, "wind_speed_ensemble", None),
            "num_ensemble_members": getattr(self, "num_ensemble_members", None),
            "ensemble_member": getattr(self, "ensemble_member", None),
            "ensemble_from_profiles": getattr(self, "_ensemble_from_profiles", False),
        }

        if kwargs.get("include_outputs", False):
            env_dict["density"] = density
            env_dict["barometric_height"] = self.barometric_height
            env_dict["speed_of_sound"] = self.speed_of_sound
            env_dict["dynamic_viscosity"] = self.dynamic_viscosity

        return env_dict

    @classmethod
    def from_dict(cls, data):  # pylint: disable=too-many-statements
        env = cls(
            gravity=data["gravity"],
            date=data["date"],
            latitude=data["latitude"],
            longitude=data["longitude"],
            elevation=data["elevation"],
            datum=data["datum"],
            timezone=data["timezone"],
            max_expected_height=data["max_expected_height"],
        )
        atmospheric_model = data["atmospheric_model_type"]
        env.atmospheric_model_type = atmospheric_model
        # set_atmospheric_model stores the type as the user spelled it (e.g.
        # "Meteomatics"), so the dispatch below must be case-insensitive.
        model_type = atmospheric_model.lower()

        match model_type:
            case "standard_atmosphere":
                env.set_atmospheric_model("standard_atmosphere")
            case "custom_atmosphere":
                env.set_atmospheric_model(
                    type="custom_atmosphere",
                    pressure=data["pressure"],
                    temperature=data["temperature"],
                    wind_u=data["wind_velocity_x"],
                    wind_v=data["wind_velocity_y"],
                )
            case _:
                env.__set_pressure_function(data["pressure"])
                env.__set_temperature_function(data["temperature"])
                env.__set_wind_velocity_x_function(data["wind_velocity_x"])
                env.__set_wind_velocity_y_function(data["wind_velocity_y"])
                env.__set_wind_heading_function(data["wind_heading"])
                env.__set_wind_direction_function(data["wind_direction"])
                env.__set_wind_speed_function(data["wind_speed"])
                env.elevation = data["elevation"]
                env.max_expected_height = data["max_expected_height"]

        if model_type in (
            "windy",
            "meteomatics",
            "open_meteo",
            "open_meteo_ensemble",
            "forecast",
            "reanalysis",
            "ensemble",
        ):
            env.atmospheric_model_init_date = data["atmospheric_model_init_date"]
            env.atmospheric_model_end_date = data["atmospheric_model_end_date"]
            env.atmospheric_model_interval = data["atmospheric_model_interval"]
            env.atmospheric_model_init_lat = data["atmospheric_model_init_lat"]
            env.atmospheric_model_end_lat = data["atmospheric_model_end_lat"]
            env.atmospheric_model_init_lon = data["atmospheric_model_init_lon"]
            env.atmospheric_model_end_lon = data["atmospheric_model_end_lon"]

        if model_type in ("ensemble", "open_meteo_ensemble"):
            env.level_ensemble = data["level_ensemble"]
            env.height_ensemble = data["height_ensemble"]
            env.temperature_ensemble = data["temperature_ensemble"]
            env.wind_u_ensemble = data["wind_u_ensemble"]
            env.wind_v_ensemble = data["wind_v_ensemble"]
            env.wind_heading_ensemble = data["wind_heading_ensemble"]
            env.wind_direction_ensemble = data["wind_direction_ensemble"]
            env.wind_speed_ensemble = data["wind_speed_ensemble"]
            env.num_ensemble_members = data["num_ensemble_members"]
            env.ensemble_member = data.get("ensemble_member", 0) or 0
            env._ensemble_from_profiles = data.get("ensemble_from_profiles", False)

        env.__reset_barometric_height_function()
        env.calculate_density_profile()
        env.calculate_speed_of_sound_profile()
        env.calculate_dynamic_viscosity()

        return env


if __name__ == "__main__":  # pragma: no cover
    import doctest

    results = doctest.testmod()
    if results.failed < 1:
        logger.debug("All the %d tests passed!", results.attempted)
    else:
        logger.error("%d out of %d tests failed.", results.failed, results.attempted)
