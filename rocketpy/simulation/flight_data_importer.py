"""Starts with a .csv, .txt or Excel file containing the rocket's collected flight data
and build a rocketpy.Flight object from it.
"""

import logging
from os import PathLike, fspath, listdir
from os.path import isfile, join, splitext

import numpy as np

from rocketpy.mathutils import Function
from rocketpy.tools import import_optional_dependency
from rocketpy.units import convert_to_base_unit

logger = logging.getLogger(__name__)

FLIGHT_LABEL_MAP = {
    # "name of Flight Attribute": "Label to be displayed"
    "acceleration": "Acceleration (m/s^2)",
    "alpha1": "Angular acceleration x (rad/s^2)",
    "alpha2": "Angular acceleration y (rad/s^2)",
    "alpha3": "Angular acceleration z (rad/s^2)",
    "altitude": "Altitude AGL (m)",
    "ax": "Acceleration x (m/s^2)",
    "ay": "Acceleration y (m/s^2)",
    "az": "Acceleration z (m/s^2)",
    "bearing": "Bearing (deg)",
    "density": "Density (kg/m^3)",
    "drift": "Drift (deg)",
    "e0": "Quaternion e0",
    "e1": "Quaternion e1",
    "e2": "Quaternion e2",
    "e3": "Quaternion e3",
    "latitude": "Latitude (deg)",
    "longitude": "Longitude (deg)",
    "mach_number": "Mach number",
    "speed": "Speed (m/s)",
    "stability_margin": "Stability margin",
    "static_margin": "Static margin",
    "vz": "Velocity z (m/s)",
    "vx": "Velocity x (m/s)",
    "vy": "Velocity y (m/s)",
    "w1": "Angular velocity x (rad/s)",
    "w2": "Angular velocity y (rad/s)",
    "w3": "Angular velocity z (rad/s)",
    "x": "Position x (m)",
    "y": "Position y (m)",
    "z": "Position z (m)",
}

# Used to reject units of another quantity that are easily given by mistake,
# such as "m" (meter) for a time or "g" (gram) for an acceleration.
TIME_UNITS = ("s", "min", "h", "d")
MASS_AND_ANGLE_UNITS = ("mg", "g", "kg", "lb", "rad", "deg", "grad")
ACCELERATION_ATTRIBUTES = ("acceleration", "ax", "ay", "az")

# The package that pandas uses to read each type of Excel file
EXCEL_ENGINES = {".xlsx": "openpyxl", ".xls": "xlrd", ".xlsb": "pyxlsb"}
SUPPORTED_EXTENSIONS = (".csv", ".txt", *EXCEL_ENGINES)


class FlightDataImporter:
    """A class used to import flight data from a .csv, .txt or Excel file and
    build an equivalent Flight object.
    """

    def __init__(
        self,
        paths,
        name="Flight Data",
        columns_map=None,
        units=None,
        interpolation="linear",
        extrapolation="zero",
        delimiter=",",
        encoding="utf-8",
    ):
        """Initializes the FlightDataImporter class.

        Parameters
        ----------
        paths : str, os.PathLike, list
            The path to a folder or file, or a list of paths to the files or
            folders containing the flight data. Only .csv, .txt and Excel files
            (.xlsx, .xls and .xlsb) are supported, any other file in a folder is
            ignored. Excel files need the optional dependencies installed by
            ``pip install rocketpy[excel]``. Without them, the Excel files of a
            folder are ignored with a warning. Only the first sheet is read,
            with the column names in the first row.
        name : str, optional
            The name of the FlightDataImporter object.
        columns_map : dict, optional
            A dictionary mapping column names to desired column names.
            Defaults to None, which will keep the original column names. The
            dictionary keys must be the original column names and the values
            must be the desired column names.
        units : dict, optional
            A dictionary mapping column names to the units of their data.
            Defaults to None, which will consider that all the data is in SI.
            The dictionary keys must be the original column names and the
            values must be the units of the data in the column. There is no need
            to specify the units for a column that is already in SI.
            The supported units are the ones in
            ``rocketpy.units.UNITS_CONVERSION_DICT``, plus "K", "degC" and
            "degF" for temperatures, which are converted to K. The time column
            is converted to seconds. Note that "g" is gram: accelerations in
            multiples of standard gravity must use "gs".
        interpolation : str, optional
            The interpolation method to use for missing data.
            Defaults to "linear", see rocketpy.mathutils.Function for more
            information.
        extrapolation : str, optional
            The extrapolation method to use for data outside the range.
            Defaults to "zero", see rocketpy.mathutils.Function for more
            information.
        delimiter : str, optional
            The delimiter used in the data file. Defaults to ",". Not used for
            Excel files.
        encoding : str, optional
            The encoding of the data file. Defaults to "utf-8". Not used for
            Excel files.

        Raises
        ------
        ValueError
            If a unit is not supported, if it is not a time unit for the time
            column, or if it is a mass or angle unit for the ``acceleration``,
            ``ax``, ``ay`` and ``az`` columns.

        Notes
        -----
        Try to avoid using forbidden characters in the column names, such as
        parenthesis, brackets, etc. These characters may cause errors when
        accessing the attributes of the Flight object.

        The spaces in the column names are replaced by underscores, so the
        column "Time (s)" must be called "Time_(s)" in ``columns_map`` and
        ``units``.
        """
        self.name = name
        self.paths = paths

        # Initialize debuggers
        self._columns_map = {}
        self._units = {}
        self._columns = {}
        self._time_cols = {}
        self._original_columns = {}
        self._data = {}
        self._delimiters = {}
        self._encodings = {}
        self._files = None

        # So now we are going to loop through the files and read them
        self.read_data(
            paths,
            columns_map,
            units,
            interpolation,
            extrapolation,
            delimiter,
            encoding,
        )

    def __repr__(self):
        """Representation method for the FlightDataImporter class.

        Returns
        -------
        str
            A string representation of the FlightDataImporter class.
        """
        return f"FlightDataImporter(name='{self.name}', paths='{self.paths}')"

    def __reveal_files(self, path):
        """Get a list of all the supported files in the given path, or simply
        return the path of the file if it is a file.

        Parameters
        ----------
        path : str, os.PathLike
            The path to the folder or file.

        Returns
        -------
        list
            A list of all the supported files in the given path.
        """
        path = fspath(path)
        if path.lower().endswith(SUPPORTED_EXTENSIONS):
            return [path]

        files = [
            join(path, f)
            for f in listdir(path)
            if f.lower().endswith(SUPPORTED_EXTENSIONS)
            # Files created by macOS ("._") and by Excel for open workbooks ("~$")
            and not f.startswith(("._", "~$"))
            and isfile(join(path, f))
        ]
        if not files:
            logger.warning(
                "No flight data files (%s) were found in '%s'.",
                ", ".join(SUPPORTED_EXTENSIONS),
                path,
            )
        return [f for f in files if self.__can_read(f)]

    @staticmethod
    def __import_pandas_for_excel(filepath):
        """Imports pandas and the package it needs to read an Excel file.

        Parameters
        ----------
        filepath : str
            The path to the Excel file.

        Returns
        -------
        tuple
            The pandas module and the name of the engine that reads the file.

        Raises
        ------
        ImportError
            If pandas or the engine is not installed.
        """
        engine = EXCEL_ENGINES[splitext(filepath)[1].lower()]
        try:
            pandas = import_optional_dependency("pandas")
            import_optional_dependency(engine)
        except ImportError as e:
            raise ImportError(
                f"pandas and {engine} are needed to read '{filepath}'. "
                "Use 'pip install rocketpy[excel]' to install them."
            ) from e
        return pandas, engine

    def __can_read(self, filepath):
        """Checks if a file of a folder can be read. A warning is logged for an
        Excel file if the optional dependencies are not installed."""
        if filepath.lower().endswith(tuple(EXCEL_ENGINES)):
            try:
                self.__import_pandas_for_excel(filepath)
            except ImportError as e:
                logger.warning("File ignored: %s", e)
                return False
        return True

    @staticmethod
    def __read_text_file(filepath, delimiter, encoding):
        """Reads the column names and the data of a .csv or .txt file.

        Parameters
        ----------
        filepath : str
            The path to the file.
        delimiter : str
            The delimiter used in the file.
        encoding : str
            The encoding of the file.

        Returns
        -------
        tuple
            The column names, as a tuple of str, and the data, as a 2D
            numpy.ndarray with one column for each name.
        """
        raw_data = np.genfromtxt(
            filepath,
            delimiter=delimiter,
            encoding=encoding,
            dtype=np.float64,
            names=True,
            deletechars="",
        )
        names = raw_data.dtype.names
        return names, raw_data.view((np.float64, len(names)))

    def __read_excel_file(self, filepath):
        """Reads the column names and the data of the first sheet of an Excel
        file. As in a text file, blank rows are skipped, cells that are not
        numbers are nan, and spaces in the names are replaced by underscores.

        Parameters
        ----------
        filepath : str
            The path to the file.

        Returns
        -------
        tuple
            The column names, as a tuple of str, and the data, as a 2D
            numpy.ndarray with one column for each name.
        """
        pandas, engine = self.__import_pandas_for_excel(filepath)

        # Without dtype=object, dates would be converted to large numbers below.
        # The dates of an .xlsb file are always numbers, a limitation of pyxlsb.
        sheet = pandas.read_excel(filepath, engine=engine, dtype=object)
        sheet = sheet.dropna(how="all")
        data = sheet.apply(pandas.to_numeric, errors="coerce")

        names = tuple(str(name).strip().replace(" ", "_") for name in sheet.columns)
        return names, data.to_numpy(dtype=np.float64)

    def __handle_dataset(self, filepath, delimiter, encoding):
        """Reads the data from the specified file and stores it in the
        appropriate attributes.

        Parameters
        ----------
        filepath : str
            The path to the file we are reading from. This should be a .csv,
            .txt or Excel file.
        delimiter : str
            The delimiter used in the data file.
        encoding : str
            The encoding of the data file.
        """
        if filepath.lower().endswith(tuple(EXCEL_ENGINES)):
            names, data = self.__read_excel_file(filepath)
        else:
            names, data = self.__read_text_file(filepath, delimiter, encoding)

        # Store the original columns and the data
        self._original_columns[filepath] = names
        self._data[filepath] = data

        # Create the columns map if necessary
        if self._columns_map[filepath] is None:
            self._columns_map[filepath] = {
                col: col for col in self._original_columns[filepath]
            }

        # Map original columns to their new names (if mapped), otherwise keep as is
        self._columns[filepath] = [
            self._columns_map[filepath].get(col, col)
            for col in self._original_columns[filepath]
        ]

    def __define_time_column(self, filepath):
        """Defines the time column of the data frame. The time column must be
        named 'time'. Alternatively, you can specify the time column using the
        'columns_map' argument.

        Parameters
        ----------
        filepath : str
            The path to the file we are reading from.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If the time column is not found in the header of the file.
        """
        if self._columns_map[filepath]:
            for col, atr in self._columns_map[filepath].items():
                if atr.lower() == "time":
                    self._time_cols[filepath] = col
                    return None
        if "time" in self._columns[filepath]:
            self._time_cols[filepath] = "time"
            return None
        raise ValueError(
            "Unable to determine the time column, please specify it. The time column "
            + "must be named 'time'. Alternatively, you "
            + "can specify the time column using the 'columns_map' argument. "
            + "Available columns are: "
            + str(self._columns[filepath])
        )

    @staticmethod
    def __convert_to_si(values, name, unit):
        """Converts the values of a column to SI.

        Parameters
        ----------
        values : numpy.ndarray
            The values of the column, which are not modified.
        name : str
            The name of the attribute the column is saved to.
        unit : str
            The unit of the values.

        Returns
        -------
        numpy.ndarray
            The values in SI.

        Raises
        ------
        ValueError
            If the unit is not supported or does not fit the attribute.
        """
        converted = convert_to_base_unit(values, unit)
        if name == "time" and unit not in TIME_UNITS:
            raise ValueError(
                f"Unit '{unit}' can't be used for '{name}'. "
                f"The accepted units are: {', '.join(TIME_UNITS)}."
            )
        if name in ACCELERATION_ATTRIBUTES and unit in MASS_AND_ANGLE_UNITS:
            raise ValueError(
                f"Unit '{unit}' can't be used for '{name}'. "
                "Use 'gs' for multiples of standard gravity."
            )
        logger.debug("Attribute '%s' converted from %s to SI", name, unit)
        return converted

    def __extract_finite_column(self, filepath, col, name, times, units):
        """Extract one column as finite (time, value) pairs, or None to skip."""
        try:
            col_idx = self._original_columns[filepath].index(col)
        except ValueError:
            return None
        values = self._data[filepath][:, col_idx]
        if units and col in units:
            values = self.__convert_to_si(values, name, units[col])
        keep = np.isfinite(times) & np.isfinite(values)
        if not keep.any():
            return None
        return np.column_stack((times[keep], values[keep]))

    def __create_attributes(self, filepath, interpolation, extrapolation):
        """Creates the attributes to emulate a Flight object.

        Parameters
        ----------
        filepath : str
            The path to the file we are reading from.
        interpolation : str
            The interpolation method to use when setting the rocketpy.Function
            objects.
        extrapolation : str
            The extrapolation method to use when setting the rocketpy.Function
            objects.

        Raises
        ------
        ValueError
            If the time column is not found in the header of the file, or if a
            unit is not supported or does not fit its column.
        """
        time_col = self._time_cols[filepath]
        units = self._units[filepath]

        # Extract time values
        try:
            times = self._data[filepath][
                :, self._original_columns[filepath].index(time_col)
            ]
        except ValueError as e:
            raise ValueError(
                f"Unable to find column '{time_col}' in the header of the file."
                + "The available columns are:"
                + str(self._original_columns[filepath])
            ) from e
        if units and time_col in units:
            times = self.__convert_to_si(times, "time", units[time_col])

        created = []
        for col, name in self._columns_map[filepath].items():
            if name == "time":  # Handle time separately
                setattr(self, name, times)
                created.append(name)
                continue

            samples = self.__extract_finite_column(filepath, col, name, times, units)
            if samples is None:
                continue

            # Create Function object and set as attribute
            setattr(
                self,
                name,
                Function(
                    samples,
                    "Time (s)",
                    FLIGHT_LABEL_MAP.get(name, name),
                    interpolation,
                    extrapolation,
                ),
            )
            created.append(name)

        logger.info(
            "The following attributes were created and are now available: %s", created
        )

    def read_data(
        self,
        paths,
        columns_map=None,
        units=None,
        interpolation="linear",
        extrapolation="zero",
        delimiter=",",
        encoding="utf-8",
    ):
        """Reads flight data from the specified paths.

        Parameters
        ----------
        paths : str, os.PathLike, list
            The path to a folder or file, or a list of paths to the files or
            folders containing the flight data. Only .csv, .txt and Excel files
            (.xlsx, .xls and .xlsb) are supported, any other file in a folder is
            ignored. Excel files need the optional dependencies installed by
            ``pip install rocketpy[excel]``. Without them, the Excel files of a
            folder are ignored with a warning. Only the first sheet is read,
            with the column names in the first row.
        columns_map : dict, optional
            A dictionary mapping column names to desired column names.
            Defaults to None, which will keep the original column names.
        units : dict, optional
            A dictionary mapping column names to the units of their data.
            Defaults to None, which will consider that all the data is in SI.
            See the class constructor for the supported units.
        interpolation : str, optional
            The interpolation method to use for missing data.
            Defaults to "linear", see rocketpy.mathutils.Function for more
            information.
        extrapolation : str, optional
            The extrapolation method to use for data outside the range.
            Defaults to "zero", see rocketpy.mathutils.Function for more
            information.
        delimiter : str, optional
            The delimiter used in the data file. Defaults to ",". Not used for
            Excel files.
        encoding : str, optional
            The encoding of the data file. Defaults to "utf-8". Not used for
            Excel files.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If a unit is not supported, or does not fit its column. See the
            class constructor for details.

        Notes
        -----
        This method handles multiple files within the same path and processes
        each of them. It reads the data, applies the specified interpolation and
        extrapolation methods, and sets the appropriate encoding and delimiter.
        """
        # We need to handle multiple files within the same path
        if isinstance(paths, (str, PathLike)):
            paths = [paths]
        list_of_files = []
        for path in paths:
            list_of_files.extend(self.__reveal_files(path))
        if not self._files:
            self._files = list_of_files
        else:
            self._files.extend(list_of_files)

        # Loop through the files and read each of them
        for filepath in list_of_files:
            self._units[filepath] = units
            self._columns_map[filepath] = columns_map
            self._encodings[filepath] = encoding
            self._delimiters[filepath] = delimiter
            self.__handle_dataset(filepath, delimiter, encoding)
            self.__define_time_column(filepath)
            self.__create_attributes(filepath, interpolation, extrapolation)

    @property
    def flight_attributes(self):
        """A list of flight attributes associated with the class.

        Returns
        -------
        list
            A list of flight attributes excluding private and weakly private
            attributes.
        """
        to_exclude = ["name", "paths", "read_data", "flight_attributes"]
        return [
            attr
            for attr in dir(self)
            if not attr.startswith("_") and attr not in to_exclude
        ]
