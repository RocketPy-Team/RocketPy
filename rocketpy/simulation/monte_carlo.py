"""
Monte Carlo Simulation Module for RocketPy

This module defines the `MonteCarlo` class, which is used to perform Monte Carlo
simulations of rocket flights. The Monte Carlo simulation is a powerful tool for
understanding the variability and uncertainty in the performance of rocket flights
by running multiple simulations with varied input parameters.

Notes
-----
This module is still under active development, and some features or attributes may
change in future versions. Users are encouraged to check for updates and read the
latest documentation.
"""

import csv
import json
import os
import secrets
import sys
import threading
import traceback
import warnings
from contextlib import suppress
from numbers import Real
from pathlib import Path
from time import monotonic, time

import numpy as np
import simplekml
from scipy.stats import bootstrap

from rocketpy._encoders import RocketPyEncoder
from rocketpy.plots.monte_carlo_plots import _MonteCarloPlots
from rocketpy.prints.monte_carlo_prints import _MonteCarloPrints
from rocketpy.tools import (
    _seed_sequence_to_int,
    generate_monte_carlo_ellipses,
    generate_monte_carlo_ellipses_coordinates,
    import_optional_dependency,
)


# simulate() writes one JSON object per line and reads that same shape back, so
# this is the only format it can both resume from and overwrite safely.
_SIMULATION_LOG_SUFFIX = ".txt"

# Which simulation a row belongs to. Every check on a finished run reads it.
_SIMULATION_INDEX_KEY = "index"

# How a manager that has gone away answers a proxy call.
_MANAGER_IS_GONE = (OSError, EOFError)

# Bounded, so a lock its dead holder never released cannot pin this worker.
_REPORT_LOCK_SECONDS = 5.0

# Longer than the exit-code path: a worker that only read the event is healthy
# and leaving at the end of the simulation in hand, not blocked on a dead lock.
_REPORTED_FAILURE_GRACE_SECONDS = 60.0

_SIMULATION_SEED_KEY = "seed"
# Written by the study on every row, so not a result and not a collector name.
_ROW_METADATA = frozenset((_SIMULATION_INDEX_KEY, _SIMULATION_SEED_KEY))


def _validate_convergence_inputs(
    batch_size, max_simulations, tolerance, target_confidence, min_simulations
):
    # Validate inputs up-front. Without this, a non-positive batch_size makes
    # the loop run zero new simulations every iteration and spin forever.
    if not isinstance(batch_size, (int, np.integer)) or batch_size <= 0:
        raise ValueError(
            f"'batch_size' must be a positive integer, got {batch_size!r}."
        )
    if not isinstance(max_simulations, (int, np.integer)) or max_simulations < 2:
        raise ValueError(
            "'max_simulations' must be an integer of at least 2 to estimate "
            f"a confidence interval, got {max_simulations!r}."
        )
    if not isinstance(min_simulations, (int, np.integer)) or min_simulations < 2:
        raise ValueError(
            "'min_simulations' must be an integer of at least 2, got "
            f"{min_simulations!r}."
        )
    if (
        not isinstance(tolerance, Real)
        or isinstance(tolerance, bool)
        or not tolerance > 0
    ):
        raise ValueError(f"'tolerance' must be a positive number, got {tolerance!r}.")
    if not 0 < target_confidence < 1:
        raise ValueError(
            "'target_confidence' must be between 0 and 1 (exclusive), got "
            f"{target_confidence!r}."
        )


def _study_seed(random_seed):
    """Validate a study seed before opening or truncating any logs."""
    if random_seed is None:
        # 63 bits, so readers that load JSON integers as int64 (pandas) take the logs.
        return secrets.randbits(63)
    if isinstance(random_seed, (bool, np.bool_)) or not isinstance(
        random_seed, (int, np.integer)
    ):
        raise TypeError("random_seed must be a non-negative integer or None")
    if random_seed < 0:
        raise ValueError("random_seed must be a non-negative integer")
    return int(random_seed)


def _in_simulation_order(rows):
    """``rows`` by simulation index when every row records one: parallel
    workers write them as they finish. Otherwise in the order given."""
    if isinstance(rows, list) and all(
        isinstance(row, dict)
        and isinstance(row.get(_SIMULATION_INDEX_KEY), int)
        and not isinstance(row.get(_SIMULATION_INDEX_KEY), bool)
        for row in rows
    ):
        return sorted(rows, key=lambda row: row[_SIMULATION_INDEX_KEY])
    return rows


def _bootstrap_seed(study_seed):
    """32-bit seed, as SciPy requires, spawned off the study seed so no
    simulation's ``[seed, index]`` stream shares it."""
    return int(np.random.SeedSequence(study_seed, spawn_key=(0,)).generate_state(1)[0])


def _checkpoint_rows(path):
    """Read validated checkpoint metadata without retaining physical results."""
    rows = []
    with open(path, encoding="utf-8") as recorded:
        for line in recorded:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as error:
                raise ValueError(
                    f"cannot continue {path}: a row cannot be read"
                ) from error
            index = row.get("index") if isinstance(row, dict) else None
            if not isinstance(index, int) or isinstance(index, bool) or index < 0:
                raise ValueError(
                    f"cannot continue {path}: a row does not number its simulation"
                )
            rows.append({key: row[key] for key in ("index", "seed") if key in row})
    return rows


_PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _caller_stacklevel():
    """``stacklevel`` naming the first frame outside rocketpy, for a warning
    issued by the function that calls this one."""
    frame, level = sys._getframe(1), 1
    while frame is not None and frame.f_code.co_filename.startswith(_PACKAGE_DIR):
        frame, level = frame.f_back, level + 1
    return level


def _warn_budget_below_minimum(max_simulations, min_simulations):
    """Warn when a study that will run cannot reach its tolerance floor."""
    if max_simulations >= min_simulations:
        return
    warnings.warn(
        f"max_simulations ({max_simulations}) is below min_simulations "
        f"({min_simulations}): the study can never stop on the tolerance "
        "and will run its full budget.",
        UserWarning,
        stacklevel=_caller_stacklevel(),
    )


def _check_finished_or_warn_budget(
    study, max_simulations, min_simulations, random_seed
):
    """Handle a finished study, or warn when a run cannot reach the floor."""
    if study.num_of_loaded_sims >= max_simulations:
        # A finished study runs no batch, so simulate() never compares the
        # requested seed with the one recorded in the logs.
        input_file = getattr(study, "_input_file", None)
        if (
            random_seed is not None
            and input_file is not None
            and os.path.exists(input_file)
        ):
            _checkpoint_seed(_checkpoint_rows(input_file), random_seed)
        warnings.warn(
            f"The logs already hold {study.num_of_loaded_sims} simulations, at "
            f"least max_simulations={max_simulations}, so nothing was run and "
            "no confidence interval width was computed.",
            stacklevel=_caller_stacklevel(),
        )
    else:
        _warn_budget_below_minimum(max_simulations, min_simulations)


def _log_stamp(*paths):
    """Size and modification time of each log, or None if one is missing."""
    try:
        return tuple((stat.st_size, stat.st_mtime_ns) for stat in map(os.stat, paths))
    except OSError:
        return None


def _checkpoint_seed(inputs, requested_seed):
    """Recover one integer seed, rejecting mixed or damaged checkpoints."""
    recorded = [row["seed"] for row in inputs if "seed" in row]
    if any(
        not isinstance(seed, int) or isinstance(seed, bool) or seed < 0
        for seed in recorded
    ):
        raise ValueError("Cannot resume a log with an invalid seed")
    seeds = set(recorded)
    if len(seeds) > 1:
        raise ValueError("Cannot resume more than one study in the same log")
    if not seeds:
        return None
    seed = seeds.pop()
    if requested_seed is not None and requested_seed != seed:
        raise ValueError("Cannot append with a different root seed")
    return seed


def _refuse_logs_this_run_cannot_write(
    input_file, output_file, error_file, export_config=None
):
    """Reject a log file ``simulate`` would damage rather than extend.

    A ``.csv`` or ``.json`` is importable for analysis, but this run would
    truncate it under ``append=False`` and leave it half one format and half
    another under ``append=True``. Checked before any file is opened.
    """
    for label, path in (
        ("input_file", input_file),
        ("output_file", output_file),
        ("error_file", error_file),
    ):
        if Path(path).suffix.lower() != _SIMULATION_LOG_SUFFIX:
            raise ValueError(
                f"Monte Carlo simulation logs must be {_SIMULATION_LOG_SUFFIX} "
                f"files holding one JSON object per line; {label} is "
                f"'{path}'. CSV and JSON results can be imported for analysis, "
                f"but simulate() cannot resume from or overwrite them. Point "
                f"{label} at a {_SIMULATION_LOG_SUFFIX} file to run."
            )

    _refuse_logs_that_are_one_file(
        (
            ("input_file", input_file),
            ("output_file", output_file),
            ("error_file", error_file),
        )
    )
    _refuse_export_options_that_break_a_line(export_config or {})


def _points_at_the_same_file(one, other):
    """Whether two names reach one file, by inode when both already exist.

    ``samefile`` settles symlinks, hard links and a case-insensitive filesystem,
    none of which text comparison sees. It needs both to exist, so a run that has
    not created them yet falls back to the resolved paths, which still normalises
    ``a/../run.txt`` and any symlinked parent.
    """
    one, other = Path(one), Path(other)
    try:
        return one.samefile(other)
    except OSError:
        return one.resolve() == other.resolve()


def _refuse_logs_that_are_one_file(labelled_paths):
    """Each log has to be its own file, however the three were named.

    ``import_results`` points all three at one path, and the run then appends
    input rows and output rows into it. The completeness check reports the mess
    afterwards, by which time the file it was given is already gone.
    """
    for index, (label, path) in enumerate(labelled_paths):
        for other_label, other in labelled_paths[index + 1 :]:
            if _points_at_the_same_file(path, other):
                raise ValueError(
                    f"{label} and {other_label} are the same file ('{path}' and "
                    f"'{other}'). A run appends input rows and output rows "
                    f"separately, so sharing one log writes both into it and "
                    f"leaves neither readable. Give each its own file."
                )


def _refuse_export_options_that_break_a_line(export_config):
    """Reject export options that would split one record over several lines.

    The logs hold one JSON object per line and every reader here assumes it, so
    ``indent`` of any kind, ``0`` and ``""`` included, leaves a file that the
    completeness check calls damaged once the run it just finished is over.
    """
    if export_config.get("indent") is not None:
        raise ValueError(
            f"indent={export_config['indent']!r} cannot be used with a Monte "
            f"Carlo run: the logs hold one JSON object per line, and an "
            f"indented record spans several. Export the results with indent "
            f"after the run instead."
        )
    separators = export_config.get("separators")
    if separators and any("\n" in str(part) for part in separators):
        raise ValueError(
            f"separators={separators!r} cannot be used with a Monte Carlo run: "
            f"a newline inside a record splits it across lines, and the logs "
            f"hold one JSON object per line."
        )


class MonteCarlo:  # pylint: disable=too-many-public-methods
    """Class to run a Monte Carlo simulation of a rocket flight.

    Attributes
    ----------
    filename : str
        Represents the initial part of the export filenames or the .txt file
        containing the outputs of a previous simulation.
    environment : StochasticEnvironment
        The stochastic environment object to be iterated over.
    rocket : StochasticRocket
        The stochastic rocket object to be iterated over.
    flight : StochasticFlight
        The stochastic flight object to be iterated over.
    export_list : list
        The list of variables to export at each simulation.
    data_collector : dict
        A dictionary whose keys are the names of the additional
        exported variables and the values are callback functions.
    inputs_log : list
        List of dictionaries with the inputs used in each simulation, in
        simulation order when every row records its index.
    outputs_log : list
        List of dictionaries with the outputs of each simulation, in
        simulation order when every row records its index.
    errors_log : list
        List of dictionaries with the errors of each simulation.
    num_of_loaded_sims : int
        Number of simulations loaded from output_file currently being used.
    results : dict
        Monte Carlo analysis results organized in a dictionary where the keys
        are the names of the saved attributes, and the values are lists with all
        the result numbers of the respective attributes.
    processed_results : dict
        Dictionary with the mean and standard deviation of each parameter
        available in the results.
    prints : _MonteCarloPrints
        Object with methods to print information about the Monte Carlo simulation.
        Use help(MonteCarlo.prints) for more information.
    plots : _MonteCarloPlots
        Object with methods to plot information about the Monte Carlo simulation.
        Use help(MonteCarlo.plots) for more information.
    number_of_simulations : int
        Number of simulations to be run.
    total_wall_time : float
        The total elapsed real-world time from the start to the end of the
        simulation, including all waiting times and delays.
    total_cpu_time : float
        The total CPU time spent running the simulation, excluding the time
        spent waiting for I/O operations or other processes to complete.
    """

    # Settled by simulate. None until then, so that a class overriding simulate
    # can still run simulate_convergence.
    __study_seed = None

    def __init__(
        self,
        filename,
        environment,
        rocket,
        flight,
        export_list=None,
        data_collector=None,
    ):
        """
        Initialize a MonteCarlo object.

        Parameters
        ----------
        filename : str
            Represents the initial part of the export filenames or the .txt file
            containing the outputs of a previous simulation.
        environment : StochasticEnvironment
            The stochastic environment object to be iterated over.
        rocket : StochasticRocket
            The stochastic rocket object to be iterated over.
        flight : StochasticFlight
            The stochastic flight object to be iterated over.
        export_list : list, optional
            The list of variables to export. If None, the default list will be
            used, which includes the following variables: `apogee`, `apogee_time`,
            `apogee_x`, `apogee_y`, `t_final`, `x_impact`, `y_impact`,
            `impact_velocity`, `initial_stability_margin`,
            `out_of_rail_stability_margin`, `out_of_rail_time`,
            `out_of_rail_velocity`, `max_mach_number`, `frontal_surface_wind`,
            `lateral_surface_wind`. Default is None.
        data_collector : dict, optional
            A dictionary whose keys are the names of the exported variables
            and the values are callback functions. The keys (variable names) must not
            overwrite the default names on 'export_list'. The callback functions receive
            a Flight object and returns a value of that variable. For instance

            .. code-block:: python

                custom_data_collector = {
                    "max_acceleration": lambda flight: max(flight.acceleration(flight.time)),
                    "date": lambda flight: flight.env.date,
                }

        Returns
        -------
        None
        """
        warnings.warn(
            "This class is still under testing and some attributes may be "
            "changed in next versions",
            UserWarning,
        )

        self.filename = Path(filename)
        self.environment = environment
        self.rocket = rocket
        self.flight = flight
        self.export_list = []
        self.inputs_log = []
        self.outputs_log = []
        self.errors_log = []
        self.num_of_loaded_sims = 0
        self.results = {}
        self.processed_results = {}
        self.prints = _MonteCarloPrints(self)
        self.plots = _MonteCarloPlots(self)

        self.export_list = self.__check_export_list(export_list)
        self._check_data_collector(data_collector)
        self.data_collector = data_collector

        self.import_inputs(self.filename.with_suffix(".inputs.txt"))
        self.import_outputs(self.filename.with_suffix(".outputs.txt"))
        self.import_errors(self.filename.with_suffix(".errors.txt"))

    def simulate(
        self,
        number_of_simulations,
        append=False,
        parallel=False,
        n_workers=None,
        *,
        random_seed=None,
        **kwargs,
    ):
        """
        Runs the Monte Carlo simulation and saves all data.

        Parameters
        ----------
        number_of_simulations : int
            Number of simulations to be run, must be non-negative.
        append : bool, optional
            If True, the results will be appended to the existing files. If
            False, the files will be overwritten. Default is False.
        parallel : bool, optional
            If True, the simulations will be run in parallel. Default is False.
        n_workers : int, optional
            Number of workers to be used if ``parallel=True``. If None, the
            number of workers will be equal to the number of CPUs available.
            A minimum of 2 workers is required for parallel mode.
            Default is None.
        random_seed : int, optional
            Fixes what every simulation draws. Simulation ``i`` takes the same
            inputs whichever way the run was split up, so serial and parallel
            results agree and the number of workers does not reach the
            sampling. Keyword-only. Default is None, which generates and prints
            an integer seed that can be used to reproduce the study.

            Every input row carries the integer seed, so an append
            carries on from the study already in the file whether or not the
            seed is given again. A different one is refused, not mixed in.

            Seeds must be non-negative integers. A legacy log without seeds
            can be extended with a warning, without recovering its old stream.
        kwargs : dict
            Custom arguments for simulation export of the ``inputs`` file. Options
            are:

                * ``include_outputs``: whether to also include outputs data of the
                  simulation. Default is ``False``.

                * ``include_function_data``: whether to include ``rocketpy.Function``
                  results into the export. Default is ``True``.

            See ``rocketpy._encoders.RocketPyEncoder`` for more information.

        Returns
        -------
        None

        Raises
        ------
        RuntimeError
            If a parallel run does not finish. A worker that ends badly, one
            that reports a failure, and logs that do not hold every simulation
            asked for are each refused, since a run that lost work must not be
            reported as one that completed.
        KeyboardInterrupt
            If the run is interrupted. The logs written so far are kept and
            reloaded first, so the object agrees with its own files and the
            run can be continued with ``append=True``, but the interrupt then
            reaches the caller rather than being reported as a finished study.

        Notes
        -----
        If you need to stop the simulations after starting them, you can
        interrupt the process and the files will be saved with the results
        until the last iteration. You can then load the results and continue
        the simulation by running the ``simulate`` method again with the
        same number of simulations and setting `append=True`.

        Important
        ---------
        If you use `append=False` and the files already exist, they will be
        overwritten. Make sure to save the files with the results before
        running the simulation again with `append=False`.
        """
        self._export_config = kwargs
        self.number_of_simulations = number_of_simulations
        self.__study_seed = _study_seed(random_seed)
        self._completed_indices = set()
        _refuse_logs_this_run_cannot_write(
            self.input_file, self.output_file, self.error_file, kwargs
        )
        if append:
            self.__continue_study(random_seed)
        self._indices_to_run = _indices_to_run(
            self._completed_indices, number_of_simulations
        )
        if (
            random_seed is None
            and not self._completed_indices
            and self.__has_object_seed()
        ):
            warnings.warn(
                "MonteCarlo reseeds stochastic objects for every simulation; "
                "their object seeds are ignored. Pass random_seed to reproduce the study.",
                UserWarning,
                stacklevel=_caller_stacklevel(),
            )
        # Every run path reseeds these, so none of their seeds is the caller's
        # any more; cleared here because parallel workers clear only copies.
        for model in self.__stochastic_models():
            model._configured_seed = None
        print(f"Monte Carlo random_seed: {self.__study_seed}")

        print("Starting Monte Carlo analysis")

        self.__setup_files(append)

        try:
            if parallel:
                self.__run_in_parallel(n_workers)
            else:
                self.__run_in_serial()
        finally:
            self.__terminate_simulation()
        # What this run left behind, so the next append of a convergence loop
        # does not parse the whole logs again to learn it.
        self._written_logs = (
            _log_stamp(self.input_file, self.output_file),
            self.__study_seed,
            self._completed_indices | set(self._indices_to_run),
        )

    def __setup_files(self, append):
        """
        Sets up the files for the simulation, creating them if necessary.

        Parameters
        ----------
        append : bool
            If ``True``, the results will be appended to the existing files. If
            ``False``, the files will be overwritten.

        Returns
        -------
        None
        """
        # Create data files for inputs, outputs and error logging
        open_mode = "r+" if append else "w+"

        try:
            with open(self._input_file, open_mode, encoding="utf-8") as input_file:
                idx_i = len(input_file.readlines())
            with open(self._output_file, open_mode, encoding="utf-8") as output_file:
                idx_o = len(output_file.readlines())
            with open(self._error_file, open_mode, encoding="utf-8"):
                pass

            if idx_i != idx_o and not append:
                warnings.warn(
                    "Input and output files are not synchronized", UserWarning
                )

        except OSError as error:
            raise OSError(f"Error creating files: {error}") from error

    def _append_simulation_record(self, inputs_json, outputs_json):
        """Append one simulation's inputs and outputs as a paired record.

        Writes the inputs row first, then the outputs row. If the outputs write
        fails, the inputs file is truncated back to its size before this call so
        the two files do not drift out of alignment.

        Parameters
        ----------
        inputs_json : str
            Serialized inputs row, including its trailing newline.
        outputs_json : str
            Serialized outputs row, including its trailing newline.
        """
        input_path = self.input_file
        output_path = self.output_file

        try:
            previous_input_size = os.path.getsize(input_path)
        except OSError:
            previous_input_size = 0
        try:
            previous_output_size = os.path.getsize(output_path)
        except OSError:
            previous_output_size = 0

        with open(input_path, "a", encoding="utf-8") as f:
            f.write(inputs_json)

        try:
            with open(output_path, "a", encoding="utf-8") as f:
                f.write(outputs_json)
        except BaseException:
            with open(input_path, "rb+") as f:
                f.truncate(previous_input_size)
            with open(output_path, "rb+") as f:
                f.truncate(previous_output_size)
            raise

    def __record_failed_inputs(self, inputs_json):
        """
        Appends an unpaired inputs row to the error file, if there is one.

        A row reaches here when the simulation it belongs to was cut short
        between the inputs being evaluated and the record being appended, so
        it has no matching outputs row and cannot go to the inputs file.

        Parameters
        ----------
        inputs_json : str
            Serialized inputs row, or an empty string when the run was cut
            short with no row in hand.

        Returns
        -------
        None
        """
        if inputs_json:
            with open(self._error_file, "a", encoding="utf-8") as f:
                f.write(inputs_json)

    def __run_in_serial(self):
        """
        Runs the monte carlo simulation in serial mode.

        Returns
        -------
        None
        """
        sim_monitor = _SimMonitor(
            indices=self._indices_to_run,
            exported_before=len(self._completed_indices),
            start_time=time(),
        )
        inputs_json = ""
        sim_idx = None
        try:
            # Counted from zero, as the parallel path already does: the two
            # used to name the same simulation 1, 2, 3 and 0, 1, 2.
            while (claimed := sim_monitor.claim_next_index()) is not None:
                sim_idx = claimed
                inputs_json, outputs_json = "", ""

                self.__seed_this_simulation(sim_idx)
                flight = self.__run_single_simulation()
                inputs_json = self.__evaluate_flight_inputs(sim_idx)
                outputs_json = self.__evaluate_flight_outputs(flight, sim_idx)

                self._append_simulation_record(inputs_json, outputs_json)
                inputs_json = ""

                sim_monitor.print_update_status()

            sim_monitor.print_final_status()

        except KeyboardInterrupt:
            print("Keyboard interrupt received. Files saved.")
            self.__record_failed_inputs(inputs_json)
            raise

        except Exception as error:
            print(f"Error on iteration {sim_idx}: {error}")
            self.__record_failed_inputs(inputs_json)
            raise error

    def __run_in_parallel(self, n_workers=None):
        """
        Runs the monte carlo simulation in parallel.

        Parameters
        ----------
        n_workers: int, optional
            Number of workers to be used. If None, the number of workers
            will be equal to the number of CPUs available. Default is None.

        Returns
        -------
        None
        """
        n_workers = self.__validate_number_of_workers(n_workers)

        print(f"Running Monte Carlo simulation with {n_workers} workers.")

        multiprocess, managers = _import_multiprocess()

        with _create_multiprocess_manager(multiprocess, managers) as manager:
            mutex = manager.Lock()
            simulation_error_event = manager.Event()
            sim_monitor = manager._SimMonitor(
                indices=self._indices_to_run,
                exported_before=len(self._completed_indices),
                start_time=time(),
            )
            processes = []

            try:
                # No seed per worker any more: every simulation takes its own
                # from its index, so the workers are interchangeable and how
                # many there are does not reach the sampling.
                for _ in range(n_workers):
                    sim_producer = multiprocess.Process(
                        target=self.__sim_producer,
                        args=(
                            sim_monitor,
                            mutex,
                            simulation_error_event,
                        ),
                    )
                    sim_producer.start()
                    # Started first: one that never did cannot be joined, and
                    # a later start failing still has to bring these down.
                    processes.append(sim_producer)

                _join_the_workers(processes, simulation_error_event)

                # Before the event: a killed worker never sets it.
                _refuse_a_worker_that_did_not_finish(processes)

                # Handle error from the child processes
                if simulation_error_event.is_set():
                    raise RuntimeError(
                        "An error occurred during the simulation. \n"
                        f"Check the logs and error file {self.error_file} "
                        "for more information."
                    )

                # An exit code cannot show a worker that left between
                # claiming an index and recording it.
                _refuse_logs_missing_a_simulation(
                    self.input_file,
                    self.output_file,
                    self._completed_indices | set(self._indices_to_run),
                )

                sim_monitor.print_final_status()

            # Handle error from the main process. Re-raising unconditionally
            # is what makes an interrupted run tell the caller it was cut
            # short instead of reporting itself as a finished study.
            except (Exception, KeyboardInterrupt):
                # Bounded here too. An unbounded join undid the bound above.
                _stop_the_workers_still_running(
                    processes, simulation_error_event, _SHUTDOWN_GRACE_SECONDS
                )
                raise

    def __validate_number_of_workers(self, n_workers):
        if n_workers is None or n_workers > os.cpu_count():
            n_workers = os.cpu_count()

        if n_workers < 2:
            raise ValueError("Number of workers must be at least 2 for parallel mode.")
        return n_workers

    def __sim_producer(self, sim_monitor, mutex, error_event):
        """Simulation producer to be used in parallel by multiprocessing.

        Parameters
        ----------
        sim_monitor : _SimMonitor
            The simulation monitor object to keep track of the simulations.
        mutex : multiprocess.Lock
            The mutex to lock access to critical regions.
        error_event : multiprocess.Event
            Event signaling an error occurred during the simulation.
        """
        # The handler reads both, and a failure above the loop precedes them.
        sim_idx, inputs_json = None, ""
        try:
            while (sim_idx := sim_monitor.claim_next_index()) is not None:
                inputs_json, outputs_json = "", ""

                self.__seed_this_simulation(sim_idx)
                flight = self.__run_single_simulation()
                inputs_json = self.__evaluate_flight_inputs(sim_idx)
                outputs_json = self.__evaluate_flight_outputs(flight, sim_idx)

                try:
                    mutex.acquire()
                    if error_event.is_set():
                        # Runs in a worker process spawned via multiprocessing:
                        # logging handlers configured in the main process are
                        # not guaranteed to be inherited (e.g. Windows "spawn"),
                        # so this must use print() to remain visible.
                        _SimMonitor.reprint(
                            f"Simulation interrupt. Files from simulation "
                            f"{sim_idx} saved."
                        )
                        with open(self.error_file, "a", encoding="utf-8") as f:
                            f.write(inputs_json)

                        break

                    self._append_simulation_record(inputs_json, outputs_json)

                    sim_monitor.print_update_status()
                finally:
                    mutex.release()

                # Nothing is in flight between two simulations, nor are these.
                sim_idx, inputs_json = None, ""

        except Exception:  # pylint: disable=broad-except
            if not self.__report_a_failed_simulation(
                sim_idx, inputs_json, mutex, error_event
            ):
                # The event could not be set; the exit code is what is left.
                raise

    def __report_a_failed_simulation(self, sim_idx, inputs_json, mutex, error_event):
        """Write down and announce a simulation this worker could not finish.

        The event goes first and from outside the lock, since a worker that
        cannot write its diagnostics still has to be able to stop the others.
        Each step under the lock is suppressed on its own: a full disk would
        otherwise replace the failure being reported, and the lock is a
        manager's, so ending while holding it leaves the next worker waiting
        on a process that no longer exists.
        """
        details = traceback.format_exc()
        where = "worker startup" if sim_idx is None else f"iteration {sim_idx}"
        announced = False
        with suppress(_MANAGER_IS_GONE):
            error_event.set()
            announced = True

        held = False
        with suppress(*_MANAGER_IS_GONE):
            held = mutex.acquire(timeout=_REPORT_LOCK_SECONDS)
        try:
            with suppress(OSError):
                with open(self.error_file, "a", encoding="utf-8") as f:
                    f.write(_worker_failure_record(where, details, inputs_json))
            with suppress(OSError, ValueError):
                # Must use print() to remain visible from a worker process.
                _SimMonitor.reprint(f"Error on {where}:\n{details}")
        finally:
            if held:
                with suppress(*_MANAGER_IS_GONE):
                    mutex.release()
        return announced

    def __continue_study(self, random_seed):
        """Recover the seed and completed indices without requiring a contiguous run."""
        written = getattr(self, "_written_logs", None)
        if written is not None and written[0] == _log_stamp(
            self.input_file, self.output_file
        ):
            _, seed, completed = written
            self.__study_seed = _checkpoint_seed([{"seed": seed}], random_seed)
            self._completed_indices = set(completed)
            return
        inputs = _checkpoint_rows(self.input_file)
        outputs = _checkpoint_rows(self.output_file)
        held = [row["index"] for row in inputs]
        written = [row["index"] for row in outputs]
        if held != written:
            raise ValueError("Input and output logs do not record the same simulations")
        if len(held) != len(set(held)):
            raise ValueError("Cannot resume duplicate simulation indices")
        recorded_seed = _checkpoint_seed(inputs, random_seed)
        if recorded_seed is not None:
            self.__study_seed = recorded_seed
        legacy = [row for row in inputs if "seed" not in row]
        if any("seed" in row for row in inputs[: len(legacy)]):
            raise ValueError("Legacy rows must precede all seeded rows")
        # Both halves of a record carry the seed, so logs from two studies
        # cannot be resumed as one.
        if [row.get("seed") for row in inputs] != [row.get("seed") for row in outputs]:
            raise ValueError(
                "Input and output logs record the same simulations from different "
                "study seeds, so they belong to two studies"
            )
        if legacy:
            warnings.warn(
                "Appending a legacy v1.13 study: its original random stream "
                "cannot be recovered; new rows use the reported study seed.",
                UserWarning,
                stacklevel=_caller_stacklevel(),
            )
        self._completed_indices = set(held)

    def __stochastic_models(self):
        """The study's models, nested rocket components included."""
        models = [self.environment, self.rocket, self.flight]
        for name in getattr(self.rocket, "_POSITIONED_COLLECTIONS", ()):
            models.extend(component for component, _ in getattr(self.rocket, name))
        for name in getattr(self.rocket, "_PLAIN_COLLECTIONS", ()):
            models.extend(getattr(self.rocket, name))
        return models

    def __has_object_seed(self):
        """Whether any model, nested components included, carries a caller's seed."""
        return any(
            getattr(model, "_configured_seed", None) is not None
            for model in self.__stochastic_models()
        )

    def __seed_this_simulation(self, sim_idx):
        """Derive independent model streams from the study seed and simulation index."""
        child = np.random.SeedSequence([self.__study_seed, sim_idx])
        environment, rocket, flight = child.spawn(3)
        for model, model_seed in (
            (self.environment, environment),
            (self.rocket, rocket),
            (self.flight, flight),
        ):
            model._set_stochastic(_seed_sequence_to_int(model_seed))
            # Derived from the study seed, so not one the caller configured.
            model._configured_seed = None

    def __run_single_simulation(self):
        """Runs a single simulation and returns the inputs and outputs.

        Returns
        -------
        Flight
            The flight object of the simulation.
        """
        rocket = self.rocket.create_object()
        environment = self.environment.create_object()
        # One builder for both paths, so a new Flight argument cannot reach
        # StochasticFlight and miss the Monte Carlo run.
        return self.flight.create_object(rocket=rocket, environment=environment)

    def estimate_confidence_interval(
        self,
        attribute,
        statistic=np.mean,
        confidence_level=0.95,
        n_resamples=1000,
        random_state=None,
    ):
        """
        Estimates the confidence interval for a specific attribute of the results
        using the bootstrap method.

        Parameters
        ----------
        attribute : str
            The name of the attribute stored in self.results (e.g., "apogee", "max_velocity").
        statistic : callable, optional
            A function that computes the statistic of interest (e.g., np.mean, np.std).
            Default is np.mean.
        confidence_level : float, optional
            The confidence level for the interval (between 0 and 1). Default is 0.95.
        n_resamples : int, optional
            The number of resamples to perform. Default is 1000.
        random_state : int or None, optional
            Seed for the random number generator to ensure reproducibility. If None (default), the random number generator is not seeded.

        Returns
        -------
        confidence_interval : ConfidenceInterval
            An object containing the low and high bounds of the confidence interval.
            Access via .low and .high.
        """
        if attribute not in self.results:
            available = list(self.results.keys())
            raise ValueError(
                f"Attribute '{attribute}' not found in results. Available attributes: {available}"
            )

        if not 0 < confidence_level < 1:
            raise ValueError(
                f"confidence_level must be between 0 and 1, got {confidence_level}"
            )

        if not isinstance(n_resamples, int) or n_resamples <= 0:
            raise ValueError(
                f"n_resamples must be a positive integer, got {n_resamples}"
            )

        data = (np.array(self.results[attribute]),)

        res = bootstrap(
            data,
            statistic,
            confidence_level=confidence_level,
            n_resamples=n_resamples,
            random_state=random_state,
            method="percentile",
        )

        return res.confidence_interval

    def simulate_convergence(
        self,
        target_attribute="apogee_time",
        target_confidence=0.95,
        tolerance=0.5,
        max_simulations=1000,
        batch_size=50,
        parallel=False,
        n_workers=None,
        *,
        min_simulations=20,
        random_seed=None,
    ):
        """Run Monte Carlo simulations in batches until the confidence interval
        width converges within the specified tolerance or the maximum number of
        simulations is reached.

        Parameters
        ----------
        target_attribute : str
            The target attribute to track its convergence (e.g., "apogee", "apogee_time", etc.).
        target_confidence : float, optional
            The confidence level for the interval (between 0 and 1). Default is 0.95.
        tolerance : float, optional
            The desired width of the confidence interval in seconds, meters, or other units.
            The width is only accepted once the study holds at least
            ``min_simulations`` results. Default is 0.5.
        max_simulations : int, optional
            The maximum number of simulations to run to avoid infinite loops. Must
            be at least 2, since a confidence interval cannot be estimated from a
            single observation. Default is 1000.
        batch_size : int, optional
            The number of simulations to run in each batch. Default is 50.
        parallel : bool, optional
            Whether to run simulations in parallel. Default is False.
        n_workers : int, optional
            The number of worker processes to use if running in parallel. Default is None.
        min_simulations : int, optional
            The study does not stop on the tolerance before it holds this many
            simulations. Must be an integer of at least 2. Default is 20.
        random_seed : int, optional
            Non-negative study seed passed to every batch. If omitted, an existing
            study keeps its recorded seed; a new study generates and prints one.
            The bootstrap behind each width is seeded from it too, so the same
            study run again with the same seed stops after the same batch,
            in parallel or not. Runs with the same seed draw a common prefix of
            one stream of samples; where the study stops can still depend on
            ``batch_size``.

        Returns
        -------
        confidence_interval_history : list of float
            History of confidence interval widths, one value per batch that leaves
            two or more results. A confidence interval cannot be estimated from a
            single observation, so a fresh study with ``batch_size=1`` has one
            entry fewer than batches run, and a ``max_simulations`` of 2 has one
            entry in all. A study stops early only after at least
            ``min_simulations`` results, so a shorter budget produces one entry
            per batch that leaves two or more results. The last element
            corresponds to the width when the simulation stopped for either
            meeting the tolerance, reaching the maximum number of simulations,
            or being NaN, which stops the study at any size. Empty, with a
            warning, when the logs already hold at least
            ``max_simulations`` rows: nothing runs. A ``random_seed`` different
            from the seed they record raises ``ValueError``.
        """

        _validate_convergence_inputs(
            batch_size,
            max_simulations,
            tolerance,
            target_confidence,
            min_simulations,
        )
        # Here as well as in simulate, which a finished study never reaches.
        if random_seed is not None:
            _study_seed(random_seed)

        self.import_outputs(self.filename.with_suffix(".outputs.txt"))
        _check_finished_or_warn_budget(
            self, max_simulations, min_simulations, random_seed
        )
        confidence_interval_history = []

        while self.num_of_loaded_sims < max_simulations:
            total_sims = min(self.num_of_loaded_sims + batch_size, max_simulations)

            self.simulate(
                number_of_simulations=total_sims,
                append=True,
                include_function_data=False,
                parallel=parallel,
                n_workers=n_workers,
                random_seed=random_seed,
            )

            # scipy.stats.bootstrap needs two or more observations of the target
            # attribute, so the first batch of a fresh study with batch_size=1
            # cannot be summarised yet. Count values, not log rows: a collector
            # added later leaves the requested attribute with fewer values.
            target_count = len(self.results.get(target_attribute, ()))
            if target_count < 2:
                continue

            ci = self.estimate_confidence_interval(
                attribute=target_attribute,
                confidence_level=target_confidence,
                random_state=_bootstrap_seed(self.__study_seed),
            )

            width = float(ci.high - ci.low)
            confidence_interval_history.append(width)

            # A NaN width means the target attribute contains NaN values; the
            # tolerance check would never pass, so the loop would run to
            # max_simulations and silently return a NaN history. Stop and warn.
            if np.isnan(width):
                warnings.warn(
                    f"The confidence interval width for '{target_attribute}' is "
                    "NaN, likely because the attribute contains NaN values. "
                    "Stopping convergence early; check the simulation outputs.",
                    stacklevel=2,
                )
                break

            # The tolerance is only meaningful once the study holds enough
            # values of the target attribute: a width computed from a handful
            # of them is noise that a loose tolerance would read as convergence.
            if width <= tolerance and target_count >= min_simulations:
                break

        return confidence_interval_history

    def __evaluate_flight_inputs(self, sim_idx):
        """Evaluates the inputs of a single flight simulation.

        Parameters
        ----------
        sim_idx : int
            The index of the simulation.

        Returns
        -------
        str
            A JSON compatible dictionary with the inputs of the simulation.
        """
        inputs_dict = dict(
            item
            for d in [
                self.environment.last_rnd_dict,
                self.rocket.last_rnd_dict,
                self.flight.last_rnd_dict,
            ]
            for item in d.items()
        )
        inputs_dict["index"] = sim_idx
        inputs_dict[_SIMULATION_SEED_KEY] = self.__study_seed
        return (
            json.dumps(inputs_dict, cls=RocketPyEncoder, **self._export_config) + "\n"
        )

    def __evaluate_flight_outputs(self, flight, sim_idx):
        """Evaluates the outputs of a single flight simulation.

        Parameters
        ----------
        flight : Flight
            The flight object to be evaluated.
        sim_idx : int
            The index of the simulation.

        Returns
        -------
        str
            A JSON compatible dictionary with the outputs of the simulation.
        """
        outputs_dict = {
            export_item: getattr(flight, export_item)
            for export_item in self.export_list
        }
        if self.data_collector is not None:
            additional_exports = {}
            for key, callback in self.data_collector.items():
                try:
                    additional_exports[key] = callback(flight)
                except Exception as e:
                    raise ValueError(
                        f"An error was encountered running 'data_collector' callback {key}. "
                    ) from e
            outputs_dict = outputs_dict | additional_exports

        # After the collectors: these two say which run the row belongs to.
        outputs_dict[_SIMULATION_INDEX_KEY] = sim_idx
        outputs_dict[_SIMULATION_SEED_KEY] = self.__study_seed
        return (
            json.dumps(outputs_dict, cls=RocketPyEncoder, **self._export_config) + "\n"
        )

    def __terminate_simulation(self):
        """
        Terminates the simulation, closes the files and prints the results.

        Returns
        -------
        None
        """
        # resave the files on self and calculate post simulation attributes
        self.input_file = self._input_file
        self.output_file = self._output_file
        self.error_file = self._error_file

        print(f"Results saved to {self._output_file}")

    def __check_export_list(self, export_list):
        """
        Checks if the export_list is valid and returns a valid list. If no
        export_list is provided, the standard list is used.

        Parameters
        ----------
        export_list : list
            The list of variables to export. If None, the default list will be
            used. Default is None.

        Returns
        -------
        list
            Validated export list.
        """
        standard_output = set(
            {
                "apogee",
                "apogee_time",
                "apogee_x",
                "apogee_y",
                "t_final",
                "x_impact",
                "y_impact",
                "impact_velocity",
                "initial_stability_margin",
                "out_of_rail_stability_margin",
                "out_of_rail_time",
                "out_of_rail_velocity",
                "max_mach_number",
                "frontal_surface_wind",
                "lateral_surface_wind",
            }
        )
        # NOTE: this list needs to be updated with Flight numerical properties
        #       example: You added the property 'inclination' to Flight.
        #       But don't add other types.
        can_be_exported = set(
            {
                "inclination",
                "heading",
                "effective1rl",
                "effective2rl",
                "out_of_rail_time",
                "out_of_rail_time_index",
                "out_of_rail_state",
                "out_of_rail_velocity",
                "rail_button1_normal_force",
                "max_rail_button1_normal_force",
                "rail_button1_shear_force",
                "max_rail_button1_shear_force",
                "rail_button2_normal_force",
                "max_rail_button2_normal_force",
                "rail_button2_shear_force",
                "max_rail_button2_shear_force",
                "out_of_rail_static_margin",
                "apogee_state",
                "apogee_time",
                "apogee_x",
                "apogee_y",
                "apogee",
                "x_impact",
                "y_impact",
                "z_impact",
                "impact_velocity",
                "impact_state",
                "parachute_events",
                "apogee_freestream_speed",
                "final_static_margin",
                "frontal_surface_wind",
                "initial_static_margin",
                "initial_stability_margin",
                "initial_stability_margin_yaw",
                "out_of_rail_stability_margin",
                "out_of_rail_stability_margin_yaw",
                "max_stability_margin",
                "max_stability_margin_yaw",
                "min_stability_margin",
                "min_stability_margin_yaw",
                "lateral_surface_wind",
                "max_acceleration",
                "max_acceleration_time",
                "max_dynamic_pressure_time",
                "max_dynamic_pressure",
                "max_mach_number_time",
                "max_mach_number",
                "max_reynolds_number_time",
                "max_reynolds_number",
                "max_speed_time",
                "max_speed",
                "max_total_pressure_time",
                "max_total_pressure",
                "t_final",
            }
        )
        if export_list:
            for attr in set(export_list):
                if not isinstance(attr, str):
                    raise TypeError("Variables in export_list must be strings.")

                # Checks if attribute is not valid
                if attr not in can_be_exported:
                    raise ValueError(
                        f"Attribute '{attr}' can not be exported. Check export_list."
                    )
        else:
            # No export list provided, using default list instead.
            export_list = standard_output

        return export_list

    def _check_data_collector(self, data_collector):
        """Check if data collector provided is a valid

        Parameters
        ----------
        data_collector : dict
            A dictionary whose keys are the names of the exported variables
            and the values are callback functions that receive a Flight object
            and returns a value of that variable
        """

        if data_collector is not None:
            if not isinstance(data_collector, dict):
                raise ValueError(
                    "Invalid 'data_collector' argument! "
                    "It must be a dict of callback functions."
                )

            for key, callback in data_collector.items():
                if key in self.export_list:
                    raise ValueError(
                        "Invalid 'data_collector' key! "
                        f"Variable names overwrites 'export_list' key '{key}'."
                    )
                if key in _ROW_METADATA:
                    raise ValueError(
                        f"Invalid 'data_collector' key '{key}'! The study "
                        f"writes it on every row after the collectors run, so "
                        f"a collector cannot use that name."
                    )
                if not callable(callback):
                    raise ValueError(
                        f"Invalid value in 'data_collector' for key '{key}'! "
                        "Values must be python callables (callback functions)."
                    )

    @property
    def input_file(self):
        """String representing the filepath of the input file"""
        return self._input_file

    @input_file.setter
    def input_file(self, value):
        """
        Setter for input_file. Sets/updates inputs_log.

        Parameters
        ----------
        value : str
            The filepath of the input file.

        Returns
        -------
        None
        """
        self._input_file = value
        self.set_inputs_log()

    @property
    def output_file(self):
        """String representing the filepath of the output file"""
        return self._output_file

    @output_file.setter
    def output_file(self, value):
        """
        Setter for output_file. Sets/updates outputs_log, num_of_loaded_sims,
        results, and processed_results.

        Parameters
        ----------
        value : str
            The filepath of the output file.

        Returns
        -------
        None
        """
        self._output_file = value
        self.set_outputs_log()
        self.set_num_of_loaded_sims()
        self.set_results()
        self.set_processed_results()

    @property
    def error_file(self):
        """String representing the filepath of the error file"""
        return self._error_file

    @error_file.setter
    def error_file(self, value):
        """
        Setter for error_file. Sets/updates errors_log.

        Parameters
        ----------
        value : str
            The filepath of the error file.

        Returns
        -------
        None
        """
        self._error_file = value
        self.set_errors_log()

    # File format helpers

    @staticmethod
    def _detect_file_format(filepath):
        """Detect file format from the file extension.

        Parameters
        ----------
        filepath : str or Path
            Path to the file.

        Returns
        -------
        str
            One of ``"jsonl"``, ``"csv"``, or ``"json"``.

        Raises
        ------
        ValueError
            If the file extension is not supported.
        """
        suffix = Path(filepath).suffix.lower()
        format_map = {".txt": "jsonl", ".csv": "csv", ".json": "json"}
        if suffix not in format_map:
            raise ValueError(
                f"Unsupported file extension '{suffix}'. "
                "Expected '.txt', '.csv', or '.json'."
            )
        return format_map[suffix]

    @staticmethod
    def _parse_csv_value(value):
        """Parse a string value from a CSV cell into its appropriate type.

        Parameters
        ----------
        value : str
            The raw string value from the CSV cell.

        Returns
        -------
        int, float, dict, list, or str
            The parsed value in its appropriate Python type.
        """
        if value == "":
            return value
        # Try parsing JSON objects/arrays
        if value.startswith(("{", "[")):
            try:
                return json.loads(value)
            except (json.JSONDecodeError, ValueError):
                pass
        # Try numeric types
        try:
            int_val = int(value)
            # Ensure the string was truly an integer (not "1.0")
            if str(int_val) == value:
                return int_val
        except ValueError:
            pass
        try:
            return float(value)
        except ValueError:
            pass
        return value

    def _read_log_file(self, filepath):
        """Read a log file in any supported format and return a list of dicts.

        Parameters
        ----------
        filepath : str or Path
            Path to the log file. Format is detected from the extension.

        Returns
        -------
        list of dict
            A list of dictionaries, one per simulation record.
        """
        fmt = self._detect_file_format(filepath)
        result = []
        with open(filepath, mode="r", encoding="utf-8") as f:
            if fmt == "jsonl":
                for line in f:
                    line = line.strip()
                    if line:
                        result.append(json.loads(line))
            elif fmt == "json":
                content = f.read().strip()
                if content:
                    result = json.loads(content)
            elif fmt == "csv":
                reader = csv.DictReader(f)
                for row in reader:
                    result.append({k: self._parse_csv_value(v) for k, v in row.items()})
        return result

    @staticmethod
    def _write_log_to_csv(log_data, filepath, flatten=False):
        """Write a list of dicts to a CSV file.

        Parameters
        ----------
        log_data : list of dict
            The data to write. Each dict is one row.
        filepath : str or Path
            Output file path.
        flatten : bool, optional
            If True, non-scalar columns (dicts, lists) are omitted.
            If False (default), non-scalar values are serialized as JSON
            strings in the CSV cells.

        Raises
        ------
        ValueError
            If ``log_data`` is empty.
        """
        if not log_data:
            raise ValueError(
                "No data to export. Run a simulation first or import existing data."
            )
        # Collect all keys preserving insertion order
        all_keys = list(dict.fromkeys(k for row in log_data for k in row))

        if flatten:
            # Identify scalar-only keys
            scalar_keys = []
            for key in all_keys:
                if all(not isinstance(row.get(key), (dict, list)) for row in log_data):
                    scalar_keys.append(key)
            fieldnames = scalar_keys
        else:
            fieldnames = all_keys

        with open(filepath, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for row in log_data:
                csv_row = {}
                for key in fieldnames:
                    value = row.get(key, "")
                    if isinstance(value, (dict, list)):
                        csv_row[key] = json.dumps(value)
                    else:
                        csv_row[key] = value
                writer.writerow(csv_row)

    def _write_log_to_json(self, log_data, filepath):
        """Write a list of dicts to a JSON file as a proper JSON array.

        Parameters
        ----------
        log_data : list of dict
            The data to write. Each dict becomes one element of the array.
        filepath : str or Path
            Output file path.

        Raises
        ------
        ValueError
            If ``log_data`` is empty.
        """
        if not log_data:
            raise ValueError(
                "No data to export. Run a simulation first or import existing data."
            )
        with open(filepath, mode="w", encoding="utf-8") as f:
            json.dump(log_data, f, cls=RocketPyEncoder, indent=2)

    # Setters for post simulation attributes

    def set_inputs_log(self):
        """
        Sets inputs_log from a file into an attribute for easy access.
        Supports .txt (JSONL), .csv, and .json file formats. When every row
        records a simulation index, the rows are sorted by it.

        Returns
        -------
        None
        """
        self.inputs_log = _in_simulation_order(self._read_log_file(self.input_file))

    def set_outputs_log(self):
        """
        Sets outputs_log from a file into an attribute for easy access.
        Supports .txt (JSONL), .csv, and .json file formats. When every row
        records a simulation index, the rows are sorted by it.

        Returns
        -------
        None
        """
        self.outputs_log = _in_simulation_order(self._read_log_file(self.output_file))

    def set_errors_log(self):
        """
        Sets errors_log from a file into an attribute for easy access.
        Supports .txt (JSONL), .csv, and .json file formats.

        Returns
        -------
        None
        """
        self.errors_log = self._read_log_file(self.error_file)

    def set_num_of_loaded_sims(self):
        """
        Determines the number of simulations loaded from output_file being
        currently used. Supports .txt (JSONL), .csv, and .json formats.

        Returns
        -------
        None
        """
        fmt = self._detect_file_format(self.output_file)
        with open(self.output_file, mode="r", encoding="utf-8") as outputs:
            # Blank lines are skipped, as in _read_log_file
            if fmt == "jsonl":
                self.num_of_loaded_sims = sum(1 for line in outputs if line.strip())
            elif fmt == "csv":
                # DictReader consumes the header row and skips blank rows
                self.num_of_loaded_sims = sum(1 for _ in csv.DictReader(outputs))
            elif fmt == "json":
                content = outputs.read().strip()
                if content:
                    self.num_of_loaded_sims = len(json.loads(content))
                else:
                    self.num_of_loaded_sims = 0

    def set_results(self):
        """
        Monte Carlo results organized in a dictionary where the keys are the
        names of the saved attributes, and the values are lists with all the
        result numbers of the respective attributes. For instance:

            .. code-block:: python

                {
                    'apogee': [1000, 1001, 1002, ...],
                    'max_speed': [100, 101, 102, ...],
                }

        Returns
        -------
        None
        """
        self.results = {}
        for result in self.outputs_log:
            for key, value in result.items():
                if key in _ROW_METADATA:
                    continue
                if key in self.results:
                    self.results[key].append(value)
                else:
                    self.results[key] = [value]

    def set_processed_results(self):
        """
        Create summary statistics for scalar, real-valued results.

        Structured and non-numeric results remain available in ``results``.
        Their entry in ``processed_results`` contains five ``None`` values
        because a scalar mean, median, standard deviation, and prediction
        interval are not defined for those values.

        Returns
        -------
        None
        """
        self.processed_results = {}
        for result, values in self.results.items():
            if not values or not all(
                isinstance(value, Real) and not isinstance(value, (bool, np.bool_))
                for value in values
            ):
                self.processed_results[result] = (None, None, None, None, None)
                continue

            mean = np.mean(values)
            stdev = np.std(values)
            pi_low = np.quantile(values, 0.025)
            pi_high = np.quantile(values, 0.975)
            median = np.median(values)
            self.processed_results[result] = (mean, median, stdev, pi_low, pi_high)

    # Import methods

    def import_outputs(self, filename=None):
        """
        Import Monte Carlo results from a file and save it into a dictionary.
        Supports .txt (JSONL), .csv, and .json file formats.

        Parameters
        ----------
        filename : str, optional
            Name or directory path to the file to be imported. If none,
            self.filename will be used with the default .outputs.txt suffix.
            Files with .csv or .json extensions are also accepted.

        Returns
        -------
        None

        Notes
        -----
        Notice that you can import the outputs, inputs, and errors from a
        file without the need to run simulations. You can use previously saved
        files to process and analyze the results, and a ``.txt`` one to continue
        a simulation. A ``.csv`` or ``.json`` is read-only here: ``simulate``
        writes JSONL and refuses to run over a file it could not read back.
        """
        filepath = filename if filename else self.filename.with_suffix(".outputs.txt")

        try:
            with open(filepath, "r+", encoding="utf-8"):
                self.output_file = filepath
        except FileNotFoundError:
            with open(filepath, "w+", encoding="utf-8"):
                self.output_file = filepath

        print(
            f"A total of {self.num_of_loaded_sims} simulation results were "
            f"loaded from: {self.output_file}"
        )

    def import_inputs(self, filename=None):
        """
        Import Monte Carlo inputs from a file and save it into a dictionary.
        Supports .txt (JSONL), .csv, and .json file formats.

        Parameters
        ----------
        filename : str, optional
            Name or directory path to the file to be imported. If none,
            self.filename will be used with the default .inputs.txt suffix.
            Files with .csv or .json extensions are also accepted.

        Returns
        -------
        None
        """
        filepath = filename if filename else self.filename.with_suffix(".inputs.txt")

        try:
            with open(filepath, "r+", encoding="utf-8"):
                self.input_file = filepath
        except FileNotFoundError:
            with open(filepath, "w+", encoding="utf-8"):
                self.input_file = filepath

        print(f"The following input file was imported: {self.input_file}")

    def import_errors(self, filename=None):
        """
        Import Monte Carlo errors from a file and save it into a dictionary.
        Supports .txt (JSONL), .csv, and .json file formats.

        Parameters
        ----------
        filename : str, optional
            Name or directory path to the file to be imported. If none,
            self.filename will be used with the default .errors.txt suffix.
            Files with .csv or .json extensions are also accepted.

        Returns
        -------
        None
        """
        filepath = filename if filename else self.filename.with_suffix(".errors.txt")

        try:
            with open(filepath, "r+", encoding="utf-8"):
                self.error_file = filepath
        except FileNotFoundError:
            with open(filepath, "w+", encoding="utf-8"):
                self.error_file = filepath

        print(f"The following error file was imported: {self.error_file}")

    def import_results(self, filename=None):
        """
        Import Monte Carlo results from a file and save it into a dictionary.

        Parameters
        ----------
        filename : str, optional
            Name or directory path to the file to be imported. If ``None``,
            self.filename will be used.

        Returns
        -------
        None
        """
        self.import_outputs(filename=filename)
        self.import_inputs(filename=filename)
        self.import_errors(filename=filename)

    # Export methods

    def export_ellipses_to_kml(  # pylint: disable=too-many-statements
        self,
        filename,
        origin_lat=None,
        origin_lon=None,
        type="all",  # TODO: Don't use "type" as a parameter name, it's a reserved word  # pylint: disable=redefined-builtin
        resolution=100,
        colors=("ffff0000", "ff00ff00"),  # impact, apogee
    ):
        """
        Generates a KML file with the ellipses on the impact point, which can be
        used to visualize the dispersion ellipses on Google Earth.

        Parameters
        ----------
        filename : str
            Name to the KML exported file.
        origin_lat : float, optional
            Latitude coordinate of Ellipses' geometric center, in degrees. If
            ``None``, defaults to the ``Environment``'s own latitude (not a
            center declared in ``StochasticEnvironment``; pass other centers
            explicitly). Must be provided together with ``origin_lon`` or
            omitted together.
        origin_lon : float, optional
            Longitude coordinate of Ellipses' geometric center, in degrees. If
            ``None``, defaults to the ``Environment``'s own longitude (not a
            center declared in ``StochasticEnvironment``; pass other centers
            explicitly). Must be provided together with ``origin_lat`` or
            omitted together.
        type : str, optional
            Type of ellipses to be exported. Options are: 'all', 'impact' and
            'apogee'. Default is 'all', it exports both apogee and impact ellipses.
        resolution : int, optional
            Number of points to be used to draw the ellipse. Default is 100. You
            can increase this number to make the ellipse smoother, but it will
            increase the file size. It is recommended to keep it below 1000.
        colors : tuple[str, str], optional
            Colors of the ellipses. Default is ['ffff0000', 'ff00ff00'], which
            are blue and green, respectively. The first element is the color of
            the impact ellipses, and the second element is the color of the
            apogee. The colors are in hexadecimal format (aabbggrr).

        Returns
        -------
        None

        Raises
        ------
        KeyError
            If a requested set is not in the results.
        ValueError
            If ``type`` is invalid, if only one of ``origin_lat`` and
            ``origin_lon`` is given, or if a requested set has fewer than two
            points.

        Notes
        -----
        - For further understanding on .kml files, see the official documentation:\
            https://developers.google.com/kml/documentation/kmlreference
        - You can set a pair of origin coordinates different from the launch site\
            to visualize the dispersion as if the rocket was launched from that\
            point. This is useful to visualize the dispersion ellipses in a\
            different location. However, this approach is not accurate for\
            large distances offsets, as the atmospheric conditions may change.
        """
        # Retrieve monte carlo data por apogee and impact XY position
        if type not in ["all", "impact", "apogee"]:
            raise ValueError("Invalid type. Options are 'all', 'impact' and 'apogee'")

        if (origin_lat is None) != (origin_lon is None):
            raise ValueError(
                "Both origin_lat and origin_lon must be provided, or neither."
            )
        if origin_lat is None and origin_lon is None:
            origin_lat = self.environment._nominal("latitude")
            origin_lon = self.environment._nominal("longitude")

        # The set that is not exported gets no ellipses.
        ellipses_data = {"n_impact": [], "n_apogee": []}
        if type in ["all", "apogee"]:
            try:
                ellipses_data["apogee_x"] = np.array(self.results["apogee_x"])
                ellipses_data["apogee_y"] = np.array(self.results["apogee_y"])
            except KeyError as e:
                raise KeyError(
                    "No apogee data found. The ellipses were not exported."
                ) from e
            ellipses_data["n_apogee"] = [1, 2, 3]

        if type in ["all", "impact"]:
            try:
                ellipses_data["impact_x"] = np.array(self.results["x_impact"])
                ellipses_data["impact_y"] = np.array(self.results["y_impact"])
            except KeyError as e:
                raise KeyError(
                    "No impact data found. The ellipses were not exported."
                ) from e
            ellipses_data["n_impact"] = [1, 2, 3]

        for name in ("apogee", "impact"):
            # The covariance of fewer than two points is nan.
            if ellipses_data[f"n_{name}"] and len(ellipses_data[f"{name}_x"]) < 2:
                raise ValueError(
                    f"At least two {name} points are needed to export the ellipses."
                )

        impact_ellipses, apogee_ellipses = generate_monte_carlo_ellipses(
            **ellipses_data
        )

        kml = simplekml.Kml()

        ellipses_to_export = [
            (f"{label} Ellipse {i}", color, ellipse)
            for label, color, ellipses in (
                ("Impact", colors[0], impact_ellipses),  # default is blue
                ("Apogee", colors[1], apogee_ellipses),  # default is green
            )
            for i, ellipse in enumerate(ellipses, start=1)
        ]
        for name, ellipse_color, ellipse in ellipses_to_export:
            coordinates = generate_monte_carlo_ellipses_coordinates(
                [ellipse], origin_lat, origin_lon, resolution=resolution
            )[0]
            points = [(lon, lat) for lat, lon in coordinates]
            points += points[:1]  # a KML ring ends on its first point

            mult_ell = kml.newmultigeometry(name=name)
            mult_ell.newpolygon(
                outerboundaryis=points,
                name=name,
            )
            # Setting ellipse style
            mult_ell.tessellate = 1
            mult_ell.visibility = 1
            mult_ell.style.linestyle.color = ellipse_color
            mult_ell.style.linestyle.width = 3
            mult_ell.style.polystyle.color = simplekml.Color.changealphaint(
                80, ellipse_color
            )

        kml.newpoint(
            name="Launch Pad",
            coords=[(origin_lon, origin_lat)],
            description="Flight initial position",
        )

        kml.save(filename)

    def info(self):
        """
        Print information about the Monte Carlo simulation.

        Returns
        -------
        None
        """
        self.prints.all()

    def all_info(self):
        """
        Print and plot information about the Monte Carlo simulation and its results.

        Returns
        -------
        None
        """
        self.info()
        self.plots.ellipses()
        self.plots.all()

    def compare_info(self, other_monte_carlo):
        """
        Prints the comparison of the information  of the Monte Carlo simulation
        against the information of another Monte Carlo simulation.
        Parameters
        ----------
        other_monte_carlo : MonteCarlo
            MonteCarlo object which the current one will be compared to.
        Returns
        -------
        None
        """
        self.prints.print_comparison(other_monte_carlo)

    def compare_plots(self, other_monte_carlo):
        """
        Plots the comparison of the information of the Monte Carlo simulation
        against the information of another Monte Carlo simulation.
        Parameters
        ----------
        other_monte_carlo : MonteCarlo
            MonteCarlo object which the current one will be compared to.
        Returns
        -------
        None
        """
        self.plots.plot_comparison(other_monte_carlo)

    def compare_ellipses(self, other_monte_carlo, **kwargs):
        """
        Plots the comparison of the ellipses of the Monte Carlo simulation
        against the ellipses of another Monte Carlo simulation.
        Parameters
        ----------
        other_monte_carlo : MonteCarlo
            MonteCarlo object which the current one will be compared to.
        Returns
        -------
        None
        """
        self.plots.ellipses_comparison(other_monte_carlo, **kwargs)

    # CSV and JSON export methods

    def export_outputs_to_csv(self, filename):
        """Export simulation outputs to a CSV file.

        Each row represents one simulation. All output values are scalar,
        so the CSV is directly usable in spreadsheet applications.

        Parameters
        ----------
        filename : str
            Path to the output CSV file.

        Raises
        ------
        ValueError
            If no output data is available to export.
        """
        self._write_log_to_csv(self.outputs_log, filename)

    def export_outputs_to_json(self, filename):
        """Export simulation outputs to a JSON file as an array of objects.

        Parameters
        ----------
        filename : str
            Path to the output JSON file.

        Raises
        ------
        ValueError
            If no output data is available to export.
        """
        self._write_log_to_json(self.outputs_log, filename)

    def export_inputs_to_csv(self, filename, flatten=False):
        """Export simulation inputs to a CSV file.

        Parameters
        ----------
        filename : str
            Path to the output CSV file.
        flatten : bool, optional
            If True, columns with non-scalar values (dicts, lists) are
            omitted from the CSV. If False (default), non-scalar values
            are serialized as JSON strings within the CSV cells.

        Raises
        ------
        ValueError
            If no input data is available to export.
        """
        self._write_log_to_csv(self.inputs_log, filename, flatten=flatten)

    def export_inputs_to_json(self, filename):
        """Export simulation inputs to a JSON file as an array of objects.

        Parameters
        ----------
        filename : str
            Path to the output JSON file.

        Raises
        ------
        ValueError
            If no input data is available to export.
        """
        self._write_log_to_json(self.inputs_log, filename)

    def export_errors_to_csv(self, filename, flatten=False):
        """Export simulation errors to a CSV file.

        Parameters
        ----------
        filename : str
            Path to the output CSV file.
        flatten : bool, optional
            If True, columns with non-scalar values (dicts, lists) are
            omitted from the CSV. If False (default), non-scalar values
            are serialized as JSON strings within the CSV cells.

        Raises
        ------
        ValueError
            If no error data is available to export.
        """
        self._write_log_to_csv(self.errors_log, filename, flatten=flatten)

    def export_errors_to_json(self, filename):
        """Export simulation errors to a JSON file as an array of objects.

        Parameters
        ----------
        filename : str
            Path to the output JSON file.

        Raises
        ------
        ValueError
            If no error data is available to export.
        """
        self._write_log_to_json(self.errors_log, filename)


# Prompt enough to notice a dead worker, cheap enough over a run of hours.
_JOIN_POLL_SECONDS = 0.2
_SHUTDOWN_GRACE_SECONDS = 5.0


def _ended_badly(worker):
    """Whether a worker has stopped, and stopped for the wrong reason."""
    return worker.exitcode not in (None, 0)


def _a_failure_was_reported(error_event):
    """Whether a worker has said it failed, false if it cannot be asked."""
    with suppress(*_MANAGER_IS_GONE):
        return error_event.is_set()
    return False


def _wait_for_the_workers(processes, seconds):
    """Join every worker against one shared deadline, not one each.

    Monotonic, since a clock correction would move a wall-clock deadline.
    """
    deadline = monotonic() + seconds
    for worker in processes:
        worker.join(timeout=max(0.0, deadline - monotonic()))


def _stop_the_workers_still_running(processes, error_event, grace_period):
    """Ask the rest to stop, end what cannot, kill what outlives that.

    Asked first because a worker between simulations reads the event and leaves
    with its logs intact. One blocked on a lock its dead sibling was holding
    never reaches that check. Terminate runs no handlers, so it comes second,
    and a worker can still ignore it.
    """
    with suppress(_MANAGER_IS_GONE):
        error_event.set()
    _wait_for_the_workers(processes, grace_period)

    for worker in processes:
        if worker.is_alive():
            worker.terminate()
    _wait_for_the_workers(processes, grace_period)

    for worker in processes:
        if worker.is_alive():
            worker.kill()
    _wait_for_the_workers(processes, grace_period)


def _join_the_workers(processes, error_event, grace_period=_SHUTDOWN_GRACE_SECONDS):
    """Wait for the workers, and stop once one of them has failed.

    A reported failure ends the wait as well as a bad exit code, since a
    worker that reports one leaves cleanly and says nothing through its exit
    status. Its siblings read the event between simulations, but one blocked
    on a lock nobody owns never reaches that check, and the run is already
    short a simulation either way, so the wait is bounded here rather than
    left to them. The reported path gets the longer grace: those siblings are
    working, not stuck.

    Slowness alone ends nothing. With no failure reported a healthy worker is
    given as long as it needs.
    """
    while any(worker.is_alive() for worker in processes):
        for worker in processes:
            worker.join(timeout=_JOIN_POLL_SECONDS)
        if any(_ended_badly(worker) for worker in processes):
            _stop_the_workers_still_running(processes, error_event, grace_period)
            return
        if _a_failure_was_reported(error_event):
            _stop_the_workers_still_running(
                processes, error_event, _REPORTED_FAILURE_GRACE_SECONDS
            )
            return


def _worker_failure_record(where, details, inputs_json=""):
    """A row saying what failed, and what the simulation had drawn so far.

    The inputs alone left the error file with no stage and no traceback, which
    is what the caller is sent there to read.
    """
    record = {"index": None, "stage": where, "error": details}
    with suppress(ValueError):
        drawn = json.loads(inputs_json)
        if isinstance(drawn, dict):
            record["index"] = drawn.get("index")
            record["inputs"] = drawn
    return json.dumps(record) + "\n"


def _indices_a_log_holds(path):
    """Every index a log records, in order, and ``None`` for a row it cannot."""
    found = []
    with open(path, "r", encoding="utf-8") as recorded:
        for line in recorded:
            if not line.strip():
                continue
            try:
                index = json.loads(line)["index"]
            except (ValueError, KeyError, TypeError):
                found.append(None)
                continue
            usable = (
                isinstance(index, int) and not isinstance(index, bool) and index >= 0
            )
            found.append(index if usable else None)
    return found


def _indices_to_run(completed, target):
    """Every index below ``target`` that ``completed`` does not hold.

    One rule for every checkpoint: seeded, legacy one-based, or with holes.
    """
    return [index for index in range(target) if index not in completed]


def _refuse_logs_missing_a_simulation(input_file, output_file, expected):
    """Require paired logs holding exactly the ``expected`` indices, once each,
    in the same order. ``expected`` is the checkpoint plus what this run planned.
    """
    expected = set(expected)
    recorded = {}
    for label, path in (("input", input_file), ("output", output_file)):
        found = _indices_a_log_holds(path)
        recorded[label] = found
        held = set(found)
        if None in held:
            raise RuntimeError(
                f"The run is incomplete: the {label} log has rows that cannot "
                f"be read, so what it holds cannot be established."
            )
        if len(found) != len(held):
            raise RuntimeError(
                f"The run is incomplete: the {label} log records "
                f"{len(found) - len(held)} simulation(s) more than once."
            )
        missing = sorted(expected - held)
        if missing:
            raise RuntimeError(
                f"The run is incomplete: the {label} log is missing "
                f"{len(missing)} of {len(expected)} simulations, the first being "
                f"{missing[0]}."
            )
        strays = sorted(held - expected)
        if strays:
            raise RuntimeError(
                f"The run is incomplete: the {label} log numbers a simulation "
                f"{strays[0]} that neither the checkpoint nor this run holds, so "
                f"what it records is not the study that was asked for."
            )

    if recorded["input"] != recorded["output"]:
        raise RuntimeError(
            "The run is incomplete: the input and output logs do not record "
            "the same simulations in the same order. A record is written to "
            "both under one lock, so they hold two different runs."
        )


def _refuse_a_worker_that_did_not_finish(processes):
    """Raise if any worker left without exiting cleanly.

    A negative code is the signal that ended it, ``None`` one still running.
    """
    unfinished = [
        f"worker {position} with exit code {process.exitcode}"
        for position, process in enumerate(processes)
        if process.exitcode != 0
    ]
    if not unfinished:
        return
    raise RuntimeError(
        f"The run is incomplete: {', '.join(unfinished)}. A worker that ends "
        "this way records nothing and cannot say why, so the simulations it "
        "held are missing from the results."
    )


def _import_multiprocess():
    """Import the necessary modules and submodules for the
    multiprocess library.

    Returns
    -------
    tuple
        Tuple containing the imported modules.
    """
    multiprocess = import_optional_dependency("multiprocess")
    managers = import_optional_dependency("multiprocess.managers")

    return multiprocess, managers


def _create_multiprocess_manager(multiprocess, managers):
    """Creates a manager for the multiprocess control of the
    Monte Carlo simulation.

    Parameters
    ----------
    multiprocess : module
        Multiprocess module.
    managers : module
        Managing submodules of the multiprocess module.

    Returns
    -------
    MonteCarloManager
        Subclass of BaseManager with the necessary classes registered.
    """

    class MonteCarloManager(managers.BaseManager):
        """Custom manager for shared objects in the Monte Carlo simulation."""

        def __init__(self):
            super().__init__()
            self.register("Lock", multiprocess.Lock)
            self.register("Queue", multiprocess.Queue)
            self.register("Event", multiprocess.Event)
            self.register("_SimMonitor", _SimMonitor)

    return MonteCarloManager()


class _SimMonitor:
    """Class to monitor the simulation progress and display the status."""

    _last_print_len = 0

    def __init__(self, indices, exported_before, start_time):
        self._indices = list(indices)
        self._next = 0
        self.n_simulations = len(self._indices)
        self.exported_before = exported_before
        self.start_time = start_time
        self.completed_count = 0
        self._claim = threading.Lock()  # proxy calls run in the manager

    def claim_next_index(self):
        """The next index to run, or None once every one has been claimed.

        One call, because a separate check and increment let two workers both
        see the last slot free and then claim an index each past the end.
        """
        with self._claim:
            if self._next >= self.n_simulations:
                return None
            self._next += 1
            return self._indices[self._next - 1]

    def print_update_status(self):
        """Prints a message on the same line as the previous one and replaces
        the previous message with the new one, deleting the extra characters
        from the previous message. This method increments the completed_count
        to track how many simulations have finished (thread-safe when called
        within a mutex-protected section).

        Returns
        -------
        None
        """
        self.completed_count += 1

        average_time = (time() - self.start_time) / self.completed_count
        remaining = self.n_simulations - self.completed_count
        estimated_time = int(remaining * average_time)

        msg = f"Iterations completed: {self.completed_count:06d}"
        msg += f" | Average Time per Iteration: {average_time:.3f} s"
        msg += f" | Estimated time left: {estimated_time} s"

        _SimMonitor.reprint(msg, end="\r", flush=True)

    def print_final_status(self):
        """Prints the final status of the simulation."""
        print()
        msg = f"Completed {self.completed_count} iterations."
        msg += (
            f" In total, {self.exported_before + self.completed_count} "
            "simulations are exported.\n"
        )
        msg += f"Total wall time: {time() - self.start_time:.1f} s"
        _SimMonitor.reprint(msg, end="\n", flush=True)

    @staticmethod
    def reprint(msg, end="\n", flush=True):
        """Prints a message replacing the previous line to avoid cluttering
        the terminal output during concurrent simulation progress updates.

        Parameters
        ----------
        msg : str
            Message to be printed.
        end : str, optional
            String appended after the message. Default is a new line.
        flush : bool, optional
            If True, the output is flushed. Default is True.

        Returns
        -------
        None
        """
        padding = ""
        if len(msg) < _SimMonitor._last_print_len:
            padding = " " * (_SimMonitor._last_print_len - len(msg))
        print(msg + padding, end=end, flush=flush)
        _SimMonitor._last_print_len = len(msg)
