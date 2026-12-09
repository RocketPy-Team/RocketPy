"""Defines a custom JSON encoder for RocketPy objects."""

import json
import warnings
from datetime import datetime
from importlib import import_module

import numpy as np

from rocketpy.mathutils.function import Function
from rocketpy.plots.flight_plots import _FlightPlots
from rocketpy.prints.flight_prints import _FlightPrints
from rocketpy.simulation.events.views import sensor_positions
from rocketpy.simulation.helpers.dynamics import FULL_POST_PROCESS_VARS
from rocketpy.simulation.flight_data_exporter import FlightDataExporter
from rocketpy.simulation.solution import Solution, _ResultsDict


class RocketPyEncoder(json.JSONEncoder):
    """Custom JSON encoder for RocketPy objects. It defines how to encode
    different types of objects to a JSON supported format.
    """

    def __init__(self, *args, **kwargs):
        """Initializes the encoder with parameter options.

        Parameters
        ----------
        *args : tuple
            Positional arguments to pass to the parent class.
        **kwargs : dict
            Keyword arguments to configure the encoder. The following
            options are available:
            - include_outputs: bool, whether to include simulation outputs.
              Default is False.
            - include_function_data: bool, whether to include Function
              data in the encoding. If False, Functions will be encoded by their
              ``__repr__``. This is useful for reducing the size of the outputs,
              but it prevents full restoration of the object upon decoding.
              Default is True.
            - discretize: bool, whether to discretize Functions whose source
              are callables. If True, the accuracy of the decoding may be reduced.
              Default is False.
            - allow_pickle: bool, whether to pickle callable objects. If
              False, callable sources (such as user-defined functions, parachute
              triggers or simulation callable outputs) will have their name
              stored instead of the function itself. This is useful for
              reducing the size of the outputs, but it prevents full restoration
              of the object upon decoding.
              Default is True.
        """
        self.include_outputs = kwargs.pop("include_outputs", False)
        self.include_function_data = kwargs.pop("include_function_data", True)
        self.discretize = kwargs.pop("discretize", False)
        self.allow_pickle = kwargs.pop("allow_pickle", True)
        super().__init__(*args, **kwargs)

    def default(self, o):
        if isinstance(o, np.generic):
            return o.item()
        elif isinstance(o, np.ndarray):
            return o.tolist()
        elif isinstance(o, np.random.SeedSequence):
            # Sensor seeds (and other RNGs) may hold a SeedSequence. Encode its
            # reconstructible state so JSON dump does not raise TypeError.
            encoding = {
                "entropy": o.entropy,
                "spawn_key": list(o.spawn_key),
                "n_children_spawned": int(o.n_children_spawned),
                "pool_size": int(o.pool_size),
            }
            encoding["signature"] = get_class_signature(o)
            return encoding
        elif isinstance(o, datetime):
            return [o.year, o.month, o.day, o.hour]
        elif isinstance(o, Solution):
            # A Solution is iterable, so it has to be encoded from its own
            # to_dict before the generic iterable branch below would flatten it
            # into bare rows and lose which states each flight phase integrated.
            return self._encode_by_to_dict(o)
        elif hasattr(o, "__iter__") and not isinstance(o, str):
            return list(o)
        elif isinstance(o, Function):
            if not self.include_function_data:
                return str(o)
            else:
                encoding = o.to_dict(
                    include_outputs=self.include_outputs,
                    discretize=self.discretize,
                    allow_pickle=self.allow_pickle,
                )
                encoding["signature"] = get_class_signature(o)
                return encoding
        elif hasattr(o, "to_dict"):
            return self._encode_by_to_dict(o)

        elif hasattr(o, "__dict__"):
            encoding = remove_circular_references(o.__dict__)

            if "rocketpy" in o.__class__.__module__:
                encoding["signature"] = get_class_signature(o)

            return encoding
        else:
            return super().default(o)

    def _encode_by_to_dict(self, o):
        """Encode an object from its ``to_dict``, stamped with its class.

        The stamp is what lets :class:`RocketPyDecoder` find the class again
        and rebuild the object through its ``from_dict``.
        """
        encoding = o.to_dict(
            include_outputs=self.include_outputs,
            discretize=self.discretize,
            allow_pickle=self.allow_pickle,
        )
        encoding = remove_circular_references(encoding)
        encoding["signature"] = get_class_signature(o)

        return encoding


class RocketPyDecoder(json.JSONDecoder):
    """Custom JSON decoder for RocketPy objects. It defines how to decode
    different types of objects from a JSON supported format."""

    def __init__(self, *args, **kwargs):
        self.resimulate = kwargs.pop("resimulate", False)
        super().__init__(object_hook=self.object_hook, *args, **kwargs)

    def object_hook(self, obj):
        if "signature" in obj:
            signature = obj.pop("signature")

            try:
                class_ = get_class_from_signature(signature)
                hash_ = signature.get("hash", None)

                if class_ is np.random.SeedSequence:
                    # Cython __init__ has no __code__, so the generic kwargs
                    # path cannot rebuild SeedSequence; restore from state.
                    return np.random.SeedSequence(
                        entropy=obj.get("entropy"),
                        spawn_key=tuple(obj.get("spawn_key", ())),
                        pool_size=obj.get("pool_size", 4),
                        n_children_spawned=obj.get("n_children_spawned", 0),
                    )
                if class_.__name__ == "Flight" and not self.resimulate:
                    return rebuild_minimal_flight(class_, obj, hash_)
                elif hasattr(class_, "from_dict"):
                    new_obj = class_.from_dict(obj)
                    if hash_ is not None:
                        setattr(new_obj, "__rpy_hash", hash_)
                    return new_obj
                else:
                    # Filter keyword arguments
                    kwargs = {
                        key: value
                        for key, value in obj.items()
                        if key in class_.__init__.__code__.co_varnames
                    }
                    new_obj = class_(**kwargs)
                    if hash_ is not None:
                        setattr(new_obj, "__rpy_hash", hash_)
                    return new_obj
            except (ImportError, AttributeError) as exc:
                warnings.warn(
                    "Could not reconstruct a RocketPy object from the stored "
                    f"signature {signature!r}: {exc}. Returning the raw data "
                    "dictionary instead; the loaded object may be incomplete.",
                    stacklevel=2,
                )
                return obj
        else:
            return obj


def rebuild_minimal_flight(class_, obj, hash_):
    """Rebuild a Flight from stored data without resimulating it.

    Parameters
    ----------
    class_ : type
        The Flight class resolved from the stored signature.
    obj : dict
        The decoded data of the Flight object.
    hash_ : str or None
        The stored hash, when the encoder recorded one.

    Returns
    -------
    Flight
        The Flight object with its minimal attributes restored.
    """
    new_flight = class_.__new__(class_)
    new_flight.prints = _FlightPrints(new_flight)
    new_flight.plots = _FlightPlots(new_flight)
    set_minimal_flight_attributes(new_flight, obj)
    if hash_ is not None:
        setattr(new_flight, "__rpy_hash", hash_)
    return new_flight


def set_minimal_flight_attributes(flight, obj):
    attributes = (
        "rocket",
        "env",
        "rail_length",
        "inclination",
        "heading",
        "initial_solution",
        "terminate_on_apogee",
        "max_time",
        "max_time_step",
        "min_time_step",
        "rtol",
        "atol",
        "time_overshoot",
        "name",
        "out_of_rail_time",
        "tip_off_end_time",
        "apogee_time",
        "apogee",
        "parachute_events",
        "impact_state",
        "impact_velocity",
        "x_impact",
        "y_impact",
        "t_final",
        "ax",
        "ay",
        "az",
        "out_of_rail_time_index",
        "function_evaluations",
        "speed",
        "alpha1",
        "alpha2",
        "alpha3",
        "R1",
        "R2",
        "R3",
        "M1",
        "M2",
        "M3",
        "net_thrust",
    )

    # A solution saved by this version has already been rebuilt by the decoder;
    # older saved flights hold a flat list of canonical rows instead. It is
    # restored before the attributes above because the fallbacks below read
    # flight outputs, which are all computed from the solution.
    raw_solution = obj["solution"]
    flight.solution = (
        raw_solution
        if isinstance(raw_solution, Solution)
        else Solution.from_legacy_list(raw_solution)
    )

    for attribute in attributes:
        try:
            setattr(flight, attribute, obj[attribute])
        except KeyError:
            # Manual resolution of new attributes
            if attribute == "net_thrust":
                # Resample the thrust curve onto the flight's time grid without
                # mutating the motor's own thrust Function.
                flight.net_thrust = obj[
                    "rocket"
                ].motor.thrust.set_discrete_based_on_model(
                    flight.speed, mutate_self=False
                )
            elif attribute == "tip_off_end_time":
                # Saved before the tip-off phase existed: there was no window
                flight.tip_off_end_time = flight.out_of_rail_time

    # The solution cannot work out its post-process variables again without
    # the equations of motion, so it gives the histories saved with the flight
    flight.solution._saved_post = {
        name: np.asarray(obj[name].source)
        for name in FULL_POST_PROCESS_VARS
        if isinstance(obj.get(name), Function)
        and isinstance(obj[name].source, np.ndarray)
    }

    # Lower button forces of the tip-off phase, absent from older files
    flight._tip_off_button_forces = obj.get("tip_off_button_forces", [])
    flight.t_initial = flight.initial_solution[0]
    # The events are not saved, so what they recorded is kept with the flight
    flight._records = _ResultsDict(obj.get("records", {}))
    flight._event_outputs = _ResultsDict(obj.get("event_outputs", {}))

    # Integration settings serialized by to_dict. Defaults cover older .rpy
    # files saved before these fields existed.
    flight.equations_of_motion = obj.get("equations_of_motion", "standard")
    flight.ode_solver = obj.get("ode_solver", "LSODA")
    flight.simulation_mode = obj.get("simulation_mode", "6DOF")

    # Controllers, sensors and custom events are derived by Flight.__init__
    # from the (already-decoded) rocket and constructor args; they are not
    # serialized separately. Mirror that derivation here so prints/plots that
    # iterate them work on flights loaded from .rpy files (which bypass
    # __init__).
    flight.controllers = list(flight.rocket.controllers)
    flight._control_owners = flight.rocket.controllables
    flight.sensors = flight.rocket.sensors.get_components()
    flight.sensors_by_name = flight.rocket.sensors_by_name
    flight._sensors_by_key = sensor_positions(
        getattr(flight.rocket, "_sensor_events", ())
    )
    # The surfaces the flight's events switched on or off, with the times,
    # rebuilt for the surfaces of the loaded rocket. A file saved before this
    # was stored has none.
    surfaces = [surface for surface, _ in flight.rocket.aerodynamic_surfaces]
    flight._surface_switches = {}
    for index, time, active in obj.get("surface_switches", ()):
        flight._surface_switches.setdefault(surfaces[index], []).append((time, active))
    # TODO: custom_events are lost when loading from .rpy because they hold
    # user-defined callables that are not currently serialized. Add proper
    # serialization/deserialization for custom_events and restore them here
    # instead of defaulting to an empty list.
    flight.custom_events = []
    flight.exports = FlightDataExporter(flight)


def get_class_signature(obj):
    """Returns the signature of a class so it can be identified on
    decoding. The signature is a dictionary with the module and
    name of the object's class as strings.


    Parameters
    ----------
    obj : object
        Object to get the signature from.

    Returns
    -------
    dict
        Signature of the class.
    """
    class_ = obj.__class__
    name = getattr(class_, "__qualname__", class_.__name__)

    signature = {"module": class_.__module__, "name": name}

    try:
        signature.update({"hash": hash(obj)})
    except TypeError:
        pass

    return signature


def get_class_from_signature(signature):
    """Returns the class from its signature dictionary by
    importing the module and loading the class.

    Parameters
    ----------
    signature : dict
        Signature of the class.

    Returns
    -------
    type
        Class defined by the signature.
    """
    replacement = _REPLACED_CLASSES.get((signature["module"], signature["name"]))
    if replacement is not None:
        module_name, class_name = replacement
        return getattr(import_module(module_name), class_name)

    module = import_module(signature["module"])
    inner_class = None

    for class_ in signature["name"].split("."):
        inner_class = getattr(module, class_)

    return inner_class


# Classes that no longer exist, with the class that loads what they saved.
# _Controller became the public Controller, which loads the function, rate,
# memory and gates it saved.
_REPLACED_CLASSES = {
    (
        "rocketpy.control.controller",
        "_Controller",
    ): ("rocketpy.control.controller", "Controller"),
}


def remove_circular_references(obj_dict):
    """Removes circular references from a dictionary.

    Parameters
    ----------
    obj_dict : dict
        Dictionary to remove circular references from.

    Returns
    -------
    dict
        Dictionary without circular references.
    """
    obj_dict.pop("prints", None)
    obj_dict.pop("plots", None)

    return obj_dict
