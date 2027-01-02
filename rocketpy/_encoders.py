"""Defines a custom JSON encoder for RocketPy objects."""

import json
import sys
import warnings
from datetime import datetime
from importlib import import_module
from inspect import getattr_static

import numpy as np

from rocketpy.mathutils.function import Function
from rocketpy.plots.flight_plots import _FlightPlots
from rocketpy.prints.flight_prints import _FlightPrints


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
            encoding = o.to_dict(
                include_outputs=self.include_outputs,
                discretize=self.discretize,
                allow_pickle=self.allow_pickle,
            )
            encoding = remove_circular_references(encoding)

            encoding["signature"] = get_class_signature(o)

            return encoding

        elif hasattr(o, "__dict__"):
            encoding = remove_circular_references(o.__dict__)

            if "rocketpy" in o.__class__.__module__:
                encoding["signature"] = get_class_signature(o)

            return encoding
        else:
            return super().default(o)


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
            except (ImportError, AttributeError, TypeError) as exc:
                # A constructor outside of RocketPy may not take the saved
                # fields, but in RocketPy's own ones this is a real error
                if (
                    isinstance(exc, TypeError)
                    and signature["module"].split(".")[0] == "rocketpy"
                ):
                    raise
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
        "solution",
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

    for attribute in attributes:
        try:
            setattr(flight, attribute, obj[attribute])
        except KeyError:
            # Manual resolution of new attributes
            if attribute == "net_thrust":
                flight.net_thrust = obj["rocket"].motor.thrust
                flight.net_thrust.set_discrete_based_on_model(flight.speed)
            elif attribute == "tip_off_end_time":
                # Saved before the tip-off phase existed: there was no window
                flight.tip_off_end_time = flight.out_of_rail_time

    # Lower button forces of the tip-off phase, absent from older files
    flight._tip_off_button_forces = obj.get("tip_off_button_forces", [])
    flight.t_initial = flight.initial_solution[0]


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
    """Returns the class from its signature dictionary.

    The signature is read from a file, so only RocketPy classes, subclasses of
    them and ``numpy.random.SeedSequence`` are accepted. Modules outside of
    RocketPy are never imported, so a custom subclass has to be imported before
    the file is loaded.

    Parameters
    ----------
    signature : dict
        Signature of the class.

    Returns
    -------
    type
        Class defined by the signature.

    Raises
    ------
    ImportError
        If the signature is malformed, or the module or the class is not
        accepted.
    """
    if not (
        isinstance(signature, dict)
        and isinstance(signature.get("module"), str)
        and isinstance(signature.get("name"), str)
    ):
        raise ImportError("the signature needs a 'module' and a 'name' string")

    module_name = signature["module"]

    if module_name.split(".")[0] == "rocketpy":
        module = import_module(module_name)
    elif module_name in sys.modules:
        module = sys.modules[module_name]
    else:
        raise ImportError(
            f"the module {module_name!r} is not part of RocketPy, import it "
            "before loading if it defines a subclass of a RocketPy class"
        )

    inner_class = module

    for part in signature["name"].split("."):
        # Unlike getattr, does not run the __getattr__ of lazy modules
        inner_class = getattr_static(inner_class, part)

    if inner_class is np.random.SeedSequence:
        return inner_class

    # Nothing of the candidate's own runs until it is accepted: isinstance()
    # would read its __class__, and plain attributes can go through a metaclass
    if issubclass(type(inner_class), type):
        # pylint: disable=unnecessary-dunder-call
        get_module = type.__dict__["__module__"].__get__
        from_rocketpy = [
            get_module(base).split(".")[0] == "rocketpy"
            for base in type.__dict__["__mro__"].__get__(inner_class)
        ]
        if any(from_rocketpy):
            # RocketPy's own nested classes, such as Flight.TimeNodes, are
            # internal records whose saved fields do not match their constructors
            if "." in signature["name"] and from_rocketpy[0]:
                raise ImportError(f"{signature['name']!r} is only loaded as data")
            return inner_class

    raise ImportError(
        f"{signature['name']!r} is not a RocketPy class or a subclass of one"
    )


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
