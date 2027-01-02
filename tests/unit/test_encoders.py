import sys
from types import ModuleType

import pytest

from rocketpy._encoders import get_class_from_signature


@pytest.mark.parametrize(
    ["module", "name"],
    [
        ("subprocess", "Popen"),
        ("rocketpy._encoders", "json"),
        ("rocketpy._encoders", "datetime"),
        ("rocketpy.tools", "from_hex_decode"),
    ],
)
def test_get_class_from_signature_rejects_other_objects(module, name):
    """Only RocketPy classes are accepted, not what their modules import."""
    with pytest.raises(ImportError, match="is not a RocketPy class"):
        get_class_from_signature({"module": module, "name": name})


def test_get_class_from_signature_does_not_call_module_getattr(monkeypatch):
    """The ``__getattr__`` of a lazy module can import others, so it is not run."""
    calls = []
    module = ModuleType("lazy_module")
    module.__getattr__ = calls.append
    monkeypatch.setitem(sys.modules, "lazy_module", module)

    with pytest.raises((AttributeError, ImportError)):
        get_class_from_signature({"module": "lazy_module", "name": "Custom"})

    assert not calls


def test_get_class_from_signature_runs_no_code_of_a_rejected_object(monkeypatch):
    """Neither a ``__class__`` property nor a metaclass is asked about it."""
    calls = []

    class Proxy:
        """Claims to be a class."""

        @property
        def __class__(self):
            calls.append("__class__")
            return type

    class Meta(type):
        """Records every attribute asked of a class."""

        def __getattribute__(cls, name):
            calls.append(name)
            return super().__getattribute__(name)

    module = ModuleType("hooked_module")
    module.proxy = Proxy()
    module.Custom = Meta("Custom", (), {})
    monkeypatch.setitem(sys.modules, "hooked_module", module)
    calls.clear()

    for name in ("proxy", "Custom"):
        with pytest.raises(ImportError, match="is not a RocketPy class"):
            get_class_from_signature({"module": "hooked_module", "name": name})

    assert not calls
