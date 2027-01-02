"""pywmm is only needed by the Magnetometer, so RocketPy must work without it.

Each test runs in a fresh interpreter where ``pywmm`` cannot be imported, since
the module under test may already be imported in the test session.
"""

import subprocess
import sys
import textwrap
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


def _run_without_pywmm(code):
    """Runs ``code`` in a new interpreter where importing pywmm fails."""
    script = "import sys\nsys.modules['pywmm'] = None\n" + textwrap.dedent(code)
    return subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_rocketpy_imports_without_pywmm():
    result = _run_without_pywmm("import rocketpy")

    assert result.returncode == 0, result.stderr


def test_magnetometer_without_pywmm_says_how_to_install_it():
    result = _run_without_pywmm(
        """
        from rocketpy import Magnetometer

        try:
            Magnetometer(sampling_rate=100)
        except ImportError as error:
            print(error)
        """
    )

    assert result.returncode == 0, result.stderr
    assert "pywmm is an optional dependency" in result.stdout
