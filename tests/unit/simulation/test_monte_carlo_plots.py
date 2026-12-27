"""Unit tests for the ellipse and box plots in ``rocketpy.plots.monte_carlo_plots``.

Background-map fetching is covered separately in
``test_monte_carlo_plots_background.py``. Everything here runs with
``background=None`` so no tile provider is contacted.
"""

import warnings
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib import MatplotlibDeprecationWarning
from matplotlib.patches import Ellipse

from rocketpy.plots.monte_carlo_plots import _MonteCarloPlots
from rocketpy.simulation import MonteCarlo

APOGEE = {"apogee_x": [100, 200, 300], "apogee_y": [100, 200, 300]}
IMPACT = {"x_impact": [1000, 2000, 3000], "y_impact": [1000, 2000, 3000]}


class MockMonteCarlo(MonteCarlo):
    """A MonteCarlo carrying only the results the ellipse plots read."""

    def __init__(self, results, filename="test"):
        # pylint: disable=super-init-not-called
        self.filename = filename
        self.results = results
        self.plots = _MonteCarloPlots(self)


@pytest.fixture(name="square_image")
def square_image_fixture(tmp_path):
    """A small on-disk image for the ``image`` background path."""
    imageio = pytest.importorskip("imageio")
    path = tmp_path / "launch_site.png"
    imageio.imwrite(path, np.zeros((8, 8, 3), dtype=np.uint8))
    return str(path)


@pytest.fixture(autouse=True)
def close_figures():
    """Close any open matplotlib figures before and after each test."""
    plt.close("all")
    yield
    plt.close("all")


@patch("matplotlib.pyplot.show")
def test_ellipses_without_apogee_data_plots_the_impact_points(mock_show, caplog):  # pylint: disable=unused-argument
    """A results file may hold impacts and no apogees.

    The apogee lookup is allowed to miss; the method warns and draws what is
    left rather than failing.
    """
    monte_carlo = MockMonteCarlo(dict(IMPACT))

    assert monte_carlo.plots.ellipses() is None
    assert "No apogee data found" in caplog.text


@patch("matplotlib.pyplot.show")
def test_ellipses_without_impact_data_plots_the_apogee_points(mock_show, caplog):  # pylint: disable=unused-argument
    """The mirror case: apogees recorded, impacts missing."""
    monte_carlo = MockMonteCarlo(dict(APOGEE))

    assert monte_carlo.plots.ellipses() is None
    assert "No impact data found" in caplog.text


def test_ellipses_refuses_results_with_neither_apogee_nor_impact():
    """With both lookups missing there is nothing to draw an ellipse around."""
    monte_carlo = MockMonteCarlo({"t_final": [10, 11, 12]})

    with pytest.raises(ValueError, match="No apogee or impact data found"):
        monte_carlo.plots.ellipses()


def test_ellipses_reports_an_image_path_that_does_not_exist(tmp_path):
    """The path is the user's input, so the failure names it rather than the read."""
    monte_carlo = MockMonteCarlo({**APOGEE, **IMPACT})

    with pytest.raises(FileNotFoundError, match="image file was not found"):
        monte_carlo.plots.ellipses(image=str(tmp_path / "absent.png"))


@patch("matplotlib.pyplot.show")
def test_ellipses_draws_over_an_image_and_marks_the_actual_landing_point(  # pylint: disable=unused-argument
    mock_show, square_image
):
    """``image`` and ``actual_landing_point`` are separate optional branches."""
    monte_carlo = MockMonteCarlo({**APOGEE, **IMPACT})

    assert (
        monte_carlo.plots.ellipses(
            image=square_image, actual_landing_point=(1500, 1500)
        )
        is None
    )


@patch("matplotlib.pyplot.show")
def test_ellipses_comparison_without_apogee_data(mock_show, caplog):  # pylint: disable=unused-argument
    """The comparison reads four series at once, so one miss drops all four."""
    monte_carlo = MockMonteCarlo(dict(IMPACT))
    other = MockMonteCarlo(dict(IMPACT), filename="other")

    assert monte_carlo.plots.ellipses_comparison(other) is None
    assert "No apogee data found" in caplog.text


@patch("matplotlib.pyplot.show")
def test_ellipses_comparison_without_impact_data(mock_show, caplog):  # pylint: disable=unused-argument
    """The mirror case for the impact series."""
    monte_carlo = MockMonteCarlo(dict(APOGEE))
    other = MockMonteCarlo(dict(APOGEE), filename="other")

    assert monte_carlo.plots.ellipses_comparison(other) is None
    assert "No impact data found" in caplog.text


@patch("matplotlib.pyplot.show")
def test_ellipses_comparison_draws_over_an_image(mock_show, square_image):  # pylint: disable=unused-argument
    """The comparison takes the same ``image`` branch as ``ellipses``."""
    monte_carlo = MockMonteCarlo({**APOGEE, **IMPACT})
    other = MockMonteCarlo({**APOGEE, **IMPACT}, filename="other")

    assert monte_carlo.plots.ellipses_comparison(other, image=square_image) is None


@pytest.mark.parametrize(
    "results",
    [
        {"apogee_x": [0, 100, 200, 100], "apogee_y": [0, 100, 0, -100]},
        {"x_impact": [0, 100, 200, 100], "y_impact": [0, 100, 0, -100]},
    ],
    ids=["apogee", "impact"],
)
@pytest.mark.filterwarnings("error::RuntimeWarning")
@patch("matplotlib.pyplot.show")
def test_ellipses_are_drawn_only_for_the_available_set(mock_show, results):  # pylint: disable=unused-argument
    """A missing set adds no ``nan`` ellipses to the axes."""
    monte_carlo = MockMonteCarlo(results)
    other = MockMonteCarlo(results, filename="other")

    monte_carlo.plots.ellipses()
    assert len(plt.gca().findobj(Ellipse)) == 3

    monte_carlo.plots.ellipses_comparison(other)
    assert len(plt.gca().findobj(Ellipse)) == 6


def _box_plot_x_range(axes):
    """The whiskers of a horizontal box plot span the data along x."""
    x_data = np.concatenate([line.get_xdata() for line in axes.lines])
    return x_data.min(), x_data.max()


@patch("matplotlib.pyplot.show")
def test_all_draws_horizontal_box_plots_without_deprecated_arguments(mock_show):
    """``vert`` is deprecated in Matplotlib 3.11 and removed in 3.13 (#1230)."""
    monte_carlo = MockMonteCarlo(dict(APOGEE))

    with warnings.catch_warnings():
        warnings.simplefilter("error", MatplotlibDeprecationWarning)
        monte_carlo.plots.all("apogee_x")

    assert _box_plot_x_range(plt.gcf().axes[0]) == (100, 300)
    mock_show.assert_called_once()


@patch("matplotlib.pyplot.show")
def test_plot_comparison_draws_horizontal_box_plots_without_deprecated_arguments(
    mock_show,
):
    """The comparison box plot takes the same ``orientation`` argument (#1230)."""
    monte_carlo = MockMonteCarlo(dict(APOGEE))
    other = MockMonteCarlo({"apogee_x": [400, 500, 600]}, filename="other")
    monte_carlo.processed_results = {"apogee_x": None}
    other.processed_results = {"apogee_x": None}

    with warnings.catch_warnings():
        warnings.simplefilter("error", MatplotlibDeprecationWarning)
        monte_carlo.plots.plot_comparison(other)

    assert _box_plot_x_range(plt.gcf().axes[0]) == (100, 600)
    mock_show.assert_called_once()


CONVERGENCE = {"apogee": list(np.linspace(3000, 3100, 50))}


@patch("matplotlib.pyplot.show")
def test_convergence_plots_one_point_per_sample_size(mock_show):  # pylint: disable=unused-argument
    """The statistic is drawn at n_points sample sizes, ending at the total
    number of results."""
    monte_carlo = MockMonteCarlo(dict(CONVERGENCE))

    assert monte_carlo.plots.convergence("apogee", n_points=10, random_state=1) is None

    line = plt.gca().get_lines()[0]
    assert len(line.get_xdata()) == 10
    assert line.get_xdata()[-1] == 50
    assert line.get_ydata()[-1] == pytest.approx(np.mean(CONVERGENCE["apogee"]))


@patch("matplotlib.pyplot.show")
def test_convergence_caps_the_points_at_the_number_of_results(mock_show):  # pylint: disable=unused-argument
    """Asking for more points than results gives one point per sample size
    from 2 to the number of results."""
    monte_carlo = MockMonteCarlo({"apogee": [1.0, 2.0, 3.0, 4.0]})

    monte_carlo.plots.convergence("apogee", n_points=20, random_state=1)

    assert list(plt.gca().get_lines()[0].get_xdata()) == [2, 3, 4]


def test_convergence_rejects_an_unknown_attribute():
    monte_carlo = MockMonteCarlo(dict(CONVERGENCE))

    with pytest.raises(ValueError, match="not found in results"):
        monte_carlo.plots.convergence("max_mach")


def test_convergence_saves_to_a_file(tmp_path):
    monte_carlo = MockMonteCarlo(dict(CONVERGENCE))
    filename = tmp_path / "convergence.png"

    monte_carlo.plots.convergence("apogee", random_state=1, filename=str(filename))

    assert filename.exists()


@pytest.mark.parametrize("bad", [float("nan"), None, float("inf")])
def test_convergence_rejects_non_finite_results(bad):
    """A NaN, None or infinite result would silently cut the plot short."""
    values = list(CONVERGENCE["apogee"])
    values[20] = bad
    monte_carlo = MockMonteCarlo({"apogee": values})

    with pytest.raises(ValueError, match="NaN, None or infinite"):
        monte_carlo.plots.convergence("apogee")


@pytest.mark.parametrize("bad", [[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], [{"a": 1}] * 3])
def test_convergence_rejects_non_scalar_results(bad):
    monte_carlo = MockMonteCarlo({"apogee": bad})

    with pytest.raises(ValueError, match="one number per simulation"):
        monte_carlo.plots.convergence("apogee")


@patch("matplotlib.pyplot.show")
def test_convergence_single_point_uses_every_result(mock_show):  # pylint: disable=unused-argument
    monte_carlo = MockMonteCarlo(dict(CONVERGENCE))

    monte_carlo.plots.convergence("apogee", n_points=1, random_state=1)

    assert list(plt.gca().get_lines()[0].get_xdata()) == [50]


@patch("matplotlib.pyplot.show")
def test_convergence_accepts_a_statistic_with_axis(mock_show):  # pylint: disable=unused-argument
    """scipy.stats.bootstrap calls vectorized statistics with ``axis``."""

    def mean(x, axis):
        return np.mean(x, axis=axis)

    monte_carlo = MockMonteCarlo(dict(CONVERGENCE))

    monte_carlo.plots.convergence("apogee", statistic=mean, n_points=3, random_state=1)

    line = plt.gca().get_lines()[0]
    assert line.get_ydata()[-1] == pytest.approx(np.mean(CONVERGENCE["apogee"]))


@patch("matplotlib.pyplot.show")
def test_convergence_accepts_numpy_integers_and_labels_exact_level(mock_show):  # pylint: disable=unused-argument
    monte_carlo = MockMonteCarlo(dict(CONVERGENCE))

    monte_carlo.plots.convergence(
        "apogee", n_points=np.int64(5), confidence_level=0.999, random_state=1
    )

    labels = [text.get_text() for text in plt.gca().get_legend().get_texts()]
    assert "99.9% confidence interval" in labels


@pytest.mark.parametrize("n_resamples", [0, -1, 1.5])
def test_convergence_rejects_invalid_n_resamples(n_resamples):
    monte_carlo = MockMonteCarlo(dict(CONVERGENCE))

    with pytest.raises(ValueError, match="n_resamples"):
        monte_carlo.plots.convergence("apogee", n_resamples=n_resamples)
