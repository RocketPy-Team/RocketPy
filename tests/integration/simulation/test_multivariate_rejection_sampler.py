import shutil
from pathlib import Path

import pytest
from scipy.stats import norm

from rocketpy import MultivariateRejectionSampler


@pytest.mark.parametrize(
    "distribution_dict",
    [
        {"mass": (norm(15.5, 1).pdf, norm(15.2, 1).pdf)},
        {"motors_total_impulse": (norm(6000, 1000).pdf, norm(6500, 1000).pdf)},
        {
            "parachutes_calisto_drogue_chute_lag": (
                norm(1.5, 0.25).pdf,
                norm(1.2, 0.25).pdf,
            )
        },
    ],
)
def test_mrs_sample_integration(distribution_dict, tmp_path):
    """Resampling the example results with each distribution writes three logs.

    Parameters
    ----------
    distribution_dict : dict
        Variable names mapped to their original and target pdfs.
    tmp_path : pathlib.Path
        Directory for the copied and the resampled logs, this is a pytest fixture.
    """
    # The sampler opens its logs "r+"; copyfile, unlike copy, drops a read-only mode.
    example = Path(__file__).parents[2] / "fixtures" / "monte_carlo" / "example"
    for suffix in (".inputs.txt", ".outputs.txt"):
        shutil.copyfile(example.with_suffix(suffix), tmp_path / f"example{suffix}")
    mrs = MultivariateRejectionSampler(str(tmp_path / "example"), str(tmp_path / "mrs"))

    mrs.sample(distribution_dict)

    for suffix in (".inputs.txt", ".outputs.txt", ".errors.txt"):
        assert (tmp_path / f"mrs{suffix}").exists()
