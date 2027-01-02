import os
from unittest.mock import patch

import numpy as np
import pytest

from rocketpy import Function, GenericMotor, SolidMotor

BURN_TIME = 3.9
GRAIN_NUMBER = 5
GRAIN_SEPARATION = 5 / 1000
GRAIN_DENSITY = 1815
GRAIN_OUTER_RADIUS = 33 / 1000
GRAIN_INITIAL_INNER_RADIUS = 15 / 1000
GRAIN_INITIAL_HEIGHT = 120 / 1000
NOZZLE_RADIUS = 33 / 1000
THROAT_RADIUS = 11 / 1000
GRAIN_VOL = 0.12 * (np.pi * (0.033**2 - 0.015**2))
GRAIN_MASS = GRAIN_VOL * 1815 * 5


@patch("matplotlib.pyplot.show")
def test_info(mock_show, cesaroni_m1670):  # pylint: disable=unused-argument
    """Tests the SolidMotor.info() method.

    Parameters
    ----------
    mock_show : mock
        Mock of the matplotlib.pyplot.show function.
    cesaroni_m1670 : rocketpy.SolidMotor
        The SolidMotor object to be used in the tests.
    """
    assert cesaroni_m1670.info() is None


@patch("matplotlib.pyplot.show")
def test_all_info(mock_show, cesaroni_m1670):  # pylint: disable=unused-argument
    """Tests the SolidMotor.all_info() method.

    Parameters
    ----------
    mock_show : mock
        Mock of the matplotlib.pyplot.show function.
    cesaroni_m1670 : rocketpy.SolidMotor
        The SolidMotor object to be used in the tests.
    """
    assert cesaroni_m1670.all_info() is None


def test_evaluate_inertia_11_asserts_extreme_values(cesaroni_m1670):
    grain_vol = GRAIN_INITIAL_HEIGHT * (
        np.pi * (GRAIN_OUTER_RADIUS**2 - GRAIN_INITIAL_INNER_RADIUS**2)
    )
    grain_mass = grain_vol * GRAIN_DENSITY

    grain_inertia_11_initial = grain_mass * (
        (1 / 4) * (GRAIN_OUTER_RADIUS**2 + GRAIN_INITIAL_INNER_RADIUS**2)
        + (1 / 12) * GRAIN_INITIAL_HEIGHT**2
    )

    initial_value = (GRAIN_NUMBER - 1) / 2
    d = np.linspace(-initial_value, initial_value, GRAIN_NUMBER)
    d = d * (GRAIN_INITIAL_HEIGHT + GRAIN_SEPARATION)

    inertia_11_initial = GRAIN_NUMBER * grain_inertia_11_initial + grain_mass * np.sum(
        d**2
    )

    # not passing because I_33 is not discrete anymore
    assert np.allclose(
        cesaroni_m1670.propellant_I_11.get_source()[0][-1],
        inertia_11_initial,
        atol=0.01,
    )
    assert np.allclose(
        cesaroni_m1670.propellant_I_11.get_source()[-1][-1], 0, atol=1e-6
    )


def test_evaluate_inertia_33_asserts_extreme_values(cesaroni_m1670):
    grain_vol = GRAIN_INITIAL_HEIGHT * (
        np.pi * (GRAIN_OUTER_RADIUS**2 - GRAIN_INITIAL_INNER_RADIUS**2)
    )
    grain_mass = grain_vol * GRAIN_DENSITY

    grain_I_33_initial = (
        grain_mass * (1 / 2.0) * (GRAIN_INITIAL_INNER_RADIUS**2 + GRAIN_OUTER_RADIUS**2)
    )

    # not passing because I_33 is not discrete anymore
    assert np.allclose(
        cesaroni_m1670.propellant_I_33.get_source()[0][-1],
        grain_I_33_initial,
        atol=0.01,
    )
    assert np.allclose(
        cesaroni_m1670.propellant_I_33.get_source()[-1][-1], 0, atol=1e-6
    )


def tests_import_eng_asserts_read_values_correctly(cesaroni_m1670):
    """Tests the import_eng method. It checks whether the import operation
    extracts the values correctly.

    Parameters
    ----------
    cesaroni_m1670_shifted : rocketpy.SolidMotor
        The SolidMotor object to be used in the tests.
    """
    _, description, data_points = cesaroni_m1670.import_eng(
        "data/motors/cesaroni/Cesaroni_M1670.eng"
    )

    assert description == ["M1670-BS", "75", "757", "0", "3.101", "5.231", "CTI"]
    assert data_points == [
        [0, 0],
        [0.055, 100.0],
        [0.092, 1500.0],
        [0.1, 2000.0],
        [0.15, 2200.0],
        [0.2, 1800.0],
        [0.5, 1950.0],
        [1.0, 2034.0],
        [1.5, 2000.0],
        [2.0, 1900.0],
        [2.5, 1760.0],
        [2.9, 1700.0],
        [3.0, 1650.0],
        [3.3, 530.0],
        [3.4, 350.0],
        [3.9, 0.0],
    ]


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_import_eng_non_ascii_comment(tmp_path, encoding):
    """Tests that a UTF-8 comment is read, regardless of the locale encoding."""
    comment = "; Júpiter – 2号機"
    eng_file = tmp_path / "motor.eng"
    eng_file.write_bytes(
        f"{comment}\nK1 75 757 0 3.1 5.2 X\n0.5 100.0\n1.0 0.0\n".encode(encoding)
    )

    comments, description, data_points = SolidMotor.import_eng(str(eng_file))

    assert comments == [comment]
    assert description == ["K1", "75", "757", "0", "3.1", "5.2", "X"]
    assert data_points == [[0, 0], [0.5, 100.0], [1.0, 0.0]]


def test_import_eng_name_in_locale_encoding(tmp_path):
    """Tests that a name saved in the locale encoding is read. Earlier versions
    of export_eng wrote such files."""
    eng_file = tmp_path / "motor.eng"
    with open(eng_file, "w", encoding="locale") as file:
        file.write("K1° 75 757 0 3.1 5.2 X\n0.5 100.0\n1.0 0.0\n")

    _, description, data_points = SolidMotor.import_eng(str(eng_file))

    assert description[0] == "K1°"
    assert data_points == [[0, 0], [0.5, 100.0], [1.0, 0.0]]


@pytest.mark.parametrize("byte_order_mark", [b"", b"\xef\xbb\xbf"])
def test_import_eng_undecodable_comment(tmp_path, byte_order_mark):
    """Tests that an invalid byte in a comment does not prevent the thrust curve
    from being read."""
    eng_file = tmp_path / "motor.eng"
    eng_file.write_bytes(
        byte_order_mark + b"; \x81 \nK1 75 757 0 3.1 5.2 X\n0.5 100.0\n1.0 0.0\n"
    )

    comments, description, data_points = SolidMotor.import_eng(str(eng_file))

    assert len(comments) == 1
    assert description == ["K1", "75", "757", "0", "3.1", "5.2", "X"]
    assert data_points == [[0, 0], [0.5, 100.0], [1.0, 0.0]]


def test_import_eng_undecodable_data_point(tmp_path):
    """Tests that an invalid byte in a data point raises an error instead of
    changing the thrust curve."""
    # With the byte order mark, the result does not depend on the locale encoding
    eng_file = tmp_path / "motor.eng"
    eng_file.write_bytes(
        b"\xef\xbb\xbfK1 75 757 0 3.1 5.2 X\n0.5 100.0\n1.0 \x9620.0\n"
    )

    with pytest.raises(ValueError, match="Invalid character in data point"):
        SolidMotor.import_eng(str(eng_file))


def test_import_eng_ignores_byte_order_mark(tmp_path):
    """Tests that a leading byte order mark is not read as part of the
    description."""
    eng_file = tmp_path / "motor.eng"
    eng_file.write_bytes(
        "K1 75 757 0 3.1 5.2 X\n0.5 100.0\n1.0 0.0\n".encode("utf-8-sig")
    )

    _, description, data_points = SolidMotor.import_eng(str(eng_file))

    assert description == ["K1", "75", "757", "0", "3.1", "5.2", "X"]
    assert data_points == [[0, 0], [0.5, 100.0], [1.0, 0.0]]


def test_export_eng_non_ascii_motor_name(tmp_path, cesaroni_m1670):
    """Tests that a non-ASCII motor name survives an export and an import."""
    eng_file = str(tmp_path / "motor.eng")
    cesaroni_m1670.export_eng(file_name=eng_file, motor_name="Júpiter-2号機")

    _, description, _ = cesaroni_m1670.import_eng(eng_file)

    assert description[0] == "Júpiter-2号機"


def test_export_eng_keeps_dry_mass(tmp_path, cesaroni_m1670):
    """Tests that the dry mass survives an export and an import."""
    eng_file = str(tmp_path / "motor.eng")
    cesaroni_m1670.export_eng(file_name=eng_file, motor_name="test_motor")

    loaded_motor = GenericMotor.load_from_eng_file(eng_file)

    # The file stores each mass with three significant digits.
    assert loaded_motor.dry_mass == pytest.approx(cesaroni_m1670.dry_mass, abs=0.01)
    assert loaded_motor.propellant_initial_mass == pytest.approx(
        cesaroni_m1670.propellant_initial_mass, abs=0.01
    )


def tests_export_eng_asserts_exported_values_correct(cesaroni_m1670):
    """Tests the export_eng method. It checks whether the exported values
    of the thrust curve still match data_points.

    Parameters
    ----------
    cesaroni_m1670_shifted : rocketpy.SolidMotor
        The SolidMotor object to be used in the tests.
    """

    cesaroni_m1670.export_eng(
        file_name="tests/cesaroni_m1670.eng", motor_name="test_motor"
    )
    comments, description, data_points = cesaroni_m1670.import_eng(
        "tests/cesaroni_m1670.eng"
    )
    os.remove("tests/cesaroni_m1670.eng")

    assert comments == []
    assert description == [
        "test_motor",
        f"{2000 * GRAIN_OUTER_RADIUS:3.1f}",
        f"{1000 * 5 * (0.12 + 0.005):3.1f}",
        "0",
        f"{GRAIN_MASS:2.3}",
        f"{cesaroni_m1670.dry_mass + GRAIN_MASS:2.3}",
        "RocketPy",
    ]

    assert data_points == [
        [0, 0],
        [0.055, 100.0],
        [0.092, 1500.0],
        [0.1, 2000.0],
        [0.15, 2200.0],
        [0.2, 1800.0],
        [0.5, 1950.0],
        [1.0, 2034.0],
        [1.5, 2000.0],
        [2.0, 1900.0],
        [2.5, 1760.0],
        [2.9, 1700.0],
        [3.0, 1650.0],
        [3.3, 530.0],
        [3.4, 350.0],
        [3.9, 0.0],
    ]


def test_initialize_motor_asserts_dynamic_values(cesaroni_m1670):
    grain_vol = GRAIN_INITIAL_HEIGHT * (
        np.pi * (GRAIN_OUTER_RADIUS**2 - GRAIN_INITIAL_INNER_RADIUS**2)
    )
    grain_mass = grain_vol * GRAIN_DENSITY

    assert abs(cesaroni_m1670.max_thrust - 2200.0) < 1e-9
    assert abs(cesaroni_m1670.max_thrust_time - 0.15) < 1e-9
    assert abs(cesaroni_m1670.burn_time[1] - BURN_TIME) < 1e-9
    assert (
        abs(cesaroni_m1670.total_impulse - cesaroni_m1670.thrust.integral(0, BURN_TIME))
        < 1e-9
    )
    assert (
        cesaroni_m1670.average_thrust
        - cesaroni_m1670.thrust.integral(0, BURN_TIME) / BURN_TIME
    ) < 1e-9
    assert abs(cesaroni_m1670.grain_initial_volume - grain_vol) < 1e-9
    assert abs(cesaroni_m1670.grain_initial_mass - grain_mass) < 1e-9
    assert (
        abs(cesaroni_m1670.propellant_initial_mass - GRAIN_NUMBER * grain_mass) < 1e-9
    )
    assert (
        abs(
            cesaroni_m1670.exhaust_velocity(0)
            - cesaroni_m1670.thrust.integral(0, BURN_TIME) / (GRAIN_NUMBER * grain_mass)
        )
        < 1e-9
    )


def test_grain_geometry_progression_asserts_extreme_values(cesaroni_m1670):
    assert np.allclose(
        cesaroni_m1670.grain_inner_radius.get_source()[-1][-1],
        cesaroni_m1670.grain_outer_radius,
    )
    assert (
        cesaroni_m1670.grain_inner_radius.get_source()[0][-1]
        < cesaroni_m1670.grain_inner_radius.get_source()[-1][-1]
    )
    assert (
        cesaroni_m1670.grain_height.get_source()[0][-1]
        > cesaroni_m1670.grain_height.get_source()[-1][-1]
    )


def test_mass_curve_asserts_extreme_values(cesaroni_m1670):
    grain_vol = GRAIN_INITIAL_HEIGHT * (
        np.pi * (GRAIN_OUTER_RADIUS**2 - GRAIN_INITIAL_INNER_RADIUS**2)
    )
    grain_mass = grain_vol * GRAIN_DENSITY

    assert np.allclose(cesaroni_m1670.propellant_mass.get_source()[-1][-1], 0)
    assert np.allclose(
        cesaroni_m1670.propellant_mass.get_source()[0][-1], GRAIN_NUMBER * grain_mass
    )


def test_burn_area_asserts_extreme_values(cesaroni_m1670):
    initial_burn_area = (
        2
        * np.pi
        * (
            GRAIN_OUTER_RADIUS**2
            - GRAIN_INITIAL_INNER_RADIUS**2
            + GRAIN_INITIAL_INNER_RADIUS * GRAIN_INITIAL_HEIGHT
        )
        * GRAIN_NUMBER
    )
    final_burn_area = (
        2
        * np.pi
        * (
            cesaroni_m1670.grain_inner_radius.get_source()[-1][-1]
            * cesaroni_m1670.grain_height.get_source()[-1][-1]
        )
        * GRAIN_NUMBER
    )

    assert np.allclose(cesaroni_m1670.burn_area.get_source()[0][-1], initial_burn_area)
    assert np.allclose(
        cesaroni_m1670.burn_area.get_source()[-1][-1], final_burn_area, atol=1e-6
    )


def _cesaroni_like_kwargs():
    """Shared Cesaroni M1670-like SolidMotor constructor kwargs."""
    return {
        "thrust_source": "data/motors/cesaroni/Cesaroni_M1670.eng",
        "burn_time": BURN_TIME,
        "dry_mass": 1.815,
        "dry_inertia": (0.125, 0.125, 0.002),
        "center_of_dry_mass_position": 0.317,
        "nozzle_position": 0,
        "grain_number": GRAIN_NUMBER,
        "grain_density": GRAIN_DENSITY,
        "nozzle_radius": NOZZLE_RADIUS,
        "throat_radius": THROAT_RADIUS,
        "grain_separation": GRAIN_SEPARATION,
        "grain_outer_radius": GRAIN_OUTER_RADIUS,
        "grain_initial_height": GRAIN_INITIAL_HEIGHT,
        "grains_center_of_mass_position": 0.397,
        "grain_initial_inner_radius": GRAIN_INITIAL_INNER_RADIUS,
        "interpolation_method": "linear",
        "coordinate_system_orientation": "nozzle_to_combustion_chamber",
    }


def test_grains_bonded_default_matches_prior_cm(cesaroni_m1670):
    """Default grains_bonded=True keeps a fixed propellant CM (prior behavior)."""
    assert cesaroni_m1670.grains_bonded is True
    assert np.allclose(
        cesaroni_m1670.center_of_propellant_mass(0),
        cesaroni_m1670.grains_center_of_mass_position,
    )
    assert np.allclose(
        cesaroni_m1670.center_of_propellant_mass(2.0),
        cesaroni_m1670.grains_center_of_mass_position,
    )

    bonded = SolidMotor(**_cesaroni_like_kwargs(), grains_bonded=True)
    assert np.allclose(
        bonded.center_of_propellant_mass.get_source()[:, 1],
        cesaroni_m1670.center_of_propellant_mass.get_source()[:, 1],
    )


def test_grains_unbonded_shifts_cm_aft_as_height_regresses():
    """Unbonded multi-grain motors pack aft; CM moves toward the nozzle."""
    kwargs = _cesaroni_like_kwargs()
    bonded = SolidMotor(**kwargs, grains_bonded=True)
    unbonded = SolidMotor(**kwargs, grains_bonded=False)

    assert unbonded.grains_bonded is False
    # At ignition the packed and bonded layouts share the same CM.
    assert np.allclose(
        unbonded.center_of_propellant_mass(0),
        bonded.center_of_propellant_mass(0),
    )

    t = 2.0
    height = unbonded.grain_height(t)
    # nozzle_to_combustion_chamber: _csys = +1, aft (toward nozzle) is smaller z.
    expected_cm = kwargs["grains_center_of_mass_position"] - (GRAIN_NUMBER / 2.0) * (
        GRAIN_INITIAL_HEIGHT - height
    )

    assert np.allclose(unbonded.center_of_propellant_mass(t), expected_cm)
    assert unbonded.center_of_propellant_mass(t) < bonded.center_of_propellant_mass(t)
    # Packing also shrinks grain pitch, so transverse propellant inertia drops.
    assert unbonded.propellant_I_11(t) < bonded.propellant_I_11(t)


def test_grains_unbonded_roundtrip_serialization():
    """grains_bonded persists through to_dict / from_dict."""
    unbonded = SolidMotor(**_cesaroni_like_kwargs(), grains_bonded=False)
    restored = SolidMotor.from_dict(unbonded.to_dict())
    assert restored.grains_bonded is False
    assert np.allclose(
        restored.center_of_propellant_mass(2.0),
        unbonded.center_of_propellant_mass(2.0),
        atol=1e-6,
    )


@pytest.mark.parametrize("tuple_parametric", [(5, 3000)])
def test_reshape_thrust_curve_asserts_resultant_thrust_curve_correct(
    cesaroni_m1670_shifted, tuple_parametric, linear_func
):
    """Tests the reshape_thrust_curve. It checks whether the resultant
    thrust curve is correct when the user passes a certain tuple to the
    reshape_thrust_curve attribute. Also checking for the correct return
    data type.

    Parameters
    ----------
    cesaroni_m1670_shifted : rocketpy.SolidMotor
        The SolidMotor object to be used in the tests.
    tuple_parametric : tuple
        Tuple passed to the reshape_thrust_curve method.
    """

    assert isinstance(
        cesaroni_m1670_shifted.reshape_thrust_curve(linear_func, 1, 3000), Function
    )
    thrust_reshaped = cesaroni_m1670_shifted.thrust.get_source()

    assert thrust_reshaped[1][0] == 0.155 * (tuple_parametric[0] / 4)
    assert thrust_reshaped[-1][0] == tuple_parametric[0]

    assert thrust_reshaped[1][1] == 100 * (tuple_parametric[1] / 7539.1875)
    assert thrust_reshaped[7][1] == 2034 * (tuple_parametric[1] / 7539.1875)
