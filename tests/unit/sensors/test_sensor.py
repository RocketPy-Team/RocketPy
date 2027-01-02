import copy
import json
import os

import numpy as np
import pytest
from pytest import approx

from rocketpy import Accelerometer, Environment
from rocketpy.exceptions import InvalidParameterError
from rocketpy.mathutils.vector_matrix import Matrix, Vector
from rocketpy.sensors.magnetometer import Magnetometer
from rocketpy.tools import euler313_to_quaternions

# calisto standard simulation no wind solution index 200
TIME = 3.338513236767685
U = [
    0.02856482783411794,
    50.919436628139216,
    1898.9056294848442,
    0.021620542063162787,
    30.468683793837055,
    284.19140267225384,
    -0.0076008223256743114,
    0.0004430927976100488,
    0.05330950836930627,
    0.9985245671704497,
    0.0026388673982115224,
    0.00010697759229808481,
    19.72526891699468,
]
U_DOT = [
    0.021620542063162787,
    30.468683793837055,
    284.19140267225384,
    0.0009380154986373648,
    1.4853035773069556,
    4.377014845613867,
    -9.848086239924413,
    0.5257087555505318,
    -0.0030529818895471124,
    -0.07503444684343626,
    0.028008532884449017,
    -0.052789015849051935,
    2.276425320359305,
]


@pytest.mark.parametrize(
    "sensor",
    [
        "noisy_rotated_magnetometer",
        "quantized_magnetometer",
        "noisy_rotated_accelerometer",
        "quantized_accelerometer",
        "noisy_rotated_gyroscope",
        "quantized_gyroscope",
        "noisy_barometer",
        "quantized_barometer",
        "noisy_gnss",
    ],
)
def test_sensors_prints(sensor, request):
    """Test the print methods of the Sensor class. Checks if all attributes are
    printed correctly.
    """
    sensor = request.getfixturevalue(sensor)
    sensor.prints.all()
    assert True


def test_rotation_matrix(noisy_rotated_accelerometer):
    """Test the rotation_matrix property of the InertialSensor class. Checks if
    the rotation matrix is correctly calculated.
    """
    # values from external source
    expected_matrix = np.array(
        [
            [-0.125, -0.6495190528383292, 0.7499999999999999],
            [0.6495190528383292, -0.625, -0.43301270189221946],
            [0.7499999999999999, 0.43301270189221946, 0.5000000000000001],
        ]
    )
    rotation_matrix = np.array(
        noisy_rotated_accelerometer.rotation_sensor_to_body.components
    )
    assert np.allclose(expected_matrix, rotation_matrix, atol=1e-8)


def test_inertial_quantization(quantized_accelerometer):
    """Test the quantize method of the InertialSensor class. Checks if returned values
    are as expected.
    """
    # expected values calculated by hand
    assert quantized_accelerometer.quantize(Vector([3, 3, 3])) == Vector(
        [1.9528, 1.9528, 1.9528]
    )
    assert quantized_accelerometer.quantize(Vector([-3, -3, -3])) == Vector(
        [-1.9528, -1.9528, -1.9528]
    )
    assert quantized_accelerometer.quantize(Vector([1, 1, 1])) == Vector(
        [0.9764, 0.9764, 0.9764]
    )


def test_scalar_quantization(quantized_barometer):
    """Test the quantize method of the ScalarSensor class. Checks if returned values
    are as expected.
    """
    # expected values calculated by hand
    assert quantized_barometer.quantize(7e5) == 7e4
    assert quantized_barometer.quantize(-7e5) == -7e4
    assert quantized_barometer.quantize(1001) == 1000.96


@pytest.mark.parametrize(
    "sensor, input_value, expected_output",
    [
        (
            "quantized_accelerometer",
            Vector([3, 3, 3]),
            Vector([1.9528, 1.9528, 1.9528]),
        ),
        (
            "quantized_accelerometer",
            Vector([-3, -3, -3]),
            Vector([-1.9528, -1.9528, -1.9528]),
        ),
        (
            "quantized_accelerometer",
            Vector([1, 1, 1]),
            Vector([0.9764, 0.9764, 0.9764]),
        ),
        ("quantized_barometer", 7e5, 7e4),
        ("quantized_barometer", -7e5, -7e4),
        ("quantized_barometer", 1001, 1000.96),
    ],
)
def test_quantization(sensor, input_value, expected_output, request):
    """Test the quantize method of various sensor classes. Checks if returned values
    are as expected.

    Parameters
    ----------
    sensor : str
        Fixture name of the sensor to be tested.
    input_value : any
        Input value to be quantized by the sensor.
    expected_output : any
        Expected output value after quantization.
    """
    sensor = request.getfixturevalue(sensor)
    result = sensor.quantize(input_value)
    assert result == expected_output


@pytest.mark.parametrize(
    "sensor",
    [
        "ideal_magnetometer",
        "ideal_accelerometer",
        "ideal_gyroscope",
    ],
)
def test_inertial_measured_data(sensor, request, example_plain_env):
    """Test the measured_data property of the Sensor class. Checks if
    the measured data is treated properly when the sensor is added once or more
    than once to the rocket.
    """
    sensor = request.getfixturevalue(sensor)

    sensor.measure(
        time=TIME,
        u=U,
        u_dot=U_DOT,
        relative_position=Vector([0, 0, 0]),
        environment=example_plain_env,
    )
    assert len(sensor.measured_data) == 1
    sensor.measure(
        time=TIME,
        u=U,
        u_dot=U_DOT,
        relative_position=Vector([0, 0, 0]),
        environment=example_plain_env,
    )
    assert len(sensor.measured_data) == 2
    assert all(isinstance(i, tuple) for i in sensor.measured_data)

    # check case when sensor is added more than once to the rocket
    sensor.measured_data = [
        sensor.measured_data[:],
        sensor.measured_data[:],
    ]
    sensor._save_data = sensor._save_data_multiple
    sensor.measure(
        time=TIME,
        u=U,
        u_dot=U_DOT,
        relative_position=Vector([0, 0, 0]),
        environment=example_plain_env,
    )
    assert len(sensor.measured_data) == 2
    assert len(sensor.measured_data[0]) == 3
    assert len(sensor.measured_data[1]) == 2
    sensor.measure(
        time=TIME,
        u=U,
        u_dot=U_DOT,
        relative_position=Vector([0, 0, 0]),
        environment=example_plain_env,
    )
    assert len(sensor.measured_data[0]) == 3
    assert len(sensor.measured_data[1]) == 3


@pytest.mark.parametrize(
    "sensor",
    [
        "ideal_barometer",
        "ideal_gnss",
    ],
)
def test_scalar_measured_data(sensor, request, example_plain_env):
    """Test the measure method of ScalarSensor. Checks if saved
    measurement is (P) and if measured_data is [(t, P), ...]
    """
    sensor = request.getfixturevalue(sensor)

    t = TIME
    u = U

    sensor.measure(
        t,
        u=u,
        relative_position=Vector([0, 0, 0]),
        environment=example_plain_env,
    )
    assert len(sensor.measured_data) == 1
    sensor.measure(
        t,
        u=u,
        relative_position=Vector([0, 0, 0]),
        environment=example_plain_env,
    )
    assert len(sensor.measured_data) == 2
    assert all(isinstance(i, tuple) for i in sensor.measured_data)

    # check case when sensor is added more than once to the rocket
    sensor.measured_data = [
        sensor.measured_data[:],
        sensor.measured_data[:],
    ]
    sensor._save_data = sensor._save_data_multiple
    sensor.measure(
        t,
        u=u,
        relative_position=Vector([0, 0, 0]),
        environment=example_plain_env,
    )
    assert len(sensor.measured_data) == 2
    assert len(sensor.measured_data[0]) == 3
    assert len(sensor.measured_data[1]) == 2
    sensor.measure(
        t,
        u=u,
        relative_position=Vector([0, 0, 0]),
        environment=example_plain_env,
    )
    assert len(sensor.measured_data[0]) == 3
    assert len(sensor.measured_data[1]) == 3


def test_noisy_rotated_magnetometer(
    noisy_rotated_magnetometer,
    example_plain_env,
    calisto_robust_with_magnetometer_wires_and_plates,
    test_communications_wire,
    test_circular_plate,
    test_personalized_plate,
    calisto_main_chute,
):
    """
    Test the measure method of the Magnetometer class.
    Verifies coordinate transformations, magnetic field readings,
    hard/soft iron distortions and power interference.
    """
    sensor_from_bacs_list = [
        0.001,
        0.002,
        0.3,
    ]
    rotation_bacs_to_inertial = Matrix.transformation(U[6:10])

    x_inertial, y_inertial, z_inertial = rotation_bacs_to_inertial @ Vector(
        sensor_from_bacs_list
    ) + Vector(U[0:3])
    b_north, b_east, b_down = noisy_rotated_magnetometer._obtain_magnetic_field(
        x_inertial,
        y_inertial,
        z_inertial,
        example_plain_env.elevation,
        example_plain_env.earth_radius,
        example_plain_env.latitude,
        example_plain_env.longitude,
        Magnetometer._resolve_year(example_plain_env),
    )
    b_field_bacs = rotation_bacs_to_inertial.transpose @ Vector(
        [b_east, b_north, -b_down]
    )  # T
    # apply magnetic interference:
    # soft iron
    soft_iron_matrix = Matrix.identity()
    for plate in [test_circular_plate, test_personalized_plate]:
        plate.calculate_soft_iron_distortion_matrix(
            Vector(sensor_from_bacs_list), frame="bacs"
        )
        soft_iron_matrix += plate._magnetic_distortion_matrices[
            tuple(sensor_from_bacs_list)
        ]
    b_field_bacs = soft_iron_matrix @ b_field_bacs

    # hard iron
    b_field_bacs += Vector([60e-6] * 3)

    # communicatons interference
    test_communications_wire.measure_magnetic_field(
        Vector(sensor_from_bacs_list), frame="bacs"
    )
    b_field_bacs += test_communications_wire._magnetic_field[
        tuple(sensor_from_bacs_list)
    ]

    # noise, temperature drift and quantize
    cross_axis_sensitivity = Matrix(
        [
            [1, 0.005, 0.005],
            [0.005, 1, 0.005],
            [0.005, 0.005, 1],
        ]
    )
    sensor_rotation = Matrix.transformation(
        euler313_to_quaternions(*np.deg2rad([60, 60, 60]))
    )
    total_rotation = sensor_rotation @ cross_axis_sensitivity

    # expected measurement without noise (and without temperature drift, operating temperature is 298.15)
    b_field_sensor = total_rotation.transpose @ b_field_bacs
    # expected measurement with constant bias
    bx, by, bz = b_field_sensor + Vector([1e-6] * 3)

    # with measure
    noisy_rotated_magnetometer.measure(
        time=TIME,
        u=U,
        u_dot=U_DOT,
        relative_position=Vector(sensor_from_bacs_list),
        environment=example_plain_env,
        rocket=calisto_robust_with_magnetometer_wires_and_plates,
        parachute_events=[[6, calisto_main_chute]],
    )
    # Assert that the sensor outputs the expected magnetic field
    assert noisy_rotated_magnetometer.measurement == approx([bx, by, bz], rel=0.1)
    assert len(noisy_rotated_magnetometer.measurement) == 3
    assert noisy_rotated_magnetometer.measured_data[0][1:] == approx(
        [bx, by, bz], rel=0.1
    )
    assert noisy_rotated_magnetometer.measured_data[0][0] == TIME


def test_magnetometer_ned_to_sensor_transformations():
    """Validation of the magnetometer's magnetic field readings and coordinate
        frame rotations through three independent checks.

    1. Comparing WMM reading: With the body and sensor frames aligned with the
       inertial ENU frame (zero rotation), the reading matches the NOAA WMM2025
       test value in Tesla ([B_east, B_north, -B_down]) with no unintended
       alteration.
    2. ENU -> BACS rotation: A +90° rotation about the z-axis rotates BACS +x
       to north and +y to west, yielding [B_north, -B_east, -B_down] and
       verifying the inertial-to-body transformation.
    3. BACS -> Sensor rotation: Aligning a tilted sensor's z-axis with the
       geomagnetic field isolates the full field magnitude along the sensor's
       z-axis ([0, 0, ||B||]), verifying the body-to-sensor transformation.
    """

    env_2027 = Environment(
        date=(2027, 7, 2, 12), latitude=-13, longitude=-59, elevation=0
    )
    # NOAA WMM2025 test values for (2027.5, 0 km, 13° S, 59° W) in T
    b_north_ref, b_east_ref, b_down_ref = (
        21365.849306e-9,
        -6732.560620e-9,
        -6112.313520e-9,
    )
    relative_position, u_dot = Vector([0, 0, 0]), [0.0] * 13

    # 1) Comparing WMM reading
    ideal_mag = Magnetometer(sampling_rate=100, orientation=(0, 0, 0))
    ideal_mag.measure(
        time=0.0,
        u=[0.0] * 6 + [1.0] + [0.0] * 6,
        u_dot=u_dot,
        relative_position=relative_position,
        environment=env_2027,
    )
    b_inertial = Vector(ideal_mag.measurement)
    assert ideal_mag.measurement == approx(
        [b_east_ref, b_north_ref, -b_down_ref], abs=0.01e-9
    )

    # 2) ENU -> BACS rotation
    ideal_mag.measure(
        time=0.0,
        u=[0.0] * 6 + list(euler313_to_quaternions(np.pi / 2, 0.0, 0.0)) + [0.0] * 3,
        u_dot=u_dot,
        relative_position=relative_position,
        environment=env_2027,
    )
    assert ideal_mag.measurement == approx(
        [b_north_ref, -b_east_ref, -b_down_ref], abs=0.01e-9
    )

    # 3) BACS -> Sensor rotation
    rotated_mag = Magnetometer(sampling_rate=100, orientation=(60, 60, 60))
    n_hat, b_hat = rotated_mag.normal_vector.unit_vector, b_inertial.unit_vector
    dot_product = max(-1.0, min(1.0, Vector.dot(n_hat, b_hat)))
    half_theta = np.arccos(dot_product) / 2.0
    quat_align_b = [
        np.cos(half_theta),
        *(Vector.cross(n_hat, b_hat).unit_vector * np.sin(half_theta)),
    ]

    rotated_mag.measure(
        time=0.0,
        u=[0.0] * 6 + quat_align_b + [0.0] * 3,
        u_dot=u_dot,
        relative_position=relative_position,
        environment=env_2027,
    )
    assert rotated_mag.measurement == approx([0.0, 0.0, abs(b_inertial)], abs=1e-12)


def test_noisy_rotated_accelerometer(noisy_rotated_accelerometer, example_plain_env):
    """Test the measure method of the Accelerometer class. Checks if saved
    measurement is (ax,ay,az) and if measured_data is [(t, (ax,ay,az)), ...]
    """

    # calculate acceleration at sensor position in inertial frame
    relative_position = Vector([0.4, 0.4, 1])
    # An accelerometer reports proper acceleration: the inertial acceleration
    # less the local gravitational field. Gravity points down, so the term it
    # contributes points up, which is why one sitting still reads +g, not 0.
    gravity = example_plain_env.gravity.get_value_opt(U[2])
    inertial_acceleration = Vector(U_DOT[3:6]) - Vector([0, 0, -gravity])
    omega = Vector(U[10:13])
    omega_dot = Vector(U_DOT[10:13])
    acceleration = (
        inertial_acceleration
        + Vector.cross(omega_dot, relative_position)
        + Vector.cross(omega, Vector.cross(omega, relative_position))
    )

    # calculate total rotation matrix
    cross_axis_sensitivity = Matrix(
        [
            [1, 0.005, 0.005],
            [0.005, 1, 0.005],
            [0.005, 0.005, 1],
        ]
    )
    sensor_rotation = Matrix.transformation(
        euler313_to_quaternions(*np.deg2rad([60, 60, 60]))
    )
    total_rotation = sensor_rotation @ cross_axis_sensitivity
    rocket_rotation = Matrix.transformation(U[6:10]).transpose
    # expected measurement without noise
    ax, ay, az = total_rotation @ (rocket_rotation @ acceleration)
    # expected measurement with constant bias
    ax += 0.5
    ay += 0.5
    az += 0.5

    # A twin with the same RNG state but no gravity draws the same noise, so
    # the gap between the two readings is exactly the rotated g at U[2].
    without_gravity = copy.deepcopy(noisy_rotated_accelerometer)
    without_gravity.consider_gravity = False

    # check last measurement considering noise error bounds
    for accelerometer in (noisy_rotated_accelerometer, without_gravity):
        accelerometer.measure(
            time=TIME,
            u=U,
            u_dot=U_DOT,
            relative_position=relative_position,
            environment=example_plain_env,
        )
    gravity_reading = np.subtract(
        noisy_rotated_accelerometer.measurement, without_gravity.measurement
    )
    expected_gravity = total_rotation @ (rocket_rotation @ Vector([0, 0, gravity]))
    assert gravity_reading == approx([*expected_gravity], abs=1e-9)
    assert noisy_rotated_accelerometer.measurement == approx([ax, ay, az], rel=0.1)
    assert len(noisy_rotated_accelerometer.measurement) == 3
    assert noisy_rotated_accelerometer.measured_data[0][1:] == approx(
        [ax, ay, az], rel=0.1
    )
    assert noisy_rotated_accelerometer.measured_data[0][0] == TIME


@pytest.mark.parametrize(
    "power_interference, hard_iron_distortion, soft_iron_distortion, activation_signal_interference, communications_interference",
    [
        (
            "a",
            [10, 10, 0],
            "plates",
            "wires",
            "wires",
        ),  # wrong power_interference: not allowed str
        (
            "personalized",
            [10, 10, 0],
            "plates",
            None,
            None,
        ),  # wrong personalized inputs: activaiton signal and communications interference cannot be None
        (
            "personalized",
            [10, 10, 0],
            "plates",
            "a",
            None,
        ),  # wrong activaiton_signal_interference: not allowed str
        (
            "personalized",
            [10, 10, 0],
            "plates",
            3,
            "None",
        ),  # wrong communications_interference: not allowed str
        (
            "personalized",
            [10, 10, 0],
            "a",
            3,
            "None",
        ),  # wrong soft_iron_distortion: not allowed str
    ],
)
def test_magnetometer_valid_parameters(
    power_interference,
    hard_iron_distortion,
    soft_iron_distortion,
    activation_signal_interference,
    communications_interference,
):
    """
    Validation of the input parameters of the arguments that are
    unique of the magnetometer (not shared with parent classes).
    """
    # common attributes
    with pytest.raises(InvalidParameterError):
        Magnetometer(
            sampling_rate=40,
            hard_iron_distortion=hard_iron_distortion,
            soft_iron_distortion=soft_iron_distortion,
            power_interference=power_interference,
            activation_signal_interference=activation_signal_interference,
            communications_interference=communications_interference,
        )


def test_from_dict_magnetometer():
    all_default_magnetometer_dict = {
        "sampling_rate": 40,
    }
    all_default_magnetometer = Magnetometer.from_dict(all_default_magnetometer_dict)
    assert isinstance(all_default_magnetometer, Magnetometer)

    nothing_default_magnetometer_dict = {
        "sampling_rate": 100.0,
        "orientation": (0.0, 0.0, 0.0),
        "measurement_range": 16.0,
        "resolution": 16,
        "hard_iron_distortion": 0.05,
        "soft_iron_distortion": 3 * Matrix.identity(),
        "power_interference": 0.01,
        "activation_signal_interference": None,
        "communications_interference": None,
        "noise_density": 0.001,
        "noise_variance": 0.05,
        "random_walk_density": 0.0001,
        "random_walk_variance": 0.01,
        "constant_bias": 0.02,
        "operating_temperature": 298.15,
        "temperature_bias": 0.005,
        "temperature_scale_factor": 0.001,
        "cross_axis_sensitivity": 0.02,
    }
    nothing_default_magnetometer = Magnetometer.from_dict(
        nothing_default_magnetometer_dict
    )
    assert isinstance(nothing_default_magnetometer, Magnetometer)


def test_accelerometer_at_rest_reads_gravity_upward(example_plain_env):
    """An accelerometer standing still reads +g along its up axis, not zero.

    The test above recomputes the expression under test, so a flipped gravity
    term gets mirrored into agreement there instead of being caught. This one
    says what the instrument does rather than how it is computed: it senses
    the support force holding it up, so at rest it reports g upward. Reversing
    the sign in ``Accelerometer.measure`` fails here.

    Every noise, bias and drift parameter is left at its default, all of which
    are zero, so the measurement is exact rather than bounded.
    """
    at_rest = [0.0] * 13
    at_rest[6] = 1.0  # identity attitude, so sensor axes are the inertial ones
    still = [0.0] * 13
    gravity = example_plain_env.gravity.get_value_opt(0)

    sensing_gravity = Accelerometer(sampling_rate=100, consider_gravity=True)
    sensing_gravity.measure(
        time=0,
        u=at_rest,
        u_dot=still,
        relative_position=Vector([0, 0, 0]),
        environment=example_plain_env,
    )

    assert sensing_gravity.measurement == approx([0, 0, gravity], abs=1e-12)

    # Without the flag the same sensor reports the coordinate acceleration, so
    # the whole of what the flag contributes is that one upward g.
    ignoring_gravity = Accelerometer(sampling_rate=100, consider_gravity=False)
    ignoring_gravity.measure(
        time=0,
        u=at_rest,
        u_dot=still,
        relative_position=Vector([0, 0, 0]),
        environment=example_plain_env,
    )

    assert ignoring_gravity.measurement == approx([0, 0, 0], abs=1e-12)


def test_accelerometer_reads_gravity_at_its_altitude():
    """Gravity is evaluated at the altitude ``u[2]``, not at the x velocity ``u[3]``."""
    env = Environment(gravity=lambda height: 10 - height / 1000)
    hovering = [0.0] * 13
    hovering[2] = 5000  # altitude, where gravity is 5 m/s^2
    hovering[3] = 2000  # x velocity, where gravity would be 8 m/s^2
    hovering[6] = 1.0  # identity attitude

    accelerometer = Accelerometer(sampling_rate=100, consider_gravity=True)
    accelerometer.measure(
        time=0,
        u=hovering,
        u_dot=[0.0] * 13,
        relative_position=Vector([0, 0, 0]),
        environment=env,
    )

    assert accelerometer.measurement == approx([0, 0, 5], abs=1e-12)


def test_accelerometer_prefers_the_gravity_it_is_given():
    """The ``gravity`` kwarg passed by ``Flight`` wins over ``environment.gravity``."""
    env = Environment(gravity=lambda height: 10 - height / 1000)
    hovering = [0.0] * 13
    hovering[2] = 5000
    hovering[6] = 1.0

    accelerometer = Accelerometer(sampling_rate=100, consider_gravity=True)
    accelerometer.measure(
        time=0,
        u=hovering,
        u_dot=[0.0] * 13,
        relative_position=Vector([0, 0, 0]),
        environment=env,
        gravity=7,
    )

    assert accelerometer.measurement == approx([0, 0, 7], abs=1e-12)


def test_accelerometer_without_gravity_does_not_need_environment():
    """With ``consider_gravity=False`` no gravity is looked up at all."""
    at_rest = [0.0] * 13
    at_rest[6] = 1.0

    accelerometer = Accelerometer(sampling_rate=100, consider_gravity=False)
    accelerometer.measure(
        time=0, u=at_rest, u_dot=[0.0] * 13, relative_position=Vector([0, 0, 0])
    )

    assert accelerometer.measurement == approx([0, 0, 0], abs=1e-12)


def test_noisy_rotated_gyroscope(noisy_rotated_gyroscope, example_plain_env):
    """Test the measure method of the Gyroscope class. Checks if saved
    measurement is (wx,wy,wz) and if measured_data is [(t, (wx,wy,wz)), ...]
    """
    # calculate acceleration at sensor position in inertial frame
    relative_position = Vector([0.4, 0.4, 1])
    omega = Vector(U[10:13])
    # calculate total rotation matrix
    cross_axis_sensitivity = Matrix(
        [
            [1, 0.005, 0.005],
            [0.005, 1, 0.005],
            [0.005, 0.005, 1],
        ]
    )
    sensor_rotation = Matrix.transformation(
        euler313_to_quaternions(*np.deg2rad([-60, -60, -60]))
    )
    total_rotation = sensor_rotation @ cross_axis_sensitivity
    # expected measurement without noise
    wx, wy, wz = total_rotation @ omega
    # expected measurement with constant bias
    wx += 0.5
    wy += 0.5
    wz += 0.5

    # check last measurement considering noise error bounds
    noisy_rotated_gyroscope.measure(
        time=TIME,
        u=U,
        u_dot=U_DOT,
        relative_position=relative_position,
        environment=example_plain_env,
    )
    assert noisy_rotated_gyroscope.measurement == approx([wx, wy, wz], rel=0.3)
    assert len(noisy_rotated_gyroscope.measurement) == 3
    assert noisy_rotated_gyroscope.measured_data[0][1:] == approx([wx, wy, wz], rel=0.3)
    assert noisy_rotated_gyroscope.measured_data[0][0] == TIME


def test_noisy_barometer(noisy_barometer, example_plain_env):
    """Test the measure method of the Barometer class. Checks if saved
    measurement is (P) and if measured_data is [(t, P), ...]
    """
    # expected measurement without noise
    relative_position = Vector([0.4, 0.4, 1])
    relative_altitude = (Matrix.transformation(U[6:10]) @ relative_position).z
    P = example_plain_env.pressure(relative_altitude + U[2])
    # expected measurement with constant bias
    P += 0.5

    noisy_barometer.measure(
        time=TIME,
        u=U,
        relative_position=relative_position,
        environment=example_plain_env,
    )
    assert noisy_barometer.measurement == approx(P, rel=0.03)
    assert noisy_barometer.measured_data[0][1] == approx(P, rel=0.03)
    assert noisy_barometer.measured_data[0][0] == TIME


def test_noisy_gnss(noisy_gnss, example_plain_env):
    """Test the measure method of the GnssReceiver class. Checks if saved
    measurement is (latitude, longitude, altitude) and if measured_data is [(t, (latitude, longitude, altitude)), ...]
    """
    # expected measurement without noise
    relative_position = Vector([0.4, 0.4, 1])
    lat, lon = example_plain_env.latitude, example_plain_env.longitude
    earth_radius = example_plain_env.earth_radius
    x, y, z = (Matrix.transformation(U[6:10]) @ relative_position) + Vector(U[0:3])
    drift = (x**2 + y**2) ** 0.5
    bearing = (2 * np.pi - np.arctan2(-x, y)) * (180 / np.pi)
    latitude = np.degrees(
        np.arcsin(
            np.sin(np.radians(lat)) * np.cos(drift / earth_radius)
            + np.cos(np.radians(lat))
            * np.sin(drift / earth_radius)
            * np.cos(np.radians(bearing))
        )
    )
    longitude = np.degrees(
        np.radians(lon)
        + np.arctan2(
            np.sin(np.radians(bearing))
            * np.sin(drift / earth_radius)
            * np.cos(np.radians(lat)),
            np.cos(drift / earth_radius)
            - np.sin(np.radians(lat)) * np.sin(np.radians(latitude)),
        )
    )
    altitude = z

    noisy_gnss.measure(
        time=TIME,
        u=U,
        relative_position=relative_position,
        environment=example_plain_env,
    )
    assert noisy_gnss.measurement == approx([latitude, longitude, altitude], abs=3.2)
    assert len(noisy_gnss.measurement) == 3
    assert noisy_gnss.measured_data[0][1:] == approx(
        [latitude, longitude, altitude], abs=3.2
    )
    assert noisy_gnss.measured_data[0][0] == TIME

    # check last measurement considering noise error bounds
    noisy_gnss.measure(
        time=TIME,
        u=U,
        relative_position=relative_position,
        environment=example_plain_env,
    )
    assert noisy_gnss.measurement == approx([latitude, longitude, altitude], abs=3.2)
    assert len(noisy_gnss.measurement) == 3
    assert noisy_gnss.measured_data[1][1:] == approx(
        [latitude, longitude, altitude], abs=3.2
    )
    assert noisy_gnss.measured_data[1][0] == TIME


@pytest.mark.parametrize(
    "sensor, file_format, expected_header",
    [
        ("ideal_magnetometer", "csv", "t,Bx,By,Bz\n"),
        ("ideal_accelerometer", "csv", "t,ax,ay,az\n"),
        ("ideal_gyroscope", "csv", "t,wx,wy,wz\n"),
        ("ideal_barometer", "csv", "t,pressure\n"),
        ("ideal_gnss", "csv", "t,latitude,longitude,altitude\n"),
    ],
)
def test_export_data_csv(
    sensor, file_format, expected_header, request, example_plain_env
):
    """Test the export_data method for CSV format."""
    sensor = request.getfixturevalue(sensor)

    # Perform measurement
    sensor.measure(
        time=TIME,
        u=U,
        u_dot=U_DOT,
        relative_position=Vector([0, 0, 0]),
        environment=example_plain_env,
    )
    file_name = f"sensors.{file_format}"

    # Export data
    sensor.export_measured_data(file_name, file_format=file_format)

    # Check CSV contents
    with open(file_name, "r") as file:
        contents = file.read()

    expected_data = expected_header
    for data in sensor.measured_data:
        expected_data += ",".join(map(str, data)) + "\n"

    assert contents == expected_data

    os.remove(file_name)


@pytest.mark.parametrize(
    "sensor, file_format, expected_keys",
    [
        ("ideal_magnetometer", "json", ("Bx", "By", "Bz")),
        ("ideal_accelerometer", "json", ("ax", "ay", "az")),
        ("ideal_gyroscope", "json", ("wx", "wy", "wz")),
        ("ideal_barometer", "json", ("pressure",)),
        ("ideal_gnss", "json", ("latitude", "longitude", "altitude")),
    ],
)
def test_export_data_json(
    sensor, file_format, expected_keys, request, example_plain_env
):
    """Test the export_data method for JSON format."""
    sensor = request.getfixturevalue(sensor)

    # Perform measurement
    sensor.measure(
        time=TIME,
        u=U,
        u_dot=U_DOT,
        relative_position=Vector([0, 0, 0]),
        environment=example_plain_env,
    )
    file_name = f"sensors.{file_format}"

    # Export data
    sensor.export_measured_data(file_name, file_format=file_format)

    # Check JSON contents
    with open(file_name, "r") as file:
        contents = json.load(file)

    expected_data = {"t": []}
    for key in expected_keys:
        expected_data[key] = []

    for data in sensor.measured_data:
        expected_data["t"].append(data[0])
        for i, key in enumerate(expected_keys):
            expected_data[key].append(data[i + 1])

    assert contents == expected_data

    os.remove(file_name)


@pytest.mark.parametrize(
    "sensor, file_format, expected_header",
    [
        ("ideal_accelerometer", "csv", "t,ax,ay,az\n"),
        ("ideal_gyroscope", "csv", "t,wx,wy,wz\n"),
    ],
)
def test_export_multiple_sensors_csv(
    sensor, file_format, expected_header, request, example_plain_env
):
    """Test exporting data for multiple instances in CSV format."""
    sensor = request.getfixturevalue(sensor)

    # Perform measurement
    sensor.measure(
        time=TIME,
        u=U,
        u_dot=U_DOT,
        relative_position=Vector([0, 0, 0]),
        environment=example_plain_env,
    )
    sensor.measured_data = [sensor.measured_data[:], sensor.measured_data[:]]
    file_name = f"sensors.{file_format}"

    # Export multiple data
    sensor.export_measured_data(file_name, file_format=file_format)

    # Check CSV for both instances
    with open(f"{file_name}_1", "r") as file:
        contents_1 = file.read()

    with open(f"{file_name}_2", "r") as file:
        contents_2 = file.read()

    expected_data = expected_header
    for data in sensor.measured_data[0]:
        expected_data += ",".join(map(str, data)) + "\n"

    assert contents_1 == expected_data
    assert contents_2 == expected_data

    os.remove(f"{file_name}_1")
    os.remove(f"{file_name}_2")


@pytest.mark.parametrize(
    "sensor, file_format, expected_keys",
    [
        ("ideal_accelerometer", "json", ("ax", "ay", "az")),
        ("ideal_gyroscope", "json", ("wx", "wy", "wz")),
    ],
)
def test_export_multiple_sensors_json(
    sensor, file_format, expected_keys, request, example_plain_env
):
    """Test exporting data for multiple instances in JSON format."""
    sensor = request.getfixturevalue(sensor)

    # Perform measurement
    sensor.measure(
        time=TIME,
        u=U,
        u_dot=U_DOT,
        relative_position=Vector([0, 0, 0]),
        environment=example_plain_env,
    )
    sensor.measured_data = [sensor.measured_data[:], sensor.measured_data[:]]
    file_name = f"sensors.{file_format}"

    # Export multiple data
    sensor.export_measured_data(file_name, file_format=file_format)

    # Check JSON for both instances
    with open(f"{file_name}_1", "r") as file:
        contents_1 = json.load(file)

    with open(f"{file_name}_2", "r") as file:
        contents_2 = json.load(file)

    expected_data = {"t": []}
    for key in expected_keys:
        expected_data[key] = []

    for data in sensor.measured_data[0]:
        expected_data["t"].append(data[0])
        for i, key in enumerate(expected_keys):
            expected_data[key].append(data[i + 1])

    assert contents_1 == expected_data
    assert contents_2 == expected_data

    os.remove(f"{file_name}_1")
    os.remove(f"{file_name}_2")


def test_rotated_accelerometer_reads_along_its_own_axes(example_plain_env):
    """A rotated accelerometer resolves the acceleration onto its own axes.

    ``test_noisy_rotated_accelerometer`` recomputes the expression under test,
    so a rotation applied in the wrong direction gets mirrored into agreement
    there instead of being caught. This one says what the instrument does: the
    sensor's z-axis points along ``normal_vector`` by construction, so an
    acceleration pointing that way in body coordinates must land entirely on
    the z channel, with nothing on x and y. Applying
    ``_total_rotation_sensor_to_body`` instead of its transpose fails here.

    Every noise, bias and drift parameter is left at its default of zero and
    the attitude is the identity, so the body and inertial frames coincide. The
    tolerance only absorbs the rounding of the Euler angle round trip; it is
    nine orders of magnitude below the signal, so the wrong rotation cannot
    slip through it.
    """
    accelerometer = Accelerometer(
        sampling_rate=100, orientation=(60, 60, 60), consider_gravity=False
    )
    normal = accelerometer.normal_vector

    at_rest = [0.0] * 13
    at_rest[6] = 1.0  # identity attitude, so body axes are the inertial ones
    magnitude = 7.0
    accelerating_along_normal = [0.0] * 13
    accelerating_along_normal[3:6] = [magnitude * component for component in normal]

    accelerometer.measure(
        time=0,
        u=at_rest,
        u_dot=accelerating_along_normal,
        relative_position=Vector([0, 0, 0]),
        environment=example_plain_env,
    )

    assert accelerometer.measurement == approx([0, 0, magnitude], abs=1e-9)
