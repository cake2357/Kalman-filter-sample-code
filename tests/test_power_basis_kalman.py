import numpy as np

from scripts.generate_data import generate_time_varying_polynomial_stream
from src.power_basis_kalman import PowerBasisKalmanFilter, fit_power_basis, power_basis


def test_fit_recovers_noise_free_coefficients() -> None:
    x = np.linspace(-1, 1, 20)
    expected = np.array([1.0, -2.0, 0.5])
    y = power_basis(x, 2) @ expected
    result = fit_power_basis(x, y, degree=2)
    np.testing.assert_allclose(result.coefficients, expected, atol=1e-12)


def test_kalman_updates_toward_new_observations() -> None:
    initial_x = np.linspace(-1, 0, 20)
    expected = np.array([0.5, 1.2])
    rng = np.random.default_rng(0)
    initial_y = power_basis(initial_x, 1) @ expected + rng.normal(
        0, 0.1, initial_x.size
    )
    fit = fit_power_basis(initial_x, initial_y, degree=1)
    kalman = PowerBasisKalmanFilter.from_fit(
        fit, measurement_variance=0.01, process_variance=1e-4
    )
    for x_new in np.linspace(0.01, 1, 100):
        y_new = power_basis([x_new], 1).reshape(-1) @ expected + rng.normal(0, 0.1)
        kalman.update(x_new, y_new)
    np.testing.assert_allclose(kalman.coefficients, expected, atol=0.08)
    np.testing.assert_allclose(kalman.covariance, kalman.covariance.T, atol=1e-14)


def test_predict_state_uses_state_transition_and_process_covariance() -> None:
    transition = np.array([[1.0, 0.2], [0.0, 0.9]])
    initial_coefficients = np.array([1.0, 2.0])
    initial_covariance = np.array([[2.0, 0.3], [0.3, 1.0]])
    process_covariance = np.diag([0.1, 0.2])
    kalman = PowerBasisKalmanFilter(
        degree=1,
        initial_coefficients=initial_coefficients,
        initial_covariance=initial_covariance,
        measurement_variance=0.5,
        process_variance=process_covariance,
        state_transition=transition,
    )

    predicted = kalman.predict_state()

    np.testing.assert_allclose(predicted, transition @ initial_coefficients)
    np.testing.assert_allclose(
        kalman.covariance,
        transition @ initial_covariance @ transition.T + process_covariance,
    )


def test_state_transition_defaults_to_identity() -> None:
    kalman = PowerBasisKalmanFilter(
        degree=1,
        initial_coefficients=[1.0, 2.0],
        initial_covariance=np.eye(2),
        measurement_variance=0.5,
        process_variance=0.1,
    )

    np.testing.assert_allclose(kalman.predict_state(), [1.0, 2.0])
    np.testing.assert_allclose(kalman.covariance, np.eye(2) * 1.1)


def test_filter_estimates_coefficient_velocity() -> None:
    kalman = PowerBasisKalmanFilter(
        degree=0,
        initial_coefficients=[0.0],
        initial_covariance=[[0.0]],
        measurement_variance=1.0,
        initial_velocity_covariance=1.0,
    )

    kalman.update(x=0.0, y=2.0)

    np.testing.assert_allclose(kalman.coefficients, [1.0])
    np.testing.assert_allclose(kalman.coefficient_velocities, [1.0])
    np.testing.assert_allclose(kalman.predict_state(), [2.0])


def test_known_initial_velocity_advances_coefficients() -> None:
    kalman = PowerBasisKalmanFilter(
        degree=1,
        initial_coefficients=[1.0, 2.0],
        initial_covariance=np.eye(2),
        measurement_variance=0.5,
        initial_coefficient_velocities=[0.5, -0.25],
        time_step=2.0,
    )

    np.testing.assert_allclose(kalman.predict_state(), [2.0, 1.5])
    np.testing.assert_allclose(kalman.coefficient_velocities, [0.5, -0.25])


def test_state_transition_must_have_state_shape() -> None:
    with np.testing.assert_raises_regex(ValueError, "state_transition"):
        PowerBasisKalmanFilter(
            degree=1,
            initial_coefficients=[1.0, 2.0],
            initial_covariance=np.eye(2),
            measurement_variance=0.5,
            state_transition=np.eye(3),
        )


def test_time_varying_data_uses_gradually_changing_coefficients() -> None:
    x, y, coefficient_history = generate_time_varying_polynomial_stream(
        degree=2,
        n_samples=11,
        noise_std=0.0,
        seed=7,
        drift_scale=0.5,
        randomize_x=False,
    )

    assert coefficient_history.shape == (11, 3)
    expected_step = np.array([0.8, 1.2, -0.9]) * 0.5 / 10
    np.testing.assert_allclose(
        np.diff(coefficient_history, axis=0),
        np.broadcast_to(expected_step, (10, 3)),
    )
    expected_y = np.einsum("ij,ij->i", power_basis(x, 2), coefficient_history)
    np.testing.assert_allclose(y, expected_y)


def test_time_varying_data_separates_x_from_time_and_delays_drift() -> None:
    x, y, coefficient_history = generate_time_varying_polynomial_stream(
        degree=2,
        n_samples=20,
        noise_std=0.0,
        seed=7,
        drift_start=5,
    )

    np.testing.assert_allclose(
        coefficient_history[:6],
        np.broadcast_to(coefficient_history[0], (6, 3)),
    )
    np.testing.assert_allclose(
        coefficient_history[-1] - coefficient_history[0],
        [0.8, 1.2, -0.9],
    )
    assert not np.all(np.diff(x) > 0)
    expected_y = np.einsum("ij,ij->i", power_basis(x, 2), coefficient_history)
    np.testing.assert_allclose(y, expected_y)


def test_time_varying_filter_recovers_drift_with_independent_x() -> None:
    x, y, coefficient_history = generate_time_varying_polynomial_stream(
        degree=2,
        n_samples=150,
        noise_std=0.1,
        seed=42,
        drift_start=29,
    )
    fit = fit_power_basis(x[:30], y[:30], degree=2)
    kalman = PowerBasisKalmanFilter.from_fit(
        fit,
        measurement_variance=0.1**2,
        initial_velocity_covariance=1e-4,
    )

    for x_new, y_new in zip(x[30:], y[30:]):
        kalman.update(x_new, y_new)

    expected_velocity = (
        coefficient_history[-1] - coefficient_history[29]
    ) / (150 - 1 - 29)
    np.testing.assert_allclose(
        kalman.coefficients, coefficient_history[-1], atol=0.12
    )
    np.testing.assert_allclose(
        kalman.coefficient_velocities, expected_velocity, atol=0.002
    )
