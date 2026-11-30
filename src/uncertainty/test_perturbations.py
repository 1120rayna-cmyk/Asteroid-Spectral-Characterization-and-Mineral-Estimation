
import numpy as np
import pytest
from src.uncertainty.perturbations import add_random_noise


# Synthetic test spectrum (not actual Bennu data)
spectrum = np.array([0.2, 0.4, 0.6, 0.8, 1.0])


def test_noise_is_added():
    rng = np.random.default_rng(42)
    noisy = add_random_noise(spectrum, 0.05, rng)

    assert noisy.shape == spectrum.shape
    assert not np.array_equal(noisy, spectrum)


def test_original_spectrum_is_unchanged():
    original = spectrum.copy()
    rng = np.random.default_rng(42)

    add_random_noise(spectrum, 0.05, rng)

    assert np.array_equal(spectrum, original)


def test_reproducible_noise():
    rng1 = np.random.default_rng(42)
    rng2 = np.random.default_rng(42)

    result1 = add_random_noise(spectrum, 0.05, rng1)
    result2 = add_random_noise(spectrum, 0.05, rng2)

    assert np.array_equal(result1, result2)


def test_channel_wise_noise():
    sigma = np.array([0.01, 0.02, 0.03, 0.04, 0.05])
    rng = np.random.default_rng(42)

    noisy = add_random_noise(spectrum, sigma, rng)

    assert noisy.shape == spectrum.shape


def test_negative_sigma_rejected():
    with pytest.raises(ValueError):
        add_random_noise(spectrum, -0.05)


def test_mismatched_sigma_rejected():
    sigma = np.array([0.01, 0.02])

    with pytest.raises(ValueError):
        add_random_noise(spectrum, sigma)


def test_non_finite_spectrum_rejected():
    bad_spectrum = np.array([0.2, 0.4, np.nan, 0.8, 1.0])

    with pytest.raises(ValueError):
        add_random_noise(bad_spectrum, 0.05)


def test_non_finite_sigma_rejected():
    with pytest.raises(ValueError):
        add_random_noise(spectrum, np.nan)


def test_multidimensional_spectrum_rejected():
    bad_spectrum = np.array([[0.2, 0.4], [0.6, 0.8]])

    with pytest.raises(ValueError):
        add_random_noise(bad_spectrum, 0.05)
