
import numpy as np
import pytest

from src.uncertainty.systematic_perturbations import (
    apply_additive_offset,
    apply_multiplicative_scaling
)


spectrum = np.array([0.2, 0.4, 0.6, 0.8])


def test_additive_offset():
    result = apply_additive_offset(spectrum, 0.05)

    expected = np.array([0.25, 0.45, 0.65, 0.85])

    assert np.allclose(result, expected)


def test_multiplicative_scaling():
    result = apply_multiplicative_scaling(spectrum, 1.05)

    expected = spectrum * 1.05

    assert np.allclose(result, expected)


def test_original_spectrum_unchanged():
    original = spectrum.copy()

    apply_additive_offset(spectrum, 0.05)
    apply_multiplicative_scaling(spectrum, 1.05)

    assert np.array_equal(spectrum, original)


def test_negative_scaling_rejected():
    with pytest.raises(ValueError):
        apply_multiplicative_scaling(spectrum, -1.0)


def test_zero_scaling_rejected():
    with pytest.raises(ValueError):
        apply_multiplicative_scaling(spectrum, 0)


def test_non_finite_offset_rejected():
    with pytest.raises(ValueError):
        apply_additive_offset(spectrum, np.nan)


def test_non_finite_spectrum_rejected():
    bad_spectrum = np.array([0.2, np.nan, 0.6])

    with pytest.raises(ValueError):
        apply_multiplicative_scaling(bad_spectrum, 1.05)


def test_multidimensional_spectrum_rejected():
    bad_spectrum = np.array([[0.2, 0.4], [0.6, 0.8]])

    with pytest.raises(ValueError):
        apply_additive_offset(bad_spectrum, 0.05)
