
import numpy as np
import pytest

from src.uncertainty.missing_bands import apply_missing_band


# Synthetic wavelength data for testing
wavelengths = np.array([1.0, 1.5, 2.0, 2.5, 2.7, 2.9, 3.0])
valid_mask = np.ones(7, dtype=bool)


def test_selected_band_is_removed():
    result = apply_missing_band(
        wavelengths, valid_mask, 2.5, 2.8
    )

    expected = np.array(
        [True, True, True, False, False, True, True]
    )

    assert np.array_equal(result, expected)


def test_original_mask_is_unchanged():
    original = valid_mask.copy()

    apply_missing_band(wavelengths, valid_mask, 2.5, 2.8)

    assert np.array_equal(valid_mask, original)


def test_existing_invalid_channels_remain_invalid():
    mask = valid_mask.copy()
    mask[1] = False

    result = apply_missing_band(wavelengths, mask, 2.5, 2.8)

    assert result[1] == False


def test_mismatched_shapes_rejected():
    with pytest.raises(ValueError):
        apply_missing_band(wavelengths, np.ones(5, dtype=bool), 2.5, 2.8)


def test_non_boolean_mask_rejected():
    bad_mask = np.ones(7, dtype=int)

    with pytest.raises(ValueError):
        apply_missing_band(wavelengths, bad_mask, 2.5, 2.8)


def test_invalid_band_boundaries_rejected():
    with pytest.raises(ValueError):
        apply_missing_band(wavelengths, valid_mask, 2.8, 2.5)


def test_non_finite_wavelengths_rejected():
    bad_wavelengths = wavelengths.copy()
    bad_wavelengths[2] = np.nan

    with pytest.raises(ValueError):
        apply_missing_band(bad_wavelengths, valid_mask, 2.5, 2.8)


def test_multidimensional_wavelengths_rejected():
    bad_wavelengths = wavelengths.reshape(1, -1)

    with pytest.raises(ValueError):
        apply_missing_band(bad_wavelengths, valid_mask, 2.5, 2.8)


def test_unordered_wavelengths_rejected():
    bad_wavelengths = np.array([1.0, 1.5, 2.0, 2.9, 2.7, 2.5, 3.0])

    with pytest.raises(ValueError):
        apply_missing_band(bad_wavelengths, valid_mask, 2.5, 2.8)
