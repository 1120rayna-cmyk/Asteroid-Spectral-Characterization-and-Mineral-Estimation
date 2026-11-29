
import numpy as np
import pytest

from src.uncertainty.input_validation import validate_inputs


# Synthetic test data
wavelengths = np.array([1.0, 1.5, 2.0, 2.5, 3.0])
spectrum = np.array([0.2, 0.3, 0.4, 0.5, 0.6])

endmembers = np.array([
    [0.1, 0.2, 0.3],
    [0.2, 0.3, 0.4],
    [0.3, 0.4, 0.5],
    [0.4, 0.5, 0.6],
    [0.5, 0.6, 0.7]
])

valid_mask = np.array([True, True, False, True, True])


def test_wrong_wavelength_dimension():
    with pytest.raises(ValueError, match="Wavelengths must be a 1D array"):
        validate_inputs(
            wavelengths.reshape(5, 1), spectrum, endmembers, valid_mask
        )


def test_spectrum_length_mismatch():
    with pytest.raises(ValueError, match="Wavelength and spectrum lengths"):
        validate_inputs(wavelengths, spectrum[:4], endmembers, valid_mask)


def test_endmember_channel_mismatch():
    with pytest.raises(ValueError, match="endmember channel counts"):
        validate_inputs(wavelengths, spectrum, endmembers[:4], valid_mask)


def test_mask_length_mismatch():
    with pytest.raises(ValueError, match="Valid mask length"):
        validate_inputs(wavelengths, spectrum, endmembers, valid_mask[:4])


def test_non_boolean_mask():
    bad_mask = np.array([1, 1, 0, 1, 1])

    with pytest.raises(ValueError, match="Boolean values"):
        validate_inputs(wavelengths, spectrum, endmembers, bad_mask)


def test_non_finite_spectrum_value():
    bad_spectrum = spectrum.copy()
    bad_spectrum[1] = np.nan

    with pytest.raises(ValueError, match="non-finite values"):
        validate_inputs(wavelengths, bad_spectrum, endmembers, valid_mask)


def test_non_finite_endmember_value():
    bad_endmembers = endmembers.copy()
    bad_endmembers[2, 0] = np.nan
    all_valid = np.ones(5, dtype=bool)

    with pytest.raises(ValueError, match="non-finite values"):
        validate_inputs(wavelengths, spectrum, bad_endmembers, all_valid)


def test_no_valid_channels():
    empty_mask = np.zeros(5, dtype=bool)

    with pytest.raises(ValueError, match="No valid wavelength channels"):
        validate_inputs(wavelengths, spectrum, endmembers, empty_mask)


def test_unordered_wavelengths():
    bad_wavelengths = np.array([1.0, 1.5, 2.0, 3.0, 2.5])

    with pytest.raises(ValueError, match="strictly increasing"):
        validate_inputs(bad_wavelengths, spectrum, endmembers, valid_mask)
