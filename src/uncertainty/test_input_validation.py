
import numpy as np
from input_validation import validate_inputs


# Valid synthetic data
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


def run_test(test_name, test_inputs, expected_error):
    try:
        validate_inputs(*test_inputs)
        print(f"FAIL: {test_name} — error was not raised.")
    except ValueError as error:
        if expected_error in str(error):
            print(f"PASS: {test_name}")
        else:
            print(f"FAIL: {test_name} — unexpected error: {error}")


# Test 1: Wrong wavelength dimension
run_test(
    "Wrong wavelength dimension",
    (wavelengths.reshape(5, 1), spectrum, endmembers, valid_mask),
    "Wavelengths must be a 1D array."
)

# Test 2: Spectrum length mismatch
run_test(
    "Spectrum length mismatch",
    (wavelengths, spectrum[:4], endmembers, valid_mask),
    "Wavelength and spectrum lengths do not match."
)

# Test 3: Endmember channel mismatch
run_test(
    "Endmember channel mismatch",
    (wavelengths, spectrum, endmembers[:4], valid_mask),
    "Wavelength and endmember channel counts do not match."
)

# Test 4: Mask length mismatch
run_test(
    "Mask length mismatch",
    (wavelengths, spectrum, endmembers, valid_mask[:4]),
    "Valid mask length does not match the channel count."
)

# Test 5: Non-Boolean mask
run_test(
    "Non-Boolean mask",
    (wavelengths, spectrum, endmembers, np.array([1, 1, 0, 1, 1])),
    "Valid mask must contain Boolean values (True/False)."
)

# Test 6: Non-finite spectrum value in a selected channel
bad_spectrum = spectrum.copy()
bad_spectrum[1] = np.nan

run_test(
    "Non-finite spectrum value",
    (wavelengths, bad_spectrum, endmembers, valid_mask),
    "Valid spectrum channels contain non-finite values."
)

# Test 7: Non-finite endmember value in a selected channel
bad_endmembers = endmembers.copy()
bad_endmembers[2, 0] = np.nan
bad_mask = np.array([True, True, True, True, True])

run_test(
    "Non-finite endmember value",
    (wavelengths, spectrum, bad_endmembers, bad_mask),
    "Valid endmember channels contain non-finite values."
)

# Test 8: No selected channels
empty_mask = np.array([False, False, False, False, False])

run_test(
    "No valid channels",
    (wavelengths, spectrum, endmembers, empty_mask),
    "No valid wavelength channels are available."
)

# Test 9: Wavelengths not strictly increasing
bad_wavelengths = np.array([1.0, 1.5, 2.0, 3.0, 2.5])

run_test(
    "Unordered wavelengths",
    (bad_wavelengths, spectrum, endmembers, valid_mask),
    "Valid wavelengths must be strictly increasing."
)
