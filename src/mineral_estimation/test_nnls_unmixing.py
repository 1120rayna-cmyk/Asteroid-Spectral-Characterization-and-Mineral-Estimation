
import numpy as np
import pytest

from src.mineral_estimation.nnls_unmixing import estimate_abundances


@pytest.fixture
def synthetic_data():
    """Create a reproducible synthetic mineral mixture."""

    rng = np.random.default_rng(42)

    n_channels = 619
    n_minerals = 4

    endmembers = rng.uniform(0.1, 1.0, size=(n_channels, n_minerals))

    true_abundances = np.array([0.20, 0.30, 0.10, 0.40])

    spectrum = endmembers @ true_abundances

    valid_mask = np.ones(n_channels, dtype=bool)
    valid_mask[[10, 200]] = False

    return spectrum, endmembers, valid_mask, true_abundances


def test_recovers_synthetic_abundances(synthetic_data):
    spectrum, endmembers, valid_mask, true_abundances = synthetic_data

    abundances, reconstructed = estimate_abundances(
        spectrum, endmembers, valid_mask
    )

    assert np.allclose(abundances, true_abundances, atol=1e-6)
    assert np.all(abundances >= 0)

    assert reconstructed.shape == spectrum.shape
    assert np.all(np.isnan(reconstructed[~valid_mask]))
    assert np.all(np.isfinite(reconstructed[valid_mask]))


def test_reconstruction_rmse(synthetic_data):
    spectrum, endmembers, valid_mask, _ = synthetic_data

    _, reconstructed = estimate_abundances(
        spectrum, endmembers, valid_mask
    )

    rmse = np.sqrt(
        np.mean((spectrum[valid_mask] - reconstructed[valid_mask]) ** 2)
    )

    assert rmse < 1e-6


def test_invalid_spectrum_dimensions(synthetic_data):
    spectrum, endmembers, valid_mask, _ = synthetic_data

    with pytest.raises(ValueError, match="spectrum must be a 1D array"):
        estimate_abundances(spectrum.reshape(-1, 1), endmembers, valid_mask)


def test_invalid_endmember_dimensions(synthetic_data):
    spectrum, endmembers, valid_mask, _ = synthetic_data

    with pytest.raises(ValueError, match="endmembers must be a 2D array"):
        estimate_abundances(spectrum, endmembers[:, 0], valid_mask)


def test_mismatched_channel_dimensions(synthetic_data):
    spectrum, endmembers, valid_mask, _ = synthetic_data

    with pytest.raises(ValueError, match="same number of channels"):
        estimate_abundances(spectrum[:-1], endmembers, valid_mask)


def test_zero_mineral_columns(synthetic_data):
    spectrum, _, valid_mask, _ = synthetic_data

    empty_endmembers = np.empty((spectrum.shape[0], 0))

    with pytest.raises(ValueError, match="at least one mineral column"):
        estimate_abundances(spectrum, empty_endmembers, valid_mask)


def test_non_boolean_validity_mask(synthetic_data):
    spectrum, endmembers, _, _ = synthetic_data

    integer_mask = np.ones(spectrum.shape[0], dtype=int)

    with pytest.raises(TypeError, match="Boolean"):
        estimate_abundances(spectrum, endmembers, integer_mask)


def test_invalid_mask_dimensions(synthetic_data):
    spectrum, endmembers, _, _ = synthetic_data

    invalid_mask = np.ones((spectrum.shape[0], 1), dtype=bool)

    with pytest.raises(ValueError, match="valid_mask must be a 1D array"):
        estimate_abundances(spectrum, endmembers, invalid_mask)


def test_mismatched_mask_length(synthetic_data):
    spectrum, endmembers, _, _ = synthetic_data

    invalid_mask = np.ones(spectrum.shape[0] - 1, dtype=bool)

    with pytest.raises(ValueError, match="valid_mask must have the same number"):
        estimate_abundances(spectrum, endmembers, invalid_mask)


def test_empty_valid_mask(synthetic_data):
    spectrum, endmembers, _, _ = synthetic_data

    empty_mask = np.zeros(spectrum.shape[0], dtype=bool)

    with pytest.raises(ValueError, match="No valid finite wavelength channels"):
        estimate_abundances(spectrum, endmembers, empty_mask)


def test_non_finite_channels_are_excluded(synthetic_data):
    spectrum, endmembers, valid_mask, _ = synthetic_data

    spectrum_with_nan = spectrum.copy()
    endmembers_with_inf = endmembers.copy()

    spectrum_with_nan[5] = np.nan
    endmembers_with_inf[8, 0] = np.inf

    _, reconstructed = estimate_abundances(
        spectrum_with_nan,
        endmembers_with_inf,
        valid_mask
    )

    assert np.isnan(reconstructed[5])
    assert np.isnan(reconstructed[8])


def test_input_arrays_are_not_modified(synthetic_data):
    spectrum, endmembers, valid_mask, _ = synthetic_data

    original_spectrum = spectrum.copy()
    original_endmembers = endmembers.copy()
    original_mask = valid_mask.copy()

    estimate_abundances(spectrum, endmembers, valid_mask)

    assert np.array_equal(spectrum, original_spectrum)
    assert np.array_equal(endmembers, original_endmembers)
    assert np.array_equal(valid_mask, original_mask)
