
import numpy as np
import pytest

from src.uncertainty.experiment_runner import run_experiment


# Synthetic test data only
wavelengths = np.array([1.0, 1.5, 2.0, 2.5, 2.7, 2.9, 3.0])
spectrum = np.array([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
valid_mask = np.ones(7, dtype=bool)


def test_no_perturbations():
    result, mask = run_experiment(
        wavelengths, spectrum, valid_mask
    )

    assert np.array_equal(result, spectrum)
    assert np.array_equal(mask, valid_mask)


def test_additive_offset():
    result, mask = run_experiment(
        wavelengths, spectrum, valid_mask, offset=0.05
    )

    assert np.allclose(result, spectrum + 0.05)
    assert np.array_equal(mask, valid_mask)


def test_multiplicative_scaling():
    result, mask = run_experiment(
        wavelengths, spectrum, valid_mask, scaling_factor=1.05
    )

    assert np.allclose(result, spectrum * 1.05)


def test_missing_band():
    result, mask = run_experiment(
        wavelengths, spectrum, valid_mask,
        missing_bands=[(2.5, 2.8)]
    )

    expected = np.array(
        [True, True, True, False, False, True, True]
    )

    assert np.array_equal(mask, expected)
    assert np.array_equal(result, spectrum)


def test_combined_perturbations():
    rng = np.random.default_rng(42)

    result, mask = run_experiment(
        wavelengths,
        spectrum,
        valid_mask,
        noise_sigma=0.01,
        offset=0.02,
        scaling_factor=1.05,
        missing_bands=[(2.5, 2.8)],
        rng=rng
    )

    assert result.shape == spectrum.shape
    assert mask.shape == valid_mask.shape
    assert np.sum(~mask) == 2


def test_original_arrays_unchanged():
    original_spectrum = spectrum.copy()
    original_mask = valid_mask.copy()

    run_experiment(
        wavelengths, spectrum, valid_mask,
        offset=0.05,
        missing_bands=[(2.5, 2.8)]
    )

    assert np.array_equal(spectrum, original_spectrum)
    assert np.array_equal(valid_mask, original_mask)


def test_mismatched_shapes_rejected():
    with pytest.raises(ValueError):
        run_experiment(
            wavelengths, spectrum[:-1], valid_mask
        )


def test_non_boolean_mask_rejected():
    with pytest.raises(ValueError):
        run_experiment(
            wavelengths, spectrum, np.ones(7, dtype=int)
        )


def test_unordered_wavelengths_rejected():
    bad_wavelengths = np.array(
        [1.0, 1.5, 2.0, 2.9, 2.7, 2.5, 3.0]
    )

    with pytest.raises(ValueError):
        run_experiment(bad_wavelengths, spectrum, valid_mask)
