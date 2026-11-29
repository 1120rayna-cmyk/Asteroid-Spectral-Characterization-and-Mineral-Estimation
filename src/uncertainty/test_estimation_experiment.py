
import numpy as np
import pytest

from src.uncertainty.estimation_experiment import (
    run_estimation_experiment
)


@pytest.fixture
def synthetic_data():
    rng = np.random.default_rng(42)

    wavelengths = np.linspace(1.8, 4.0, 100)

    endmembers = np.column_stack([
        0.2 + 0.1 * np.sin(wavelengths),
        0.3 + 0.1 * np.cos(wavelengths),
        0.4 + 0.05 * np.sin(2 * wavelengths),
        0.5 + 0.05 * np.cos(2 * wavelengths)
    ])

    true_abundances = np.array([0.2, 0.3, 0.1, 0.4])
    spectrum = endmembers @ true_abundances

    valid_mask = np.ones(100, dtype=bool)

    return wavelengths, spectrum, endmembers, valid_mask, true_abundances


def test_baseline_estimation(synthetic_data):
    wavelengths, spectrum, endmembers, mask, expected = synthetic_data

    abundances, reconstructed, modified, modified_mask = (
        run_estimation_experiment(
            wavelengths, spectrum, endmembers, mask
        )
    )

    assert np.allclose(abundances, expected, atol=1e-6)
    assert np.allclose(reconstructed, spectrum, atol=1e-6)
    assert np.array_equal(modified, spectrum)
    assert np.array_equal(modified_mask, mask)


def test_estimation_with_random_noise(synthetic_data):
    wavelengths, spectrum, endmembers, mask, _ = synthetic_data

    abundances, reconstructed, modified, modified_mask = (
        run_estimation_experiment(
            wavelengths, spectrum, endmembers, mask,
            noise_sigma=0.001,
            rng=np.random.default_rng(42)
        )
    )

    assert abundances.shape == (4,)
    assert np.all(abundances >= 0)
    assert np.all(np.isfinite(reconstructed))
    assert np.array_equal(modified_mask, mask)


def test_estimation_with_missing_band(synthetic_data):
    wavelengths, spectrum, endmembers, mask, _ = synthetic_data

    abundances, reconstructed, modified, modified_mask = (
        run_estimation_experiment(
            wavelengths, spectrum, endmembers, mask,
            missing_bands=[(2.5, 3.0)]
        )
    )

    missing = (wavelengths >= 2.5) & (wavelengths <= 3.0)

    assert np.all(~modified_mask[missing])
    assert np.all(np.isnan(reconstructed[missing]))
    assert np.all(np.isfinite(abundances))


def test_combined_perturbations(synthetic_data):
    wavelengths, spectrum, endmembers, mask, _ = synthetic_data

    abundances, reconstructed, modified, modified_mask = (
        run_estimation_experiment(
            wavelengths, spectrum, endmembers, mask,
            noise_sigma=0.001,
            offset=0.002,
            scaling_factor=1.05,
            missing_bands=[(2.5, 3.0)],
            rng=np.random.default_rng(42)
        )
    )

    assert abundances.shape == (4,)
    assert np.all(abundances >= 0)
    assert np.all(np.isfinite(abundances))
    assert np.any(~modified_mask)
    assert np.all(np.isnan(reconstructed[~modified_mask]))


def test_original_inputs_are_not_modified(synthetic_data):
    wavelengths, spectrum, endmembers, mask, _ = synthetic_data

    original_spectrum = spectrum.copy()
    original_endmembers = endmembers.copy()
    original_mask = mask.copy()

    run_estimation_experiment(
        wavelengths, spectrum, endmembers, mask,
        noise_sigma=0.001,
        offset=0.002,
        missing_bands=[(2.5, 3.0)],
        rng=np.random.default_rng(42)
    )

    assert np.array_equal(spectrum, original_spectrum)
    assert np.array_equal(endmembers, original_endmembers)
    assert np.array_equal(mask, original_mask)
