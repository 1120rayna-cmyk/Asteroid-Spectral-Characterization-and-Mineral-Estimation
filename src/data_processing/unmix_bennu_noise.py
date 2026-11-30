from pathlib import Path
import numpy as np
from scipy.optimize import lsq_linear

import matplotlib.pyplot as plt


DATA_DIR = Path(r"C:\Users\ffgon\OneDrive\Desktop\RELAB_lizardite")

ENDMEMBER_FILES = {
    "Serpentine": DATA_DIR / "serpentine.tab.txt",
    "Magnetite": DATA_DIR / "magnetite.tab.txt",
    "Calcite": DATA_DIR / "calcite.tab.txt",
    "Olivine": DATA_DIR / "olivine.tab.txt",
}


def load_relab_spectrum(filepath: Path):
    """Load a RELAB ASCII spectrum, convert nm -> um, and clean invalid values."""
    rows = []
    with filepath.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            try:
                wl = float(parts[0])
                val = float(parts[1])
            except ValueError:
                continue
            if np.isfinite(wl) and np.isfinite(val) and wl > 0 and -0.5 < val < 5.0:
                rows.append((wl, val))

    if not rows:
        raise ValueError(f"No valid numeric (wavelength, reflectance) pairs found in {filepath}")

    arr = np.array(rows, dtype=float)
    wl, refl = arr[:, 0], arr[:, 1]

    # Convert RELAB nanometers -> micrometers
    if np.median(wl) > 50.0:
        wl = wl / 1000.0

    order = np.argsort(wl)
    wl, refl = wl[order], refl[order]
    unique_wl, idx = np.unique(wl, return_index=True)
    return unique_wl, refl[idx]


def stepped_ovirs_rel_uncertainty(wl_um: np.ndarray) -> np.ndarray:
    """Approximate fractional 1-sigma relative uncertainty across OVIRS."""
    sigma_rel = np.full_like(wl_um, 0.005, dtype=float)
    sigma_rel[(wl_um >= 1.10) & (wl_um < 1.80)] = 0.010
    sigma_rel[(wl_um >= 1.80) & (wl_um < 2.40)] = 0.015
    sigma_rel[(wl_um >= 2.40) & (wl_um < 2.85)] = 0.010
    sigma_rel[(wl_um >= 2.85) & (wl_um < 3.50)] = 0.006
    sigma_rel[wl_um >= 3.50] = 0.004
    return sigma_rel


def unmix_nnls(spectrum: np.ndarray, library_matrix: np.ndarray) -> np.ndarray:
    """Constrained non-negative least squares unmixing."""
    res = lsq_linear(library_matrix, spectrum, bounds=(0.0, np.inf))
    return res.x


def main():
    names = []
    raw_spectra = []

    for name, path in ENDMEMBER_FILES.items():
        # Fallback in case Windows did NOT append .txt
        if not path.exists() and path.with_suffix("").exists():
            path = path.with_suffix("")
        if not path.exists():
            raise FileNotFoundError(f"Could not find {path} in {DATA_DIR.resolve()}")

        wl, refl = load_relab_spectrum(path)
        names.append(name)
        raw_spectra.append((wl, refl))
        print(f"Loaded {name:10s}: {len(wl):4d} pts | range {wl.min():.3f} - {wl.max():.3f} um")

    # Shared overlap range across all 4 minerals (1.80 - 4.00 um)
    wl_min = max(0.85, max(wl.min() for wl, _ in raw_spectra))
    wl_max = min(4.00, min(wl.max() for wl, _ in raw_spectra))
    grid_wl = np.linspace(wl_min, wl_max, 400)

    A = np.column_stack([np.interp(grid_wl, wl, refl) for wl, refl in raw_spectra])

    # Bennu-like synthetic test mixture
    true_w = np.array([0.55, 0.25, 0.10, 0.10])
    clean_obs = A @ true_w
    rel_unc = stepped_ovirs_rel_uncertainty(grid_wl)

    est_clean = unmix_nnls(clean_obs, A)

    # Monte Carlo noise propagation (2x OVIRS uncertainty)
    rng = np.random.default_rng(42)
    n_trials = 300
    noise_scale = 2.0

    perturbed_ests = np.zeros((n_trials, len(names)))
    for i in range(n_trials):
        noisy_obs = clean_obs + rng.normal(
            0.0, noise_scale * rel_unc * np.maximum(np.abs(clean_obs), 1e-4)
        )
        perturbed_ests[i] = unmix_nnls(noisy_obs, A)

    mean_est = perturbed_ests.mean(axis=0)
    std_est = perturbed_ests.std(axis=0)
    p5_est = np.percentile(perturbed_ests, 5, axis=0)
    p95_est = np.percentile(perturbed_ests, 95, axis=0)

    print("\n--- Unmixing Results ---")
    for idx, name in enumerate(names):
        print(
            f"{name:10s} | True: {true_w[idx]:.3f} | Clean: {est_clean[idx]:.3f} | "
            f"Noisy: {mean_est[idx]:.3f} ± {std_est[idx]:.3f} (5-95%: [{p5_est[idx]:.3f}, {p95_est[idx]:.3f}])"
        )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    for j, name in enumerate(names):
        ax1.plot(grid_wl, A[:, j], label=name, linewidth=1.5)
    ax1.plot(grid_wl, clean_obs, "k--", label="Mixed Target", linewidth=1.8)
    ax1.set_title(f"Resampled Endmembers ({wl_min:.2f}–{wl_max:.2f} μm)")
    ax1.set_xlabel("Wavelength (μm)")
    ax1.set_ylabel("Reflectance")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    x_pos = np.arange(len(names))
    ax2.bar(x_pos - 0.15, true_w, width=0.3, label="True Weight", color="#4C72B0")
    ax2.bar(x_pos + 0.15, mean_est, width=0.3, yerr=std_est, capsize=4, label="Noisy Mean ± 1σ", color="#DD8452")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(names)
    ax2.set_title(f"Noise Sensitivity ({n_trials} MC trials, {noise_scale}× OVIRS rel. unc.)")
    ax2.set_ylabel("Estimated Weight")
    ax2.legend(fontsize=8)
    ax2.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    out_img = DATA_DIR / "bennu_unmixing_uncertainty.png"
    plt.savefig(out_img, dpi=200)
    print(f"\nSaved plot to {out_img.resolve()}")
    plt.show()


if __name__ == "__main__":
    main()