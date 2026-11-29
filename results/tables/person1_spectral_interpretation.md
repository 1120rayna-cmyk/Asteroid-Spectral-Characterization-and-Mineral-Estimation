# Person 1 – Spectral Analysis and Scientific Interpretation

## 1. Bennu Dataset

The analysis uses OVIRS observations of asteroid Bennu (101955), acquired by NASA's OSIRIS-REx mission during the Detailed Survey on 7 March 2019.

The SCIL3C product contains the calibrated reflectance factor (I/F) spectrum:
- Original spectral channels: 1393
- Wavelength coverage: 0.392–4.34 µm
- Common analysis interval: 1.8–4.0 µm
- Valid channels in the common analysis interval: 619

The SCIL3A product contains calibrated radiance and an associated radiance uncertainty array. The radiance uncertainty is retained as an instrument-derived uncertainty input and is not treated as SCIL3C I/F uncertainty.

## 2. Spectral Preprocessing

The Bennu spectrum and mineral reference spectra were prepared on a common wavelength grid for comparison.

The analysis used:
- Wavelength alignment and interpolation without extrapolation.
- Finite-value and valid-channel checks.
- A common wavelength interval of 1.8–4.0 µm for the principal comparison.
- A restricted interval of 1.8–3.7 µm for sensitivity analysis.

The restricted interval is motivated by published OVIRS photometry work identifying increased noise in the 3.7–4.3 µm region, associated with weak reflected solar signal.

One negative SCIL3C I/F value occurs within the 1.8–4.0 µm interval, near 3.995 µm. It was not automatically clipped or removed.

## 3. Observation Geometry and Reference Compatibility

The observation has a boresight incidence angle of approximately 77.16° and a boresight emission angle of approximately 74.18°.

The corresponding FOV-averaged angles are approximately:
- Incidence: 62.08°
- Emission: 61.43°
- Phase angle: 7.51°

The field of view was fully filled (FILL_FAC = 1).

The FOV-averaged incidence and emission angles are more appropriate than boresight angles when comparing the observation with published FOV-based photometric selection criteria.

The mineral reference spectra are laboratory reflectance measurements. Their exact measurement geometries are not fully established for all samples. No photometric correction was applied to make the laboratory spectra geometrically equivalent to Bennu's observation.

Consequently, direct spectral comparisons are exploratory and must account for possible geometry-related differences.

## 4. Hydration-Related Band-Depth Comparison

A continuum-removed band-depth comparison was performed using identical wavelength intervals for Bennu and all four mineral references.

Continuum anchor intervals:
- Left: 2.52–2.58 µm
- Right: 3.00–3.08 µm

Band interval:
- 2.65–2.90 µm

| Spectrum | Band minimum (µm) | Apparent band depth |
|---|---:|---:|
| Bennu | 2.7650 | 16.46% |
| Calcite | 2.7902 | 5.81% |
| Magnetite | 2.7142 | 3.83% |
| Olivine | 2.7120 | 84.62% |
| Serpentine | 2.7164 | 95.38% |

Bennu exhibits an absorption feature within the selected 2.65–2.90 µm interval. The mineral reference spectra show substantially different apparent band depths under the same calculation procedure.

These values describe spectral band depth, not mineral abundance. Differences in laboratory measurement geometry, sample properties, and observation conditions prevent direct conversion of these values into mineral proportions.

## 5. Endmember Pairwise Similarity

Pairwise endmember similarity was evaluated using cosine similarity and Pearson correlation over two wavelength intervals.

The calculation used four endmember columns: calcite, magnetite, olivine, and serpentine.

For each interval, the endmember columns were normalized using their L2 norms before calculating cosine similarity and the matrix condition number. Pearson correlation was calculated using the original filtered endmember columns.

### 1.8–4.0 µm

| Mineral pair | Cosine similarity | Pearson correlation |
|---|---:|---:|
| Calcite–Magnetite | 0.9366 | -0.8784 |
| Calcite–Olivine | 0.9286 | 0.6628 |
| Calcite–Serpentine | 0.9456 | 0.6335 |
| Magnetite–Olivine | 0.8342 | -0.8166 |
| Magnetite–Serpentine | 0.8736 | -0.7860 |
| Olivine–Serpentine | 0.9958 | 0.9928 |

### 1.8–3.7 µm

| Mineral pair | Cosine similarity | Pearson correlation |
|---|---:|---:|
| Calcite–Magnetite | 0.9595 | -0.8573 |
| Calcite–Olivine | 0.9305 | 0.7283 |
| Calcite–Serpentine | 0.9482 | 0.6836 |
| Magnetite–Olivine | 0.8394 | -0.8747 |
| Magnetite–Serpentine | 0.8775 | -0.8333 |
| Olivine–Serpentine | 0.9959 | 0.9925 |

The strongest pairwise similarity occurs between olivine and serpentine in both wavelength intervals. Their cosine similarity is approximately 0.996 and their Pearson correlation is approximately 0.993.

This indicates very strong similarity between the two reference spectra and suggests that distinguishing their individual contributions may be difficult in a multicomponent fit.

Cosine similarity and Pearson correlation measure different properties. In particular, some pairs have high cosine similarity but strongly negative Pearson correlation. These measures should therefore not be interpreted interchangeably.

## 6. Endmember Matrix Condition Number

The condition number was calculated from the L2-normalized endmember matrix using singular value decomposition.

| Wavelength interval | Valid channels | Endmembers | Condition number |
|---|---:|---:|---:|
| 1.8–4.0 µm | 619 | 4 | 55.5458 |
| 1.8–3.7 µm | 559 | 4 | 63.5188 |

Restricting the interval to 1.8–3.7 µm increases the condition number by approximately 14.35%.

The increase indicates that the normalized endmember matrix is more ill-conditioned over the restricted interval. This can imply greater sensitivity of fitted coefficients to small changes in the input spectrum or endmember data.

The condition number describes the numerical conditioning of the endmember matrix; it does not independently establish mineral abundance or the accuracy of a particular mineral estimate.

## 7. Interpretation Alongside NNLS Results

The NNLS results should be interpreted in the context of endmember similarity and matrix conditioning.

The strong olivine–serpentine similarity provides a plausible explanation for difficulty separating their contributions. A zero fitted coefficient does not establish that a mineral is physically absent. It means that the fitting procedure did not assign that endmember a positive coefficient under the particular model, data, and endmember combination.

The fitted coefficients are nonnegative model coefficients and are not normalized mineral percentages or independently validated abundance estimates.

## 8. Instrument Uncertainty and Limitations

The SCIL3A radiance product provides a per-channel radiance uncertainty array. The available SCIL3C I/F product does not contain a corresponding propagated I/F uncertainty array.

Therefore:
- SCIL3A radiance uncertainty is a documented instrument-derived input.
- It must not be directly presented as SCIL3C I/F uncertainty.
- A fractional perturbation derived from relative radiance uncertainty and applied to I/F would be an exploratory proxy, not measured I/F uncertainty.
- The available documentation does not establish that the uncertainty values are necessarily 1-sigma standard deviations or that channels are statistically independent.

Further uncertainty propagation would be needed to establish a defensible SCIL3C I/F uncertainty estimate.

## 9. Overall Scientific Interpretation

The Bennu spectrum contains an absorption feature in the selected 2.65–2.90 µm interval. The laboratory reference spectra exhibit substantially different apparent band depths, while the olivine and serpentine references are highly similar to one another across both tested wavelength intervals.

The endmember matrix is more ill-conditioned when the analysis is restricted to 1.8–3.7 µm. These results highlight potential limitations in separating individual mineral contributions using the selected reference spectra.

The spectral comparisons and NNLS coefficients should therefore be presented as exploratory mineral-characterization results rather than definitive mineral-abundance measurements.

## 10. Reproducibility Notes

The pairwise similarity and condition-number results were obtained from Person 2's `nnls-mineral-estimation` branch.

Source commit: `9025a0b`

Source script:
`src/mineral_estimation/endmember_similarity.py`

Result files:
- `results/mineral_estimation/endmember_pairwise_similarity.csv`
- `results/mineral_estimation/endmember_condition_numbers.csv`

The analysis used 619 valid channels for 1.8–4.0 µm and 559 valid channels for 1.8–3.7 µm.
