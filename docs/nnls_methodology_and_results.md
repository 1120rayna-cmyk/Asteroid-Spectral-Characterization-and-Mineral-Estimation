# NNLS-Based Mineral Estimation and Spectral Reconstruction

## 1. Introduction

This work implements Non-Negative Least Squares (NNLS) to estimate the contributions of four mineral endmembers to the observed near-infrared spectrum of asteroid Bennu.

The four mineral endmembers used are:

1. Calcite
2. Magnetite
3. Olivine
4. Serpentine

The main objectives are to:

- Implement an NNLS-based spectral unmixing method.
- Validate the implementation using synthetic mixtures with known coefficients.
- Estimate mineral endmember contributions from the actual Bennu spectrum.
- Reconstruct the Bennu spectrum using the estimated coefficients.
- Evaluate reconstruction accuracy using error metrics and residual analysis.
- Investigate the effects of wavelength selection and endmember normalization.
- Examine endmember similarity and the stability of individual coefficient estimates.

The experiments use two wavelength intervals: 1.8–4.0 µm and 1.8–3.7 µm.

## 2. Theoretical Background

### 2.1 Spectral unmixing

Spectral unmixing is a technique used to represent an observed spectrum as a combination of reference spectra, also called endmembers.

The observed Bennu spectrum is represented by a vector:

\[
\mathbf{y}\in\mathbb{R}^{n}
\]

where \(n\) is the number of wavelength channels.

The endmember matrix is:

\[
\mathbf{E}\in\mathbb{R}^{n\times 4}
\]

Each column of this matrix represents one mineral endmember, with the columns arranged in the order:

\[
[\text{calcite},\text{magnetite},\text{olivine},\text{serpentine}]
\]

The coefficient vector is:

\[
\mathbf{a}=
\begin{bmatrix}
a_1\\a_2\\a_3\\a_4
\end{bmatrix}
\]

The reconstructed spectrum is:

\[
\hat{\mathbf{y}}=\mathbf{E}\mathbf{a}
\]

### 2.2 Non-Negative Least Squares

Ordinary least squares minimizes the squared difference between the observed and reconstructed spectra.

However, unconstrained least squares can produce negative coefficients.

NNLS addresses this by requiring all coefficients to be non-negative:

\[
\boxed{
\hat{\mathbf{a}}=
\arg\min_{\mathbf{a}\geq 0}
\|\mathbf{y}-\mathbf{E}\mathbf{a}\|_2^2
}
\]

The non-negativity constraint ensures that the estimated endmember contributions are not negative.

The implementation uses `scipy.optimize.nnls`.

**Important:** The current implementation does not impose a sum-to-one constraint. Therefore:

\[
\sum_{i=1}^{4}a_i\neq 1
\]

in general.

The coefficients represent fitted contributions under the selected spectral scaling. They must not automatically be interpreted as physical mineral percentages or mass fractions.

### 2.3 Reconstruction and residuals

After estimating the coefficients, the reconstructed spectrum is calculated as:

\[
\hat{\mathbf{y}}=\mathbf{E}\hat{\mathbf{a}}
\]

The residual vector is:

\[
\mathbf{r}=\mathbf{y}-\hat{\mathbf{y}}
\]

A positive residual means the observed spectrum is greater than the reconstructed value at that channel. A negative residual means the reconstruction is greater.

Residual analysis helps identify wavelength regions where the model does not adequately reproduce the observed spectrum.

## 3. Input Data and Preprocessing

The experiments use the following processed input files:

| File | Description |
|---|---|
| `data/processed/common_bennu_spectrum.npy` | Observed Bennu spectrum |
| `data/processed/common_wavelengths.npy` | Common wavelength grid |
| `data/processed/mineral_endmembers.npy` | Four mineral endmember spectra |
| `data/processed/common_valid_wavelength_mask.npy` | Valid wavelength channel mask |

The input arrays have the following dimensions:

| Input | Shape |
|---|---|
| Bennu spectrum | (619,) |
| Wavelength array | (619,) |
| Mineral endmember matrix | (619, 4) |
| Valid wavelength mask | (619,) |

The common wavelength grid spans approximately 1.802–3.995 µm and contains 619 channels.

The experiments preserve the mineral order:

1. Calcite
2. Magnetite
3. Olivine
4. Serpentine

The validity mask and finite-value checks are used to select usable wavelength channels. The fitting procedure excludes invalid channels rather than treating them as measured values.

The two wavelength intervals are selected using inclusive wavelength bounds:

- **Full interval:** 1.8–4.0 µm, containing 619 usable channels.
- **Restricted interval:** 1.8–3.7 µm, containing 559 usable channels.

The restricted interval allows the effect of changing the wavelength selection on the estimated coefficients and reconstruction quality to be investigated.

### 3.1 Observation Geometry Metadata

The OVIRS geometry metadata was inspected using the SCIL3C product metadata and the OVIRS Software Interface Specification.

The recorded geometry values are:

| Parameter | Value |
|---|---:|
| Incidence angle | 77.16046° |
| Emission angle | 74.17889° |
| Phase angle | 7.51462° |
| Bore flag | 1 |
| FOV fill flag | 1 |
| FOV fill factor | 1.0 |

The incidence and emission angles are defined at the boresight intersection with Bennu's surface. They are not field-of-view (FOV)-averaged angles.

The FOV fill flag and fill factor indicate that the entire instrument field of view is filled by Bennu. They do not indicate that the reported geometry angles are spatial averages.

Both incidence and emission angles are relatively high. This is an important consideration when interpreting the observed spectrum and comparing it directly with laboratory reference spectra.

The original geometry measurements were retained without modification.
## 4. NNLS Implementation

The main implementation is located in:

`src/mineral_estimation/nnls_unmixing.py`

The implementation:

- Accepts an observed spectrum and an endmember matrix.
- Checks input dimensions and validity masks.
- Excludes invalid or non-finite wavelength channels.
- Uses SciPy's NNLS solver to estimate non-negative coefficients.
- Reconstructs the spectrum using the estimated coefficients.
- Preserves invalid channels as NaN in the reconstructed spectrum.

The function `estimate_abundances()` returns a tuple containing:

1. The estimated coefficient array.
2. The reconstructed spectrum.

The returned coefficient array follows the original mineral order.

The implementation does not normalize endmembers internally. This allows normalization to be investigated separately without changing the baseline fitting procedure.

## 5. Synthetic Validation

Before applying the implementation to Bennu, synthetic experiments were performed using spectra generated from known mineral coefficient combinations.

This provides a controlled way to test whether the NNLS implementation can recover known coefficients.

Six experiments were conducted.

### 5.1 Ideal known-mixture recovery

A synthetic spectrum was generated using known endmember coefficients.

The NNLS implementation recovered the known coefficients accurately, with the estimated values matching the true values to the reported precision.

This verifies the basic implementation under ideal conditions.

### 5.2 Noise sensitivity

Random noise was added to a synthetic mixture.

Results:

| Metric | Result |
|---|---:|
| Noise standard deviation | 0.00292367 |
| Reconstruction RMSE | 0.00292866 |
| Coefficient MAE | 0.00050282 |
| Coefficient RMSE | 0.00053039 |
| Maximum coefficient error | 0.00063743 |

The estimated coefficients remained close to their known values, demonstrating good recovery under this noise level for the tested synthetic mixture.

### 5.3 Highly correlated endmembers without noise

An experiment was conducted using highly correlated endmembers.

| Metric | Result |
|---|---:|
| Condition number | 835.2562 |
| Endmember correlation | 0.999972 |

The known coefficients were recovered accurately in the absence of noise.

However, the high correlation and condition number indicate that the estimation problem is poorly conditioned.

### 5.4 Highly correlated endmembers with noise

Noise was added to the highly correlated endmember experiment.

| Mineral | True coefficient | Estimated coefficient |
|---|---:|---:|
| Calcite | 0.2000 | 0.1072 |
| Magnetite | 0.3000 | 0.3927 |
| Olivine | 0.1000 | 0.1004 |
| Serpentine | 0.4000 | 0.3996 |

Additional results:

| Metric | Result |
|---|---:|
| Reconstruction RMSE | 0.00330215 |
| Coefficient MAE | 0.04657147 |
| Coefficient RMSE | 0.06558012 |
| Maximum coefficient error | 0.09277545 |

This experiment demonstrates that highly similar endmembers can cause individual coefficient estimates to change considerably when noise is present, even when the reconstructed spectrum remains relatively accurate.

### 5.5 Missing wavelength channels

Approximately 25% of the synthetic wavelength channels were removed from the fitting process.

The valid-channel fraction was approximately 0.7512.

The known coefficients were recovered accurately using the remaining valid channels.

### 5.6 Unnormalized coefficients

A synthetic mixture with coefficients:

\[
[0.4,\ 0.5,\ 0.3,\ 0.3]
\]

was tested.

The coefficient sum was:

\[
0.4+0.5+0.3+0.3=1.5
\]

The implementation recovered the coefficients accurately.

This confirms that the implementation does not require coefficients to sum to one.

### 5.7 Synthetic validation conclusion

The synthetic experiments verify that the implementation can recover known non-negative coefficients under ideal conditions.

They also demonstrate that noise and highly correlated endmembers can reduce the reliability of individual coefficient estimates.

These are synthetic validation results and should not be interpreted as measurements of Bennu's mineral composition.

## 6. Actual Bennu Mineral Estimation

The validated NNLS implementation was applied to the processed Bennu spectrum.

Two wavelength intervals were investigated.

### 6.1 Results for 1.8–4.0 µm

Number of usable channels: 619.

Estimated coefficients:

| Mineral | NNLS coefficient |
|---|---:|
| Calcite | 0.00355612 |
| Magnetite | 0.27771181 |
| Olivine | 0.00000000 |
| Serpentine | 0.00542065 |

Coefficient sum:

\[
\sum_i a_i=0.28668859
\]

Reconstruction metrics:

| Metric | Result |
|---|---:|
| RMSE | 0.00093169 |
| MAE | 0.00038465 |
| Mean residual | 0.00000228 |
| Residual standard deviation | 0.00093169 |
| Maximum absolute residual | 0.00903106 |
| R² | 0.25461575 |

The current fit assigns the largest coefficient to magnetite.

The R² value indicates that the reconstruction explains a modest proportion of the variation in the observed spectrum over this interval.

### 6.2 Results for 1.8–3.7 µm

Number of usable channels: 559.

Estimated coefficients:

| Mineral | NNLS coefficient |
|---|---:|
| Calcite | 0.00189892 |
| Magnetite | 0.29608338 |
| Olivine | 0.00000000 |
| Serpentine | 0.00620535 |

Coefficient sum:

\[
\sum_i a_i=0.30418765
\]

Reconstruction metrics:

| Metric | Result |
|---|---:|
| RMSE | 0.00033933 |
| MAE | 0.00021749 |
| Mean residual | 0.00000358 |
| Residual standard deviation | 0.00033931 |
| Maximum absolute residual | 0.00204533 |
| R² | 0.72604366 |

The restricted interval produces a lower RMSE and higher R² within its own wavelength range.

However, the two intervals contain different sets of wavelength channels. Therefore, the improvement in metrics does not by itself establish that the restricted interval is physically superior.

### 6.3 Comparison of wavelength intervals

| Metric | 1.8–4.0 µm | 1.8–3.7 µm |
|---|---:|---:|
| Usable channels | 619 | 559 |
| Calcite | 0.00355612 | 0.00189892 |
| Magnetite | 0.27771181 | 0.29608338 |
| Olivine | 0 | 0 |
| Serpentine | 0.00542065 | 0.00620535 |
| RMSE | 0.00093169 | 0.00033933 |
| MAE | 0.00038465 | 0.00021749 |
| R² | 0.25461575 | 0.72604366 |

Magnetite has the largest fitted coefficient in both intervals.

Olivine has a zero fitted coefficient in both full four-endmember fits. This does not establish that olivine is physically absent. It means that the NNLS solver did not assign it a positive contribution under the current endmember set, wavelength selection, and fitting assumptions.

## 7. Olivine Sensitivity Analysis

A sensitivity analysis was conducted to investigate why olivine receives a zero coefficient in the full NNLS fits.

The experiments compared the full four-endmember model with models in which selected endmembers were excluded.

### 7.1 Main results

| Experiment | Wavelength interval | Olivine coefficient | RMSE |
|---|---|---:|---:|
| All four endmembers | 1.8–4.0 µm | 0 | 0.00093169 |
| All four endmembers | 1.8–3.7 µm | 0 | 0.00033933 |
| Olivine only | 1.8–4.0 µm | 0.02979435 | 0.00395813 |
| Olivine only | 1.8–3.7 µm | 0.02895244 | 0.00382417 |
| Excluding calcite | 1.8–4.0 µm | 0.00006486 | 0.00097981 |
| Excluding calcite | 1.8–3.7 µm | 0.00363255 | 0.00035758 |
| Excluding serpentine | 1.8–4.0 µm | 0.00581548 | 0.00094335 |
| Excluding serpentine | 1.8–3.7 µm | 0.00705038 | 0.00035555 |
| Excluding magnetite | 1.8–4.0 µm | 0 | 0.00228709 |
| Excluding magnetite | 1.8–3.7 µm | 0 | 0.00168178 |

### 7.2 Interpretation

Olivine receives a zero coefficient when all four endmembers are included.

Its coefficient becomes nonzero when calcite or serpentine is excluded, although the resulting fits are not necessarily better.

The olivine-only model produces substantially larger reconstruction errors than the full model.

These observations suggest that olivine's fitted contribution is sensitive to competition among the selected endmembers.

The results should not be interpreted as evidence that olivine is absent from Bennu.

## 8. Pairwise Endmember Similarity and Conditioning

Pairwise similarity analysis was performed to investigate the degree of spectral overlap between mineral endmembers.

Two measures were calculated:

1. Cosine similarity.
2. Pearson correlation.

The cosine similarity between two endmember vectors is:

\[
\operatorname{cosine}(A,B)=
\frac{A\cdot B}{\|A\|_2\|B\|_2}
\]

Pearson correlation measures the linear relationship between mean-centered vectors.

These measures are not interchangeable. In particular, cosine similarity uses the original vectors without mean-centering, whereas Pearson correlation measures similarity after mean-centering.

### 8.1 Results for 1.8–4.0 µm

| Mineral pair | Cosine similarity | Pearson correlation |
|---|---:|---:|
| Calcite–Magnetite | 0.93657 | -0.87842 |
| Calcite–Olivine | 0.92856 | 0.66284 |
| Calcite–Serpentine | 0.94557 | 0.63348 |
| Magnetite–Olivine | 0.83415 | -0.81663 |
| Magnetite–Serpentine | 0.87357 | -0.78599 |
| Olivine–Serpentine | 0.99581 | 0.99282 |

### 8.2 Results for 1.8–3.7 µm

| Mineral pair | Cosine similarity | Pearson correlation |
|---|---:|---:|
| Calcite–Magnetite | 0.95953 | -0.85732 |
| Calcite–Olivine | 0.93048 | 0.72830 |
| Calcite–Serpentine | 0.94818 | 0.68357 |
| Magnetite–Olivine | 0.83945 | -0.87468 |
| Magnetite–Serpentine | 0.87751 | -0.83329 |
| Olivine–Serpentine | 0.99592 | 0.99253 |

The olivine–serpentine pair has extremely high cosine similarity and Pearson correlation in both wavelength intervals.

This indicates substantial spectral similarity between these two endmembers and helps explain why their individual fitted contributions may be difficult to distinguish.

### 8.3 Normalized condition number

The endmember columns were L2-normalized before calculating the condition number of the endmember matrix.

The condition number is defined as:

\[
\kappa(\mathbf{E})=
\frac{\sigma_{\max}}{\sigma_{\min}}
\]

where \(\sigma_{\max}\) and \(\sigma_{\min}\) are the largest and smallest singular values.

Results:

| Wavelength interval | Normalized condition number |
|---|---:|
| 1.8–4.0 µm | 55.54583 |
| 1.8–3.7 µm | 63.51883 |

The higher condition number for the restricted interval indicates that the normalized endmember matrix is more poorly conditioned over that interval.

This suggests greater potential sensitivity of the coefficient estimates to perturbations and measurement noise.

The condition number is a numerical diagnostic; it does not independently establish the physical composition of Bennu.

## 9. Endmember L2 Normalization Comparison

A separate experiment investigated the effect of L2 normalization on the actual Bennu NNLS results.

For each wavelength interval, the L2 norm of each endmember column was calculated:

\[
\|\mathbf{E}_j\|_2=
\sqrt{\sum_{i=1}^{n}E_{ij}^2}
\]

The normalized endmember column is:

\[
\mathbf{E}'_j=
\frac{\mathbf{E}_j}{\|\mathbf{E}_j\|_2}
\]

NNLS was then applied using both the original and normalized endmember matrices.

### 9.1 Results for 1.8–4.0 µm

| Mineral | Original coefficient | L2-normalized coefficient |
|---|---:|---:|
| Calcite | 0.00355612 | 0.03238243 |
| Magnetite | 0.27771181 | 0.14910811 |
| Olivine | 0 | 0 |
| Serpentine | 0.00542065 | 0.04420700 |

Original endmember L2 norms:

| Mineral | L2 norm |
|---|---:|
| Calcite | 9.10610 |
| Magnetite | 0.53692 |
| Olivine | 6.65740 |
| Serpentine | 8.15529 |

### 9.2 Results for 1.8–3.7 µm

| Mineral | Original coefficient | L2-normalized coefficient |
|---|---:|---:|
| Calcite | 0.00189892 | 0.01704437 |
| Magnetite | 0.29608338 | 0.14830311 |
| Olivine | 0 | 0 |
| Serpentine | 0.00620535 | 0.04961127 |

Original endmember L2 norms:

| Mineral | L2 norm |
|---|---:|
| Calcite | 8.97584 |
| Magnetite | 0.50088 |
| Olivine | 6.55357 |
| Serpentine | 7.99491 |

### 9.3 Reconstruction comparison

| Wavelength interval | Normalization | RMSE | MAE | R² |
|---|---|---:|---:|---:|
| 1.8–4.0 µm | Original | 0.00093169 | 0.00038465 | 0.25461575 |
| 1.8–4.0 µm | L2-normalized | 0.00093169 | 0.00038465 | 0.25461575 |
| 1.8–3.7 µm | Original | 0.00033933 | 0.00021749 | 0.72604366 |
| 1.8–3.7 µm | L2-normalized | 0.00033933 | 0.00021749 | 0.72604366 |

The maximum difference between the original and normalized reconstructions was approximately:

- \(6.94\times10^{-18}\) for 1.8–4.0 µm.
- \(8.67\times10^{-18}\) for 1.8–3.7 µm.

These differences are at floating-point numerical precision.

### 9.4 Interpretation

L2 normalization changes the numerical coefficient values because the endmember columns are rescaled.

For positive column scaling, the corresponding fitted coefficients change inversely with the scaling factor, while the reconstructed spectrum remains unchanged.

Therefore, normalization did not improve the reconstruction accuracy in these experiments.

The comparison demonstrates that coefficient values depend on the scaling of the endmember spectra. Consequently, the coefficients cannot be interpreted as physical mineral percentages without additional calibration and physical justification.

## 10. Reconstruction Evaluation Metrics

The experiments use several metrics to evaluate reconstruction quality.

### 10.1 Root Mean Square Error

\[
RMSE=
\sqrt{
\frac{1}{n}
\sum_{i=1}^{n}(y_i-\hat y_i)^2
}
\]

RMSE measures the typical magnitude of reconstruction errors while giving greater weight to larger errors.

### 10.2 Mean Absolute Error

\[
MAE=
\frac{1}{n}
\sum_{i=1}^{n}|y_i-\hat y_i|
\]

MAE measures the average absolute difference between observed and reconstructed values.

### 10.3 Coefficient of Determination

\[
R^2=
1-
\frac{\sum_i(y_i-\hat y_i)^2}
{\sum_i(y_i-\bar y)^2}
\]

R² measures the proportion of variation explained by the reconstruction relative to a constant-mean baseline.

A higher R² indicates a better fit under this definition.

### 10.4 Residual analysis

Residuals are calculated as:

\[
r_i=y_i-\hat y_i
\]

The mean residual helps identify systematic overestimation or underestimation, while residual standard deviation measures residual spread.

Maximum absolute residual identifies the largest individual reconstruction error.

No single metric is sufficient to establish physical validity. Reconstruction metrics should be considered together with residual patterns, endmember similarity, and the limitations of the input spectra.

## 11. Software and Reproducibility

The project uses Python and the following main dependencies:

- NumPy
- SciPy
- Pandas
- Matplotlib
- Pytest

Important implementation and experiment files:

| File | Purpose |
|---|---|
| `src/mineral_estimation/nnls_unmixing.py` | Core NNLS implementation |
| `src/mineral_estimation/test_nnls_unmixing.py` | NNLS unit tests |
| `src/mineral_estimation/synthetic_validation.py` | Synthetic validation |
| `src/mineral_estimation/actual_bennu_estimation.py` | Full-range Bennu estimation |
| `src/mineral_estimation/actual_bennu_estimation_1_8_3_7.py` | Restricted-range Bennu estimation |
| `src/mineral_estimation/olivine_sensitivity.py` | Olivine sensitivity analysis |
| `src/mineral_estimation/endmember_similarity.py` | Pairwise similarity and condition numbers |
| `src/mineral_estimation/normalization_comparison.py` | Endmember normalization comparison |
| `src/mineral_estimation/plot_actual_bennu_results.py` | Bennu reconstruction visualizations |
| `src/mineral_estimation/compare_endmembers.py` | Endmember spectral comparison |

The NNLS unit tests can be executed using:

```powershell
.\.venv\Scripts\python.exe -m pytest -v src/mineral_estimation/test_nnls_unmixing.py
```

The synthetic validation experiment can be executed using:

```powershell
.\.venv\Scripts\python.exe -m src.mineral_estimation.synthetic_validation
```

The normalization comparison can be reproduced using:

```powershell
.\.venv\Scripts\python.exe -m src.mineral_estimation.normalization_comparison
```

## 12. Limitations and Scientific Considerations

The results demonstrate the computational implementation and its behaviour under the selected experimental conditions. However, several limitations must be considered before interpreting the coefficients as actual mineral abundances.

### 12.1 Spectral compatibility

The Bennu spectrum is an I/F spectrum, whereas the laboratory mineral endmembers are reflectance spectra.

Differences in calibration, measurement geometry, photometric effects, and spectral conditions may affect their direct comparability.

Additional calibration and spectral compatibility checks are needed before interpreting fitted coefficients physically.

### 12.2 Endmember similarity

Olivine and serpentine have extremely high spectral similarity in both wavelength intervals.

This can make their individual coefficients difficult to distinguish and can cause coefficient instability.

### 12.3 No sum-to-one constraint

The current NNLS implementation enforces non-negativity but does not require the coefficients to sum to one.

The coefficients are therefore fitted contributions, not automatically normalized fractions.

### 12.4 Wavelength selection

The reconstruction metrics differ between the two wavelength intervals.

Since the number and identity of fitted channels differ, comparisons must be interpreted within their respective wavelength ranges.

### 12.5 Serpentine endmember quality

The selected serpentine endmember is a lizardite sample. Its laboratory spectrum includes a splice at approximately 3100 nm and has high-frequency noise after the splice.

Although no obvious reflectance step was observed during visual inspection, the quality and calibration of the spectrum remain considerations when interpreting the results.
The wavelength interval from approximately 3.10–3.30 μm was specifically
investigated through a missing-band sensitivity experiment. Excluding this
interval produced only modest changes in the fitted coefficients. However,
this does not establish that the serpentine splice or wavelength sampling
has no effect on the estimation.
### 12.6 Zero coefficients

A zero NNLS coefficient indicates that the optimizer did not assign a positive fitted contribution to that endmember under the current model.

It does not prove that the mineral is physically absent.

### 12.7 Reconstruction accuracy versus physical validity

A low reconstruction error does not necessarily mean that the individual mineral coefficients are physically accurate.

Highly correlated endmembers can produce similar reconstructed spectra using different coefficient combinations.

Consequently, reconstruction quality, coefficient stability, endmember quality, and physical calibration must all be considered.

## 13. Overall Conclusion

An NNLS-based mineral spectral unmixing pipeline was implemented and tested using both synthetic mixtures and the actual Bennu spectrum.

Synthetic validation demonstrated accurate coefficient recovery under ideal conditions and highlighted the effects of noise, missing wavelength channels, and highly correlated endmembers.

The actual Bennu experiments were performed over 1.8–4.0 µm and 1.8–3.7 µm. Magnetite received the largest fitted coefficient in both intervals, while olivine received a zero coefficient in the full four-endmember models.

The olivine sensitivity analysis and pairwise similarity results indicate that competition between similar endmember spectra can affect individual coefficient estimates. In particular, olivine and serpentine exhibit extremely high spectral similarity.

The L2 normalization experiment showed that normalization changes the numerical coefficients but leaves the reconstructed spectra and fit metrics effectively unchanged.

Overall, the work establishes a functioning and synthetically validated NNLS estimation pipeline, provides quantitative reconstruction results, and investigates important sources of coefficient sensitivity.

However, the estimated coefficients should be treated as model-dependent fitted contributions rather than confirmed physical mineral abundances. Further spectral calibration, endmember validation, and uncertainty analysis are needed before making stronger mineralogical conclusions about Bennu.
