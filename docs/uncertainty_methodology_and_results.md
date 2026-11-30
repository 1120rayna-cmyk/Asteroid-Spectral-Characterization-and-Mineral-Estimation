# Uncertainty and Robustness Analysis of Bennu Mineral Estimation

## 1. Objective

The objective of this work was to evaluate the stability and reliability of NNLS mineral-estimation results when the Bennu spectrum and mineral endmember spectra are subjected to different perturbations.

The analysis focused on:

- Sensitivity of fitted mineral coefficients to additive offsets and multiplicative scaling.
- Sensitivity to the removal of selected wavelength intervals.
- Coefficient variability under repeated spectral perturbations.
- Effects of hypothetical correlations between neighbouring spectral-channel perturbations.
- Sensitivity of mineral coefficients to perturbations in the endmember spectra.
- Characterization of the available OVIRS radiance uncertainty information.
- Comparison of coefficient stability and reconstruction stability.

The experiments used the processed Bennu spectrum and endmember data prepared for the team's NNLS estimation pipeline.

## 2. Baseline Estimation

The baseline analysis used the wavelength range **1.8–4.0 μm**, with 619 usable channels.

| Mineral | Baseline coefficient |
|---|---:|
| Calcite | 0.003556 |
| Magnetite | 0.277712 |
| Olivine | 0.000000 |
| Serpentine | 0.005421 |

Baseline reconstruction metrics:

| Metric | Value |
|---|---:|
| RMSE | 0.00093169 |
| MAE | 0.00038465 |
| R² | 0.25462 |
| Usable channels | 619 |

A second baseline was evaluated over **1.8–3.7 μm**, using 559 channels.

| Metric | Value |
|---|---:|
| RMSE | 0.00033933 |
| MAE | 0.00021749 |
| R² | 0.72604 |
| Usable channels | 559 |

These coefficients are NNLS fitting coefficients. They should not be interpreted directly as physical mineral percentages.

## 3. Methods

### 3.1 Synthetic Robustness Experiments

Before applying the robustness framework to the Bennu data, synthetic spectra with known endmember contributions were used to test its behaviour.

The experiments included:

- Random spectral noise.
- Additive offsets.
- Multiplicative scaling.
- Missing wavelength intervals.
- Combined perturbations.
- Highly correlated endmember spectra.

The synthetic experiments used fixed random seeds and repeated trials to compare coefficient errors and reconstruction errors under controlled conditions.

For example, with independent noise:

| Noise standard deviation | Coefficient RMSE | Reconstruction RMSE |
|---|---:|---:|
| 0.001 | 0.000373 | 0.000984 |
| 0.005 | 0.001863 | 0.004918 |
| 0.010 | 0.003727 | 0.009836 |

A correlated-endmember experiment produced a coefficient RMSE of approximately 0.008070, compared with 0.001863 under the 0.005 independent-noise scenario. The reconstruction RMSE was approximately 0.004918.

This demonstrated that similar endmember spectra can make individual coefficient estimates less stable, even when reconstruction performance remains comparatively similar.

These are synthetic validation results, not measurements from Bennu.

### 3.2 Additive Offset Sensitivity

A constant offset was added to every spectral channel. The tested offsets were selected relative to the baseline reconstruction RMSE:

- ±0.5 times the baseline RMSE.
- ±1 times the baseline RMSE.
- ±5 times the baseline RMSE.

The NNLS estimation was repeated for each modified spectrum. Changes in fitted coefficients and reconstruction were recorded.

### 3.3 Multiplicative Scaling Sensitivity

The spectrum was multiplied by scaling factors of:

- 0.95
- 0.99
- 1.01
- 1.05

The same endmember matrix was used for each experiment. This tests how fitted coefficients respond to uniform changes in spectral magnitude.

### 3.4 Missing-Band Sensitivity

Four wavelength-exclusion scenarios were tested:

1. 2.60–3.20 μm.
2. 3.10–3.30 μm.
3. 3.70–3.995 μm.
4. All three intervals removed together.

For each scenario, the excluded channels were removed from the valid-channel mask and NNLS was repeated. The resulting coefficients and reconstruction metrics were compared with the baseline evaluated on the same retained channels.

### 3.5 Exploratory I/F Perturbation Experiments

The available SCIL3A product contains radiance and a corresponding uncertainty plane.

The relative radiance uncertainty was calculated as:

**Relative uncertainty = radiance uncertainty / absolute radiance**

The 619 Bennu analysis wavelengths were matched with the SCIL3A uncertainty data. The maximum wavelength mismatch was approximately \(4.44 \times 10^{-16}\) μm.

The mean relative radiance uncertainty across the matched analysis grid was approximately **1.0527%**.

This relative uncertainty was used as an exploratory fractional perturbation scale for the Bennu I/F spectrum. Independent Gaussian perturbations were generated, and NNLS was repeated 500 times for each wavelength range.

This is a proxy experiment. The relative radiance uncertainty has not been demonstrated to equal the uncertainty of the final I/F product.

### 3.6 Correlated Perturbation Experiments

A further experiment investigated whether neighbouring-channel perturbations could affect coefficient stability differently from independent perturbations.

An autoregressive correlation model was used:

\[
\operatorname{Corr}(\epsilon_i,\epsilon_{i+k})=\rho^k
\]

Three correlation scenarios were tested:

- \(\rho=0.0\): independent perturbations.
- \(\rho=0.5\): moderate hypothetical correlation.
- \(\rho=0.9\): strong hypothetical correlation.

For each scenario, 500 trials were performed over both wavelength ranges.

These correlation values are hypothetical test conditions. They are not measured OVIRS channel-correlation values.

### 3.7 Endmember Sensitivity Experiments

The previous experiments primarily perturbed the Bennu spectrum while keeping the endmember matrix fixed. An additional experiment was therefore performed to investigate the effect of uncertainty in the reference endmember spectra.

The original endmember matrix was preserved. Independent multiplicative perturbations were applied to its individual elements using three hypothetical relative perturbation levels:

- 0.1%.
- 0.5%.
- 1.0%.

Negative perturbed endmember values were clipped to zero.

For each perturbation level, 500 trials were performed over both the 1.8–4.0 μm and 1.8–3.7 μm wavelength ranges.

The mean coefficients, coefficient standard deviations, zero fractions and reconstruction changes were recorded.

These perturbation levels are controlled sensitivity scenarios. They are not measured laboratory uncertainty estimates for the reference spectra.

## 4. Results

### 4.1 Additive Offset Sensitivity

The fitted coefficients changed noticeably when additive offsets were introduced.

For an offset equal to one baseline RMSE, the magnetite coefficient changed from approximately 0.27771 to:

- 0.24418 for a negative offset.
- 0.31124 for a positive offset.

For offsets of five times the baseline RMSE, the magnetite coefficient changed to approximately:

- 0.11006 for a negative offset.
- 0.44537 for a positive offset.

Olivine remained zero in all tested offset scenarios.

This indicates that fitted coefficients, particularly magnetite, are sensitive to additive changes in the input spectrum. The largest tested offsets are relatively large compared with the spectrum's mean intensity, so these scenarios should not be treated as small calibration errors.

### 4.2 Multiplicative Scaling Sensitivity

The coefficients changed proportionally with the applied scaling factors. For example, reducing the spectrum by 5% reduced the fitted magnetite coefficient from approximately 0.27771 to 0.26383.

This behaviour is expected for uniform scaling when the endmember matrix remains unchanged. It demonstrates the dependence of fitted coefficients on input magnitude, rather than independently establishing robustness to calibration uncertainty.

Olivine remained zero in all scaling scenarios.

### 4.3 Missing-Band Sensitivity

Removing wavelength intervals changed the fitted coefficients by different amounts.

| Excluded interval | Calcite change | Magnetite change | Serpentine change |
|---|---:|---:|---:|
| 2.60–3.20 μm | +28.6% | +0.5% | −20.0% |
| 3.10–3.30 μm | +0.8% | +0.2% | −1.0% |
| 3.70–3.995 μm | −46.6% | +6.6% | +14.5% |
| All three intervals | −70.1% | +8.0% | +27.1% |
The absolute coefficient values for the 3.10–3.30 μm exclusion are:

| Mineral | Baseline coefficient | After exclusion | Percentage change |
|---|---:|---:|---:|
| Calcite | 0.00355612 | 0.00358423 | +0.8% |
| Magnetite | 0.27771181 | 0.27831397 | +0.2% |
| Olivine | 0.00000000 | 0.00000000 | Remained zero |
| Serpentine | 0.00542065 | 0.00536419 | -1.0% |

The exclusion of this interval produced relatively small changes in the
fitted coefficients under the current NNLS model. This is a sensitivity
result for the selected wavelength interval, not proof that the serpentine
reference spectrum is free from sampling or splice-related errors.
Olivine remained zero in all four scenarios.

The results show that the fitted coefficients depend on the wavelength intervals included in the analysis. The long-wavelength interval above 3.7 μm had a particularly noticeable effect on the calcite coefficient.

The serpentine-splice interval alone produced comparatively small coefficient changes.

Removing channels can reduce the reconstruction RMSE because the model is fitted to a smaller subset of the spectrum. A lower RMSE after channel removal does not automatically mean that the overall model has improved. RMSE and R² values from different wavelength subsets should therefore be interpreted carefully.

### 4.4 Independent Exploratory I/F Perturbations

The independent Gaussian perturbation experiment used 500 trials per wavelength range.

For the 1.8–4.0 μm range:

| Mineral | Mean coefficient | Standard deviation |
|---|---:|---:|
| Calcite | 0.00355474 | 0.00002391 |
| Magnetite | 0.27772374 | 0.00027147 |
| Olivine | 0.00000000 | 0.00000000 |
| Serpentine | 0.00542121 | 0.00002943 |

The mean reconstruction-change RMSE was approximately 0.00000534.

For the 1.8–3.7 μm range:

| Mineral | Mean coefficient | Standard deviation |
|---|---:|---:|
| Calcite | 0.00189989 | 0.00003664 |
| Magnetite | 0.29607025 | 0.00039579 |
| Olivine | 0.00000000 | 0.00000000 |
| Serpentine | 0.00620485 | 0.00003226 |

The mean reconstruction-change RMSE was approximately 0.00000579.

Under this particular independent perturbation assumption, coefficient variability was relatively small. Olivine remained zero in every trial.

These results describe sensitivity to the selected proxy perturbation model. They are not calibrated confidence intervals or a direct measurement of I/F uncertainty.

### 4.5 Correlated Perturbation Results

Increasing the assumed correlation between neighbouring-channel perturbations increased coefficient variability.

For the 1.8–4.0 μm range:

| Correlation \(\rho\) | Magnetite coefficient SD | Reconstruction spread RMS |
|---:|---:|---:|
| 0.0 | 0.00027147 | 0.00000603 |
| 0.5 | 0.00049196 | 0.00001062 |
| 0.9 | 0.00119856 | 0.00002661 |

For the 1.8–3.7 μm range:

| Correlation \(\rho\) | Magnetite coefficient SD | Reconstruction spread RMS |
|---:|---:|---:|
| 0.0 | 0.00033608 | 0.00000631 |
| 0.5 | 0.00066331 | 0.00001142 |
| 0.9 | 0.00181772 | 0.00002763 |

The restricted wavelength range also showed changes in the olivine active-set behaviour:

- At \(\rho=0.0\), olivine was zero in all trials.
- At \(\rho=0.5\), olivine was nonzero in 0.4% of trials.
- At \(\rho=0.9\), olivine was nonzero in 11.2% of trials.

For the full 1.8–4.0 μm range, olivine remained zero in all trials.

This suggests that stronger assumed channel correlation can increase coefficient variability and can affect which endmember coefficients become nonzero. It does not establish that olivine is present in the sample.

The correlation scenarios are hypothetical and should not be described as measured instrument behaviour.

### 4.6 Endmember Sensitivity Results

The endmember sensitivity experiment used 500 trials at each of three hypothetical perturbation levels.

For the 1.8–4.0 μm range:

| Perturbation level | Calcite SD | Magnetite SD | Serpentine SD | Olivine nonzero trials |
|---|---:|---:|---:|---:|
| 0.1% | 0.00000342 | 0.00004040 | 0.00000252 | 0% |
| 0.5% | 0.00001668 | 0.00019436 | 0.00001260 | 0% |
| 1.0% | 0.00003577 | 0.00041151 | 0.00002565 | 0% |

For the 1.8–3.7 μm range:

| Perturbation level | Calcite SD | Magnetite SD | Serpentine SD | Olivine nonzero trials |
|---|---:|---:|---:|---:|
| 0.1% | 0.00000466 | 0.00005650 | 0.00000287 | 0% |
| 0.5% | 0.00002244 | 0.00026768 | 0.00001439 | 0% |
| 1.0% | 0.00004370 | 0.00051901 | 0.00002873 | 0.2% |

The coefficient variability increased as the assumed endmember perturbation level increased. Magnetite showed the largest absolute coefficient standard deviation across the tested scenarios.

Olivine remained zero in every full-range trial. In the restricted range, it became nonzero in 0.2% of trials at the 1.0% perturbation level, corresponding to one trial out of 500.

The mean reconstruction-change RMSE also increased with perturbation strength:

| Wavelength range | 0.1% perturbation | 0.5% perturbation | 1.0% perturbation |
|---|---:|---:|---:|
| 1.8–4.0 μm | 0.00000637 | 0.00003181 | 0.00006365 |
| 1.8–3.7 μm | 0.00000664 | 0.00003326 | 0.00006630 |

These results indicate that the fitted coefficients respond to changes in the endmember matrix, although variability remained relatively small under the tested perturbation levels.

The experiment does not quantify actual laboratory endmember uncertainty because the perturbation levels were hypothetical.

## 5. Interpretation and Limitations

The experiments indicate that NNLS coefficient stability depends on the type of spectral perturbation, the endmember matrix and the wavelength range used.

The main observations are:

1. Additive offsets can cause noticeable changes in fitted coefficients.
2. Uniform multiplicative scaling changes coefficients proportionally.
3. Removing selected wavelength regions can substantially alter individual mineral coefficients.
4. Under the exploratory independent Gaussian proxy model, coefficient variability was comparatively small.
5. Stronger hypothetical channel correlation increased coefficient variability and reconstruction spread.
6. Endmember perturbations also increased coefficient variability, with magnetite showing the largest absolute standard deviation.
7. Olivine remained zero in most experiments, but became nonzero in some restricted-range trials under the strongest assumed correlated or endmember perturbations.
8. Reconstruction stability and individual coefficient stability are not identical. A similar reconstructed spectrum does not necessarily mean that every mineral coefficient is uniquely determined.

There are important limitations:

- The SCIL3A uncertainty plane is available, but the documentation examined did not establish that it represents a confirmed 1σ uncertainty.
- The exact uncertainty propagation from SCIL3A radiance to SCIL3C I/F was not established from the available repository scripts and metadata.
- The independent Gaussian and AR(1) perturbation models are assumptions used for sensitivity testing.
- The AR(1) correlation values are hypothetical, not measured OVIRS covariance values.
- Endmember perturbation levels are hypothetical and do not represent measured laboratory reference-spectrum uncertainty.
- The independent element-wise endmember perturbations do not model all possible wavelength-dependent or systematic errors in laboratory spectra.
- The NNLS coefficients are fitting coefficients and are not validated physical mineral percentages.
- The high similarity between olivine and serpentine endmember spectra may contribute to uncertainty in separating their individual contributions.
- The analysis does not establish the physical absence or presence of a mineral from a zero or nonzero fitted coefficient.

Consequently, these results should be described as robustness and sensitivity experiments rather than calibrated mineral-abundance uncertainty estimates.
### Observation Geometry Limitation

The OVIRS incidence angle (77.16046°) and emission angle (74.17889°)
are boresight geometry values, not FOV-averaged angles. Although the
FOV fill factor is 1.0, indicating complete surface coverage within the
field of view, this does not convert the reported angles into averages.

The relatively high incidence and emission angles should be considered
when interpreting the Bennu I/F spectrum and its compatibility with
laboratory endmember reflectance spectra. The original geometry values
were retained without modification.
## 6. Output Files and Figures

### 6.1 Experiment CSV outputs

The actual Bennu experiments produced the following CSV files:

- `actual_bennu_systematic_sensitivity.csv`
- `actual_bennu_missing_band_sensitivity.csv`
- `actual_bennu_exploratory_if_perturbation_trials.csv`
- `actual_bennu_exploratory_if_perturbation_summary.csv`
- `actual_bennu_correlated_perturbation_trials.csv`
- `actual_bennu_correlated_perturbation_summary.csv`
- `actual_bennu_endmember_sensitivity_trials.csv`
- `actual_bennu_endmember_sensitivity_summary.csv`

### 6.2 Figures

The following nine figures were generated:

1. `correlated_coefficient_variability.png`
2. `olivine_nonzero_frequency.png`
3. `missing_band_coefficient_sensitivity.png`
4. `additive_offset_sensitivity.png`
5. `multiplicative_scaling_sensitivity.png`
6. `scil3a_relative_radiance_uncertainty.png`
7. `correlated_reconstruction_spread.png`
8. `endmember_coefficient_variability_1_8-4_0.png`
9. `endmember_coefficient_variability_1_8-3_7.png`

All figures are stored in:

`results/uncertainty/figures/`

## 7. Conclusion

The uncertainty experiments show that the fitted NNLS coefficients are not equally stable under all types of spectral changes. Additive offsets, wavelength exclusions, assumed correlations between neighbouring-channel perturbations and changes to the endmember matrix can affect the estimated coefficients.

The reconstruction can remain relatively stable while individual coefficients change, which is important when interpreting mineral contributions from similar endmember spectra.

The results provide a sensitivity-based assessment of the current Bennu NNLS solution. They do not provide calibrated confidence intervals or definitive physical mineral abundances. Further validation of the spectral calibration, endmember suitability, laboratory reference spectra and uncertainty propagation is required before making stronger mineralogical claims.