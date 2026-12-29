# NIR Chemometric Analysis
## Calibration, Scanner Transfer, Validation & Blind Prediction
**Si-Ware / ITI Technical Review Exercise**

---

# Executive Summary & Deployment Recommendation

**Recommendation: Do not deploy either prediction model to production yet.**

The current PLS + SNV calibration provides a useful baseline across the five source scanners (3, 4, 11, 22, and 52). However, the available reference dataset contains only 24 independent labelled samples, and the results do not yet satisfy the predefined deployment criteria.

On held-out samples, scanner 3 achieved:

| Target | RMSEP (pp) | MAE (pp) |
|---|---:|---:|
| TLC/SUM | 5.30 | 3.84 |
| Starch/SUM | 5.01 | 3.73 |

Following a six-standard bias adjustment on held-out scanner 41:

| Target | RMSEP (pp) | MAE (pp) |
|---|---:|---:|
| TLC/SUM | 5.26 | 3.89 |
| Starch/SUM | 5.09 | 3.99 |

Although the transfer adjustment provides some improvement in RMSEP, neither target consistently meets the required accuracy thresholds. Furthermore, scanner 41 exhibits a relatively small spectral offset, so its transfer performance cannot establish that the same correction will work on a substantially different instrument such as scanner 74.

The recommended next steps are to expand the reference dataset, investigate identified sample anomalies, and perform an independent validation on scanner 74 using actual laboratory reference measurements.

---

# Step 1. Raw Data Audit & Spectral Integrity

## 1.1 Dataset Structure

The task contains seven scanner CSV files, each containing:

- 90 spectral readings.
- 257 wavenumber channels.
- 30 physical samples.
- Three replicate scans per sample, identified by the final digit (1, 2, or 3).

Overall, the dataset contains 630 scans:

| Data category | Number of scans |
|---|---:|
| Labelled measurements | 504 |
| Blind measurements | 126 |
| Total | 630 |

The 504 labelled scans represent 24 samples measured across seven scanners. The 126 blind scans correspond to six samples (2, 4, 13, 18, 21, and 27) measured across all seven scanners.

The raw files contain no missing cells or duplicate reading IDs.

Two file-format observations were also documented:

- Scanner 52's filename contains a typo: `scannerr_52.csv`.
- Scanner 11's CSV file is smaller because its numerical values are stored with fewer decimal places.

## 1.2 Reflectance Handling

The raw measurements range from 19.5% to 126.2% reflectance, consistent with the percent-reflectance specification in the task.

The conversion to absorbance was performed using:

\[
A=-\log_{10}\left(\max\left(\frac{R}{100},10^{-6}\right)\right)
\]

Values above 100% reflectance were deliberately preserved without clipping.

This is important because clipping would artificially flatten spectral peaks and remove information from the original measurements. Negative absorbance values are mathematically valid in this context and indicate reflectance above the white reference tile.

Measurements above 100% were observed particularly in the 4480–7407 cm⁻¹ region:

| Scanner | Scans exceeding 100% |
|---|---:|
| Scanner 11 | 54/90 |
| Scanner 41 | 19/90 |
| Scanner 74 | 56/90 |

Bright samples, particularly sample 14, exceeded 100% reflectance across every scanner.

## 1.3 Wavenumber Alignment

The maximum observed wavenumber-grid deviation relative to scanner 3 was only 0.061 cm⁻¹.

Given the approximate channel spacing of 13.6 cm⁻¹, this deviation is negligible.

Nevertheless, all spectra were linearly interpolated onto scanner 3's wavenumber grid to ensure consistent channel alignment before modelling.

## 1.4 Replicate Quality Assessment

The following sample IDs were flagged for unusual replicate variation:

| Scanner | Flagged samples |
|---|---|
| 3 | 11, 17 |
| 4 | 27 |
| 11 | 18 |
| 22 | 26 |
| 52 | 19, 26 |
| 74 | 15 |
| 41 | None |

The observed differences were generally minor intensity variations of approximately 1–4% reflectance between replicate scans.

For example, on scanner 74, sample 15 scan 151 averaged 75.1% reflectance, compared with 79.1% and 79.6% for scans 152 and 153.

No flagged replicates were removed from the evaluation metrics, preserving the original dataset and avoiding selective exclusion of difficult measurements.

## 1.5 Cross-Scanner Sample Identity Anomaly

A more significant issue emerged during cross-scanner spectral similarity analysis.

All three scans labelled as sample 25 on scanner 22 closely resemble sample 26 on scanner 3.

After SNV preprocessing:

- RMSE against scanner 3 sample 26: 0.018.
- RMSE against scanner 3 sample 25: 0.229.

This strongly suggests that sample 26 may have been scanned a second time and incorrectly recorded under sample 25 on scanner 22.

The original measurements were retained in the analysis, and the anomaly was documented as a potential acquisition or sample-labeling error.

---

# Step 2. Calibration Strategy & Leakage Assessment

## 2.1 Validation Design

Calibration and model evaluation were restricted to the five designated source scanners:

`3, 4, 11, 22, 52`

Scanners 41 and 74 were excluded from source-model training and model selection.

An eight-fold GroupKFold strategy was used, grouping observations by physical sample ID.

Each fold contains:

- 21 training samples.
- 3 held-out samples.

This ensures that replicate scans belonging to the same physical sample cannot appear in both training and validation sets.

All eight folds were checked explicitly, and every fold had zero sample-ID overlap.

## 2.2 SNV Preprocessing

The main preprocessing comparison evaluated PLS using raw absorbance against PLS with Standard Normal Variate (SNV).

SNV applies row-wise centering and scaling:

\[
x_{\text{SNV}}=
\frac{x-\bar{x}}{s_x}
\]

This reduces baseline offsets and multiplicative scattering effects within individual spectra without using information from other samples.

The comparison used identical validation splits.

### Performance Comparison

| Target | Evaluation | Raw PLS RMSEP | PLS + SNV RMSEP |
|---|---|---:|---:|
| TLC/SUM | Scanner 3 | 8.81 | 5.30 |
| TLC/SUM | Five-scanner average | 8.44 | 5.28 |
| Starch/SUM | Scanner 3 | 6.66 | 5.01 |
| Starch/SUM | Five-scanner average | 6.51 | 5.43 |

SNV substantially improved TLC/SUM performance and also improved Starch/SUM performance overall.

Pooling the five source scanners also improved robustness across instruments. For example, Starch/SUM RMSEP on scanner 52 decreased from 9.57 pp with scanner-3-only training to 5.54 pp with pooled-source training.

Based on these results, PLS + SNV was retained as the primary calibration approach.

## 2.3 Sample-Level Leakage Investigation

A separate experiment examined the effect of randomly splitting individual scans instead of grouping by physical sample ID.

Random row-level splitting allows replicate scans of the same physical sample to appear in both training and testing sets.

Across the validation folds, 23 or 24 of the 24 sample IDs appeared in both partitions.

Using the same scan-level PLS + SNV model with five components:

| Target | Random scan-level split | Grouped sample-level split |
|---|---:|---:|
| TLC/SUM RMSEP | 4.13 | 6.01 |
| Starch/SUM RMSEP | 3.71 | 5.34 |

The random-split results are overly optimistic because the model can effectively recognize repeated measurements of samples it has already encountered.

Therefore, sample-level GroupKFold was retained as the valid evaluation strategy.

## 2.4 Corrections to the Initial Implementation

The initial draft contained several deviations from the technical specification:

- An unnecessarily broad parameter search.
- Inclusion of scanners 41 and 74 in transfer tuning.
- Selection of up to 15 transfer standards.

These were removed during the technical audit.

The final methodology uses source scanners only, retains SNV as the principal preprocessing change, and enforces the maximum limit of six paired transfer standards.

---

# Step 3. Scanner Transfer: Scanner 41

## 3.1 Standard Selection

For each validation fold, six training samples were selected using the Kennard–Stone algorithm.

Selection was performed on scanner 3 SNV spectra, without using reference labels or scanner 41 spectra.

The objective was to select standards that span the widest available spectral variation while respecting the six-standard limit.

## 3.2 Bias Assessment

Scanner 41 exhibited a relatively small average prediction shift compared with scanner 3:

- TLC/SUM: -0.65 pp.
- Starch/SUM: -1.53 pp.

A one-parameter bias adjustment was evaluated using the six paired transfer standards.

### Transfer Performance

| Target | Metric | Before correction | After correction |
|---|---|---:|---:|
| TLC/SUM | RMSEP | 5.46 | 5.26 |
| TLC/SUM | MAE | 3.93 | 3.89 |
| Starch/SUM | RMSEP | 5.65 | 5.09 |
| Starch/SUM | MAE | 4.59 | 3.99 |

The adjustment produced modest improvements in both targets, particularly for Starch/SUM.

However, the results do not establish that bias correction is sufficient for scanners with substantially larger spectral offsets.

## 3.3 Why Complex Transfer Models Were Rejected

Piecewise Direct Standardization (PDS) was also investigated using a window size of seven and two components.

With only six standards, the more complex transfer model performed poorly:

| Target | PDS RMSEP |
|---|---:|
| TLC/SUM | 9.73 |
| Starch/SUM | 6.04 |

This indicates that the available transfer standards are insufficient to reliably estimate a complex local mapping.

A simple one-parameter bias adjustment is therefore more defensible for the current dataset.

## 3.4 Leave-One-Standard-Out Stability

To determine whether the transfer results depended heavily on any individual standard, a Leave-One-Standard-Out analysis was performed.

One standard was removed at a time while keeping the source calibration model fixed.

The resulting performance ranges were:

| Target | RMSEP range | MAE range |
|---|---:|---:|
| TLC/SUM | 5.04–5.47 | 3.74–4.09 |
| Starch/SUM | 5.08–5.12 | 3.97–4.02 |

The results remained relatively stable across all six experiments.

No individual standard appeared to dominate the transfer performance.

A major deterioration after removing one standard, or evidence that transfer fails on a genuinely high-offset scanner, would be reasons to reconsider the current correction strategy.

---

# Step 4. Error Analysis, Uncertainty & Deployment Decision

## 4.1 Bootstrap Uncertainty on Scanner 41

A paired bootstrap analysis was conducted using 5,000 resamples grouped by sample ID.

The analysis estimated the change in MAE after bias correction:

\[
\Delta MAE =
MAE_{\text{corrected}}-
MAE_{\text{uncorrected}}
\]

| Target | ΔMAE (pp) | 95% Bootstrap CI |
|---|---:|---|
| TLC/SUM | -0.04 | [-0.51, +0.47] |
| Starch/SUM | -0.59 | [-1.54, +0.31] |

Both confidence intervals include zero.

Consequently, the observed improvements do not provide sufficient statistical evidence that bias adjustment consistently improves prediction accuracy.

More importantly, scanner 41 does not represent the most challenging transfer scenario.

Its median reflectance was approximately 67.7%, compared with 65.7% for scanner 3, whereas scanner 74 had a median reflectance of 74.6% and a maximum of 126.2%.

A correction validated on scanner 41 cannot automatically be generalized to scanner 74.

## 4.2 Investigation of Major Prediction Errors

### A. Sample 11: Sample-Dependent Error

Sample 11 produced the largest sample-wide errors for both targets:

| Target | Reference value | Mean absolute error |
|---|---:|---:|
| TLC/SUM | 35.07% | 13.69 pp |
| Starch/SUM | 2.24% | 11.88 pp |

The errors had approximately the same direction and magnitude across scanners.

Its replicate spectra were also relatively consistent, with maximum replicate RMSE values between 0.005 and 0.016 absorbance units.

This suggests that the problem may be related to unusual sample chemistry or an incorrect laboratory reference entry rather than a scanner-specific measurement failure.

The laboratory reference value should be independently checked.

### B. Scanner 22, Sample 25: Acquisition or Labeling Error

The largest individual scanner-specific TLC error occurred for sample 25 on scanner 22:

- Prediction error: +19.48 pp.
- Reference TLC/SUM: 3.43%.

The predicted value was close to sample 26's TLC/SUM value of 22.99%.

This is consistent with the earlier spectral similarity investigation, which suggested that sample 26 may have been scanned twice and incorrectly assigned to sample 25 on scanner 22.

### C. Sample 14: High-Range Extrapolation

Sample 14 has the highest TLC/SUM reference value:

- Sample 14: 65.83%.
- Next-highest sample: 40.65%.

Its reflectance exceeds 100% on every scanner, reaching 126.15% on scanner 74.

Hotelling T² also identifies it as an extrapolation case:

- Observed T²: 17.45.
- 99th-percentile limit: 17.13.

This highlights a coverage limitation: the calibration dataset contains insufficient samples in the high-TLC range.

### D. Sample 9: Previous Ensemble Error

Sample 9 has:

- TLC/SUM: 6.04%.
- Starch/SUM: 15.93%.

It was the worst Starch/SUM error in the earlier ensemble-based draft.

However, its replicate spectra were highly consistent across scanners, with absolute replicate RMSE values between 0.0005 and 0.0055.

Its reflectance profile also lies within the typical 54–63% range.

Therefore, this issue was more consistent with a modelling mismatch in the earlier ensemble approach than with poor spectral acquisition.

## 4.3 Prediction Review and Outlier Detection

A binary review flag is generated using four criteria:

1. Hotelling T² exceeds the 99th-percentile source-training threshold.
2. Q residual exceeds the 99th-percentile source-training threshold.
3. Maximum SNV replicate spread exceeds five times the source median, corresponding to 0.047.
4. Either predicted percentage falls outside the valid 0–100% range.

Flagged observations are retained in all performance metrics to avoid artificially improving reported accuracy by excluding difficult predictions.

Across the 144 labelled evaluations (six scanners multiplied by 24 samples):

| Target | Predictions flagged | Flag rate |
|---|---:|---:|
| TLC/SUM | 10/144 | 6.9% |
| Starch/SUM | 8/144 | 5.6% |

These flags indicate predictions requiring additional investigation rather than automatically proving that the measurements are invalid.

## 4.4 Predefined Deployment Criteria

Deployment requirements were established before blind prediction.

| Target | Maximum RMSEP | Maximum MAE | Additional requirement |
|---|---:|---:|---|
| TLC/SUM | 5.0 pp | 3.5 pp | Coverage up to approximately 65% |
| Starch/SUM | 4.0 pp | 3.0 pp | Validation on a large-offset scanner |

Neither target satisfies all its deployment requirements.

The current performance is not sufficiently reliable for production use, especially considering the limited number of independent labelled samples and the unresolved scanner 74 transfer challenge.

### Deployment Decision

**Do not deploy either target yet.**

The next steps are:

- Collect more independent reference samples, particularly in the TLC/SUM 40–70% range.
- Include additional samples with near-zero Starch/SUM values.
- Verify sample 11's laboratory reference values.
- Investigate scanner 22's sample 25 labeling anomaly.
- Perform a proper scanner 74 evaluation using real laboratory reference measurements.
- Reassess the deployment thresholds after expanding the dataset.

## 4.5 When Would a Spectral Foundation Model Be Justified?

A spectral foundation model may become worth investigating when the available data and validation evidence support a more complex approach.

The necessary conditions would include:

- A substantially larger multi-instrument spectral corpus, ideally hundreds to thousands of spectra across different scanners and sample matrices.
- Evidence that PLS + SNV and simple transfer methods have reached their performance limits.
- Sufficient independent labelled samples for fine-tuning and leakage-free validation.
- A measurable cross-validation improvement large enough to justify additional computational requirements, inference latency, and debugging complexity.

With only 24 independent labelled samples, a foundation model would introduce more complexity without enough evidence to establish reliable generalization.

For the current dataset, PLS + SNV remains the more appropriate and interpretable modelling choice.

---

# Step 5. Final Model & Blind Predictions

## 5.1 Frozen Model Configuration

The final `outputs/model.joblib` contains PLS + SNV models refitted using all 24 labelled samples from the five source scanners:

`3, 4, 11, 22, 52`

The six Kennard–Stone transfer standards were selected strictly from source scanner 3:

```python
[11, 23, 14, 26, 16, 25]
```

Bias adjustment parameters are calculated separately for scanners 41 and 74 using only these six selected standards.

The remaining 18 labelled spectra on scanner 74 are excluded completely from transfer calibration and are not used to tune the model.

## 5.2 Blind Prediction Generation

The final `outputs/predictions.csv` contains exactly 42 predictions:

- Six blind samples.
- Seven scanners.
- One prediction per sample per scanner.

Each prediction uses only the three replicate scans belonging to that specific sample on that specific scanner.

The required output schema is:

```text
scanner_id,sample_id,TLC/SUM,Starch/SUM,review
```

No reference values are required during inference.

## 5.3 Blind Review Results

A total of 16 out of 42 blind predictions were flagged for review.

| Scanner | Flagged predictions | Total |
|---|---:|---:|
| Scanner 3 | 2 | 6 |
| Scanner 4 | 2 | 6 |
| Scanner 11 | 1 | 6 |
| Scanner 22 | 1 | 6 |
| Scanner 41 | 2 | 6 |
| Scanner 52 | 2 | 6 |
| Scanner 74 | 6 | 6 |
| **Total** | **16** | **42** |

All six predictions on scanner 74 triggered the Q-residual threshold.

This indicates that scanner 74's spectra lie outside the spectral subspace represented by the source-scanner calibration data.

The result is an important warning against assuming that the scanner 41 transfer correction generalizes to scanner 74.

## 5.4 Negative Starch Predictions

Blind sample 2 produced slightly negative Starch/SUM predictions across six of the seven scanners:

- Minimum: -2.60%.
- Maximum: -0.33%.

The lowest reference Starch/SUM value available during calibration was 2.24%.

These negative predictions are therefore consistent with extrapolation below the available calibration range.

The predictions were intentionally left unclipped so the original model output remains transparent, and the corresponding rows were flagged for review.

---

# Final Conclusion

The analysis demonstrates that PLS + SNV provides a reasonable baseline for NIR calibration across the five designated source scanners.

The investigation also demonstrates why sample-level validation, careful scanner-transfer design, raw-data inspection, and prediction-level review are essential in small-sample chemometric applications.

Three findings are particularly important:

1. **SNV improves calibration performance:** It substantially reduces prediction errors compared with raw-absorbance PLS on the evaluated splits.
2. **Simple transfer is preferable with limited standards:** A six-standard bias adjustment is more stable than complex PDS on scanner 41, although the statistical evidence of improvement remains inconclusive.
3. **Scanner 74 remains an unresolved deployment risk:** All six blind predictions trigger the Q-residual threshold, indicating a substantial domain difference from the source scanners.

The final model and blind predictions are reproducible, but reproducibility alone does not establish production readiness.

**Final recommendation: Retain the models for research and evaluation purposes, expand the reference dataset, and validate scanner 74 independently before considering production deployment.**

---

## Use of AI

I used Claude and Gemini (Antigravity) as supporting tools during development.

Claude was used to generate an initial draft of the scripts and technical notes. Gemini (Antigravity) assisted with reviewing the implementation against the requirements in `Technical Task.pdf`, identifying potential compliance issues, refining parts of the pipeline and improving the documentation. Both tools were also used during development and testing with the synthetic datasets generated by `make_synthetic.py`.

I personally reviewed the task requirements and raw CSV data, investigated data-quality issues, evaluated the modeling and calibration-transfer approaches, and made the final methodological decisions. This included verifying the reflectance values, identifying suspicious sample readings, checking the scanner 22 sample 25/26 mismatch, validating the prediction output schema, and adding tests for scan-order shuffling and missing spectral channels.

The synthetic data was used for development and testing, while the final analysis and validation were based on the actual provided dataset. All AI-generated suggestions and code changes were reviewed and validated before being included in the final submission.