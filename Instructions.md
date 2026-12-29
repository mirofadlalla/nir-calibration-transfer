# Si-Ware / ITI Chemometrics Review Exercise
## NIR Calibration, Scanner Transfer & Blind Prediction

### Project Overview

This project implements an end-to-end chemometric pipeline for predicting two reference properties from Near-Infrared (NIR) percent reflectance spectra:

- `TLC/SUM`
- `Starch/SUM`

The pipeline covers spectral data inspection, calibration, preprocessing, scanner transfer, model validation, blind prediction, and automated verification.

The implementation follows the requirements specified in `Technical Task.pdf`, with particular attention to data integrity, transfer-standard limitations, sample-level validation, and the required output format.

---

### 1. Environment and Dependencies

- Python 3.11
- Dependencies are pinned in `requirements.txt`.

Install the dependencies:

```powershell
python -m pip install -r requirements.txt
```

---

### 2. Reproducing the Full Analysis

Place the seven scanner CSV files and `Reference values.xlsx` in the same data directory.

Run the complete pipeline:

```powershell
python run.py "path\to\data" --out outputs --signal percent --master 3
```

Generate the final human-readable commentary:

```powershell
python add_commentary.py "path\to\data"
```

The pipeline performs the required analysis, including:

1. Raw spectral data inspection and validation.
2. Spectral preprocessing using SNV.
3. PLS-based calibration for both target properties.
4. Scanner transfer using a maximum of six selected standards.
5. Model evaluation and error analysis.
6. Leave-one-standard-out transfer assessment.
7. Bootstrap confidence intervals for transfer-related changes in MAE.
8. Grouped cross-validation with sample-ID overlap verification.
9. Blind prediction generation without requiring reference values for the blind samples.

The master scanner is scanner 3.

Source scanners used for calibration and transfer are:

`3, 4, 11, 22, 52`

Scanners 41 and 74 are excluded from source-scanner calibration and model fitting. Scanner 74 is only involved in the specifically permitted six-standard selection procedure.

---

### 3. Generated Outputs

The analysis generates the following artifacts:

| File | Description |
|---|---|
| `outputs/model.joblib` | Frozen PLS and SNV models with scanner-transfer parameters. |
| `outputs/predictions.csv` | Final blind predictions. |
| `outputs/report.html` | Interactive analysis report. |
| `outputs/report_final.html` | Final human-readable report with commentary. |

#### Blind Prediction Format

The final `predictions.csv` contains exactly 42 rows and five columns:

```text
scanner_id,sample_id,TLC/SUM,Starch/SUM,review
```

- `scanner_id`: Integer scanner identifier.
- `sample_id`: Integer sample identifier.
- `TLC/SUM`: Predicted percentage value.
- `Starch/SUM`: Predicted percentage value.
- `review`: Binary review indicator (`0` or `1`).

Predictions are reported on the percentage scale without appending the `%` character.

---

### 4. Raw Data Audit and Integrity Checks

The raw CSV files were inspected directly to verify the assumptions used by the pipeline and identify potential data-quality issues.

The audit covered:

- **Signal range:** Confirmed that the input represents percent reflectance and contains values above 100%. These values were preserved without clipping.
- **Wavenumber alignment:** Verified a maximum observed wavenumber shift of 0.061 cm⁻¹.
- **Replicate consistency:** Inspected the three scans associated with samples 1, 9, 11, and 14.
- **Potential sample-label anomaly:** Identified that scanner 22's three scans labelled as sample 25 closely resemble scanner 3's sample 26. The SNV spectral RMSE was 0.018 for this comparison, versus 0.229 for the expected same-ID comparison.

These findings were treated as data-audit observations rather than silently modifying the original measurements or sample identifiers.

---

### 5. Technical Compliance and Validation

The initial implementation was audited line-by-line against `Technical Task.pdf`.

The review identified several issues that were corrected during refactoring:

| Initial issue | Correction |
|---|---|
| Scanner 74 was used for transfer tuning. | Removed it from source-scanner calibration and transfer fitting. |
| Transfer selection allowed up to 15 standards. | Enforced the six-standard limit. |
| Required MAE evaluation was missing. | Added the required MAE analysis. |
| Leave-one-standard-out evaluation was missing. | Added leave-one-standard-out assessment. |
| Bootstrap confidence intervals for ΔMAE were missing. | Added bootstrap ΔMAE confidence interval analysis. |
| Sample-ID fold overlap verification was missing. | Added an explicit fold overlap table. |
| Foundation-model answer was omitted. | Added the required foundation-model discussion to the final notes. |
| Blind output filename and schema were incorrect. | Corrected the output to `predictions.csv` with exactly five columns. |

#### Automated Testing

The test suite was expanded in `tests/test_pipeline.py`.

Run the tests:

```powershell
python make_synthetic.py "path\to\data"
python -m pytest -q
```

Synthetic spectra are generated using only the CSV header wavenumbers. Real spectral measurements and reference values are not committed as test fixtures.

The tests verify:

1. End-to-end training and label-free inference.
2. Exact blind prediction schema: 42 rows and five columns.
3. Integer scanner and sample identifiers.
4. Binary `review` values.
5. Prediction invariance when the three scans of a sample are shuffled.
6. Clear `ValueError` handling for missing wavenumber channels and NaN values.
7. Exclusion of scanners 41 and 74 from `source_scanners`.
8. Zero sample-ID overlap across all eight `GroupKFold` validation splits.

Additionally, `predict.py` was checked against scan-order changes and missing-channel scenarios.

---

### 6. Running Blind Inference with the Saved Model

The frozen model can be used independently of the reference-value spreadsheet.

Predict all samples in a scanner CSV:

```powershell
python predict.py path\to\Scanner_41.csv --model outputs\model.joblib --out outputs\predictions_test.csv
```

Predict selected blind sample IDs:

```powershell
python predict.py path\to\scanner_74.csv --model outputs\model.joblib --samples 2 4 13 18 21 27 --out outputs\preds_74.csv
```

If the scanner identifier cannot be inferred from the CSV filename, specify it explicitly:

```powershell
python predict.py path\to\data.csv --scanner 74 --model outputs\model.joblib --out outputs\predictions_test.csv
```

Selected-sample inference uses only the three scans belonging to each requested sample.

---

### 7. Use of AI

I used Claude and Gemini (Antigravity) as supporting tools during development.

Claude was used to generate an initial draft of the scripts and technical notes. Gemini (Antigravity) assisted with reviewing the implementation against the requirements in `Technical Task.pdf`, identifying potential compliance issues, refining parts of the pipeline, running code checks, and improving the documentation. Both tools were also used during development and testing with the synthetic datasets generated by `make_synthetic.py`.

I personally reviewed the task requirements and raw CSV data, investigated data-quality issues, evaluated the modeling and calibration-transfer approaches, and made the final methodological decisions. This included verifying the reflectance values, identifying suspicious sample readings, checking the scanner 22 sample 25/26 mismatch, validating the prediction output schema, and adding tests for scan-order shuffling and missing spectral channels.

The synthetic data was used for development and testing, while the final analysis and validation were based on the actual provided dataset. All AI-generated suggestions and code changes were reviewed and validated before being included in the final submission.

---

### 8. Confidentiality and Data Handling

The task contains confidential spectral measurements and reference values.

To protect the original data:

- Only synthetic spectra generated through `make_synthetic.py` should be shared with external AI tools.
- The original task archive and real measurements remain within the private review workspace.
- Reference values and actual blind prediction outputs should not be uploaded to external AI services.

---

### 9. Final Deliverables

The project provides:

- A reproducible NIR calibration and scanner-transfer pipeline.
- A frozen model for independent blind inference.
- A validated 42-row blind prediction file.
- An interactive offline HTML report.
- An expanded automated test suite.
- Human-readable technical commentary documenting the analysis, findings, and validation.

The implementation was reviewed against the supplied technical specification, with the final pipeline and deliverables checked for compliance and reproducibility.