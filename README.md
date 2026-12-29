# NIR Calibration and Transfer

Reproducible Python pipeline for predicting `TLC/SUM` and `Starch/SUM` from NIR percent reflectance spectra across seven scanners (`3, 4, 11, 22, 52` source; `41` transfer test; `74` final blind-only).

See [Instructions.md](Instructions.md) for setup, exact commands to reproduce the analysis, blind inference usage, test commands, and AI tool disclosure.

Key deliverables after running the pipeline:
- `outputs/report_final.html` — offline interactive report (leads with recommendation and limitations)
- `outputs/predictions.csv` — 42 blind predictions (`scanner_id,sample_id,TLC/SUM,Starch/SUM,review`)
- `outputs/model.joblib` — frozen PLS + SNV models and 6-standard transfer parameters
