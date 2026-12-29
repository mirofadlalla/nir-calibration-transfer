import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import predict
import run
from chem import data


def _prepare_synthetic(tmp_path):
    src = ROOT / "synthetic_data"
    if not src.exists():
        pytest.skip("synthetic_data not generated yet; run make_synthetic.py first")
    out = tmp_path / "out"
    bundle = run.main(src, out, "percent", data.MASTER_SCANNER)
    return src, out, bundle


def test_train_and_blind_inference_schema(tmp_path):
    src, out, _ = _prepare_synthetic(tmp_path)
    pred_path = out / "predictions.csv"
    assert pred_path.exists()
    df = pd.read_csv(pred_path)
    assert list(df.columns) == ["scanner_id", "sample_id", "TLC/SUM", "Starch/SUM", "review"]
    assert len(df) == 42
    assert set(df["review"].unique()).issubset({0, 1})
    assert pd.api.types.is_integer_dtype(df["scanner_id"])
    assert pd.api.types.is_integer_dtype(df["sample_id"])
    assert pd.api.types.is_integer_dtype(df["review"])
    assert np.isfinite(df[["TLC/SUM", "Starch/SUM"]].to_numpy()).all()

    blind_dir = tmp_path / "blind"
    blind_dir.mkdir()
    csv_file = next(src.glob("*.csv"))
    shutil.copy(csv_file, blind_dir / csv_file.name)
    res = predict.run(out / "model.joblib", blind_dir / csv_file.name, tmp_path / "p.csv")
    assert list(res.columns) == ["scanner_id", "sample_id", "TLC/SUM", "Starch/SUM", "review"]
    assert len(res) == 30
    assert np.isfinite(res[["TLC/SUM", "Starch/SUM"]].to_numpy()).all()


def test_shuffling_scans_preserves_predictions(tmp_path):
    src, _, bundle = _prepare_synthetic(tmp_path)
    csv_file = next(src.glob("Scanner_3.csv"))
    rids, wn, _, raw = data.read_spectra(csv_file, "percent")
    sids = data.sample_ids(rids, bundle["replicate"])
    sid = sids.unique()[0]
    scans = raw[sids == sid]
    assert len(scans) == 3

    a = predict.predict_one(bundle, wn, scans, 3, int(sid))
    b = predict.predict_one(bundle, wn, scans[[2, 0, 1]], 3, int(sid))
    assert np.isclose(a["TLC/SUM"], b["TLC/SUM"], atol=1e-12)
    assert np.isclose(a["Starch/SUM"], b["Starch/SUM"], atol=1e-12)
    assert a["review"] == b["review"]


def test_missing_channel_raises_clear_error(tmp_path):
    src, _, bundle = _prepare_synthetic(tmp_path)
    csv_file = next(src.glob("Scanner_3.csv"))
    rids, wn, _, raw = data.read_spectra(csv_file, "percent")
    sids = data.sample_ids(rids, bundle["replicate"])
    sid = sids.unique()[0]
    scans = raw[sids == sid]

    with pytest.raises(ValueError, match="Missing spectral channel"):
        predict.predict_one(bundle, wn[:-1], scans[:, :-1], 3, int(sid))

    bad = scans.copy()
    bad[1, 10] = np.nan
    with pytest.raises(ValueError, match="Missing or non-finite reflectance"):
        predict.predict_one(bundle, wn, bad, 3, int(sid))


def test_scanner_74_excluded_from_source_and_splits_disjoint(tmp_path):
    src, _, bundle = _prepare_synthetic(tmp_path)
    assert 74 not in bundle["source_scanners"]
    assert 41 not in bundle["source_scanners"]
    d = data.load(src, "percent", data.MASTER_SCANNER)
    for tr, te in GroupKFold(run.N_OUTER).split(d["X"][3], d["Y"], d["ids"]):
        assert not (set(d["ids"][tr]) & set(d["ids"][te]))
