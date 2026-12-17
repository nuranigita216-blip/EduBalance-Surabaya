from __future__ import annotations

"""Refit the selected Random Forest model for application inference.

Run this script from the repository root after the notebook exports:
- output/data/dataset_fitur_prediksi.csv
- output/data/data_bersih_long.csv
- output/ringkasan_eksperimen.json

The notebook's test scores remain the independent evaluation result. Once the
model has been selected using validation RMSE, it is normal to refit the chosen
algorithm on every labelled example whose target is already observed in the
latest source dataset. That refitted artifact is intended for future inference.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parents[1]
FEATURE_DATA_PATH = ROOT / "output" / "data" / "dataset_fitur_prediksi.csv"
RAW_DATA_PATH = ROOT / "output" / "data" / "data_bersih_long.csv"
EXPERIMENT_PATH = ROOT / "output" / "ringkasan_eksperimen.json"
MODEL_DIR = ROOT / "output" / "models"
MODEL_PATH = MODEL_DIR / "random_forest_production.joblib"
METADATA_PATH = MODEL_DIR / "random_forest_production_metadata.json"


def as_bool(series: pd.Series) -> pd.Series:
    """Convert CSV boolean values safely (the string 'False' stays False)."""
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return series.astype(str).str.strip().str.lower().isin(
        {"true", "1", "yes", "y", "ya", "benar"}
    )


def main() -> None:
    for path in [FEATURE_DATA_PATH, RAW_DATA_PATH, EXPERIMENT_PATH]:
        if not path.is_file():
            raise FileNotFoundError(f"File wajib tidak ditemukan: {path.relative_to(ROOT)}")

    features_data = pd.read_csv(FEATURE_DATA_PATH)
    raw_data = pd.read_csv(RAW_DATA_PATH, usecols=["tanggal"])
    with EXPERIMENT_PATH.open("r", encoding="utf-8") as file:
        experiment = json.load(file)

    predictive_meta = experiment.get("predictive", {})
    split_meta = experiment.get("split", {})
    selected_model = predictive_meta.get("model_terbaik")
    if selected_model != "Random Forest":
        raise ValueError(
            "Model terbaik pada ringkasan eksperimen bukan Random Forest. "
            "Pastikan notebook sudah diperbarui dan seleksi berbasis validation RMSE. "
            f"Nilai saat ini: {selected_model!r}."
        )

    feature_columns = list(predictive_meta.get("fitur_prediktor", []))
    if not feature_columns:
        raise ValueError("Daftar fitur prediktor tidak tersedia di ringkasan eksperimen.")

    required = set(feature_columns) | {"target", "rasio", "tanggal", "tanggal_target"}
    missing = sorted(required - set(features_data.columns))
    if missing:
        raise ValueError("Kolom pada dataset fitur tidak lengkap: " + ", ".join(missing))

    latest_observed_date = pd.to_datetime(raw_data["tanggal"], errors="coerce").max()
    if pd.isna(latest_observed_date):
        raise ValueError("Tidak dapat menentukan tanggal observasi terakhir dari data historis.")

    features_data["tanggal"] = pd.to_datetime(features_data["tanggal"], errors="coerce")
    features_data["tanggal_target"] = pd.to_datetime(
        features_data["tanggal_target"], errors="coerce"
    )
    for column in list(feature_columns) + ["target", "rasio"]:
        features_data[column] = pd.to_numeric(features_data[column], errors="coerce")

    usable = features_data.dropna(
        subset=feature_columns + ["target", "rasio", "tanggal", "tanggal_target"]
    ).copy()

    # The original notebook excludes rows whose origin or target is imputed.
    if "imputed" in usable.columns:
        usable = usable[~as_bool(usable["imputed"])].copy()
    if "target_imputed" in usable.columns:
        usable = usable[~as_bool(usable["target_imputed"])].copy()

    # Do not train on a target later than the latest observation in the raw file.
    usable = usable[usable["tanggal_target"] <= latest_observed_date].copy()
    if usable.empty:
        raise ValueError("Tidak ada baris berlabel yang sudah diketahui untuk pelatihan model produksi.")

    X = usable[feature_columns].astype(float)
    target = usable["target"].astype(float)
    target_delta = bool(split_meta.get("target_delta", True))
    y = target - usable["rasio"].astype(float) if target_delta else target

    if not np.isfinite(X.to_numpy()).all() or not np.isfinite(y.to_numpy()).all():
        raise ValueError("Dataset pelatihan masih mengandung nilai tidak finite setelah validasi.")

    hyperparameters = predictive_meta.get("hyperparameter_terbaik", {}).get("Random Forest")
    if not isinstance(hyperparameters, dict) or not hyperparameters:
        raise ValueError("Hyperparameter terbaik Random Forest tidak ditemukan di ringkasan eksperimen.")

    parameters = dict(hyperparameters)
    parameters["random_state"] = int(experiment.get("seed", 42))
    parameters["n_jobs"] = -1

    model = RandomForestRegressor(**parameters)
    model.fit(X, y)

    validation_rows = [
        row for row in predictive_meta.get("metrik", [])
        if row.get("model") == "Random Forest" and row.get("split") == "validation"
    ]
    validation_rmse = (
        float(validation_rows[0]["RMSE"]) if validation_rows else None
    )

    bundle = {
        "model": model,
        "model_name": "Random Forest",
        "feature_columns": feature_columns,
        "target_delta": target_delta,
        "horizon_months": int(split_meta.get("horizon_bulan", 6)),
        "cluster_model": "Agglomerative Clustering",
        "selection_metric": "RMSE validation",
        "selection_value": validation_rmse,
        "training_rows": int(len(usable)),
        "training_origin_max": str(usable["tanggal"].max().date()),
        "training_target_max": str(usable["tanggal_target"].max().date()),
        "latest_observed_date": str(latest_observed_date.date()),
        "sklearn_version": sklearn.__version__,
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)

    metadata = {key: value for key, value in bundle.items() if key != "model"}
    metadata["model_artifact"] = str(MODEL_PATH.relative_to(ROOT))
    with METADATA_PATH.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, ensure_ascii=False)

    print("Model produksi berhasil dibuat.")
    print(f"Model               : {bundle['model_name']}")
    print(f"Jumlah data latih   : {bundle['training_rows']:,}")
    print(f"Observasi terakhir  : {bundle['latest_observed_date']}")
    print(f"Target terakhir     : {bundle['training_target_max']}")
    print(f"Horizon             : {bundle['horizon_months']} bulan")
    print(f"Versi scikit-learn  : {bundle['sklearn_version']}")
    print(f"Artefak             : {MODEL_PATH.relative_to(ROOT)}")
    print(f"Metadata            : {METADATA_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
