from __future__ import annotations

"""Feature engineering and inference for the EduBalance six-month forecast.

The feature definitions below mirror the predictive feature engineering in
Edubalance_Final_2.ipynb (cells 97-104 and 128). The model predicts the change
(delta) in the student-teacher ratio; the current ratio is added back to obtain
its predicted level six months ahead.
"""

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "sekolah",
    "murid",
    "guru",
    "rasio",
    "rasio_lag1",
    "rasio_lag2",
    "rasio_lag3",
    "perubahan_rasio",
    "selisih_murid",
    "selisih_guru",
    "rasio_roll3_mean",
    "rasio_roll3_std",
    "rasio_roll6_mean",
    "rasio_roll6_std",
    "murid_per_sekolah",
    "guru_per_sekolah",
    "bulan",
    "bulan_sin",
    "bulan_cos",
    "jenjang_SD",
    "jenjang_SMP",
    "jenjang_MI",
    "jenjang_MTS",
    "cluster_0",
    "cluster_1",
    "cluster_2",
]

REQUIRED_HISTORY_COLUMNS = {
    "kecamatan", "jenjang", "tanggal", "sekolah", "murid", "guru"
}


def _normalize_code(value: Any) -> str:
    """Normalisasi kode kecamatan, termasuk kode yang terbaca sebagai float."""
    if value is None or pd.isna(value):
        return ""
    value = str(value).strip()
    if value.endswith(".0"):
        value = value[:-2]
    return value


def _to_bool(value: Any) -> bool:
    if value is None or pd.isna(value):
        return False
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return str(value).strip().lower() in {"true", "1", "yes", "y", "ya", "benar"}


def load_prediction_bundle(
    production_model_path: str | Path,
    evaluation_model_path: str | Path,
    experiment_metadata_path: str | Path,
) -> tuple[dict[str, Any], str]:
    """Load the production model, or fall back to the notebook's RF artifact.

    Returns (bundle, source). The legacy artifact is a plain estimator saved by
    the experiment notebook; its feature order and target convention are read
    from output/ringkasan_eksperimen.json.
    """
    production_path = Path(production_model_path)
    evaluation_path = Path(evaluation_model_path)
    metadata_path = Path(experiment_metadata_path)

    if production_path.is_file():
        loaded = joblib.load(production_path)
        if not isinstance(loaded, dict) or "model" not in loaded:
            raise ValueError(
                "Artefak model produksi tidak memiliki format bundle yang diharapkan. "
                "Jalankan ulang scripts/train_production_model.py."
            )
        if list(loaded.get("feature_columns", [])) != FEATURE_COLUMNS:
            raise ValueError(
                "Urutan fitur pada model produksi berbeda dari helper inference. "
                "Jalankan ulang training produksi setelah memeriksa feature engineering."
            )
        return loaded, "production"

    if not evaluation_path.is_file():
        raise FileNotFoundError(
            "Model Random Forest tidak ditemukan. Periksa output/models/ "
            "atau jalankan scripts/train_production_model.py."
        )
    if not metadata_path.is_file():
        raise FileNotFoundError(
            "output/ringkasan_eksperimen.json tidak ditemukan sehingga urutan fitur model "
            "tidak dapat diverifikasi."
        )

    with metadata_path.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    model = joblib.load(evaluation_path)
    predictive_meta = metadata.get("predictive", {})
    split_meta = metadata.get("split", {})
    feature_columns = predictive_meta.get("fitur_prediktor", FEATURE_COLUMNS)

    if list(feature_columns) != FEATURE_COLUMNS:
        raise ValueError(
            "Urutan fitur pada ringkasan eksperimen tidak sama dengan implementasi inference. "
            "Periksa ulang feature engineering notebook sebelum menjalankan prediksi."
        )

    return {
        "model": model,
        "model_name": "Random Forest",
        "feature_columns": feature_columns,
        "target_delta": bool(split_meta.get("target_delta", True)),
        "horizon_months": int(split_meta.get("horizon_bulan", 6)),
        "training_kind": "evaluation_artifact_train_validation",
    }, "evaluation-artifact"


def build_latest_feature_rows(
    history: pd.DataFrame,
    cluster_labels: pd.DataFrame,
    horizon_months: int = 6,
) -> pd.DataFrame:
    """Build one inference row for each available district × education level.

    Lag and rolling values are aligned by calendar month and use only values up
    to the forecast origin. Rolling standard deviation uses pandas' sample
    standard deviation (ddof=1), matching the original notebook.
    """
    missing = sorted(REQUIRED_HISTORY_COLUMNS - set(history.columns))
    if missing:
        raise ValueError(
            "Data historis tidak memiliki kolom yang dibutuhkan untuk inference: "
            + ", ".join(missing)
        )

    required_label_columns = {"kode_kecamatan", "cluster_agglomerative"}
    missing_labels = sorted(required_label_columns - set(cluster_labels.columns))
    if missing_labels:
        raise ValueError(
            "File label clustering tidak memiliki kolom: " + ", ".join(missing_labels)
        )

    data = history.copy()
    data["tanggal"] = pd.to_datetime(data["tanggal"], errors="coerce")
    data["jenjang"] = data["jenjang"].astype(str).str.strip().str.upper()
    data["kecamatan"] = data["kecamatan"].astype(str).str.strip()
    for column in ["sekolah", "murid", "guru"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    if "imputed" in data.columns:
        data["imputed"] = data["imputed"].map(_to_bool)
    else:
        data["imputed"] = False

    data = data.dropna(subset=["tanggal", "sekolah", "murid", "guru"])
    data = data[(data["guru"] > 0) & (data["murid"] > 0) & (data["sekolah"] > 0)].copy()
    data["rasio"] = data["murid"] / data["guru"]
    data["tanggal"] = data["tanggal"].dt.to_period("M").dt.to_timestamp()

    labels = cluster_labels.copy()
    labels["kode_kecamatan"] = labels["kode_kecamatan"].map(_normalize_code)
    labels["cluster_agglomerative"] = pd.to_numeric(
        labels["cluster_agglomerative"], errors="coerce"
    )
    labels = labels.dropna(subset=["kode_kecamatan", "cluster_agglomerative"])
    if labels["kode_kecamatan"].duplicated().any():
        raise ValueError("Kode kecamatan pada file label clustering tidak unik.")
    cluster_lookup = labels.set_index("kode_kecamatan")["cluster_agglomerative"].astype(int).to_dict()

    if "kode_kecamatan" in data.columns:
        data["kode_kecamatan"] = data["kode_kecamatan"].map(_normalize_code)
    else:
        if "kecamatan" not in labels.columns:
            raise ValueError(
                "Kolom kode_kecamatan tidak ada pada data historis dan file label clustering "
                "tidak memiliki kolom kecamatan untuk pencocokan alternatif."
            )
        name_to_code = (
            labels.assign(kecamatan=labels["kecamatan"].astype(str).str.strip())
            .drop_duplicates("kecamatan")
            .set_index("kecamatan")["kode_kecamatan"]
            .to_dict()
        )
        data["kode_kecamatan"] = data["kecamatan"].map(name_to_code)

    data = data.dropna(subset=["kode_kecamatan"])
    records: list[dict[str, Any]] = []

    for (code, district, level), group in data.groupby(
        ["kode_kecamatan", "kecamatan", "jenjang"], sort=True
    ):
        if level not in {"SD", "SMP", "MI", "MTS"}:
            continue
        cluster = cluster_lookup.get(_normalize_code(code))
        if cluster not in {0, 1, 2}:
            continue

        group = group.sort_values("tanggal").copy()
        if group["tanggal"].duplicated().any():
            raise ValueError(
                f"Data {district}–{level} memiliki lebih dari satu baris pada bulan yang sama."
            )

        indexed = group.set_index("tanggal")[["sekolah", "murid", "guru", "rasio", "imputed"]]
        calendar = pd.date_range(indexed.index.min(), indexed.index.max(), freq="MS")
        indexed = indexed.reindex(calendar)

        eligible = indexed.dropna(subset=["sekolah", "murid", "guru", "rasio"])
        eligible = eligible[~eligible["imputed"].fillna(False).astype(bool)]
        if eligible.empty:
            continue
        origin = pd.Timestamp(eligible.index.max())

        current = indexed.loc[origin]
        ratios = indexed["rasio"].astype(float)
        murid = indexed["murid"].astype(float)
        guru = indexed["guru"].astype(float)

        ratio_lag1 = ratios.shift(1).loc[origin]
        ratio_lag2 = ratios.shift(2).loc[origin]
        ratio_lag3 = ratios.shift(3).loc[origin]
        murid_lag1 = murid.shift(1).loc[origin]
        guru_lag1 = guru.shift(1).loc[origin]

        past_ratio = ratios.shift(1)
        roll3 = past_ratio.rolling(3, min_periods=3)
        roll6 = past_ratio.rolling(6, min_periods=6)

        forecast_date = origin + pd.DateOffset(months=int(horizon_months))
        target_month = int(forecast_date.month)
        current_ratio = float(current["rasio"])
        school_count = float(current["sekolah"])
        student_count = float(current["murid"])
        teacher_count = float(current["guru"])

        row: dict[str, Any] = {
            "kode_kecamatan": _normalize_code(code),
            "kecamatan": district,
            "jenjang": level,
            "cluster": int(cluster),
            "tanggal_asal": origin,
            "tanggal_target": forecast_date,
            "rasio_saat_ini": current_ratio,
            "sekolah": school_count,
            "murid": student_count,
            "guru": teacher_count,
            "rasio": current_ratio,
            "rasio_lag1": ratio_lag1,
            "rasio_lag2": ratio_lag2,
            "rasio_lag3": ratio_lag3,
            "perubahan_rasio": current_ratio - ratio_lag1,
            "selisih_murid": student_count - murid_lag1,
            "selisih_guru": teacher_count - guru_lag1,
            "rasio_roll3_mean": roll3.mean().loc[origin],
            "rasio_roll3_std": roll3.std().loc[origin],
            "rasio_roll6_mean": roll6.mean().loc[origin],
            "rasio_roll6_std": roll6.std().loc[origin],
            "murid_per_sekolah": student_count / school_count,
            "guru_per_sekolah": teacher_count / school_count,
            "bulan": target_month,
            "bulan_sin": float(np.sin(2 * np.pi * target_month / 12)),
            "bulan_cos": float(np.cos(2 * np.pi * target_month / 12)),
            "jenjang_SD": int(level == "SD"),
            "jenjang_SMP": int(level == "SMP"),
            "jenjang_MI": int(level == "MI"),
            "jenjang_MTS": int(level == "MTS"),
            "cluster_0": int(cluster == 0),
            "cluster_1": int(cluster == 1),
            "cluster_2": int(cluster == 2),
        }

        feature_values = np.asarray([row[column] for column in FEATURE_COLUMNS], dtype=float)
        if not np.isfinite(feature_values).all():
            # The notebook also drops rows for which lag/rolling features are
            # unavailable. Do the same rather than silently imputing features.
            continue
        records.append(row)

    if not records:
        raise ValueError(
            "Tidak ada kombinasi kecamatan–jenjang yang memiliki riwayat lengkap "
            "untuk membentuk seluruh fitur lag dan rolling. Periksa kelengkapan data."
        )

    return pd.DataFrame(records).sort_values(["kecamatan", "jenjang"]).reset_index(drop=True)


def predict_ratio_from_bundle(bundle: dict[str, Any], row: pd.Series) -> float:
    """Predict the ratio level from a one-row feature record."""
    feature_columns = list(bundle.get("feature_columns") or FEATURE_COLUMNS)
    missing = [column for column in feature_columns if column not in row.index]
    if missing:
        raise ValueError("Fitur untuk model belum lengkap: " + ", ".join(missing))

    X = pd.DataFrame([[row[column] for column in feature_columns]], columns=feature_columns)
    X = X.apply(pd.to_numeric, errors="coerce")
    if X.isna().any().any() or not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Fitur prediksi memiliki nilai kosong atau tidak valid.")

    model = bundle.get("model")
    if model is None or not hasattr(model, "predict"):
        raise ValueError("Objek model tidak memiliki method predict().")

    predicted_value = float(np.asarray(model.predict(X), dtype=float).reshape(-1)[0])
    current_ratio = float(row["rasio_saat_ini"])
    target_delta = bool(bundle.get("target_delta", True))
    prediction = current_ratio + predicted_value if target_delta else predicted_value

    if not np.isfinite(prediction):
        raise ValueError("Model menghasilkan nilai prediksi yang tidak finite.")
    return float(prediction)
