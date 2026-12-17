from __future__ import annotations

"""Patch the existing app.py with six-month Random Forest inference.

Run from the repository root after copying src/predictive_inference.py and
src/__init__.py into the repository's src/ directory:

    python scripts/patch_app.py

The script makes guarded, one-time text edits. It stops instead of guessing if
an expected section of app.py has changed or has already been patched.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP_PATH = ROOT / "app.py"
REQUIREMENTS_PATH = ROOT / "requirements.txt"


def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(
            f"Tidak dapat menerapkan perubahan '{label}': ditemukan {count} "
            "kemunculan anchor, seharusnya tepat satu. Periksa app.py secara manual."
        )
    return text.replace(old, new, 1)


def main() -> None:
    if not APP_PATH.is_file():
        raise FileNotFoundError("app.py tidak ditemukan. Jalankan script dari repository EduBalance.")

    app = APP_PATH.read_text(encoding="utf-8")
    if "render_live_forecast(all_data, filtered)" in app:
        raise RuntimeError("app.py tampaknya sudah dipatch. Tidak ada perubahan yang dilakukan.")

    app = replace_once(
        app,
        'APP_VERSION = "2.0.0"',
        'APP_VERSION = "2.1.0"',
        "versi aplikasi",
    )
    app = replace_once(
        app,
        "import streamlit as st\n",
        "import streamlit as st\n\n"
        "from src.predictive_inference import (\n"
        "    build_latest_feature_rows,\n"
        "    load_prediction_bundle,\n"
        "    predict_ratio_from_bundle,\n"
        ")\n",
        "import helper inference",
    )
    app = replace_once(
        app,
        'FEATURE_IMPORTANCE_PATH = APP_ROOT / "output" / "tables" / "feature_importance.csv"\n',
        'FEATURE_IMPORTANCE_PATH = APP_ROOT / "output" / "tables" / "feature_importance.csv"\n'
        'BEST_PREDICTIVE_MODEL_PATH = APP_ROOT / "output" / "models" / "random_forest.joblib"\n'
        'PRODUCTION_MODEL_PATH = APP_ROOT / "output" / "models" / "random_forest_production.joblib"\n'
        'EXPERIMENT_METADATA_PATH = APP_ROOT / "output" / "ringkasan_eksperimen.json"\n',
        "path model inference",
    )
    app = replace_once(
        app,
        'model = st.selectbox("Model prediksi", list(model_columns.keys()))',
        'model_options = list(model_columns.keys())\n'
        '    model = st.selectbox(\n'
        '            "Model prediksi", model_options,\n'
        '            index=model_options.index("Random Forest"),\n'
        '    )',
        "default model backtesting",
    )
    app = replace_once(
        app,
        'def render_prediction(filtered: pd.DataFrame) -> None:',
        'def render_prediction(filtered: pd.DataFrame, all_data: pd.DataFrame) -> None:',
        "argumen data lengkap ke halaman prediksi",
    )

    live_forecast_function = r'''

# 8.8 PREDIKSI BARU DENGAN MODEL RANDOM FOREST TERPILIH
@st.cache_resource(show_spinner=False)
def load_forecast_bundle_cached(
    production_path: str, evaluation_path: str, metadata_path: str
) -> tuple[dict[str, Any], str]:
    """Memuat model sekali selama sesi aplikasi Streamlit."""
    return load_prediction_bundle(production_path, evaluation_path, metadata_path)


def render_live_forecast(all_data: pd.DataFrame, filtered: pd.DataFrame) -> None:
    st.divider()
    st.subheader("Prediksi Baru — Random Forest")
    st.caption(
        "Bagian ini menjalankan inference menggunakan model .joblib. Sistem mengambil "
        "observasi non-imputasi terakhir untuk setiap kecamatan dan jenjang, membentuk "
        "fitur lag/rolling yang sama dengan notebook, lalu memprediksi rasio enam bulan ke depan."
    )

    labels, label_error = safe_read_optional_csv(
        CLUSTER_LABEL_PATH,
        {"kode_kecamatan", "kecamatan", "cluster_agglomerative"},
    )
    if label_error:
        st.error(label_error)
        return
    if labels is None:
        st.error(
            "File label clustering tidak ditemukan. Pastikan "
            "`output/data/hasil_clustering_kmeans_agglomerative.csv` tersedia."
        )
        return

    try:
        bundle, artifact_source = load_forecast_bundle_cached(
            str(PRODUCTION_MODEL_PATH),
            str(BEST_PREDICTIVE_MODEL_PATH),
            str(EXPERIMENT_METADATA_PATH),
        )
        horizon = int(bundle.get("horizon_months", 6))
        latest_features = build_latest_feature_rows(all_data, labels, horizon_months=horizon)
    except Exception as error:
        st.error(f"Model atau fitur inference gagal disiapkan: {error}")
        return

    active_districts = set(filtered["kecamatan"].dropna().astype(str))
    active_levels = set(filtered["jenjang"].dropna().astype(str).str.upper())
    latest_features = latest_features[
        latest_features["kecamatan"].isin(active_districts)
        & latest_features["jenjang"].isin(active_levels)
    ].copy()
    if latest_features.empty:
        st.warning(
            "Tidak ada kombinasi kecamatan–jenjang pada filter aktif yang memiliki "
            "riwayat lengkap untuk prediksi. Pilih kecamatan/jenjang lain atau periksa data."
        )
        return

    if artifact_source == "production":
        st.info("Model produksi tersedia: Random Forest yang telah di-refit pada seluruh target historis yang sudah teramati.")
    else:
        st.warning(
            "Aplikasi sedang memakai `random_forest.joblib` dari eksperimen train+validation. "
            "Model ini dapat menjalankan inference, tetapi belum di-refit dengan seluruh label "
            "historis terbaru. Untuk memperbaruinya, jalankan `python scripts/train_production_model.py` "
            "dan unggah artefak produksi yang dihasilkan ke GitHub."
        )

    st.caption(
        "Model utama dipilih berdasarkan RMSE validation terkecil (Random Forest = 3,2866). "
        "Data test tidak digunakan untuk memilih model; data test hanya menjadi evaluasi akhir."
    )

    pairs = [
        (str(row.kecamatan), str(row.jenjang))
        for row in latest_features[["kecamatan", "jenjang"]].drop_duplicates().itertuples(index=False)
    ]
    selected_pair = st.selectbox(
        "Pilih kecamatan dan jenjang untuk prediksi baru",
        options=pairs,
        format_func=lambda pair: f"{pair[0]} — {JENJANG_LABEL.get(pair[1].lower(), pair[1])}",
        key="new_forecast_pair",
    )
    selected_row = latest_features[
        (latest_features["kecamatan"] == selected_pair[0])
        & (latest_features["jenjang"] == selected_pair[1])
    ].iloc[0]

    st.write(
        f"Periode asal data: **{pd.Timestamp(selected_row['tanggal_asal']):%B %Y}**  "
        f"→ periode target: **{pd.Timestamp(selected_row['tanggal_target']):%B %Y}**."
    )
    if st.button("Jalankan prediksi enam bulan ke depan", type="primary", key="run_new_forecast"):
        try:
            predicted_ratio = predict_ratio_from_bundle(bundle, selected_row)
            current_ratio = float(selected_row["rasio_saat_ini"])
            change = predicted_ratio - current_ratio

            c1, c2, c3 = st.columns(3)
            c1.metric("Rasio pada observasi terakhir", f"{format_id(current_ratio, 2)} murid/guru")
            c2.metric("Prediksi rasio enam bulan", f"{format_id(predicted_ratio, 2)} murid/guru")
            c3.metric("Perubahan perkiraan", f"{change:+.2f} murid/guru")

            result = pd.DataFrame([{
                "Kecamatan": selected_row["kecamatan"],
                "Jenjang": JENJANG_LABEL.get(str(selected_row["jenjang"]).lower(), selected_row["jenjang"]),
                "Periode asal": pd.Timestamp(selected_row["tanggal_asal"]).strftime("%B %Y"),
                "Periode target": pd.Timestamp(selected_row["tanggal_target"]).strftime("%B %Y"),
                "Rasio saat ini": current_ratio,
                "Prediksi rasio": predicted_ratio,
                "Perubahan": change,
                "Model": "Random Forest",
            }])
            st.dataframe(
                result.style.format({
                    "Rasio saat ini": "{:.3f}",
                    "Prediksi rasio": "{:.3f}",
                    "Perubahan": "{:+.3f}",
                }),
                use_container_width=True,
                hide_index=True,
            )
            st.caption(
                "Prediksi merupakan estimasi model untuk satu titik target enam bulan, bukan "
                "jaminan nilai aktual. Hasil bergantung pada ketersediaan dan kualitas data historis."
            )
        except Exception as error:
            st.error(f"Prediksi tidak dapat dihitung: {error}")
'''

    app = replace_once(
        app,
        '            st.info("Gambar evaluasi belum ditemukan pada output/figures/.")',
        '            st.info("Gambar evaluasi belum ditemukan pada output/figures/.")\n\n'
        '    render_live_forecast(all_data, filtered)',
        "memanggil inference setelah backtesting",
    )
    app = replace_once(
        app,
        "\n\n# 9. HALAMAN TENTANG\n",
        live_forecast_function + "\n\n# 9. HALAMAN TENTANG\n",
        "menambahkan fungsi inference baru",
    )
    app = replace_once(
        app,
        '    st.caption(f"Versi aplikasi {APP_VERSION}")',
        '    st.markdown("#### Artificial Intelligence dan model predictive utama")\n'
        '    st.write(\n'
        '        "EduBalance menerapkan Machine Learning melalui predictive modeling. "\n'
        '        "Tiga model regresi dibandingkan: Linear Regression, Random Forest, dan XGBoost. "\n'
        '        "Model utama aplikasi adalah Random Forest karena memperoleh RMSE validation terkecil. "\n'
        '        "K-Means dan Agglomerative Clustering digunakan sebagai pendekatan unsupervised "\n'
        '        "untuk membentuk tipologi kecamatan; label Agglomerative menjadi fitur model regresi."\n'
        '    )\n'
        '    model_metrics = pd.DataFrame([\n'
        '        {"Model": "Linear Regression", "RMSE validation": 3.7656, "RMSE test": 1.4476, "MAE test": 0.9691, "R² test": 0.8855},\n'
        '        {"Model": "Random Forest (model utama)", "RMSE validation": 3.2866, "RMSE test": 1.1302, "MAE test": 0.6960, "R² test": 0.9302},\n'
        '        {"Model": "XGBoost", "RMSE validation": 3.4234, "RMSE test": 1.0285, "MAE test": 0.6717, "R² test": 0.9422},\n'
        '    ])\n'
        '    st.dataframe(model_metrics, use_container_width=True, hide_index=True)\n'
        '    st.caption(\n'
        '        "Random Forest dipilih berdasarkan validation, bukan test. XGBoost memperoleh "\n'
        '        "skor test lebih baik, tetapi hasil test tidak digunakan untuk menentukan model utama "\n'
        '        "agar data test tetap menjadi evaluasi akhir yang independen."\n'
        '    )\n'
        '    st.markdown("#### Cara kerja prediksi baru")\n'
        '    st.write(\n'
        '        "Halaman Prediksi menyediakan dua keluaran yang berbeda: backtesting historis "\n'
        '        "dan inference enam bulan ke depan dari observasi terakhir yang tersedia. "\n'
        '        "Inference memuat artefak `.joblib`, menggunakan fitur lag/rolling, dummy jenjang, "\n'
        '        "dan label cluster yang konsisten dengan notebook."\n'
        '    )\n'
        '    st.markdown("#### Keterbatasan prediksi")\n'
        '    st.write(\n'
        '        "Prediksi dibuat enam bulan dari observasi non-imputasi terakhir pada dataset; "\n'
        '        "tanggal target mengikuti tanggal data yang benar-benar tersedia, bukan tanggal sistem. "\n'
        '        "Label Agglomerative yang dipakai sebagai fitur merupakan tipologi statis berbasis "\n'
        '        "data sampai Desember 2024. Model tidak menggantikan evaluasi kebijakan pendidikan."\n'
        '    )\n'
        '    st.caption(f"Versi aplikasi {APP_VERSION}")',
        "dokumentasi AI di halaman Tentang",
    )
    app = replace_once(
        app,
        'st.caption("Sistem analisis, pemetaan ketimpangan, klasterisasi, dan backtesting prediksi rasio murid-guru antar kecamatan Surabaya.")',
        'st.caption("Sistem analisis, pemetaan ketimpangan, klasterisasi, backtesting, dan prediksi rasio murid-guru enam bulan ke depan antar kecamatan Surabaya.")',
        "keterangan utama aplikasi",
    )
    app = replace_once(
        app,
        '        "Dataset aplikasi tidak ditemukan. Pastikan `output/app_data/long_edubalance.csv` "\n'
        '        "tersedia di folder proyek."',
        '        "Dataset aplikasi tidak ditemukan. Pastikan `output/data/data_bersih_long.csv` "\n'
        '        "tersedia di folder proyek."',
        "pesan path dataset yang benar",
    )
    app = replace_once(
        app,
        '    render_prediction(filtered)',
        '    render_prediction(filtered, data)',
        "mengirim data historis lengkap ke inference",
    )

    APP_PATH.write_text(app, encoding="utf-8")

    if REQUIREMENTS_PATH.is_file():
        requirements = REQUIREMENTS_PATH.read_text(encoding="utf-8")
        additions = []
        if "scikit-learn" not in requirements:
            additions.append("scikit-learn==1.9.1")
        if "joblib" not in requirements:
            additions.append("joblib>=1.3,<2.0")
        if additions:
            requirements = requirements.rstrip() + "\n" + "\n".join(additions) + "\n"
            REQUIREMENTS_PATH.write_text(requirements, encoding="utf-8")
    else:
        raise FileNotFoundError("requirements.txt tidak ditemukan di repository root.")

    print("Patch app.py selesai.")
    print("Dependensi scikit-learn dan joblib telah ditambahkan bila belum ada.")
    print("Periksa perubahan dengan git diff sebelum commit/push.")


if __name__ == "__main__":
    main()
