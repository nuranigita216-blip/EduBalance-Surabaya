from __future__ import annotations

"""EduBalance Surabaya — Streamlit application.

The application consumes the cleaned long-format CSV and validated district
GeoJSON included in this project. Clustering and prediction pages read model
outputs produced by the responsible modelling notebooks; they never invent
labels, predictions, or evaluation metrics.
"""

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.predictive_inference import (
    build_latest_feature_rows,
    load_prediction_bundle,
    predict_ratio_from_bundle,
)

# 1. KONFIGURASI APLIKASI DAN LOKASI FILE
APP_TITLE = "EduBalance Surabaya"
APP_VERSION = "2.1.0"
APP_ROOT = Path(__file__).resolve().parent

DATA_PATH = APP_ROOT / "output" / "data" / "data_bersih_long.csv"
MAP_PATH = APP_ROOT / "data" / "geospatial" / "surabaya_kecamatan.geojson"

# Output clustering STUPEN 2 (K-Means dan Agglomerative Clustering).
CLUSTER_FEATURE_PATH = APP_ROOT / "output" / "data" / "hasil_clustering_kecamatan.csv"
CLUSTER_LABEL_PATH = APP_ROOT / "output" / "data" / "hasil_clustering_kmeans_agglomerative.csv"
CLUSTER_METRIC_PATH = APP_ROOT / "output" / "tables" / "tabel_perbandingan_clustering.csv"
CLUSTER_SCORE_PATH = APP_ROOT / "output" / "tables" / "clustering_skor_per_k.csv"
CLUSTER_PROFILE_PATH = APP_ROOT / "output" / "tables" / "profil_cluster.csv"
CLUSTER_SELECTION_PATH = APP_ROOT / "output" / "tables" / "seleksi_model_final.csv"

# Output predictive STUPEN 2 (format prediksi lebar: satu kolom per model).
PREDICTION_PATH = APP_ROOT / "output" / "data" / "hasil_prediksi_test.csv"
PREDICTION_METRIC_PATH = APP_ROOT / "output" / "tables" / "metrik_evaluasi.csv"
PREDICTION_SELECTION_PATH = APP_ROOT / "output" / "tables" / "seleksi_model_final.csv"
FEATURE_IMPORTANCE_PATH = APP_ROOT / "output" / "tables" / "feature_importance.csv"
BEST_PREDICTIVE_MODEL_PATH = APP_ROOT / "output" / "models" / "random_forest.joblib"
PRODUCTION_MODEL_PATH = APP_ROOT / "output" / "models" / "random_forest_production.joblib"
EXPERIMENT_METADATA_PATH = APP_ROOT / "output" / "ringkasan_eksperimen.json"

# Gambar eksperimen dari notebook STUPEN 2.
KMEANS_PCA_IMAGE_PATH = APP_ROOT / "output" / "figures" / "kmeans_visualisasi_cluster.png"
KMEANS_SCORE_IMAGE_PATH = APP_ROOT / "output" / "figures" / "kmeans_elbow_silhouette.png"
AGGLO_DENDROGRAM_PATH = APP_ROOT / "output" / "figures" / "agglomerative_dendrogram.png"
CLUSTER_COMPARISON_IMAGE_PATH = APP_ROOT / "output" / "figures" / "clustering_kmeans_vs_agglomerative.png"
PREDICTION_ACTUAL_IMAGE_PATH = APP_ROOT / "output" / "figures" / "evaluasi_aktual_vs_prediksi.png"
PREDICTION_RESIDUAL_IMAGE_PATH = APP_ROOT / "output" / "figures" / "evaluasi_analisis_residual.png"
PREDICTION_IMPORTANCE_IMAGE_PATH = APP_ROOT / "output" / "figures" / "evaluasi_fitur_penting.png"
PREDICTION_METRIC_IMAGE_PATH = APP_ROOT / "output" / "figures" / "evaluasi_perbandingan_metrik.png"

JENJANG_ORDER = ["sd", "smp", "mi", "mts"]
JENJANG_LABEL = {"sd": "SD", "smp": "SMP", "mi": "MI", "mts": "MTs"}
REQUIRED_COLUMNS = {"kecamatan", "jenjang", "tanggal", "sekolah", "murid", "guru"}
PAGE_OPTIONS = ["Dashboard", "Analisis", "Clustering", "Prediksi", "Tentang"]

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 2. FUNGSI UMUM DAN VALIDASI DATA
def normalize_name(value: Any) -> str:
    """Normalisasi nama kecamatan untuk join nama yang konsisten."""
    if value is None or pd.isna(value):
        return ""
    return re.sub(r"[^A-Z0-9]", "", str(value).strip().upper())


def parse_bool(value: Any) -> bool:
    """Membaca kolom imputed tanpa mengubah string 'False' menjadi True."""
    if value is None or pd.isna(value):
        return False
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        return bool(value != 0)
    return str(value).strip().lower() in {"true", "1", "yes", "y", "ya", "benar"}


def format_id(value: Any, digits: int = 0) -> str:
    """Format angka dengan titik ribuan dan koma desimal."""
    if value is None or pd.isna(value):
        return "—"
    formatted = f"{float(value):,.{digits}f}"
    return formatted.replace(",", "§").replace(".", ",").replace("§", ".")


@st.cache_data(show_spinner=False)
def load_clean_data(path_string: str, modified_time: float) -> pd.DataFrame:
    """Membaca data long hasil cleaning dari CSV."""
    del modified_time  # used as cache key so a changed file is reloaded
    data = pd.read_csv(path_string)
    missing = sorted(REQUIRED_COLUMNS - set(data.columns))
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan: {', '.join(missing)}")

    data = data.copy()
    data["kecamatan"] = data["kecamatan"].astype("string").str.strip()
    data["jenjang"] = data["jenjang"].astype("string").str.strip().str.lower()
    data["tanggal"] = pd.to_datetime(data["tanggal"], errors="coerce")

    for column in ["sekolah", "murid", "guru"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data = data.dropna(subset=["kecamatan", "jenjang", "tanggal", "sekolah", "murid", "guru"])
    data = data[data["jenjang"].isin(JENJANG_ORDER)].copy()
    data = data[(data["sekolah"] >= 0) & (data["murid"] > 0) & (data["guru"] > 0)].copy()
    if data.empty:
        raise ValueError("Data tidak memiliki baris valid setelah pemeriksaan awal.")

    # Rasio selalu dihitung ulang dari murid/guru untuk konsistensi.
    data["rasio"] = data["murid"] / data["guru"]
    if "imputed" in data.columns:
        data["imputed"] = data["imputed"].map(parse_bool).astype(bool)
    else:
        data["imputed"] = False

    if data.duplicated(["kecamatan", "jenjang", "tanggal"]).any():
        duplicate_rows = int(data.duplicated(["kecamatan", "jenjang", "tanggal"], keep=False).sum())
        raise ValueError(
            f"Ditemukan {duplicate_rows} baris dengan kunci kecamatan-jenjang-tanggal ganda. "
            "Periksa kembali file hasil cleaning."
        )

    return data.sort_values(["tanggal", "kecamatan", "jenjang"]).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_geojson(path_string: str, modified_time: float) -> dict[str, Any]:
    """Membaca GeoJSON batas kecamatan."""
    del modified_time
    with open(path_string, "r", encoding="utf-8") as file:
        geojson = json.load(file)
    if geojson.get("type") != "FeatureCollection":
        raise ValueError("GeoJSON bukan FeatureCollection.")
    return geojson


def aggregate_counts(data: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
    """Agregasi jumlah terlebih dahulu, lalu hitung rasio tertimbang."""
    if data.empty:
        return pd.DataFrame(columns=group_columns + ["sekolah", "murid", "guru", "rasio"])

    result = (
        data.groupby(group_columns, as_index=False, dropna=False)
        .agg(
            sekolah=("sekolah", "sum"),
            murid=("murid", "sum"),
            guru=("guru", "sum"),
        )
    )
    result["rasio"] = result["murid"] / result["guru"].where(result["guru"] > 0)
    return result


def build_latest_snapshot(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Membentuk snapshot kecamatan pada periode terbaru dalam filter aktif."""
    if data.empty:
        return pd.DataFrame(), pd.NaT
    latest_date = data["tanggal"].max()
    latest = data[data["tanggal"] == latest_date]
    snapshot = aggregate_counts(latest, ["kecamatan"])
    return snapshot, latest_date


def gini_coefficient(values: pd.Series) -> float:
    """Gini untuk nilai positif; dipakai sebagai indikator ketimpangan relatif."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0 or np.any(x < 0) or np.sum(x) == 0:
        return float("nan")
    x = np.sort(x)
    n = len(x)
    cumulative = np.cumsum(x)
    return float((n + 1 - 2 * np.sum(cumulative) / cumulative[-1]) / n)


def safe_read_optional_csv(path: Path, required: set[str]) -> tuple[pd.DataFrame | None, str | None]:
    """Membaca output model opsional dan memberi pesan validasi jika skema salah."""
    if not path.is_file():
        return None, None
    try:
        frame = pd.read_csv(path)
        missing = sorted(required - set(frame.columns))
        if missing:
            return None, f"File {path.name} belum sesuai skema. Kolom yang kurang: {', '.join(missing)}."
        return frame, None
    except Exception as error:
        return None, f"File {path.name} gagal dibaca: {error}"

# 3. FILTER SIDEBAR
def render_sidebar_filters(data: pd.DataFrame) -> dict[str, Any]:
    """Membuat filter jenjang, rentang tanggal, dan kecamatan."""
    with st.sidebar:
        st.markdown("### Filter data")
        available_levels = [level for level in JENJANG_ORDER if level in set(data["jenjang"])]
        selected_levels = st.multiselect(
            "Jenjang pendidikan",
            options=available_levels,
            default=available_levels,
            format_func=lambda level: JENJANG_LABEL[level],
            help="Pilih satu atau beberapa jenjang. Jika lebih dari satu, rasio gabungan dihitung dari total murid dibagi total guru.",
        )

        minimum_date = data["tanggal"].min().date()
        maximum_date = data["tanggal"].max().date()
        selected_range = st.date_input(
            "Rentang periode",
            value=(minimum_date, maximum_date),
            min_value=minimum_date,
            max_value=maximum_date,
        )
        if isinstance(selected_range, (tuple, list)):
            if len(selected_range) >= 2:
                start_date, end_date = selected_range[0], selected_range[1]
            elif len(selected_range) == 1:
                start_date = end_date = selected_range[0]
            else:
                start_date, end_date = minimum_date, maximum_date
        else:
            start_date = end_date = selected_range
        if start_date > end_date:
            start_date, end_date = end_date, start_date

        district_options = sorted(data["kecamatan"].dropna().unique().tolist())
        selected_districts = st.multiselect(
            "Kecamatan",
            options=district_options,
            default=district_options,
            help="Pilih kecamatan yang ingin ditampilkan pada grafik, tabel, dan peta.",
        )

    return {
        "jenjang": selected_levels,
        "tanggal_mulai": start_date,
        "tanggal_selesai": end_date,
        "kecamatan": selected_districts,
    }


def apply_filters(data: pd.DataFrame, filters: dict[str, Any]) -> pd.DataFrame:
    """Menerapkan seluruh filter sidebar."""
    if not filters["jenjang"] or not filters["kecamatan"]:
        return data.iloc[0:0].copy()
    mask = (
        data["jenjang"].isin(filters["jenjang"])
        & data["kecamatan"].isin(filters["kecamatan"])
        & data["tanggal"].dt.date.between(filters["tanggal_mulai"], filters["tanggal_selesai"])
    )
    return data.loc[mask].copy()

# 4. PETA CHOROPLETH KECAMATAN
def prepare_map_geojson(geojson: dict[str, Any], data_all: pd.DataFrame, map_values: pd.DataFrame) -> tuple[dict[str, Any], int, list[str]]:
    """Join geometri BIG dengan CSV melalui nama WADMKC dan validasi 31/31."""
    features = geojson.get("features", [])
    if len(features) != 31:
        raise ValueError(f"GeoJSON harus berisi 31 fitur; ditemukan {len(features)}.")

    name_lookup = {normalize_name(name): str(name) for name in data_all["kecamatan"].dropna().unique()}
    matched_names: list[str] = []
    unmatched: list[str] = []
    used_names: set[str] = set()

    ratio_lookup = (
        map_values.set_index("kecamatan")["rasio"].to_dict()
        if not map_values.empty else {}
    )

    for feature in features:
        properties = feature.setdefault("properties", {})
        geo_name = properties.get("WADMKC") or properties.get("NAMOBJ")
        city_name = str(properties.get("WADMKK", "")).upper()

        if city_name and "SURABAYA" not in city_name:
            unmatched.append(f"{geo_name} (bukan Kota Surabaya)")
            properties["EB_Kecamatan"] = None
            properties["EB_Rasio"] = None
            continue

        canonical_name = name_lookup.get(normalize_name(geo_name))
        if not canonical_name:
            unmatched.append(str(geo_name or "Nama kecamatan kosong"))
            properties["EB_Kecamatan"] = None
            properties["EB_Rasio"] = None
            continue

        if canonical_name in used_names:
            unmatched.append(f"Duplikasi geometri: {canonical_name}")
            properties["EB_Kecamatan"] = None
            properties["EB_Rasio"] = None
            continue

        used_names.add(canonical_name)
        matched_names.append(canonical_name)
        ratio = ratio_lookup.get(canonical_name, np.nan)
        properties["EB_Kecamatan"] = canonical_name
        properties["EB_Rasio"] = None if pd.isna(ratio) else float(ratio)

        geometry = feature.get("geometry") or {}
        if geometry.get("type") not in {"Polygon", "MultiPolygon"}:
            unmatched.append(f"Geometri tidak didukung: {canonical_name}")

    if len(used_names) != 31 or unmatched:
        raise ValueError(
            f"Validasi join peta belum lolos: {len(used_names)}/31 kecamatan cocok. "
            f"Contoh masalah: {unmatched[:5]}"
        )

    return geojson, len(used_names), unmatched


def render_choropleth(map_path: Path, data_all: pd.DataFrame, map_values: pd.DataFrame, basemap: str = "OpenStreetMap") -> None:
    """Menampilkan peta interaktif. OSM tidak membutuhkan API key; atribusi tetap ditampilkan."""
    if not map_path.is_file():
        st.info(
            "File batas wilayah tidak ditemukan. Gunakan grafik ranking dan heatmap pada halaman Analisis. "
            "Lokasi yang diharapkan: `data/geospatial/surabaya_kecamatan.geojson`."
        )
        return

    try:
        import folium
        from branca.colormap import LinearColormap
        from streamlit_folium import st_folium

        geo = load_geojson(str(map_path), map_path.stat().st_mtime)
        geo, matched_count, _ = prepare_map_geojson(geo, data_all, map_values)

        if map_values.empty or map_values["rasio"].dropna().empty:
            st.info("Belum ada nilai rasio pada filter aktif untuk ditampilkan pada peta.")
            return

        values = map_values["rasio"].dropna()
        minimum, maximum = float(values.min()), float(values.max())
        if np.isclose(minimum, maximum):
            maximum = minimum + 1e-6

        color_scale = LinearColormap(
            colors=["#fff7bc", "#fec44f", "#fe9929", "#d95f0e", "#993404"],
            vmin=minimum,
            vmax=maximum,
        )

        # OSM digunakan sebagai basemap tanpa API key. Atribusi wajib ditampilkan.
        if basemap == "OpenStreetMap":
            fmap = folium.Map(
                location=[-7.25, 112.75],
                zoom_start=10,
                tiles="OpenStreetMap",
                control_scale=True,
            )
        else:
            # Opsi ini menampilkan hanya geometri kecamatan tanpa tile pihak ketiga.
            fmap = folium.Map(
                location=[-7.25, 112.75],
                zoom_start=10,
                tiles=None,
                control_scale=True,
            )

        def style_feature(feature: dict[str, Any]) -> dict[str, Any]:
            ratio = feature.get("properties", {}).get("EB_Rasio")
            if ratio is None:
                return {
                    "fillColor": "#D1D5DB",
                    "color": "#475569",
                    "weight": 1,
                    "fillOpacity": 0.35,
                }
            return {
                "fillColor": color_scale(float(ratio)),
                "color": "#334155",
                "weight": 1,
                "fillOpacity": 0.78,
            }

        folium.GeoJson(
            geo,
            name="Rasio murid-guru",
            style_function=style_feature,
            highlight_function=lambda feature: {
                "weight": 3,
                "color": "#111827",
                "fillOpacity": 0.9,
            },
            tooltip=folium.GeoJsonTooltip(
                fields=["EB_Kecamatan", "EB_Rasio"],
                aliases=["Kecamatan", "Rasio murid-guru"],
                localize=True,
                sticky=False,
            ),
        ).add_to(fmap)

        color_scale.caption = "Rasio murid per guru"
        color_scale.add_to(fmap)
        folium.LayerControl().add_to(fmap)
        folium.FitBounds(
            [[-7.36, 112.58], [-7.22, 112.79]]
        ).add_to(fmap)

        st.caption(
            f"Batas wilayah: BIG GeoServices | Join berdasarkan WADMKC | Validasi {matched_count}/31 kecamatan. "
            "Basemap OpenStreetMap menampilkan atribusi sumber peta."
        )
        st_folium(fmap, use_container_width=True, height=590, returned_objects=[])

    except ImportError:
        st.error(
            "Komponen peta belum terpasang. Pasang dependensi dari requirements.txt "
            "(folium dan streamlit-folium), kemudian jalankan ulang aplikasi."
        )
    except Exception as error:
        st.warning(f"Peta belum dapat ditampilkan: {error}")

# 5. HALAMAN DASHBOARD
def render_dashboard(filtered: pd.DataFrame, all_data: pd.DataFrame, map_path: Path) -> None:
    st.subheader("Ringkasan kondisi pendidikan")
    latest_date = filtered["tanggal"].max()
    latest_rows = filtered[filtered["tanggal"] == latest_date]
    latest_counts = latest_rows[["sekolah", "murid", "guru"]].sum()
    total_ratio = latest_counts["murid"] / latest_counts["guru"] if latest_counts["guru"] > 0 else np.nan

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Jumlah sekolah", format_id(latest_counts["sekolah"]))
    m2.metric("Jumlah murid", format_id(latest_counts["murid"]))
    m3.metric("Jumlah guru", format_id(latest_counts["guru"]))
    m4.metric("Rasio murid-guru", format_id(total_ratio, 2))

    st.caption(
        f"KPI dihitung pada periode terbaru dalam filter ({latest_date:%B %Y}). "
        "Rasio gabungan = total murid ÷ total guru."
    )

    trend = aggregate_counts(filtered, ["tanggal", "jenjang"])
    trend["jenjang_label"] = trend["jenjang"].map(JENJANG_LABEL)
    trend_plot = px.line(
        trend,
        x="tanggal",
        y="rasio",
        color="jenjang_label",
        markers=True,
        labels={"tanggal": "Periode", "rasio": "Murid per guru", "jenjang_label": "Jenjang"},
        title="Tren rasio murid-guru menurut jenjang",
        color_discrete_map={JENJANG_LABEL[k]: v for k, v in zip(JENJANG_ORDER, ["#2563eb", "#16a34a", "#d97706", "#9333ea"])},
    )
    trend_plot.update_layout(margin=dict(l=10, r=10, t=55, b=10), legend_title_text="Jenjang")
    trend_plot.update_yaxes(tickformat=".2f")
    st.plotly_chart(trend_plot, use_container_width=True)

    latest_district = aggregate_counts(latest_rows, ["kecamatan"])
    top_district = latest_district.sort_values("rasio", ascending=False).head(10).sort_values("rasio")
    top_plot = px.bar(
        top_district,
        x="rasio",
        y="kecamatan",
        orientation="h",
        color="rasio",
        color_continuous_scale="YlOrRd",
        labels={"rasio": "Murid per guru", "kecamatan": "Kecamatan"},
        title="10 kecamatan dengan rasio tertinggi pada periode terbaru",
    )
    top_plot.update_layout(coloraxis_showscale=False, margin=dict(l=10, r=10, t=55, b=10))
    st.plotly_chart(top_plot, use_container_width=True)

    st.subheader("Peta ketimpangan rasio murid-guru")
    basemap_choice = st.radio(
        "Tampilan peta",
        ["OpenStreetMap", "Batas wilayah saja"],
        horizontal=True,
        help="OpenStreetMap tidak memerlukan API key dan menampilkan atribusi. 'Batas wilayah saja' tidak memakai tile pihak ketiga.",
    )
    map_values = latest_district.copy()
    render_choropleth(map_path, all_data, map_values, basemap_choice)

    imputed_share = float(filtered["imputed"].mean() * 100)
    st.caption(
        f"Kualitas data: {imputed_share:.1f}% baris pada filter aktif ditandai sebagai hasil imputasi/interpolasi."
    )

# 6. HALAMAN ANALISIS DAN EDA

def render_analysis(filtered: pd.DataFrame, all_data: pd.DataFrame, map_path: Path) -> None:
    st.subheader("Analisis eksploratif dan perbandingan kecamatan")
    indicator = st.selectbox(
        "Indikator utama",
        ["Rasio murid-guru", "Jumlah murid", "Jumlah guru", "Jumlah sekolah"],
    )
    indicator_columns = {
        "Rasio murid-guru": "rasio",
        "Jumlah murid": "murid",
        "Jumlah guru": "guru",
        "Jumlah sekolah": "sekolah",
    }
    value_column = indicator_columns[indicator]

    # Tren indikator per jenjang.
    trend = aggregate_counts(filtered, ["tanggal", "jenjang"])
    trend["jenjang_label"] = trend["jenjang"].map(JENJANG_LABEL)
    if value_column == "rasio":
        trend_value = trend
    else:
        trend_value = trend
    fig_trend = px.line(
        trend_value,
        x="tanggal",
        y=value_column,
        color="jenjang_label",
        markers=True,
        labels={"tanggal": "Periode", value_column: indicator, "jenjang_label": "Jenjang"},
        title=f"Tren {indicator.lower()} menurut jenjang",
    )
    fig_trend.update_layout(margin=dict(l=10, r=10, t=55, b=10))
    st.plotly_chart(fig_trend, use_container_width=True)

    # Ringkasan rata-rata bulanan per kecamatan.
    monthly_district = aggregate_counts(filtered, ["kecamatan", "tanggal"])
    district_summary = (
        monthly_district.groupby("kecamatan", as_index=False)
        .agg(
            sekolah=("sekolah", "mean"),
            murid=("murid", "mean"),
            guru=("guru", "mean"),
            jumlah_bulan=("tanggal", "nunique"),
        )
    )
    district_summary["rasio"] = district_summary["murid"] / district_summary["guru"].where(district_summary["guru"] > 0)

    left, right = st.columns([1.15, 1])
    with left:
        ranking = district_summary.sort_values(value_column, ascending=True)
        fig_rank = px.bar(
            ranking,
            x=value_column,
            y="kecamatan",
            orientation="h",
            color=value_column,
            color_continuous_scale="YlOrRd",
            labels={value_column: indicator, "kecamatan": "Kecamatan"},
            title=f"Perbandingan {indicator.lower()} per kecamatan",
        )
        fig_rank.update_layout(coloraxis_showscale=False, margin=dict(l=10, r=10, t=55, b=10))
        st.plotly_chart(fig_rank, use_container_width=True)

    with right:
        # Boxplot dihitung dari rasio hasil agregasi bulanan per kecamatan-jenjang.
        level_rollup = aggregate_counts(filtered, ["kecamatan", "jenjang"])
        level_rollup["jenjang_label"] = level_rollup["jenjang"].map(JENJANG_LABEL)
        fig_box = px.box(
            level_rollup,
            x="jenjang_label",
            y="rasio",
            color="jenjang_label",
            labels={"jenjang_label": "Jenjang", "rasio": "Murid per guru"},
            title="Distribusi rasio per jenjang",
        )
        fig_box.update_layout(showlegend=False, margin=dict(l=10, r=10, t=55, b=10))
        st.plotly_chart(fig_box, use_container_width=True)

    # Heatmap kecamatan x jenjang.
    heat = level_rollup.pivot(index="kecamatan", columns="jenjang_label", values="rasio")
    level_order = [JENJANG_LABEL[level] for level in JENJANG_ORDER if JENJANG_LABEL[level] in heat.columns]
    heat = heat.reindex(columns=level_order)
    fig_heat = px.imshow(
        heat,
        aspect="auto",
        color_continuous_scale="YlOrRd",
        text_auto=".1f",
        labels={"x": "Jenjang", "y": "Kecamatan", "color": "Murid per guru"},
        title="Heatmap rasio kecamatan x jenjang",
    )
    fig_heat.update_layout(margin=dict(l=10, r=10, t=55, b=10))
    st.plotly_chart(fig_heat, use_container_width=True)

    # Scatter murid-guru pada snapshot terbaru.
    snapshot, latest_date = build_latest_snapshot(filtered)
    if not snapshot.empty:
        fig_scatter = px.scatter(
            snapshot,
            x="murid",
            y="guru",
            text="kecamatan",
            hover_name="kecamatan",
            labels={"murid": "Jumlah murid", "guru": "Jumlah guru"},
            title=f"Hubungan jumlah murid dan guru — {latest_date:%B %Y}",
        )
        fig_scatter.update_traces(textposition="top center")
        st.plotly_chart(fig_scatter, use_container_width=True)

        gini = gini_coefficient(snapshot["rasio"])
        cv = snapshot["rasio"].std() / snapshot["rasio"].mean() if snapshot["rasio"].mean() else np.nan
        m1, m2, m3 = st.columns(3)
        m1.metric("Median rasio kecamatan", format_id(snapshot["rasio"].median(), 2))
        m2.metric("Gini rasio", format_id(gini, 3))
        m3.metric("Koefisien variasi", format_id(cv, 3))

    st.subheader("Tabel per kecamatan")
    table = district_summary.rename(columns={
        "kecamatan": "Kecamatan",
        "sekolah": "Rata-rata sekolah/bulan",
        "murid": "Rata-rata murid/bulan",
        "guru": "Rata-rata guru/bulan",
        "rasio": "Rasio murid-guru",
        "jumlah_bulan": "Jumlah bulan",
    })
    table = table.sort_values("Rasio murid-guru", ascending=False)
    st.dataframe(
        table.style.format({
            "Rata-rata sekolah/bulan": "{:,.1f}",
            "Rata-rata murid/bulan": "{:,.1f}",
            "Rata-rata guru/bulan": "{:,.1f}",
            "Rasio murid-guru": "{:.2f}",
        }),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Peta atau alternatif visualisasi")
    basemap_choice = st.radio(
        "Tampilan peta",
        ["OpenStreetMap", "Batas wilayah saja"],
        horizontal=True,
        key="analysis_basemap_choice",
        help="OpenStreetMap tidak memerlukan API key dan menampilkan atribusi. Pilihan batas wilayah saja tidak memakai tile eksternal.",
    )
    latest_values, _ = build_latest_snapshot(filtered)
    render_choropleth(map_path, all_data, latest_values, basemap_choice)


# 7. HALAMAN CLUSTERING — K-MEANS DAN AGGLOMERATIVE CLUSTERING
# ============================================================================
def render_clustering(filtered: pd.DataFrame) -> None:
    st.subheader("Hasil Klasterisasi Kecamatan")
    st.caption(
        "Label cluster dibentuk dari snapshot indikator sampai Desember 2024 "
        "dengan fitur rasio SD/SMP/MI/MTs, rasio gabungan, murid per sekolah, "
        "dan koefisien variasi rasio. Filter kecamatan membatasi daftar yang ditampilkan; "
        "pilihan jenjang tidak melatih ulang label cluster lintas-jenjang."
    )

    # ------------------------------------------------------------------
    # 7.1 Membaca file hasil pemodelan dan menggabungkan label algoritma
    # ------------------------------------------------------------------
    fitur_cluster, error_fitur = safe_read_optional_csv(
        CLUSTER_FEATURE_PATH,
        {"kode_kecamatan", "kecamatan", "cluster", "rasio_gabungan"},
    )
    label_cluster, error_label = safe_read_optional_csv(
        CLUSTER_LABEL_PATH,
        {"kode_kecamatan", "kecamatan", "cluster", "cluster_agglomerative"},
    )

    if error_fitur:
        st.error(error_fitur)
        return
    if error_label:
        st.error(error_label)
        return
    if fitur_cluster is None or label_cluster is None:
        st.error(
            "Output clustering STUPEN 2 belum lengkap. Pastikan file berikut tersedia: "
            "`output/data/hasil_clustering_kecamatan.csv` dan "
            "`output/data/hasil_clustering_kmeans_agglomerative.csv`."
        )
        return

    fitur_cluster = fitur_cluster.copy()
    label_cluster = label_cluster.copy()
    for frame in (fitur_cluster, label_cluster):
        frame["kode_kecamatan"] = frame["kode_kecamatan"].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
        frame["kecamatan"] = frame["kecamatan"].astype(str).str.strip()

    # Join dengan kode wilayah, bukan berdasarkan urutan baris.
    if fitur_cluster["kode_kecamatan"].duplicated().any() or label_cluster["kode_kecamatan"].duplicated().any():
        st.error("Kode kecamatan pada file clustering tidak unik. Periksa output notebook STUPEN 2.")
        return

    cluster_data = fitur_cluster.merge(
        label_cluster[["kode_kecamatan", "cluster_agglomerative"]],
        on="kode_kecamatan",
        how="left",
        validate="one_to_one",
    )
    if cluster_data["cluster_agglomerative"].isna().any():
        st.error("Sebagian label Agglomerative tidak cocok dengan data fitur berdasarkan kode kecamatan.")
        return

    if len(cluster_data) != 31 or cluster_data["kecamatan"].nunique() != 31:
        st.warning(
            f"Output clustering berisi {cluster_data['kecamatan'].nunique()} kecamatan; "
            "periksa kelengkapan 31 kecamatan sebelum menafsirkan hasil."
        )

    # Pastikan label K-Means pada dua berkas konsisten.
    merged_label_check = cluster_data["cluster"].astype(str) == label_cluster.set_index("kode_kecamatan").loc[
        cluster_data["kode_kecamatan"], "cluster"
    ].astype(str).to_numpy()
    if not bool(np.all(merged_label_check)):
        st.error("Label K-Means pada dua file output tidak konsisten. Jalankan ulang ekspor notebook STUPEN 2.")
        return

    # ------------------------------------------------------------------
    # 7.2 Memilih algoritma clustering
    # ------------------------------------------------------------------
    algorithm = st.radio(
        "Algoritma clustering",
        ["K-Means", "Agglomerative Clustering"],
        horizontal=True,
        help="Kedua algoritma menggunakan snapshot dan tujuh fitur clustering yang sama.",
    )
    cluster_column = "cluster" if algorithm == "K-Means" else "cluster_agglomerative"
    cluster_data[cluster_column] = pd.to_numeric(cluster_data[cluster_column], errors="coerce")
    cluster_data = cluster_data.dropna(subset=[cluster_column]).copy()
    cluster_data["cluster_tampil"] = cluster_data[cluster_column].astype(int).astype(str)

    # Menyelaraskan daftar kecamatan dengan filter sidebar.
    active_districts = set(filtered["kecamatan"].dropna().astype(str))
    cluster_data = cluster_data[cluster_data["kecamatan"].isin(active_districts)].copy()
    if cluster_data.empty:
        st.warning("Tidak ada kecamatan hasil clustering yang cocok dengan filter kecamatan aktif.")
        return

    available_clusters = sorted(cluster_data["cluster_tampil"].unique().tolist(), key=lambda value: int(value))
    selected_clusters = st.multiselect(
        "Filter cluster",
        options=available_clusters,
        default=available_clusters,
        format_func=lambda value: f"Cluster {value}",
    )
    cluster_data = cluster_data[cluster_data["cluster_tampil"].isin(selected_clusters)].copy()
    if cluster_data.empty:
        st.info("Pilih minimal satu cluster untuk menampilkan hasil.")
        return

    # ------------------------------------------------------------------
    # 7.3 KPI dan jumlah anggota setiap cluster
    # ------------------------------------------------------------------
    cluster_counts = (
        cluster_data.groupby("cluster_tampil", as_index=False)
        .agg(jumlah_kecamatan=("kecamatan", "nunique"))
        .sort_values("cluster_tampil", key=lambda values: values.astype(int))
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Algoritma", algorithm)
    c2.metric("Jumlah cluster tampil", format_id(cluster_data["cluster_tampil"].nunique()))
    c3.metric("Kecamatan tampil", format_id(cluster_data["kecamatan"].nunique()))

    count_plot = px.bar(
        cluster_counts,
        x="cluster_tampil",
        y="jumlah_kecamatan",
        color="cluster_tampil",
        text="jumlah_kecamatan",
        labels={"cluster_tampil": "Cluster", "jumlah_kecamatan": "Jumlah kecamatan"},
        title=f"Jumlah Kecamatan pada Setiap Cluster — {algorithm}",
    )
    count_plot.update_traces(textposition="outside")
    count_plot.update_layout(showlegend=False, margin=dict(l=10, r=10, t=55, b=10))
    st.plotly_chart(count_plot, use_container_width=True)

    # ------------------------------------------------------------------
    # 7.4 Visualisasi hasil eksperimen
    # ------------------------------------------------------------------
    st.subheader("Visualisasi Hasil Clustering")
    if algorithm == "K-Means":
        if KMEANS_PCA_IMAGE_PATH.is_file():
            st.image(
                str(KMEANS_PCA_IMAGE_PATH),
                caption=(
                    "Hasil K-Means: proyeksi PCA 2D kecamatan, pusat cluster "
                    "terstandardisasi, dan distribusi rasio gabungan per cluster."
                ),
                use_container_width=True,
            )
        else:
            st.warning("Gambar `kmeans_visualisasi_cluster.png` tidak ditemukan pada output/figures/.")
        if KMEANS_SCORE_IMAGE_PATH.is_file():
            with st.expander("Lihat Elbow Method dan Silhouette Score"):
                st.image(str(KMEANS_SCORE_IMAGE_PATH), use_container_width=True)
    else:
        if AGGLO_DENDROGRAM_PATH.is_file():
            st.image(
                str(AGGLO_DENDROGRAM_PATH),
                caption="Dendrogram Agglomerative Clustering dengan linkage Ward.",
                use_container_width=True,
            )
        if CLUSTER_COMPARISON_IMAGE_PATH.is_file():
            st.image(
                str(CLUSTER_COMPARISON_IMAGE_PATH),
                caption="Perbandingan Silhouette Score dan Davies-Bouldin untuk K-Means dan Agglomerative Clustering.",
                use_container_width=True,
            )

    # ------------------------------------------------------------------
    # 7.5 Profil cluster berdasarkan fitur yang digunakan model
    # ------------------------------------------------------------------
    feature_columns = [
        column for column in [
            "rasio_sd", "rasio_smp", "rasio_mi", "rasio_mts",
            "rasio_gabungan", "murid_per_sekolah", "cv_rasio",
        ] if column in cluster_data.columns
    ]
    if feature_columns:
        profile_table = (
            cluster_data.groupby("cluster_tampil", as_index=False)
            .agg(
                jumlah_kecamatan=("kecamatan", "nunique"),
                **{column: (column, "mean") for column in feature_columns},
            )
            .sort_values("cluster_tampil", key=lambda values: values.astype(int))
        )
        st.subheader("Profil Indikator Setiap Cluster")
        st.caption(
            "Nilai merupakan rata-rata fitur kecamatan pada masing-masing cluster. "
            "Label cluster diurutkan menurut rata-rata rasio gabungan yang lebih rendah ke lebih tinggi "
            "sesuai proses remapping pada notebook."
        )
        st.dataframe(
            profile_table.rename(columns={"cluster_tampil": "Cluster"}).style.format(
                {column: "{:,.3f}" for column in feature_columns}
            ),
            use_container_width=True,
            hide_index=True,
        )

    # ------------------------------------------------------------------
    # 7.6 Perbandingan metrik K-Means dan Agglomerative
    # ------------------------------------------------------------------
    comparison, comparison_error = safe_read_optional_csv(
        CLUSTER_METRIC_PATH,
        {"model", "silhouette", "davies_bouldin", "ukuran_cluster_terkecil"},
    )
    if comparison_error:
        st.warning(comparison_error)
    elif comparison is not None:
        st.subheader("Perbandingan Kinerja Algoritma Clustering")
        st.dataframe(comparison, use_container_width=True, hide_index=True)

        score_per_k, score_error = safe_read_optional_csv(
            CLUSTER_SCORE_PATH,
            {"model", "k", "silhouette", "davies_bouldin"},
        )
        if score_error:
            st.warning(score_error)
        elif score_per_k is not None:
            with st.expander("Detail evaluasi untuk setiap nilai K"):
                st.dataframe(score_per_k, use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # 7.7 Daftar anggota kecamatan
    # ------------------------------------------------------------------
    st.subheader("Daftar Kecamatan Berdasarkan Cluster")
    display_columns = ["kode_kecamatan", "kecamatan", "cluster_tampil"] + feature_columns
    display_data = cluster_data[display_columns].rename(columns={"cluster_tampil": "cluster"})
    st.dataframe(
        display_data.sort_values(["cluster", "kecamatan"]),
        use_container_width=True,
        hide_index=True,
    )

    # ------------------------------------------------------------------
    # 7.8 Ringkasan seleksi model
    # ------------------------------------------------------------------
    selection, selection_error = safe_read_optional_csv(
        CLUSTER_SELECTION_PATH,
        {"kelompok", "model", "peringkat_dalam_kelompok"},
    )
    if selection_error:
        st.warning(selection_error)
    elif selection is not None:
        cluster_selection = selection[selection["kelompok"].astype(str).str.lower() == "clustering"]
        if not cluster_selection.empty:
            st.subheader("Model Clustering dalam Seleksi Akhir")
            st.dataframe(cluster_selection, use_container_width=True, hide_index=True)


# 8. HALAMAN PREDIKSI — LINEAR REGRESSION, RANDOM FOREST, DAN XGBOOST
# ============================================================================
def render_prediction(filtered: pd.DataFrame, all_data: pd.DataFrame) -> None:
    st.subheader("Prediksi Rasio Murid-Guru")
    st.caption(
        "Halaman ini menampilkan hasil backtesting horizon enam bulan pada periode test tahun 2026. "
        "Nilai prediksi dibandingkan dengan aktual yang tersedia; ini bukan proyeksi masa depan "
        "setelah periode data test terakhir."
    )

    # ------------------------------------------------------------------
    # 8.1 Membaca hasil prediksi lebar dari notebook STUPEN 2
    # ------------------------------------------------------------------
    prediction_wide, error = safe_read_optional_csv(
        PREDICTION_PATH,
        {
            "kecamatan", "jenjang", "tanggal_target", "aktual",
            "pred_linear_regression", "pred_random_forest", "pred_xgboost",
        },
    )
    if error:
        st.error(error)
        return
    if prediction_wide is None:
        st.error(
            "File hasil prediksi belum ditemukan. Pastikan "
            "`output/data/hasil_prediksi_test.csv` tersedia."
        )
        return

    prediction_wide = prediction_wide.copy()
    prediction_wide["kecamatan"] = prediction_wide["kecamatan"].astype(str).str.strip()
    prediction_wide["jenjang"] = prediction_wide["jenjang"].astype(str).str.lower().str.strip()
    prediction_wide["tanggal_target"] = pd.to_datetime(prediction_wide["tanggal_target"], errors="coerce")
    prediction_wide["tanggal"] = pd.to_datetime(prediction_wide["tanggal"], errors="coerce")
    for column in [
        "aktual", "pred_linear_regression", "pred_random_forest", "pred_xgboost",
        "residual_linear_regression", "residual_random_forest", "residual_xgboost",
    ]:
        if column in prediction_wide.columns:
            prediction_wide[column] = pd.to_numeric(prediction_wide[column], errors="coerce")

    model_columns = {
        "Linear Regression": "pred_linear_regression",
        "Random Forest": "pred_random_forest",
        "XGBoost": "pred_xgboost",
    }
    residual_columns = {
        "Linear Regression": "residual_linear_regression",
        "Random Forest": "residual_random_forest",
        "XGBoost": "residual_xgboost",
    }

    prediction_parts = []
    base_columns = [
        column for column in [
            "kode_kecamatan", "kecamatan", "jenjang", "cluster", "tanggal", "tanggal_target", "aktual"
        ] if column in prediction_wide.columns
    ]
    for model_name, prediction_column in model_columns.items():
        part = prediction_wide[base_columns].copy()
        part["prediksi"] = prediction_wide[prediction_column]
        part["model"] = model_name
        part["split"] = "test"
        residual_column = residual_columns[model_name]
        if residual_column in prediction_wide.columns:
            part["residual"] = prediction_wide[residual_column]
        prediction_parts.append(part)

    prediction_data = pd.concat(prediction_parts, ignore_index=True)
    prediction_data = prediction_data.dropna(subset=["kecamatan", "jenjang", "tanggal_target", "aktual", "prediksi"])
    if prediction_data.empty:
        st.warning("File prediksi tidak memiliki baris valid setelah pemeriksaan kolom dan tanggal.")
        return

    # Filter global jenjang dan kecamatan tetap berlaku. Rentang periode di sidebar
    # dipakai sebagai konteks target agar backtesting tidak tercampur dengan periode lain.
    active_districts = set(filtered["kecamatan"].dropna().astype(str))
    active_levels = set(filtered["jenjang"].dropna().astype(str).str.lower())
    prediction_data = prediction_data[
        prediction_data["kecamatan"].isin(active_districts)
        & prediction_data["jenjang"].isin(active_levels)
    ].copy()

    if prediction_data.empty:
        st.warning("Tidak ada hasil prediksi yang cocok dengan filter kecamatan dan jenjang aktif.")
        return

    # ------------------------------------------------------------------
    # 8.2 Pilihan kecamatan, jenjang, model, dan periode target
    # ------------------------------------------------------------------
    min_target = prediction_data["tanggal_target"].min().date()
    max_target = prediction_data["tanggal_target"].max().date()
    selected_target_range = st.date_input(
        "Rentang periode target backtesting",
        value=(min_target, max_target),
        min_value=min_target,
        max_value=max_target,
        key="prediction_target_range",
    )
    if isinstance(selected_target_range, (tuple, list)) and len(selected_target_range) >= 2:
        target_start, target_end = selected_target_range[0], selected_target_range[1]
    else:
        target_start = target_end = selected_target_range[0] if isinstance(selected_target_range, (tuple, list)) else selected_target_range
    if target_start > target_end:
        target_start, target_end = target_end, target_start

    available_districts = sorted(prediction_data["kecamatan"].unique().tolist())
    available_levels = [level for level in JENJANG_ORDER if level in set(prediction_data["jenjang"])]

    col1, col2, col3 = st.columns(3)
    with col1:
        district = st.selectbox("Kecamatan", available_districts)
    with col2:
        level = st.selectbox("Jenjang", available_levels, format_func=lambda value: JENJANG_LABEL[value])
    with col3:
        model_options = list(model_columns.keys())
    model = st.selectbox(
            "Model prediksi", model_options,
            index=model_options.index("Random Forest"),
    )

    selected_prediction = prediction_data[
        (prediction_data["kecamatan"] == district)
        & (prediction_data["jenjang"] == level)
        & (prediction_data["model"] == model)
        & prediction_data["tanggal_target"].dt.date.between(target_start, target_end)
    ].copy()

    if selected_prediction.empty:
        st.warning("Tidak ada baris prediksi pada pilihan kecamatan, jenjang, model, dan periode target tersebut.")
        return

    selected_prediction = selected_prediction.sort_values("tanggal_target")

    # ------------------------------------------------------------------
    # 8.3 Grafik aktual vs prediksi dan ringkasan hasil pilihan
    # ------------------------------------------------------------------
    st.subheader(f"Aktual vs Prediksi — {district}, {JENJANG_LABEL[level]}")
    actual_plot = px.line(
        selected_prediction,
        x="tanggal_target",
        y=["aktual", "prediksi"],
        markers=True,
        labels={
            "tanggal_target": "Periode target",
            "value": "Rasio murid per guru",
            "variable": "Seri",
        },
        title=f"Backtesting {model} — horizon enam bulan",
        color_discrete_map={"aktual": "#2563eb", "prediksi": "#ea580c"},
    )
    actual_plot.update_layout(margin=dict(l=10, r=10, t=55, b=10), legend_title_text="Seri")
    st.plotly_chart(actual_plot, use_container_width=True)

    paired = selected_prediction.dropna(subset=["aktual", "prediksi"])
    if not paired.empty:
        absolute_error = (paired["aktual"] - paired["prediksi"]).abs()
        mae = float(absolute_error.mean())
        rmse = float(np.sqrt(((paired["aktual"] - paired["prediksi"]) ** 2).mean()))
        denominator = (paired["aktual"].abs() + paired["prediksi"].abs()) / 2
        smape_values = np.divide(
            absolute_error.to_numpy(dtype=float),
            denominator.to_numpy(dtype=float),
            out=np.zeros(len(paired), dtype=float),
            where=denominator.to_numpy(dtype=float) != 0,
        )
        smape = float(smape_values.mean() * 100)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("MAE pada pilihan", format_id(mae, 3))
        m2.metric("RMSE pada pilihan", format_id(rmse, 3))
        m3.metric("sMAPE pada pilihan", f"{format_id(smape, 2)}%")
        m4.metric("Jumlah titik test", format_id(len(paired)))
        st.caption(
            "Metrik di atas dihitung hanya untuk kecamatan, jenjang, model, dan rentang target yang dipilih. "
            "Untuk evaluasi keseluruhan model gunakan tabel validation/test di bawah."
        )

    st.subheader("Tabel Prediksi")
    display_columns = [
        column for column in [
            "kode_kecamatan", "kecamatan", "jenjang", "tanggal", "tanggal_target",
            "aktual", "prediksi", "residual", "model", "split",
        ] if column in selected_prediction.columns
    ]
    st.dataframe(
        selected_prediction[display_columns].rename(columns={
            "tanggal": "Periode asal",
            "tanggal_target": "Periode target",
            "aktual": "Rasio aktual",
            "prediksi": "Rasio prediksi",
            "residual": "Residual",
        }),
        use_container_width=True,
        hide_index=True,
    )

    # ------------------------------------------------------------------
    # 8.4 Evaluasi validation dan test dari notebook
    # ------------------------------------------------------------------
    evaluation, evaluation_error = safe_read_optional_csv(
        PREDICTION_METRIC_PATH,
        {"model", "split", "MAE", "RMSE", "R2", "sMAPE (%)"},
    )
    if evaluation_error:
        st.warning(evaluation_error)
    elif evaluation is not None:
        st.subheader("Evaluasi Keseluruhan Model")
        evaluation = evaluation.copy()
        evaluation = evaluation[evaluation["model"].astype(str) == model]
        evaluation_display = evaluation.rename(columns={
            "model": "Model",
            "split": "Data evaluasi",
            "MAE": "MAE",
            "RMSE": "RMSE",
            "R2": "R²",
            "sMAPE (%)": "sMAPE (%)",
        })
        st.dataframe(
            evaluation_display.style.format({
                "MAE": "{:.4f}",
                "RMSE": "{:.4f}",
                "R²": "{:.4f}",
                "sMAPE (%)": "{:.2f}",
            }),
            use_container_width=True,
            hide_index=True,
        )

    # ------------------------------------------------------------------
    # 8.5 Seleksi model predictive
    # ------------------------------------------------------------------
    selection, selection_error = safe_read_optional_csv(
        PREDICTION_SELECTION_PATH,
        {"kelompok", "model", "peringkat_dalam_kelompok", "ringkasan_evaluasi_kelompoknya", "alasan_dipilih"},
    )
    if selection_error:
        st.warning(selection_error)
    elif selection is not None:
        predictive_selection = selection[
            selection["kelompok"].astype(str).str.lower() == "predictive"
        ]
        if not predictive_selection.empty:
            st.subheader("Hasil Seleksi Model Predictive")
            st.dataframe(predictive_selection, use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # 8.6 Feature importance
    # ------------------------------------------------------------------
    importance, importance_error = safe_read_optional_csv(
        FEATURE_IMPORTANCE_PATH,
        {"Random Forest", "XGBoost", "Linear Regression"},
    )
    if importance_error:
        st.warning(importance_error)
    elif importance is not None:
        importance = importance.copy()
        feature_column = next(
            (column for column in ["fitur", "Unnamed: 0", "feature"] if column in importance.columns),
            None,
        )
        if feature_column:
            importance = importance.rename(columns={feature_column: "fitur"})
            if model in importance.columns:
                importance[model] = pd.to_numeric(importance[model], errors="coerce")
                top_features = importance.nlargest(15, model).sort_values(model)
                feature_plot = px.bar(
                    top_features,
                    x=model,
                    y="fitur",
                    orientation="h",
                    title=f"15 Fitur Terpenting — {model}",
                    labels={model: "Importance (dinormalisasi)", "fitur": "Fitur"},
                )
                st.plotly_chart(feature_plot, use_container_width=True)

    # ------------------------------------------------------------------
    # 8.7 Visualisasi evaluasi statis dari eksperimen
    # ------------------------------------------------------------------
    with st.expander("Lihat visualisasi evaluasi model dari notebook"):
        image_paths = [
            (PREDICTION_METRIC_IMAGE_PATH, "Perbandingan metrik validation dan test"),
            (PREDICTION_ACTUAL_IMAGE_PATH, "Aktual vs prediksi pada data test"),
            (PREDICTION_RESIDUAL_IMAGE_PATH, "Analisis residual model"),
            (PREDICTION_IMPORTANCE_IMAGE_PATH, "Feature importance seluruh model"),
        ]
        available_images = [(path, caption) for path, caption in image_paths if path.is_file()]
        if available_images:
            for image_path, caption in available_images:
                st.image(str(image_path), caption=caption, use_container_width=True)
        else:
            st.info("Gambar evaluasi belum ditemukan pada output/figures/.")

    render_live_forecast(all_data, filtered)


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


# 9. HALAMAN TENTANG
def render_about(data: pd.DataFrame | None) -> None:
    st.subheader("Tentang EduBalance Surabaya")
    st.markdown(
        "EduBalance Surabaya merupakan aplikasi untuk menganalisis, memetakan, "
        "dan menyajikan hasil pemodelan rasio murid-guru antar kecamatan di Kota Surabaya."
    )
    st.markdown("#### Ruang lingkup")
    st.write("Unit analisis adalah kecamatan dan jenjang pendidikan SD, SMP, MI, dan MTs. Data bukan data individual sekolah.")

    st.markdown("#### Definisi indikator")
    st.write("Rasio murid-guru = jumlah murid dibagi jumlah guru. Rasio gabungan dihitung dari total murid dibagi total guru, bukan rata-rata rasio empat jenjang.")

    st.markdown("#### Metode proyek")
    st.write("EDA untuk memahami pola data; K-Means dan Agglomerative Clustering untuk mengelompokkan kecamatan; Linear Regression, Random Forest, dan XGBoost untuk menguji prediksi rasio enam bulan ke depan. Halaman prediksi menampilkan hasil backtesting pada periode test yang memiliki nilai aktual.")

    st.markdown("#### Sumber data dan peta")
    st.markdown("- Data pendidikan: Satu Data Surabaya / Dinas Pendidikan Kota Surabaya.")
    st.markdown("- Batas kecamatan: BIG GeoServices, layer batas administrasi kecamatan.")
    st.markdown("- Basemap pilihan: OpenStreetMap dengan atribusi sesuai ketentuan pemakaian.")

    st.markdown("#### Keterbatasan")
    st.write("Nilai yang ditandai `imputed` merupakan hasil imputasi/interpolasi dan harus dibedakan dari nilai observasi. Rasio tinggi tidak otomatis berarti kualitas pendidikan rendah. Hasil clustering dan prediksi bersifat analitis, bukan keputusan kebijakan otomatis.")

    if data is not None:
        st.markdown("#### Ringkasan file data yang dimuat")
        c1, c2, c3 = st.columns(3)
        c1.metric("Baris data", format_id(len(data)))
        c2.metric("Kecamatan", format_id(data["kecamatan"].nunique()))
        c3.metric("Baris imputasi", format_id(int(data["imputed"].sum())))
        st.caption(f"Rentang data: {data['tanggal'].min():%B %Y} – {data['tanggal'].max():%B %Y}.")

    st.markdown("#### Artificial Intelligence dan model predictive utama")
    st.write(
        "EduBalance menerapkan Machine Learning melalui predictive modeling. "
        "Tiga model regresi dibandingkan: Linear Regression, Random Forest, dan XGBoost. "
        "Model utama aplikasi adalah Random Forest karena memperoleh RMSE validation terkecil. "
        "K-Means dan Agglomerative Clustering digunakan sebagai pendekatan unsupervised "
        "untuk membentuk tipologi kecamatan; label Agglomerative menjadi fitur model regresi."
    )
    model_metrics = pd.DataFrame([
        {"Model": "Linear Regression", "RMSE validation": 3.7656, "RMSE test": 1.4476, "MAE test": 0.9691, "R² test": 0.8855},
        {"Model": "Random Forest (model utama)", "RMSE validation": 3.2866, "RMSE test": 1.1302, "MAE test": 0.6960, "R² test": 0.9302},
        {"Model": "XGBoost", "RMSE validation": 3.4234, "RMSE test": 1.0285, "MAE test": 0.6717, "R² test": 0.9422},
    ])
    st.dataframe(model_metrics, use_container_width=True, hide_index=True)
    st.caption(
        "Random Forest dipilih berdasarkan validation, bukan test. XGBoost memperoleh "
        "skor test lebih baik, tetapi hasil test tidak digunakan untuk menentukan model utama "
        "agar data test tetap menjadi evaluasi akhir yang independen."
    )
    st.markdown("#### Cara kerja prediksi baru")
    st.write(
        "Halaman Prediksi menyediakan dua keluaran yang berbeda: backtesting historis "
        "dan inference enam bulan ke depan dari observasi terakhir yang tersedia. "
        "Inference memuat artefak `.joblib`, menggunakan fitur lag/rolling, dummy jenjang, "
        "dan label cluster yang konsisten dengan notebook."
    )
    st.markdown("#### Keterbatasan prediksi")
    st.write(
        "Prediksi dibuat enam bulan dari observasi non-imputasi terakhir pada dataset; "
        "tanggal target mengikuti tanggal data yang benar-benar tersedia, bukan tanggal sistem. "
        "Label Agglomerative yang dipakai sebagai fitur merupakan tipologi statis berbasis "
        "data sampai Desember 2024. Model tidak menggantikan evaluasi kebijakan pendidikan."
    )
    st.caption(f"Versi aplikasi {APP_VERSION}")

# 10. ALUR UTAMA DAN NAVIGASI
st.title("📊 EduBalance Surabaya")
st.caption("Sistem analisis, pemetaan ketimpangan, klasterisasi, backtesting, dan prediksi rasio murid-guru enam bulan ke depan antar kecamatan Surabaya.")

with st.sidebar:
    st.markdown("## Navigasi")
    selected_page = st.radio("Pilih halaman", PAGE_OPTIONS, label_visibility="collapsed")
    st.divider()

# Halaman Tentang tidak membutuhkan filter analitik.
if selected_page == "Tentang":
    if DATA_PATH.is_file():
        try:
            about_data = load_clean_data(str(DATA_PATH), DATA_PATH.stat().st_mtime)
        except Exception:
            about_data = None
    else:
        about_data = None
    render_about(about_data)
    st.stop()

# Memuat dataset utama.
if not DATA_PATH.is_file():
    st.error(
        "Dataset aplikasi tidak ditemukan. Pastikan `output/data/data_bersih_long.csv` "
        "tersedia di folder proyek."
    )
    st.stop()

try:
    data = load_clean_data(str(DATA_PATH), DATA_PATH.stat().st_mtime)
except Exception as error:
    st.error(f"Data gagal dimuat: {error}")
    st.stop()

filters = render_sidebar_filters(data)
if not filters["jenjang"]:
    st.info("Pilih minimal satu jenjang pendidikan pada panel filter.")
    st.stop()
if not filters["kecamatan"]:
    st.info("Pilih minimal satu kecamatan pada panel filter.")
    st.stop()

filtered = apply_filters(data, filters)
if filtered.empty:
    st.warning("Tidak ada data untuk kombinasi filter yang dipilih. Ubah jenjang, periode, atau kecamatan.")
    st.stop()

period_text = f"{pd.Timestamp(filters['tanggal_mulai']):%b %Y} – {pd.Timestamp(filters['tanggal_selesai']):%b %Y}"
levels_text = ", ".join(JENJANG_LABEL[level] for level in filters["jenjang"])
st.caption(f"Filter aktif: {levels_text} | {period_text} | {len(filters['kecamatan'])} kecamatan")

if selected_page == "Dashboard":
    render_dashboard(filtered, data, MAP_PATH)
elif selected_page == "Analisis":
    render_analysis(filtered, data, MAP_PATH)
elif selected_page == "Clustering":
    render_clustering(filtered)
elif selected_page == "Prediksi":
    render_prediction(filtered, data)
