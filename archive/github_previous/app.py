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

# 1. KONFIGURASI APLIKASI DAN LOKASI FILE
APP_TITLE = "EduBalance Surabaya"
APP_VERSION = "1.0.0"
APP_ROOT = Path(__file__).resolve().parent

DATA_PATH = APP_ROOT / "output" / "app_data" / "long_edubalance.csv"
MAP_PATH = APP_ROOT / "data" / "geospatial" / "surabaya_kecamatan.geojson"
CLUSTER_PATH = APP_ROOT / "output" / "clustering" / "hasil_clustering.csv"
CLUSTER_METRIC_PATH = APP_ROOT / "output" / "clustering" / "evaluasi_clustering.csv"
PREDICTION_PATH = APP_ROOT / "output" / "predictions" / "hasil_prediksi.csv"
PREDICTION_METRIC_PATH = APP_ROOT / "output" / "predictions" / "evaluasi_model.csv"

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


# 7. HALAMAN CLUSTERING — HASIL K-MEANS DAN VISUALISASI PCA
def render_clustering(filtered: pd.DataFrame) -> None:
    st.subheader("Hasil Klasterisasi Kecamatan")

    # 7.1 Lokasi file hasil clustering dan gambar PCA
    PCA_IMAGE_PATH = (
        APP_ROOT
        / "output"
        / "figures"
        / "pca_cluster_kecamatan.png"
    )

    # Membaca hasil clustering
    cluster_data, error = safe_read_optional_csv(
        CLUSTER_PATH,
        {"kecamatan", "cluster"}
    )

    if error:
        st.error(error)
        return

    if cluster_data is None:
        st.info(
            "Output K-Means belum tersedia di "
            "`output/clustering/hasil_clustering.csv`. "
            "Tambahkan hasil clustering terlebih dahulu."
        )

        st.markdown("**Format file yang diharapkan:**")

        st.code(
            "kecamatan,cluster\n"
            "Asemrowo,1\n"
            "Benowo,2\n"
            "Bubutan,0\n\n"
            "Kolom opsional: jenjang, tanggal_snapshot, PC1, PC2",
            language="text",
        )

        st.caption(
            "Halaman Clustering akan menampilkan hasil aktual "
            "setelah file hasil K-Means tersedia."
        )
        return

    # 7.2 Persiapan dan pembersihan hasil clustering
    cluster_data = cluster_data.copy()

    cluster_data["kecamatan"] = (
        cluster_data["kecamatan"]
        .astype(str)
        .str.strip()
    )

    cluster_data["cluster"] = (
        cluster_data["cluster"]
        .astype(str)
        .str.strip()
    )

    # Filter jenjang apabila output clustering memiliki kolom jenjang.
    if "jenjang" in cluster_data.columns:

        cluster_data["jenjang"] = (
            cluster_data["jenjang"]
            .astype(str)
            .str.lower()
            .str.strip()
        )

        levels = filtered["jenjang"].unique().tolist()

        cluster_data = cluster_data[
            cluster_data["jenjang"].isin(levels)
        ]

    # Filter snapshot apabila tersedia.
    if "tanggal_snapshot" in cluster_data.columns:

        cluster_data["tanggal_snapshot"] = pd.to_datetime(
            cluster_data["tanggal_snapshot"],
            errors="coerce"
        )

        available_snapshots = sorted(
            cluster_data["tanggal_snapshot"]
            .dropna()
            .unique()
        )

        if available_snapshots:

            chosen_snapshot = st.selectbox(
                "Snapshot hasil clustering",
                available_snapshots,
                format_func=lambda value: pd.Timestamp(value).strftime("%B %Y"),
            )

            cluster_data = cluster_data[
                cluster_data["tanggal_snapshot"] == chosen_snapshot
            ]

    cluster_data = cluster_data.drop_duplicates("kecamatan")

    if cluster_data.empty:
        st.warning(
            "Tidak ada hasil cluster untuk kombinasi filter yang dipilih."
        )
        return

    # Menyesuaikan dengan filter kecamatan pada sidebar.
    cluster_data = cluster_data[
        cluster_data["kecamatan"].isin(
            filtered["kecamatan"].unique()
        )
    ]

    if cluster_data.empty:
        st.warning(
            "Tidak ada kecamatan hasil cluster yang cocok "
            "dengan filter kecamatan aktif."
        )
        return

    # 7.3 Filter cluster
    available_clusters = sorted(
        cluster_data["cluster"]
        .dropna()
        .unique()
        .tolist()
    )

    chosen_clusters = st.multiselect(
        "Filter cluster",
        options=available_clusters,
        default=available_clusters,
    )

    cluster_data = cluster_data[
        cluster_data["cluster"].isin(chosen_clusters)
    ]

    if cluster_data.empty:
        st.info("Pilih minimal satu cluster untuk ditampilkan.")
        return

    # 7.4 Ringkasan jumlah cluster
    cluster_counts = (
        cluster_data
        .groupby("cluster", as_index=False)
        .agg(
            jumlah_kecamatan=("kecamatan", "nunique")
        )
    )

    c1, c2 = st.columns(2)

    c1.metric(
        "Jumlah cluster",
        format_id(cluster_data["cluster"].nunique())
    )

    c2.metric(
        "Kecamatan dengan label",
        format_id(cluster_data["kecamatan"].nunique())
    )

    # Grafik jumlah kecamatan per cluster.
    count_plot = px.bar(
        cluster_counts,
        x="cluster",
        y="jumlah_kecamatan",
        color="cluster",
        text="jumlah_kecamatan",
        labels={
            "cluster": "Cluster",
            "jumlah_kecamatan": "Jumlah kecamatan",
        },
        title="Jumlah Kecamatan pada Setiap Cluster",
    )

    count_plot.update_traces(
        textposition="outside"
    )

    count_plot.update_layout(
        showlegend=False,
        margin=dict(l=10, r=10, t=55, b=10),
    )

    st.plotly_chart(
        count_plot,
        use_container_width=True
    )

    # 7.5 Menampilkan gambar hasil PCA dan profil cluster
    st.subheader("Visualisasi PCA dan Profil Cluster")

    if PCA_IMAGE_PATH.is_file():

        st.image(
            str(PCA_IMAGE_PATH),
            caption=(
                "Hasil clustering K-Means: posisi kecamatan "
                "pada PCA 2D, pusat cluster terstandardisasi, "
                "dan distribusi rasio gabungan per cluster."
            ),
            use_container_width=True,
        )

        st.caption(
            "Visualisasi ini merupakan gambar statis dari "
            "hasil eksperimen clustering untuk seluruh snapshot. "
            "Gambar tidak berubah mengikuti filter kecamatan "
            "dan cluster pada aplikasi."
        )

    else:

        st.warning(
            "Gambar PCA belum ditemukan. Pastikan file "
            "`pca_cluster_kecamatan.png` sudah diunggah ke "
            "`output/figures/` pada GitHub."
        )

    # 7.6 Scatter PCA interaktif jika PC1 dan PC2 tersedia
    pc1 = next(
        (
            col for col in [
                "PC1",
                "pc1",
                "PCA1",
                "pca_1"
            ]
            if col in cluster_data.columns
        ),
        None
    )

    pc2 = next(
        (
            col for col in [
                "PC2",
                "pc2",
                "PCA2",
                "pca_2"
            ]
            if col in cluster_data.columns
        ),
        None
    )

    if pc1 is not None and pc2 is not None:

        scatter = px.scatter(
            cluster_data,
            x=pc1,
            y=pc2,
            color="cluster",
            hover_name="kecamatan",
            title="Sebaran Kecamatan pada Proyeksi PCA",
            labels={
                pc1: "Komponen Utama 1 (PC1)",
                pc2: "Komponen Utama 2 (PC2)",
            },
        )

        scatter.update_traces(
            marker=dict(size=11, opacity=0.85)
        )

        scatter.update_layout(
            margin=dict(l=10, r=10, t=55, b=10),
        )

        st.plotly_chart(
            scatter,
            use_container_width=True
        )

    else:

        st.info(
            "Kolom PC1 dan PC2 belum tersedia pada CSV hasil "
            "clustering. Scatter PCA interaktif dilewati. "
            "Visualisasi PCA statis dari file PNG tetap "
            "ditampilkan di atas."
        )

    # 7.7 Profil indikator setiap cluster
    snapshot, latest_date = build_latest_snapshot(filtered)

    profile = snapshot.merge(
        cluster_data[["kecamatan", "cluster"]],
        on="kecamatan",
        how="inner"
    )

    if not profile.empty:

        profile_table = (
            profile
            .groupby("cluster", as_index=False)
            .agg(
                rata_rasio=("rasio", "mean"),
                rata_murid=("murid", "mean"),
                rata_guru=("guru", "mean"),
                rata_sekolah=("sekolah", "mean"),
                jumlah_kecamatan=("kecamatan", "nunique"),
            )
        )

        st.subheader("Profil Indikator Setiap Cluster")

        st.caption(
            f"Profil dihitung berdasarkan snapshot data "
            f"terbaru pada filter aktif: {latest_date:%B %Y}. "
            "Nilai merupakan rata-rata indikator kecamatan "
            "dalam setiap cluster."
        )

        profile_display = profile_table.rename(
            columns={
                "cluster": "Cluster",
                "rata_rasio": "Rata-rata rasio murid-guru",
                "rata_murid": "Rata-rata murid",
                "rata_guru": "Rata-rata guru",
                "rata_sekolah": "Rata-rata sekolah",
                "jumlah_kecamatan": "Jumlah kecamatan",
            }
        )

        st.dataframe(
            profile_display.style.format({
                "Rata-rata rasio murid-guru": "{:.2f}",
                "Rata-rata murid": "{:,.1f}",
                "Rata-rata guru": "{:,.1f}",
                "Rata-rata sekolah": "{:,.1f}",
            }),
            use_container_width=True,
            hide_index=True,
        )

    else:

        st.warning(
            "Profil indikator tidak dapat dihitung karena "
            "data snapshot tidak cocok dengan anggota cluster."
        )

    # 7.8 Tabel anggota cluster
    st.subheader("Daftar Kecamatan Berdasarkan Cluster")

    st.dataframe(
        cluster_data.sort_values(
            ["cluster", "kecamatan"]
        ),
        use_container_width=True,
        hide_index=True,
    )

    # 7.9 Evaluasi clustering
    cluster_metrics, metric_error = safe_read_optional_csv(
        CLUSTER_METRIC_PATH,
        {"metrik", "nilai"}
    )

    if metric_error:

        st.warning(metric_error)

    elif cluster_metrics is not None:

        st.subheader("Evaluasi Model K-Means")

        st.dataframe(
            cluster_metrics,
            use_container_width=True,
            hide_index=True,
        )

    else:

        st.info(
            "File evaluasi clustering belum tersedia. "
            "Letakkan evaluasi_clustering.csv pada "
            "`output/clustering/` jika ingin menampilkannya."
        )

# 8. HALAMAN PREDIKSI — MEMBACA OUTPUT MODEL ARYA
def render_prediction(filtered: pd.DataFrame) -> None:
    st.subheader("Prediksi rasio murid-guru")
    prediction_data, error = safe_read_optional_csv(
        PREDICTION_PATH,
        {"kecamatan", "jenjang", "tanggal_target"},
    )
    if error:
        st.error(error)
        return
    if prediction_data is None:
        st.info(
            "Output prediksi belum tersedia di `output/predictions/hasil_prediksi.csv`. "
            "Halaman ini siap menerima hasil model yang sudah dievaluasi."
        )
        st.code(
            "kecamatan,jenjang,tanggal_target,aktual,prediksi,model,split\n"
            "...,...,...,...,...,...,...",
            language="text",
        )
        st.caption("Angka prediksi dan metrik tidak dibuat sebelum output model final tersedia.")
        return

    prediction_data = prediction_data.copy()
    prediction_data["tanggal_target"] = pd.to_datetime(prediction_data["tanggal_target"], errors="coerce")
    prediction_data["jenjang"] = prediction_data["jenjang"].astype(str).str.lower().str.strip()
    prediction_data["kecamatan"] = prediction_data["kecamatan"].astype(str).str.strip()

    actual_col = next((col for col in ["aktual", "actual", "target"] if col in prediction_data.columns), None)
    predicted_col = next((col for col in ["prediksi", "predicted", "prediction"] if col in prediction_data.columns), None)
    if predicted_col is None:
        st.error("Kolom prediksi tidak ditemukan. Gunakan nama `prediksi` atau `predicted`.")
        return

    available_districts = sorted(set(prediction_data["kecamatan"]) & set(filtered["kecamatan"]))
    if not available_districts:
        st.warning("Tidak ada kecamatan pada file prediksi yang sesuai dengan filter aplikasi.")
        return

    p1, p2, p3 = st.columns(3)
    with p1:
        district = st.selectbox("Kecamatan prediksi", available_districts)
    with p2:
        available_levels = [level for level in JENJANG_ORDER if level in set(prediction_data["jenjang"]) and level in set(filtered["jenjang"])]
        level = st.selectbox("Jenjang prediksi", available_levels, format_func=lambda value: JENJANG_LABEL[value]) if available_levels else None
    with p3:
        model_options = sorted(prediction_data["model"].dropna().astype(str).unique()) if "model" in prediction_data.columns else ["Semua model"]
        model = st.selectbox("Model", model_options)

    if level is None:
        st.warning("Tidak ada jenjang pada file prediksi yang sesuai dengan filter.")
        return

    selected_prediction = prediction_data[
        (prediction_data["kecamatan"] == district)
        & (prediction_data["jenjang"] == level)
    ].copy()
    if "model" in selected_prediction.columns and model != "Semua model":
        selected_prediction = selected_prediction[selected_prediction["model"].astype(str) == model]
    selected_prediction = selected_prediction.dropna(subset=["tanggal_target", predicted_col])
    if selected_prediction.empty:
        st.warning("Tidak ada prediksi untuk pilihan tersebut.")
        return

    if actual_col:
        selected_prediction[actual_col] = pd.to_numeric(selected_prediction[actual_col], errors="coerce")
    selected_prediction[predicted_col] = pd.to_numeric(selected_prediction[predicted_col], errors="coerce")

    if actual_col and selected_prediction[actual_col].notna().any():
        fig = px.line(
            selected_prediction,
            x="tanggal_target",
            y=[actual_col, predicted_col],
            markers=True,
            labels={"tanggal_target": "Periode target", "value": "Rasio murid-guru", "variable": "Seri"},
            title=f"Aktual vs prediksi — {district}, {JENJANG_LABEL[level]}",
        )
        st.plotly_chart(fig, use_container_width=True)

        paired = selected_prediction.dropna(subset=[actual_col, predicted_col])
        if not paired.empty:
            absolute_error = (paired[actual_col] - paired[predicted_col]).abs()
            mae = float(absolute_error.mean())
            rmse = float(np.sqrt(((paired[actual_col] - paired[predicted_col]) ** 2).mean()))
            denominator = (paired[actual_col].abs() + paired[predicted_col].abs()) / 2
            smape_values = np.divide(
                absolute_error.to_numpy(dtype=float),
                denominator.to_numpy(dtype=float),
                out=np.zeros(len(paired), dtype=float),
                where=denominator.to_numpy(dtype=float) != 0,
            )
            smape = float(smape_values.mean() * 100)
            metric_cols = st.columns(3)
            metric_cols[0].metric("MAE pada baris yang ditampilkan", format_id(mae, 3))
            metric_cols[1].metric("RMSE pada baris yang ditampilkan", format_id(rmse, 3))
            metric_cols[2].metric("sMAPE pada baris yang ditampilkan", f"{format_id(smape, 2)}%")
            st.caption("Metrik ini dihitung dari baris aktual-prediksi pada filter yang ditampilkan; bukan pengganti tabel evaluasi test final.")
    else:
        st.info("Kolom aktual tidak tersedia; hanya nilai prediksi yang ditampilkan.")
        st.line_chart(selected_prediction.set_index("tanggal_target")[[predicted_col]])

    st.subheader("Tabel prediksi")
    st.dataframe(selected_prediction.sort_values("tanggal_target"), use_container_width=True, hide_index=True)

    evaluation, evaluation_error = safe_read_optional_csv(
        PREDICTION_METRIC_PATH,
        {"model", "MAE", "RMSE"},
    )
    if evaluation_error:
        st.warning(evaluation_error)
    elif evaluation is not None:
        st.subheader("Evaluasi model")
        st.dataframe(evaluation, use_container_width=True, hide_index=True)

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
    st.write("EDA untuk memahami pola data; K-Means untuk mengelompokkan kecamatan; Random Forest dan XGBoost untuk menguji prediksi rasio pada periode berikutnya. Aplikasi hanya menampilkan hasil model setelah file hasil eksperimen tersedia.")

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

    st.caption(f"Versi aplikasi {APP_VERSION}")

# 10. ALUR UTAMA DAN NAVIGASI
st.title("📊 EduBalance Surabaya")
st.caption("Sistem analisis, pemetaan ketimpangan, dan prediksi rasio murid-guru antar kecamatan.")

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
        "Dataset aplikasi tidak ditemukan. Pastikan `output/app_data/long_edubalance.csv` "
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
    render_prediction(filtered)
