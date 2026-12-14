from pathlib import Path
import argparse
import pandas as pd
import numpy as np

MONTHS = ["Januari","Februari","Maret","April","Mei","Juni",
          "Juli","Agustus","September","Oktober","November","Desember"]

def audit(input_path: Path, report_dir: Path):
    df = pd.read_csv(input_path, sep=";")
    report_dir.mkdir(parents=True, exist_ok=True)

    # Column profile
    profile = []
    for col in df.columns:
        s = df[col]
        profile.append({
            "kolom": col,
            "tipe_data": str(s.dtype),
            "jumlah_nilai_kosong": int(s.isna().sum()),
            "persentase_kosong": round(float(s.isna().mean() * 100), 2),
            "jumlah_nilai_unik": int(s.nunique(dropna=True)),
            "contoh_nilai": " | ".join(map(str, s.dropna().unique()[:3]))
        })
    pd.DataFrame(profile).to_csv(report_dir / "column_profile.csv", index=False)

    # Period coverage
    coverage = (df.groupby(["tahun", "periode"])
                  .agg(jumlah_baris=("kecamatan", "size"),
                       jumlah_kecamatan=("kode_kecamatan_kemendagri", "nunique"))
                  .reset_index())
    coverage["urutan_bulan"] = coverage["periode"].map({m:i+1 for i,m in enumerate(MONTHS)})
    coverage.sort_values(["tahun","urutan_bulan"]).drop(columns="urutan_bulan").to_csv(
        report_dir / "period_coverage.csv", index=False
    )

    count_cols = [c for c in df.columns if c.endswith(("_sekolah","_murid","_guru"))]
    ratio_cols = ["sd_rasio","smp_rasio","mi_rasio","mts_rasio"]
    nonint = {}
    affected_rows = pd.Series(False, index=df.index)
    for col in count_cols:
        values = pd.to_numeric(df[col], errors="coerce")
        mask = values.notna() & ((values - values.round()).abs() > 1e-9)
        nonint[col] = int(mask.sum())
        affected_rows |= mask

    ratio_missing = {c:int(df[c].isna().sum()) for c in ratio_cols}
    ratio_gt100 = {c:int((df[c] > 100).sum()) for c in ratio_cols}
    zero_teacher_positive_students = {}
    for level in ["sd","smp","mi","mts"]:
        zero_teacher_positive_students[level] = int(
            ((df[f"{level}_guru"] == 0) & (df[f"{level}_murid"] > 0)).sum()
        )

    district_variants = (df.groupby("kode_kecamatan_kemendagri")["kecamatan"]
                           .nunique().gt(1).sum())
    observed_periods = set(zip(df["tahun"], df["periode"]))
    missing_periods = []
    for year in range(2022, 2027):
        last_month = 10 if year == 2026 else 12
        for month in MONTHS[:last_month]:
            if (year, month) not in observed_periods:
                missing_periods.append(f"{month} {year}")

    issues = [
        {"temuan":"Delimiter CSV", "jumlah_terdampak":"Seluruh file", "tingkat":"Penting",
         "keterangan":"Gunakan sep=';' saat membaca CSV."},
        {"temuan":"Variasi nama kecamatan", "jumlah_terdampak":int(district_variants), "tingkat":"Rendah",
         "keterangan":"Gunakan kode kecamatan sebagai kunci standardisasi nama."},
        {"temuan":"Periode bulanan tidak tersedia", "jumlah_terdampak":len(missing_periods), "tingkat":"Sedang",
         "keterangan":", ".join(missing_periods) if missing_periods else "Tidak ada."},
        {"temuan":"Nilai kosong kolom rasio", "jumlah_terdampak":sum(ratio_missing.values()),
         "tingkat":"Sedang", "keterangan":str(ratio_missing)},
        {"temuan":"Nilai non-integer pada kolom jumlah", "jumlah_terdampak":int(affected_rows.sum()),
         "tingkat":"Tinggi", "keterangan":str(nonint)},
        {"temuan":"Rasio >100", "jumlah_terdampak":sum(ratio_gt100.values()),
         "tingkat":"Tinggi", "keterangan":str(ratio_gt100)},
        {"temuan":"Duplikat baris identik", "jumlah_terdampak":int(df.duplicated().sum()),
         "tingkat":"Rendah", "keterangan":"Periksa kembali jika skema kunci berubah."},
        {"temuan":"Duplikat kode kecamatan-tahun-bulan",
         "jumlah_terdampak":int(df.duplicated(["kode_kecamatan_kemendagri","tahun","periode"]).sum()),
         "tingkat":"Rendah", "keterangan":"Kombinasi kunci seharusnya unik."},
        {"temuan":"Guru nol, murid positif", "jumlah_terdampak":sum(zero_teacher_positive_students.values()),
         "tingkat":"Tinggi", "keterangan":str(zero_teacher_positive_students)}
    ]
    pd.DataFrame(issues).to_csv(report_dir / "quality_issues.csv", index=False)

    print(f"Dataset: {df.shape[0]} baris x {df.shape[1]} kolom")
    print(f"Kecamatan (berdasarkan kode): {df['kode_kecamatan_kemendagri'].nunique()}")
    print(f"Periode unik: {df[['tahun','periode']].drop_duplicates().shape[0]}")
    print(f"Missing values total: {int(df.isna().sum().sum())}")
    print(f"Duplikat identik: {int(df.duplicated().sum())}")
    print(f"Baris dengan angka jumlah non-integer: {int(affected_rows.sum())}")
    print(f"Rasio >100: {sum(ratio_gt100.values())}")
    print(f"Laporan tersimpan di: {report_dir.resolve()}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Audit awal dataset EduBalance Surabaya")
    parser.add_argument("--input", default="data/raw/new-sekolah-murid-guru-dan-rasio-murid-guru-menurut-jenjang-pendidikan-per-kecamatan.csv")
    parser.add_argument("--output", default="reports")
    args = parser.parse_args()
    audit(Path(args.input), Path(args.output))
