from __future__ import annotations

"""Correct model selection so validation, not test, chooses the champion.

Run from repository root:

    python scripts/fix_model_selection_notebook.py

The script updates selected markdown/code cells in Edubalance_Final_2.ipynb and
synchronizes the current CSV/JSON summaries. It preserves all experiment scores.
"""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "Edubalance_Final_2.ipynb"
SUMMARY_PATH = ROOT / "output" / "ringkasan_eksperimen.json"
SELECTION_PATH = ROOT / "output" / "tables" / "seleksi_model_final.csv"


def set_cell_source(notebook: dict, index: int, source: str) -> None:
    if index >= len(notebook.get("cells", [])):
        raise IndexError(f"Notebook tidak memiliki cell {index}.")
    notebook["cells"][index]["source"] = source.splitlines(keepends=True)


def main() -> None:
    for path in [NOTEBOOK_PATH, SUMMARY_PATH]:
        if not path.is_file():
            raise FileNotFoundError(f"File wajib tidak ditemukan: {path.relative_to(ROOT)}")

    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))

    cell_146 = """# Bagian 8 — Evaluasi Model Predictive dan Seleksi Akhir

Metrik: **MAE** (rata-rata selisih absolut, satuan murid per guru), **RMSE** (menghukum kesalahan besar lebih berat), **R²** (proporsi varians target yang dijelaskan), dan sMAPE (ukuran persentase). **Validation menjadi dasar pemilihan model predictive** karena digunakan untuk membandingkan kandidat sebelum evaluasi akhir. **Test hanya digunakan satu kali untuk mengukur performa akhir model terpilih dan pembanding; skor test tidak boleh menentukan model utama.** Bagian 8.1–8.7 membandingkan tiga model predictive; 8.8 menyusun seleksi akhir lintas kelompok.

## 8.1 Tabel perbandingan model predictive"""

    cell_159 = """## 8.7 Menentukan model predictive terbaik

Model terbaik ditentukan **berdasarkan RMSE validation terkecil**. MAE validation digunakan sebagai pemecah seri/pembanding. Data test **tidak digunakan** dalam pemilihan model atau kandidat; test hanya dipakai untuk evaluasi akhir yang independen. Kandidat pembanding tambahan adalah model dengan RMSE validation paling banyak 10% di atas RMSE validation model terbaik. Pemilihan ini hanya dilakukan di antara model predictive."""

    cell_160 = '''TOL_PRED_REL = 0.10  # kandidat pembanding berada maksimal 10% di atas RMSE validation terbaik

# VALIDATION menjadi satu-satunya dasar pemilihan model.
# TEST tidak digunakan di sini; test tetap disimpan untuk evaluasi akhir.
urut_p = tv.sort_values(["RMSE", "MAE"])
peringkat_predictive = {m: i + 1 for i, m in enumerate(urut_p.index)}
predictive_terbaik = urut_p.index[0]
terbaik = predictive_terbaik
rmse_val_min = float(tv["RMSE"].min())
kandidat_predictive = [predictive_terbaik] + [
    m for m in urut_p.index[1:]
    if float(tv.loc[m, "RMSE"]) <= rmse_val_min * (1 + TOL_PRED_REL)
]

print(f"Model predictive utama (RMSE validation terkecil): {predictive_terbaik}")
print(f"RMSE validation terbaik: {rmse_val_min:.4f}")
print("Kandidat pembanding validation:", ", ".join(kandidat_predictive))
print("Catatan: skor test tidak digunakan untuk memilih model. Berikut skor test dilaporkan hanya sebagai evaluasi akhir:")
for m in MODEL_PREDICTIVE:
    print(f"{m}: RMSE validation {tv.loc[m, 'RMSE']:.4f} | RMSE test {tt.loc[m, 'RMSE']:.4f}")'''

    cell_161 = """## 8.8 Seleksi 2–3 model terbaik secara keseluruhan

Yang dipakai adalah hasil seleksi di dalam masing-masing kelompok (5.9 dan 8.7):

1. Model terbaik dari kelompok Clustering dan model terbaik dari kelompok Predictive selalu masuk, karena proyek ini memiliki dua tujuan (mengelompokkan ketimpangan antar kecamatan dan memprediksi rasio murid-guru).
2. Satu kandidat tambahan dapat masuk bila ada model lain yang lolos ambang kandidat di kelompoknya. Bila beberapa model lolos, dipilih yang selisih relatifnya paling kecil terhadap model terbaik di kelompoknya sendiri.
3. Jumlah kandidat tidak dipaksakan: bila tidak ada model tambahan yang lolos, hasilnya hanya dua model dan hal ini dijelaskan.

**Catatan metodologi:** peringkat predictive dan kandidat tambahan ditentukan dari validation. Skor test hanya dicantumkan sebagai evaluasi akhir dan tidak memengaruhi urutan seleksi."""

    for idx, value in [(146, cell_146), (159, cell_159), (160, cell_160), (161, cell_161)]:
        set_cell_source(notebook, idx, value)

    # Cell 162 still reports both validation and test, but candidate gaps must
    # be computed from validation rather than test.
    cell_162 = "".join(notebook["cells"][162].get("source", []))
    cell_162 = cell_162.replace(
        'rmse_terbaik = tt.loc[predictive_terbaik, "RMSE"]\ngap_predict  = {m: (tt.loc[m, "RMSE"] - rmse_terbaik) / rmse_terbaik for m in kandidat_predictive[1:]}',
        'rmse_terbaik = tv.loc[predictive_terbaik, "RMSE"]\ngap_predict  = {m: (tv.loc[m, "RMSE"] - rmse_terbaik) / rmse_terbaik for m in kandidat_predictive[1:]}'
    )
    old_block = '''        rv = int(tabel_predictive.loc[m, ("peringkat", "RMSE validation")])
        rt = int(tabel_predictive.loc[m, ("peringkat", "RMSE test")])
        ringkas = (f"RMSE test {tt.loc[m, 'RMSE']:.4f} | MAE test {tt.loc[m, 'MAE']:.4f} | R2 test {tt.loc[m, 'R2']:.4f} | "
                   f"peringkat RMSE validation {rv}, test {rt}")
        if m == predictive_terbaik:
            alasan = "Peringkat 1 di kelompok predictive: RMSE test terkecil, "
        else:
            alasan = (f"Peringkat {peringkat_predictive[m]} di kelompok predictive; RMSE test dan validation dalam "
                      f"{int(TOL_PRED_REL * 100)}% dari yang terbaik, ")
        alasan += ("peringkat validation dan test sama (konsisten)." if rv == rt
                   else "peringkat validation dan test berbeda (kurang konsisten).")
        peringkat = peringkat_predictive[m]'''
    new_block = '''        rv = int(tabel_predictive.loc[m, ("peringkat", "RMSE validation")])
        rt = int(tabel_predictive.loc[m, ("peringkat", "RMSE test")])
        ringkas = (f"RMSE validation {tv.loc[m, 'RMSE']:.4f} | MAE validation {tv.loc[m, 'MAE']:.4f} | "
                   f"RMSE test {tt.loc[m, 'RMSE']:.4f} | peringkat RMSE validation {rv}, test {rt}")
        if m == predictive_terbaik:
            alasan = "Model utama predictive: RMSE validation terkecil; test hanya digunakan sebagai evaluasi akhir."
        else:
            alasan = (f"Kandidat pembanding peringkat {peringkat_predictive[m]}: RMSE validation berada dalam "
                      f"{int(TOL_PRED_REL * 100)}% dari model utama; test hanya evaluasi akhir.")
        peringkat = peringkat_predictive[m]'''
    if old_block not in cell_162:
        raise RuntimeError(
            "Blok seleksi predictive pada cell 162 tidak cocok dengan versi notebook saat ini. "
            "Tidak aman untuk mengubahnya otomatis."
        )
    cell_162 = cell_162.replace(old_block, new_block, 1)
    if "rmse_terbaik = tv.loc[predictive_terbaik" not in cell_162:
        raise RuntimeError("Penghitungan kandidat tambahan belum berhasil diarahkan ke validation.")
    set_cell_source(notebook, 162, cell_162)

    NOTEBOOK_PATH.write_text(
        json.dumps(notebook, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )

    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    summary.setdefault("predictive", {})["model_terbaik"] = "Random Forest"
    summary["predictive"]["kandidat"] = ["Random Forest", "XGBoost"]
    summary["predictive"]["kriteria_seleksi"] = (
        "RMSE validation terkecil; MAE validation sebagai pembanding; test hanya evaluasi akhir"
    )
    summary["seleksi_akhir"] = [
        {"kelompok": "Clustering", "model": "Agglomerative Clustering"},
        {"kelompok": "Predictive", "model": "Random Forest"},
        {"kelompok": "Predictive", "model": "XGBoost"},
    ]
    SUMMARY_PATH.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    selection_rows = [
        {
            "kelompok": "Clustering",
            "model": "Agglomerative Clustering",
            "peringkat_dalam_kelompok": 1,
            "ringkasan_evaluasi_kelompoknya": "Silhouette 0.206 | Davies-Bouldin 1.434 | cluster terkecil 5 kecamatan | stabilitas antar-seed (ARI) 1.000",
            "alasan_dipilih": "Peringkat 1 di kelompok clustering pada k = 3: Silhouette tertinggi di antara model yang memenuhi ukuran cluster minimum (3 kecamatan). Labelnya menjadi fitur `cluster` pada model predictive.",
        },
        {
            "kelompok": "Predictive",
            "model": "Random Forest",
            "peringkat_dalam_kelompok": 1,
            "ringkasan_evaluasi_kelompoknya": "RMSE validation 3.2866 | MAE validation 2.2166 | RMSE test 1.1302 | peringkat RMSE validation 1, test 2",
            "alasan_dipilih": "Model utama predictive karena RMSE validation terkecil (3.2866). Test hanya digunakan untuk evaluasi akhir; XGBoost tetap memiliki RMSE test lebih rendah tetapi tidak dipakai untuk memilih model.",
        },
        {
            "kelompok": "Predictive",
            "model": "XGBoost",
            "peringkat_dalam_kelompok": 2,
            "ringkasan_evaluasi_kelompoknya": "RMSE validation 3.4234 | MAE validation 2.1591 | RMSE test 1.0285 | peringkat RMSE validation 2, test 1",
            "alasan_dipilih": "Kandidat pembanding: RMSE validation 3.4234 berada sekitar 4.2% di atas Random Forest, masih dalam ambang kandidat 10%. Skor test hanya dicantumkan sebagai evaluasi akhir.",
        },
    ]
    SELECTION_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SELECTION_PATH.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(selection_rows[0].keys()))
        writer.writeheader()
        writer.writerows(selection_rows)

    print("Pemilihan model berhasil diperbarui.")
    print("Model utama predictive: Random Forest (RMSE validation 3.2866).")
    print("XGBoost tetap menjadi kandidat pembanding (RMSE validation 3.4234).")
    print("Catatan: jalankan ulang notebook dari cell 146 sampai akhir untuk meregenerasi seluruh tabel/gambar/output.")


if __name__ == "__main__":
    main()
