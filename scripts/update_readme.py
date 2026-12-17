from __future__ import annotations

"""Append the verified AI/inference documentation to the root README."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README_PATH = ROOT / "README.md"

SECTION = r'''## Penerapan Artificial Intelligence (Machine Learning)

EduBalance Surabaya menerapkan **Machine Learning** dengan dua pendekatan:

- **Supervised learning / predictive modeling:** Linear Regression, Random Forest, dan XGBoost untuk memprediksi rasio murid-guru enam bulan ke depan.
- **Unsupervised learning / clustering:** K-Means dan Agglomerative Clustering untuk membentuk tipologi kecamatan. Label Agglomerative Clustering yang terpilih menjadi salah satu fitur predictive model.

### Pemilihan model predictive

Model utama dipilih berdasarkan **RMSE validation terkecil**, bukan RMSE test. Berdasarkan hasil eksperimen yang tersedia:

| Model | RMSE validation | MAE test | RMSE test | R² test |
|---|---:|---:|---:|---:|
| Linear Regression | 3,7656 | 0,9691 | 1,4476 | 0,8855 |
| **Random Forest (model utama)** | **3,2866** | **0,6960** | 1,1302 | 0,9302 |
| XGBoost | 3,4234 | 0,6717 | **1,0285** | **0,9422** |

Random Forest dipilih karena memiliki RMSE validation paling kecil (3,2866). XGBoost tetap dicantumkan sebagai pembanding. Walaupun XGBoost memperoleh skor test lebih baik, data test tidak digunakan untuk mengubah pilihan model karena test berfungsi sebagai evaluasi akhir yang independen.

### Dua jenis keluaran prediksi

1. **Backtesting historis:** menampilkan perbandingan aktual dan prediksi pada periode test yang memiliki label aktual. Hasil yang tersimpan di `output/data/hasil_prediksi_test.csv` merupakan hasil eksperimen historis, bukan ramalan masa depan.
2. **Inference enam bulan ke depan:** halaman Prediksi memuat model `.joblib`, membentuk fitur dari observasi non-imputasi terakhir, lalu menghasilkan estimasi rasio pada bulan target enam bulan setelah periode asal. Tanggal target dihitung dari tanggal observasi yang tersedia di data.

Feature engineering inference mengikuti notebook: nilai saat ini, lag rasio 1–3 bulan, perubahan rasio/murid/guru, rolling mean dan standar deviasi 3/6 bulan (hanya data masa lalu), fitur rasio per sekolah, bulan target dalam bentuk sinus/kosinus, dummy jenjang, dan dummy cluster. Model memprediksi **delta rasio**; nilai delta ditambahkan kembali ke rasio periode asal untuk menghasilkan estimasi rasio target.

### Membangun model produksi

Setelah notebook diperbaiki agar seleksi menggunakan validation, jalankan dari direktori root repository:

```bash
python scripts/fix_model_selection_notebook.py
python scripts/patch_app.py
pip install -r requirements.txt
python scripts/train_production_model.py
streamlit run app.py
```

`train_production_model.py` melakukan refit Random Forest terpilih pada seluruh baris berlabel yang targetnya sudah tersedia di dataset. Artefak aplikasi disimpan sebagai:

- `output/models/random_forest_production.joblib`
- `output/models/random_forest_production_metadata.json`

File `output/models/random_forest.joblib` yang sudah ada tetap dipertahankan sebagai artefak model evaluasi train+validation. Aplikasi dapat menggunakan artefak tersebut sebagai fallback, tetapi akan memberi peringatan bahwa model belum di-refit dengan seluruh label historis terbaru.

### Batasan interpretasi

- Prediksi adalah estimasi model, bukan kepastian atau rekomendasi kebijakan otomatis.
- Horizon prediksi adalah enam bulan dan bergantung pada data historis terakhir yang benar-benar tersedia.
- Fitur cluster menggunakan tipologi kecamatan statis yang dibentuk dari data sampai Desember 2024; cluster bukan label yang diperbarui otomatis setiap bulan.
- Baris yang diimputasi tidak dipilih sebagai titik asal prediksi. Jika lag/rolling tidak lengkap, kombinasi kecamatan–jenjang tersebut tidak ditampilkan.
- Skor test adalah hasil evaluasi historis. Skor tersebut tidak menjamin performa yang sama pada periode mendatang.

### Lokasi kode terkait

```text
src/predictive_inference.py             # feature engineering dan inference
scripts/fix_model_selection_notebook.py # koreksi seleksi model berbasis validation
scripts/patch_app.py                    # integrasi inference ke app.py
scripts/train_production_model.py       # refit artefak model produksi
output/models/                          # model .joblib
output/data/dataset_fitur_prediksi.csv  # dataset hasil feature engineering untuk training
output/ringkasan_eksperimen.json        # konfigurasi eksperimen dan fitur model
```
'''


def main() -> None:
    if not README_PATH.is_file():
        raise FileNotFoundError("README.md tidak ditemukan di repository root.")
    readme = README_PATH.read_text(encoding="utf-8")
    heading = "## Penerapan Artificial Intelligence (Machine Learning)"
    if heading in readme:
        raise RuntimeError("Bagian AI sudah ada di README.md; tidak ditambahkan ulang.")

    # README lama pada repository memuat beberapa nama/path folder yang sudah
    # tidak sesuai dengan branch main. Perbarui blok struktur proyek jika ada.
    structure_heading = "## Struktur proyek"
    if structure_heading in readme:
        start = readme.index(structure_heading)
        fence_start = readme.find("```text", start)
        fence_end = readme.find("```", fence_start + 7) if fence_start >= 0 else -1
        if fence_start >= 0 and fence_end >= 0:
            current_block_end = fence_end + 3
            corrected_tree = r'''```text
EduBalance-Surabaya/
├── Edubalance_Final_2.ipynb           # notebook feature engineering dan eksperimen ML
├── app.py                             # aplikasi Streamlit
├── requirements.txt                   # dependensi aplikasi/deployment
├── requirements_notebook.txt          # dependensi eksperimen notebook
├── notebooks/
│   └── EDUBALANCE_DESAIN_UI.ipynb      # rancangan antarmuka
├── data/
│   ├── raw/                            # data sumber
│   └── geospatial/                     # GeoJSON dan atribusi sumber peta
├── output/
│   ├── app_data/                       # data bersih untuk aplikasi (paket data)
│   ├── data/                           # data bersih dan hasil prediksi/clustering
│   ├── figures/                        # visualisasi eksperimen
│   ├── models/                         # artefak model .joblib
│   ├── tables/                         # metrik dan seleksi model
│   └── ui/                             # aset rancangan antarmuka
├── reports/                            # audit dan laporan kualitas data
├── src/                                # modul utilitas dan inference
└── scripts/                            # script patch dan refit model produksi
```'''
            readme = readme[:fence_start] + corrected_tree + readme[current_block_end:]

    README_PATH.write_text(readme.rstrip() + "\n\n" + SECTION.strip() + "\n", encoding="utf-8")
    print("Struktur repository dan dokumentasi AI berhasil diperbarui di README.md.")


if __name__ == "__main__":
    main()
