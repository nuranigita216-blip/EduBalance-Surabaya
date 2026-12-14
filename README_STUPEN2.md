# EduBalance Surabaya — Repository Baru (STUPEN 2)

Repository ini merupakan gabungan proyek aplikasi EduBalance sebelumnya dan pengerjaan terbaru dari ZIP **STUPEN 2**. Tujuannya agar GitHub dan Streamlit baru dapat dibuat tanpa mengubah repository lama.

## Mulai dari sini

- Notebook utama terbaru: `Edubalance_Final_2.ipynb` (nama dan isi dipertahankan dari STUPEN 2).
- Aplikasi Streamlit: `app.py` (satu-satunya file kode yang diperbarui untuk membaca output STUPEN 2).
- Rancangan UI Gita: `notebooks/EDUBALANCE_DESAIN_UI.ipynb` (dipertahankan dari repository sebelumnya).
- Panduan lengkap: `PANDUAN_GITHUB_STREAMLIT.md`.

File `README.md`, notebook lama, source Python audit, data mentah, GeoJSON, dan file lain dari repository sebelumnya tetap dipertahankan. Notebook lama yang sudah digantikan dipindahkan ke `archive/github_previous/notebooks/` agar tidak tertukar sebagai notebook utama.

## Ringkasan perubahan data/model

Notebook STUPEN 2 memuat:

- K-Means dan Agglomerative Clustering untuk klasterisasi kecamatan.
- Linear Regression, Random Forest, dan XGBoost untuk predictive modeling.
- Feature engineering temporal, pembagian train/validation/test, dan embargo label.
- Evaluasi model dan seleksi model akhir.

Aplikasi menampilkan hasil yang dihasilkan notebook. Aplikasi tidak melakukan training ulang ketika dijalankan.

## Lokasi output yang dibaca aplikasi

- Data utama aplikasi: `output/data/data_bersih_long.csv` (hasil preprocessing terbaru STUPEN 2).
- Label/fitur clustering: `output/data/hasil_clustering_kecamatan.csv` dan `output/data/hasil_clustering_kmeans_agglomerative.csv`.
- Tabel evaluasi clustering: `output/tables/tabel_perbandingan_clustering.csv` dan `output/tables/clustering_skor_per_k.csv`.
- Data prediksi: `output/data/hasil_prediksi_test.csv`.
- Metrik predictive: `output/tables/metrik_evaluasi.csv`.
- Gambar: `output/figures/`.

File lama `output/app_data/long_edubalance.csv` tetap dipertahankan dari repository sebelumnya, tetapi `app.py` terbaru membaca `output/data/data_bersih_long.csv` agar sejalan dengan notebook STUPEN 2. Kedua file mempunyai 6.517 baris dan nilai yang sama pada seluruh kolom bersama; file lama juga memiliki kolom tambahan `kode_kecamatan_bps`.

## Menjalankan aplikasi

```bash
pip install -r requirements.txt
streamlit run app.py
```

Untuk menjalankan notebook STUPEN 2 dari root repository:

```bash
pip install -r requirements_stupen2.txt
jupyter notebook Edubalance_Final_2.ipynb
```

Notebook STUPEN 2 mencari dataset berdasarkan nama file dari working directory root. Karena itu, salinan dataset mentah di root sengaja disediakan agar notebook yang tidak diubah dapat menemukan file; salinan kanonis di `data/raw/` tetap dipertahankan.

## Model dan hasil

File `.joblib` disimpan di `output/models/` sebagai artefak eksperimen. Aplikasi Streamlit saat ini membaca hasil CSV dan gambar, bukan memuat ulang objek model `.joblib` untuk melakukan inference langsung.

Hasil prediksi yang ditampilkan adalah **backtesting enam bulan pada periode test 2026**, yaitu periode yang telah mempunyai nilai aktual pada output. Jangan menyebutnya sebagai ramalan sesudah periode test terakhir.
