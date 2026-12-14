# Panduan Mengunggah Repository Baru dan Deploy Streamlit

## A. Sebelum upload

1. Unduh dan ekstrak `EduBalance_Surabaya_GitHub_Baru.zip`.
2. Gunakan folder `EduBalance_Surabaya_GitHub_Baru` sebagai isi repository baru.
3. Jangan mengunggah folder ZIP itu sendiri ke GitHub. Unggah isi folder hasil ekstrak.
4. Pastikan `app.py`, `requirements.txt`, `output/data/data_bersih_long.csv`, dan `data/geospatial/surabaya_kecamatan.geojson` berada pada struktur yang sama seperti paket.

## B. Membuat GitHub baru

1. Buka https://github.com/new.
2. Buat repository baru, misalnya `EduBalance-Surabaya-STUPEN2`.
3. Pilih Private/Public sesuai ketentuan tugas dan izin distribusi data.
4. Jangan centang pembuatan README tambahan jika akan mengunggah seluruh isi folder paket.
5. Upload seluruh isi folder hasil ekstrak ke root repository.
6. Commit ke branch `main`.

## C. File aktif dan file arsip

- `Edubalance_Final_2.ipynb` adalah notebook utama terbaru dari STUPEN 2.
- `notebooks/EDUBALANCE_DESAIN_UI.ipynb` adalah notebook rancangan UI.
- `app.py` adalah entrypoint Streamlit yang sudah disesuaikan ke output STUPEN 2.
- `archive/github_previous/` menyimpan salinan file lama yang digantikan/diarsipkan. Aplikasi tidak membaca file di folder arsip.
- `README.md` asli tetap dipertahankan. Baca `README_STUPEN2.md` dan panduan ini untuk struktur terbaru.

## D. Deploy ke Streamlit Community Cloud

1. Buka https://share.streamlit.io/ dan login dengan GitHub.
2. Klik **Create app**.
3. Repository: pilih repository baru yang barusan dibuat.
4. Branch: `main`.
5. Main file path: `app.py`.
6. App URL: pilih subdomain sesuai ketersediaan, misalnya `edubalance-surabaya-stupen2`.
7. Klik **Deploy**.

Streamlit Cloud menggunakan `requirements.txt` di root untuk memasang dependensi aplikasi. `requirements_stupen2.txt` hanya untuk notebook STUPEN 2 dan tidak dipakai sebagai requirements aplikasi.

## E. Uji setelah deploy

1. Dashboard: KPI, tren, ranking kecamatan, dan peta.
2. Analisis: trend, boxplot, heatmap, ranking, tabel dan peta.
3. Clustering: radio pilihan K-Means/Agglomerative, jumlah anggota, visualisasi, profil, dan metrik.
4. Prediksi: Linear Regression/Random Forest/XGBoost, aktual vs prediksi, evaluasi validation/test, serta feature importance.
5. Tentang: definisi rasio, metodologi, sumber peta, dan keterbatasan.

## F. Menjalankan notebook STUPEN 2

Notebook `Edubalance_Final_2.ipynb` mencari dataset bernama `new-sekolah-murid-guru-dan-rasio-murid-guru-menurut-jenjang-pendidikan-per-kecamatan.csv` pada working directory root. Jalankan Jupyter dari root repository, bukan dari folder lain.

```bash
pip install -r requirements_stupen2.txt
jupyter notebook Edubalance_Final_2.ipynb
```

Notebook menulis output ke folder `output/`. Setelah menjalankan ulang notebook, commit kembali file output yang berubah agar Streamlit mengambil hasil terbaru.

## G. Penting tentang output model

- `output/data/data_bersih_long.csv`, `hasil_clustering_kecamatan.csv`, dan `hasil_clustering_kmeans_agglomerative.csv` harus berasal dari eksekusi notebook yang sama, karena aplikasi memvalidasi join keduanya berdasarkan `kode_kecamatan`.
- `output/data/hasil_prediksi_test.csv` adalah format wide dengan kolom prediksi terpisah untuk setiap model. `app.py` mengubahnya menjadi format tampilan di runtime.
- Evaluasi di `output/tables/metrik_evaluasi.csv` memuat validation dan test.
- Model `.joblib` disertakan untuk reproduksibilitas; aplikasi saat ini tidak memuatnya untuk inference.
- Prediksi test tahun 2026 adalah backtesting dengan aktual yang tersedia, bukan ramalan waktu mendatang setelah data terakhir.
