# Audit penggabungan EduBalance-main dan STUPEN 2

Repository baru ini disusun tanpa mengubah isi notebook atau script sumber. Satu-satunya file kode aktif yang diperbarui adalah `app.py`, karena perlu membaca lokasi dan skema output STUPEN 2.

## Aturan penggabungan

1. File yang identik pada kedua ZIP disimpan satu kali pada lokasi aktif. Ini berlaku untuk 8 file audit, sebagian besar gambar EDA, dan file K-Means elbow/PCA yang identik.
2. Output STUPEN 2 ditempatkan pada lokasi aslinya relatif terhadap folder `output/`: `data/`, `figures/`, `models/`, dan `tables/`. Nama file tidak diganti.
3. Jika nama/path sama tetapi isi berbeda, versi STUPEN 2 dipakai pada lokasi aktif. Versi GitHub sebelumnya disimpan byte-for-byte di `archive/github_previous/`.
4. Output lama pada `output/clustering/` dan `output/predictions/` dipindahkan ke arsip karena notebook STUPEN 2 menghasilkan output kanonis baru pada `output/data/` dan `output/tables/`.
5. `CAPSTONE_EDUBALANCE.ipynb` dan `EduBalance_Surabaya.ipynb` lama disimpan di `archive/github_previous/notebooks/`. `EDUBALANCE_DESAIN_UI.ipynb` tetap aktif. Notebook utama baru `Edubalance_Final_2.ipynb` dipertahankan persis seperti file STUPEN 2.
6. `README.md`, `requirements.txt`, `requirements_notebook.txt`, `src/audit_dataset.py`, data mentah, GeoJSON, laporan, dan notebook UI tetap tidak diubah. Panduan terbaru ditambahkan pada file terpisah.
7. CSV mentah juga tersedia di root repository dengan nama persis yang dicari notebook STUPEN 2. Salinan kanonis `data/raw/` tetap dipertahankan. Kedua file identik; salinan root disediakan agar notebook tidak perlu diubah dan dapat menemukan input saat dijalankan dari root.
8. `app.py` adalah satu-satunya source code yang diubah. Ia membaca data bersih STUPEN 2, kedua label clustering, tabel evaluasi, prediksi wide, feature importance, dan gambar hasil eksperimen.

## Uji kompatibilitas

- Notebook baru: 167 cell, byte-for-byte sama dengan ZIP STUPEN 2.
- Notebook UI: dipertahankan byte-for-byte dari GitHub lama.
- Data bersih STUPEN 2: 6.517 baris, 31 kecamatan, 4 jenjang, Januari 2022–Oktober 2026.
- GeoJSON: 31 geometri valid.
- K-Means dan Agglomerative: masing-masing memiliki label untuk 31 kecamatan dan digabung berdasarkan `kode_kecamatan`, bukan urutan baris.
- Prediksi: 1.001 baris test dengan tiga kolom model; metrik 6 baris untuk validation/test.
- Aplikasi: smoke test halaman Dashboard, Analisis, Clustering (kedua algoritma), Prediksi, dan Tentang lulus.

## Batasan

- Aplikasi menampilkan hasil clustering dan prediksi yang sudah dihasilkan notebook; aplikasi tidak melatih ulang model saat dibuka.
- File `.joblib` disertakan sebagai artefak eksperimen, tetapi aplikasi saat ini membaca CSV dan PNG, bukan melakukan inference langsung dari objek model.
- URL Streamlit Cloud belum diterbitkan; pemilik repository perlu melakukan deploy menggunakan repository GitHub baru.
