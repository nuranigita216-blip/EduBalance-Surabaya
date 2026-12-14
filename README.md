# EduBalance Surabaya

**Judul proyek:** *EduBalance Surabaya: Sistem Analisis, Pemetaan Ketimpangan, dan Prediksi Rasio Murid-Guru Antar Kecamatan di Kota Surabaya Menggunakan Machine Learning.*

## Struktur proyek

```text
EduBalance_Surabaya/
├── app.py                              # aplikasi Streamlit lima halaman
├── requirements.txt                    # dependensi aplikasi / Streamlit Cloud
├── requirements_notebook.txt           # dependensi notebook pengolahan data
├── notebooks/
│   ├── CAPSTONE_EDUBALANCE.ipynb       # Bagian 1–8 + ekspor data bersih (8.3)
│   └── EDUBALANCE_DESAIN_UI.ipynb      # rancangan halaman, grafik, filter, peta, wireframe
├── data/
│   ├── raw/                            # dataset mentah, tidak diubah
│   └── geospatial/
│       ├── surabaya_kecamatan.geojson  # 31 batas kecamatan, disederhanakan
│       └── SUMBER_PETA.md
├── output/
│   ├── app_data/                       # CSV bersih yang digunakan app.py
│   ├── ui/                             # tabel rancangan, wireframe, fallback plot
│   ├── clustering/                     # output K-Means (menunggu model final)
│   └── predictions/                   # output prediksi (menunggu model final)
├── reports/                            # audit dataset dan laporan kualitas
├── src/audit_dataset.py                # utilitas audit awal
├── docs/                               # panduan integrasi, tugas, deployment
└── .streamlit/config.toml
```

## Ringkasan isi data yang disertakan

File hasil cleaning `output/app_data/long_edubalance.csv` pada paket yang diperiksa berisi 6.517 baris dan 12 kolom, mencakup 31 kecamatan, jenjang SD/SMP/MI/MTs, dan rentang Januari 2022–Oktober 2026. Terdapat 710 baris yang ditandai `imputed`. Tidak semua kecamatan memiliki MI/MTs dalam panel, sehingga beberapa sel pada heatmap dapat kosong.

Rasio selalu dihitung sebagai `murid / guru`. Rasio gabungan dihitung dari `total murid / total guru`, bukan rata-rata rasio tiap jenjang.

## Isi aplikasi

Aplikasi memiliki navigasi lima halaman:

- **Dashboard:** KPI sekolah/murid/guru/rasio, tren bulanan, 10 kecamatan dengan rasio tertinggi, dan peta choropleth.
- **Analisis:** EDA, tren indikator, ranking, boxplot, heatmap kecamatan × jenjang, scatter murid-guru, tabel per kecamatan, dan peta.
- **Clustering:** membaca label K-Means, jumlah cluster, scatter PCA bila tersedia, profil indikator dan daftar anggota cluster.
- **Prediksi:** membaca hasil aktual-prediksi, pilihan kecamatan/jenjang/model, serta metrik evaluasi bila disediakan.
- **Tentang:** tujuan, sumber data/peta, definisi rasio, dan keterbatasan.

Filter global (kecuali halaman Tentang) adalah jenjang, rentang periode, dan kecamatan. Filter diterapkan secara konsisten ke tabel, grafik, dan peta.

## Peta kecamatan dan atribusi

GeoJSON batas kecamatan sudah disertakan di `data/geospatial/surabaya_kecamatan.geojson`. File tersebut berisi 31 Polygon/MultiPolygon. Aplikasi mencocokkan nama `WADMKC` dari GeoJSON dengan `kecamatan` di CSV; validasi proyek menunjukkan kecocokan 31/31. Field `KDCBPS` pada GeoJSON ini kosong, sehingga aplikasi tidak menggunakannya untuk join.

Basemap dapat dipilih antara OpenStreetMap (tanpa API key, dengan atribusi) dan **Batas wilayah saja** (tanpa tile eksternal). Atribusi `© OpenStreetMap contributors` tetap wajib ditampilkan ketika OSM dipakai. Notebook desain juga menghasilkan `peta_preview_tanpa_tile.png`, pratinjau statis dari polygon GeoJSON tanpa tile pihak ketiga. Lihat `data/geospatial/SUMBER_PETA.md` dan kebijakan tile OSM: https://operations.osmfoundation.org/policies/tiles/.

## Integrasi hasil clustering dan prediksi

ZIP sumber yang diperiksa belum memuat output K-Means atau file prediksi final. Pada lembar pembagian tugas, pekerjaan modelling tahap 3 masih berstatus Belum. Karena itu halaman Clustering dan Prediksi sudah disiapkan untuk membaca output model, tetapi tidak menampilkan angka contoh yang seolah-olah hasil final.

Skema file dan kolom wajib ada di:

- `output/clustering/README.md`
- `output/predictions/README.md`
- `docs/INTEGRASI_MODEL.md`

Setelah output dari anggota pemodelan tersedia, letakkan file pada folder yang sesuai lalu restart/rerun aplikasi.

## Catatan penggunaan sumber

Sumber dataset mentah berasal dari Satu Data Surabaya / Dinas Pendidikan Kota Surabaya. Sebelum repository dijadikan publik, pastikan lisensi/ketentuan redistribusi dataset dan geometri wilayah mengizinkan file tersebut dipublikasikan. Untuk sumber peta, cantumkan layer BIG; untuk basemap, pertahankan atribusi OpenStreetMap.
