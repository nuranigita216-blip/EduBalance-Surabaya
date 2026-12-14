# Laporan Audit Dataset EduBalance Surabaya

## 1. Identitas dataset
- File: `new-sekolah-murid-guru-dan-rasio-murid-guru-menurut-jenjang-pendidikan-per-kecamatan.csv`
- Ukuran tabel setelah dibaca dengan delimiter yang benar: **1,767 baris × 25 kolom**
- Kecamatan: **31** berdasarkan kode kecamatan
- Periode unik: **57 bulan**
- Rentang periode: **Januari 2022–Oktober 2026**
- Jenjang: SD, SMP, MI, dan MTs

> Catatan pembacaan: file menggunakan pemisah kolom titik koma (`;`). Jika dibaca memakai delimiter koma bawaan pandas, file akan terbaca sebagai satu kolom. Gunakan `pd.read_csv(path, sep=';')`.

## 2. Struktur data
Kolom identitas: kode provinsi, nama provinsi, kode kota, nama kota, kode kecamatan Kemendagri, kode kecamatan BPS, kecamatan, periode, dan tahun.

Setiap jenjang (SD, SMP, MI, MTs) memiliki indikator:
- jumlah sekolah
- jumlah murid
- jumlah guru
- rasio murid-guru

## 3. Ringkasan kualitas data
- Nilai kosong pada seluruh kolom: **251**
- Nilai kosong pada kolom rasio: **251**
- Duplikat baris identik: **0**
- Duplikat berdasarkan kode kecamatan + tahun + periode: **0**
- Nama kecamatan unik sebagai teks: **32**
- Kode kecamatan unik: **31**
- Variasi nama kecamatan: ASEM ROWO / ASEMROWO (kode sama)
- Periode yang tidak tersedia dalam rentang: **Juli 2024**

### Nilai kosong per kolom rasio
| Kolom | Jumlah kosong |
|---|---:|
| sd_rasio | 2 |
| smp_rasio | 2 |
| mi_rasio | 47 |
| mts_rasio | 200 |
| **Total** | **251** |

### Nilai jumlah murid yang terbaca desimal
Ditemukan **31 baris** terdampak dengan total **77 nilai non-integer** pada kolom jumlah murid:
- sd_murid: 31
- smp_murid: 31
- mi_murid: 14
- mts_murid: 1

Seluruh nilai ini muncul pada Juni 2022. Contoh nilai `5.075` kemungkinan merupakan 5.075 murid (lima ribu tujuh puluh lima) dengan titik sebagai pemisah ribuan, bukan nilai desimal. **Jangan otomatis mengubah tanpa membandingkan dengan sumber asli atau aturan format dataset.**

### Nilai rasio yang lebih besar dari 100
| Kolom | Jumlah nilai >100 |
|---|---:|
| sd_rasio | 186 |
| smp_rasio | 184 |
| mi_rasio | 157 |
| mts_rasio | 102 |
| **Total** | **629** |

Seluruh nilai rasio >100 berada pada tahun 2022. Sebagian tampak kehilangan tanda desimal atau menggunakan skala angka berbeda. Rasio sebaiknya dihitung ulang dari jumlah murid dan jumlah guru yang sudah divalidasi:
`rasio = jumlah_murid / jumlah_guru`.
Jika jumlah guru = 0, rasio harus dibiarkan tidak terdefinisi (NaN), bukan dipaksakan menjadi nol.

### Guru nol tetapi murid positif
- SD: 0
- SMP: 0
- MI: 36
- MTs: 1

Kondisi ini perlu diperiksa sebelum menghitung rasio.

## 4. Rekomendasi preprocessing
1. Baca CSV dengan `sep=';'`.
2. Simpan salinan data mentah dan jangan menimpa file asli.
3. Standarkan nama kecamatan menggunakan kode kecamatan sebagai kunci.
4. Validasi angka jumlah murid pada Juni 2022 dengan sumber asli; jika titik terbukti pemisah ribuan, hapus titik hanya pada kolom jumlah yang terdampak.
5. Hitung ulang rasio murid-guru dari jumlah murid dan guru yang sudah tervalidasi.
6. Untuk guru = 0, isi rasio sebagai NaN dan telusuri penyebabnya.
7. Jangan mengisi nilai rasio kosong dengan nol.
8. Buat variabel tanggal dari tahun dan bulan, lalu dokumentasikan periode yang hilang (Juli 2024).
9. Lakukan split data berdasarkan waktu untuk eksperimen prediksi agar tidak terjadi data leakage.

## 5. Kelayakan untuk project
Dataset cukup relevan untuk analisis deskriptif, pemetaan perbandingan antar kecamatan, dan clustering setelah cleaning. Untuk prediksi, gunakan target rasio periode berikutnya hanya setelah rasio dihitung ulang dan konsistensi data historis diperiksa. Data ini berada pada tingkat kecamatan dan jenjang, sehingga tidak mendukung kesimpulan tentang sekolah individual.

## 6. File audit
- `column_profile.csv`: tipe data, jumlah nilai kosong, jumlah nilai unik, dan contoh nilai.
- `period_coverage.csv`: jumlah baris dan kecamatan per periode.
- `quality_issues.csv`: ringkasan temuan audit.
- `june_2022_student_count_review.csv`: nilai jumlah murid pada Juni 2022 untuk pemeriksaan lanjutan.
