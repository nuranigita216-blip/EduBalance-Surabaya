# Batas wilayah kecamatan Surabaya

File: `surabaya_kecamatan.geojson`

Sumber geospasial pada paket proyek: BIG GeoServices, layer Area Batas Wilayah Administrasi Kecamatan.

URL layer:
https://geoservices.big.go.id/rbi/rest/services/BATASWILAYAH/BATAS_KECAMATAN_AR/MapServer/0

## Validasi pada file yang disertakan

- 31 fitur geometri.
- Tipe geometri: Polygon/MultiPolygon.
- 31 nama kecamatan unik.
- Seluruh 31 nama `WADMKC` cocok dengan nama kecamatan pada CSV hasil cleaning setelah normalisasi spasi dan kapital.
- Field `KDCBPS` tersedia tetapi nilainya kosong pada file GeoJSON ini. Karena itu aplikasi menggabungkan data melalui nama kecamatan `WADMKC`, bukan dengan mengarang kode BPS.
- Geometri disederhanakan dengan toleransi kecil `0.00002` derajat agar lebih ringan untuk aplikasi web. Proses mempertahankan topologi; pemeriksaan geometri tetap valid dan perubahan luas agregat sangat kecil (sekitar 0,002% pada pengukuran file ini).

## Basemap dan atribusi

Aplikasi menggunakan OpenStreetMap sebagai basemap tanpa API key. Atribusi `© OpenStreetMap contributors` tetap ditampilkan dan tidak boleh dihilangkan. Atribusi adalah kewajiban sumber data, bukan watermark promosi atau pesan `API KEY REQUIRED`.

Pengguna juga dapat memilih opsi `Batas wilayah saja` untuk menampilkan poligon kecamatan tanpa tile basemap pihak ketiga.

Kebijakan tile OpenStreetMap:
https://operations.osmfoundation.org/policies/tiles/

Catatan: tile server publik memiliki kapasitas dan kebijakan penggunaan. Jangan melakukan bulk download tile. Untuk penggunaan publik dengan trafik besar, gunakan penyedia tile yang sesuai atau host layanan sendiri.
