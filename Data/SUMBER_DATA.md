# Sumber dan Metadata Data

Penulis: Filsa Salsabilah (E1E125041), Teknik Informatika, Universitas Halu Oleo

## 1. Citra kerusakan jalan (data sekunder)

| Hal | Isi |
|---|---|
| Dataset | Road Damage Indonesia, versi 2 |
| Sumber | Roboflow Universe (Kantor, 2023) |
| Tautan | https://universe.roboflow.com/kantor-uskvs/road-damage-indonesia/dataset/2 |
| Lisensi | MIT License |
| Tanggal unduh | 6 Desember 2026 |
| Format | YOLOv8 |
| Kelas | alligator cracking, lateral cracking, longitudinal cracking, pothole |
| Jumlah | 8.622 gambar diolah (README ekspor menyebut 8.623) |
| Augmentasi bawaan | 3 versi per foto sumber: flip horizontal, kecerahan, Gaussian blur |
| Dipakai | 7.545 gambar berlabel dari 3.315 foto asli; 15.918 potongan objek 224x224 piksel |
| Tidak dipakai | 1.077 gambar tanpa label |
| Pembagian | 70/15/15 per foto asli (seed 42): 11.154 latih, 2.365 validasi, 2.399 uji |

## 2. Titik inspeksi (data primer)

| Hal | Isi |
|---|---|
| Lokasi | Kota Kendari |
| Waktu survei | Sabtu, 12 Desember 2026, pukul 17.00 WITA |
| Alat | GPS Camera |
| Jumlah | 1 titik awal dan 10 titik inspeksi |
| Akses | Koordinat tidak disertakan di repositori publik |

## 3. Jaringan jalan

OpenStreetMap Kota Kendari (13.250 simpul, 30.658 ruas). © kontributor OpenStreetMap, lisensi ODbL.

## 4. Privasi

Citra jalan dapat memuat wajah, pelat kendaraan, atau aktivitas warga. Data lapangan harus dikaburkan sebelum disimpan atau dibagikan (UU No. 27 Tahun 2022 tentang Pelindungan Data Pribadi).
