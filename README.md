# ROADGUARD-AI: Klasifikasi Kerusakan Jalan dan Optimasi Rute Inspeksi

Klasifikasi Kerusakan Infrastruktur Jalan Sulawesi Tenggara melalui Komparasi MobileNetV2 dan Support Vector Machine serta Optimasi Rute Inspeksi A-Star.

Penulis: Filsa Salsabilah (E1E125041), Teknik Informatika, Universitas Halu Oleo

## Fitur aplikasi
- **Overview**: ringkasan sistem
- **AI Detection**: klasifikasi kerusakan dari citra
- **Peta Kerusakan**: lokasi hasil inspeksi
- **Optimasi Rute A-Star**: rute inspeksi pada jaringan jalan Kota Kendari
- **Database Inspeksi**: daftar data inspeksi
- **Informasi Model**: keterangan model

Kelas kerusakan: alligator cracking, lateral cracking, longitudinal cracking, pothole.

## Hasil evaluasi (2.399 data uji)

| Model | Akurasi | F1 tertimbang | F1 makro | Ukuran |
|---|---|---|---|---|
| MobileNetV2 | 77,66% | 0,776 | 0,750 | 9,24 MB |
| HOG + LinearSVC | 68,82% | 0,687 | 0,639 | 0,43 MB |

Rute pada 11 titik survei: A-Star dan Dijkstra sama-sama 6,190 km. Median waktu komputasi A-Star 0,001907 detik dan Dijkstra 0,004994 detik (diukur di notebook).

## Dataset
- Sumber: Roboflow Universe, Road Damage Indonesia (Kantor, 2023), versi 2
- Lisensi: MIT License
- Tautan: https://universe.roboflow.com/kantor-uskvs/road-damage-indonesia/dataset/2
- Tanggal unduh: 6 Desember 2026
- 7.545 gambar berlabel (dari 3.315 foto asli), 15.918 potongan objek, pembagian 70/15/15 per foto asli

Graf jalan: © kontributor OpenStreetMap (ODbL).

## Menjalankan
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Struktur
```
app.py                 aplikasi Streamlit
models/                mobilenetv2_final.keras, hog_svm_final.joblib
astar/                 kendari_road_network.graphml
Data/                  SUMBER_DATA.md
dokumen/               bahan_paper.md
laporan/               tabel, confusion matrix, A-Star vs Dijkstra
class_names.json
experiment_config.json
requirements.txt
```

## Dokumen
- [Laporan hasil evaluasi](laporan/README.md)
- [Sumber dan metadata data](Data/SUMBER_DATA.md)
- [Bahan paper](dokumen/bahan_paper.md)

## Keterbatasan
- MobileNetV2 hanya dilatih 5 epoch dengan backbone beku.
- Klasifikasi memakai potongan objek dari anotasi, bukan deteksi otomatis.
- Urutan kunjungan memakai nearest neighbor, sehingga belum tentu terpendek secara keseluruhan.
- Data inspeksi di Streamlit Community Cloud bersifat sementara.

Hasil model hanya pendukung keputusan; prioritas perbaikan ditentukan petugas.

