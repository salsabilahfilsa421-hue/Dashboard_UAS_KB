# Bahan Paper

Klasifikasi Kerusakan Infrastruktur Jalan Sulawesi Tenggara melalui Komparasi MobileNetV2 dan Support Vector Machine serta Optimasi Rute Inspeksi A-Star

Angka berasal dari keluaran tersimpan notebook Tugas_Final_AI_Filsa_Salsabilah_7.ipynb.

## Data (metode)

- Citra (data sekunder): Road Damage Indonesia versi 2 dari Roboflow, format YOLOv8, oleh Kantor (kantor-uskvs), lisensi MIT, diunduh 6 Desember 2026. Tautan: https://universe.roboflow.com/kantor-uskvs/road-damage-indonesia/dataset/2. Empat kelas: alligator cracking, lateral cracking, longitudinal cracking, pothole.

- Koordinat (data primer): 1 titik awal dan 10 titik inspeksi di Kota Kendari, survei Sabtu 12 Desember 2026 pukul 17.00 WITA, sumber GPS Camera. Berkas: inspection_points.csv.

- Jaringan jalan: graf OpenStreetMap Kota Kendari, 13.250 simpul dan 30.658 ruas.

- Lingkungan: Google Colab (CPU), Python 3.13, TensorFlow 2.21, scikit-learn 1.6.1, seed 42.

- Keterbatasan: citra tidak menyertakan koordinat, sehingga titik inspeksi belum terhubung dengan hasil klasifikasi; dataset belum tentu mewakili jalan di Sulawesi Tenggara.

## Data dan pelabelan

- 8.622 gambar; 7.545 berlabel (3.315 foto asli); 1.077 tanpa label tidak dipakai; 15.918 anotasi valid.

- Augmentasi bawaan Roboflow (3 versi per foto sumber): flip horizontal 50%, kecerahan -10% sampai +10%, Gaussian blur 0–1,25 piksel. Menurut README, ekspor bertanggal 25 Oktober 2023 dan berisi 8.623 gambar; notebook membaca 8.622.

- Label berasal dari anotasi bounding box dataset. Tiap objek dipotong persegi (1,35 kali sisi terpanjang kotak) menjadi 224×224 piksel; 15.918 berhasil, 0 gagal.

- Pembagian 70/15/15 per foto asli; tidak ada foto asli yang muncul di lebih dari satu subset.

| **Kelas**             | **Latih** | **Validasi** | **Uji** |
|-----------------------|-----------|--------------|---------|
| Alligator cracking    | 1.569     | 332          | 335     |
| Lateral cracking      | 1.927     | 399          | 457     |
| Longitudinal cracking | 3.481     | 731          | 707     |
| Pothole               | 4.177     | 903          | 900     |
| Total                 | 11.154    | 2.365        | 2.399   |

## Hasil model (2.399 data uji)

| **Model**                        | **Pengaturan**                                                                   | **Akurasi** | **Presisi** | **Recall** | **F1 tertimbang** | **F1 makro** |
|----------------------------------|----------------------------------------------------------------------------------|-------------|-------------|------------|-------------------|--------------|
| Mayoritas dasar (selalu pothole) | \-                                                                               | 0,375       | 0,141       | 0,375      | 0,205             | 0,136        |
| MobileNetV2                      | Backbone ImageNet beku, dropout 0,30, Adam 0,001, batch 16, 5 epoch, bobot kelas | 0,777       | 0,777       | 0,777      | 0,776             | 0,750        |
| HOG-SVM (LinearSVC)              | HOG 128×128, 9 orientasi, sel 8×8, blok 2×2; C=1,0, bobot seimbang               | 0,688       | 0,687       | 0,688      | 0,687             | 0,639        |

Presisi dan recall adalah rata-rata tertimbang. Baris mayoritas dihitung dari sebaran kelas data uji, bukan dari notebook.

| **MobileNetV2 per kelas** | **TP** | **FP** | **FN** | **Presisi** | **Recall** | **F1** |
|---------------------------|--------|--------|--------|-------------|------------|--------|
| Alligator cracking        | 217    | 141    | 118    | 0,61        | 0,65       | 0,63   |
| Lateral cracking          | 337    | 86     | 120    | 0,80        | 0,74       | 0,77   |
| Longitudinal cracking     | 515    | 141    | 192    | 0,79        | 0,73       | 0,76   |
| Pothole                   | 794    | 168    | 106    | 0,83        | 0,88       | 0,85   |

| **HOG-SVM per kelas** | **TP** | **FP** | **FN** | **Presisi** | **Recall** | **F1** |
|-----------------------|--------|--------|--------|-------------|------------|--------|
| Alligator cracking    | 114    | 210    | 221    | 0,35        | 0,34       | 0,35   |
| Lateral cracking      | 317    | 122    | 140    | 0,72        | 0,69       | 0,71   |
| Longitudinal cracking | 531    | 210    | 176    | 0,72        | 0,75       | 0,73   |
| Pothole               | 689    | 206    | 211    | 0,77        | 0,77       | 0,77   |

- Waktu latih: MobileNetV2 1.932,96 detik; HOG-SVM 101,73 detik (ditambah ekstraksi fitur seluruh data 113,83 detik).

- Inferensi: MobileNetV2 81,922 detik (termasuk baca dan ubah ukuran citra); HOG-SVM 0,097 detik (tanpa ekstraksi fitur), sehingga tidak sebanding langsung.

- Ukuran model: MobileNetV2 9,24 MB; HOG-SVM 0,43 MB.

- Kelas tersulit bagi kedua model: alligator cracking; termudah: pothole.

## Komponen AI klasik

- HOG-SVM sebagai pembanding klasik bagi deep learning.

- A-Star berbobot panjang ruas dengan heuristik Haversine; urutan kunjungan memakai nearest neighbor; titik dipasangkan ke simpul terdekat (batas 500 m).

- Urutan: Awal, P02, P01, P03, P05, P04, P06, P07, P08, P09, P10. Jarak 6,190 km; estimasi 12,38 menit pada 30 km/jam.

- Pembanding Dijkstra: jarak sama (6,190454 km). Median lima pengulangan: A-Star 0,001907 detik, Dijkstra 0,004994 detik (sekitar 2,62 kali). Hanya satu graf dan 11 titik.

## Etika, privasi, SDGs

- Citra dapat memuat wajah atau pelat kendaraan; kaburkan sebelum disimpan atau dibagikan (UU 27/2022 PDP). Koordinat diperlakukan sebagai data terbatas.

- Risiko salah prediksi: kerusakan salah jenis dapat menggeser prioritas perbaikan. Keputusan akhir tetap pada petugas.

- SDGs 9 (utama), 11, dan 3.

