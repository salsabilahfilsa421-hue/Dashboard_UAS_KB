# ROADGUARD-AI: Klasifikasi Kerusakan Jalan dan Optimasi Rute Inspeksi

**Klasifikasi Kerusakan Infrastruktur Jalan Sulawesi Tenggara melalui Komparasi MobileNetV2 dan Support Vector Machine serta Optimasi Rute Inspeksi A-Star.**

Proyek Final (UAS) mata kuliah **Kecerdasan Buatan (EEA63032)**, semester III.

| | |
|---|---|
| Penulis | Filsa Salsabilah (E1E125041) |
| Program studi | Teknik Informatika, Universitas Halu Oleo |
| Dosen pengampu | Rizal Adi Saputra, S.T., M.Kom. |
| **Dashboard (demo)** | **https://dashboardkerusakanjalansulawesitenggara.streamlit.app/** |
| Draft paper | [`dokumen/`](dokumen/) (judul: *Klasifikasi Kerusakan Jalan di Sulawesi Tenggara melalui Perbandingan MobileNetV2 dan Support Vector Machine disertai Optimasi Rute Inspeksi dengan Algoritma A-Star*) |

---

## 1. Ringkasan

Menurut data BPS 2024 yang dirangkum Databoks Katadata, 5.403 km jalan kabupaten/kota di Sulawesi Tenggara rusak berat. Inspeksi manual memakan waktu dan dipengaruhi penilaian subjektif petugas. ROADGUARD-AI menggabungkan dua jalur dalam satu dashboard:

- **Jalur A, klasifikasi kerusakan.** Mengenali empat jenis kerusakan (`alligator cracking`, `lateral cracking`, `longitudinal cracking`, `pothole`) dan membandingkan **MobileNetV2** (transfer learning) dengan **HOG + LinearSVC** (machine learning klasik).
- **Jalur B, optimasi rute inspeksi.** Mencari rute pada graf jalan OpenStreetMap Kota Kendari dengan **A-Star** (heuristik Haversine) dan membandingkannya dengan Dijkstra.

Hasil utama pada 2.399 data uji:

| Model | Akurasi | F1 tertimbang | F1 makro | Ukuran |
|---|---|---|---|---|
| **MobileNetV2** | **75,03%** | **0,748** | **0,722** | 9,23 MB |
| HOG + LinearSVC | 68,82% | 0,687 | 0,639 | 0,43 MB |

- Validasi silang 5 lipatan per foto asli menunjukkan pola serupa: **76,12% berbanding 69,66%**.
- Pelatihan HOG-SVM sekitar **19,0 kali lebih cepat** daripada MobileNetV2, dan modelnya sekitar 21 kali lebih kecil.
- Rute inspeksi melalui 11 titik GPS survei: **6,190 km**, sama untuk A-Star dan Dijkstra. Median waktu komputasi A-Star **0,001353 detik** dan Dijkstra **0,008094 detik** (A-Star sekitar 5,98 kali lebih cepat).

Temuan bersifat awal: MobileNetV2 dilatih lima epoch dengan backbone beku, dan perutean baru diuji pada satu graf kota dengan 11 titik survei.

---

## 2. Fitur Aplikasi

| Halaman | Fungsi |
|---|---|
| **Overview** | Ringkasan sistem |
| **AI Detection** | Klasifikasi jenis kerusakan dari citra |
| **Peta Kerusakan** | Lokasi hasil inspeksi di peta OpenStreetMap (Folium) |
| **Optimasi Rute A-Star** | Rute inspeksi pada jaringan jalan Kota Kendari |
| **Database Inspeksi** | Daftar data inspeksi |
| **Informasi Model** | Keterangan model dan metrik evaluasi |

Keluaran sistem hanya mendukung keputusan; penetapan prioritas perbaikan tetap menjadi kewenangan petugas.

---

## 3. Analisis Masalah

**Masalah.** Kerusakan permukaan jalan membahayakan pengguna dan menghambat lalu lintas. Survei manual sulit dilakukan rutin karena keterbatasan petugas, waktu, dan jangkauan, sehingga perbaikan kerap menunggu laporan warga. Jenis kerusakan menentukan prioritas dan penanganan.

**Pengguna.** Petugas survei atau inspeksi jalan dan pengelola pemeliharaan jalan.

| Kebutuhan | Data |
|---|---|
| Mengenali jenis kerusakan | Citra kerusakan jalan berformat YOLO, 4 kelas, dengan kotak pembatas |
| Menyusun rute | Graf jalan Kota Kendari dari OpenStreetMap (13.250 simpul, 30.658 ruas) |
| Titik inspeksi | 11 koordinat GPS survei lapangan di Kendari (1 titik awal, 10 titik inspeksi; antara lain kawasan Jalan Haluoleo, Jalan Malaka, Kambu, Poasia) |

---

## 4. Dataset

| | |
|---|---|
| Sumber | Roboflow Universe, *Road Damage Indonesia* (Kantor, 2023), versi 2 |
| Lisensi | MIT License |
| Tautan | https://universe.roboflow.com/kantor-uskvs/road-damage-indonesia/dataset/2 |
| Tanggal unduh | 6 Desember 2026 |

| Pemeriksaan | Hasil |
|---|---|
| Total gambar | 8.622 (pembagian bawaan: 7.958 train, 598 valid, 66 test) |
| Gambar berlabel | 7.545 (dari **3.315 foto asli**) |
| Gambar tanpa label | 1.077 (tidak dipakai) |
| Anotasi valid | 15.918 (0 anotasi bermasalah) |

**Pembagian per foto asli.** Roboflow membuat beberapa varian augmentasi dari satu foto (nama berkas sama sebelum `.rf.`). Agar varian yang nyaris identik tidak tersebar ke subset latih dan uji, data dibagi pada level foto asli **sebelum** cropping dengan *multilabel stratified shuffle split*: 70% latih, 15% validasi, 15% uji (5.272, 1.126, dan 1.147 berkas). Tidak ada foto asli di lebih dari satu subset.

**Cropping.** Tiap kotak pembatas dipotong menjadi persegi bersisi 1,35 kali sisi terpanjang kotak, diberi bingkai berwarna median piksel bila melewati tepi gambar, lalu diubah ke 224 × 224 piksel (`INTER_AREA`). Seluruh 15.918 objek berhasil dipotong.

| Kelas | Latih | Validasi | Uji | Total |
|---|---|---|---|---|
| Alligator cracking | 1.569 | 332 | 335 | 2.236 |
| Lateral cracking | 1.927 | 399 | 457 | 2.783 |
| Longitudinal cracking | 3.481 | 731 | 707 | 4.919 |
| Pothole | 4.177 | 903 | 900 | 5.980 |
| **Total** | **11.154** | **2.365** | **2.399** | **15.918** |

Graf jalan: © kontributor OpenStreetMap (ODbL). Rincian metadata: [`Data/SUMBER_DATA.md`](Data/SUMBER_DATA.md).

---

## 5. Arsitektur Sistem

Dua jalur berjalan independen dan keluarannya disatukan di dashboard.

```mermaid
flowchart LR
    subgraph A[Jalur A: klasifikasi kerusakan]
        A1[Dataset YOLO 8.622 gambar] --> A2[Audit label, split per foto asli 70/15/15, crop 224x224]
        A2 --> A3[MobileNetV2 backbone beku + Dropout 0,30 + Dense 4]
        A2 --> A4[HOG 8.100 fitur + StandardScaler + LinearSVC]
        A3 --> A5[Evaluasi: P/R/F1, confusion matrix, waktu, ukuran]
        A4 --> A5
    end
    subgraph B[Jalur B: optimasi rute]
        B1[Graf OSM Kendari 13.250 simpul] --> B2[11 titik GPS di-snap ke simpul terdekat]
        B2 --> B3[A-Star heuristik Haversine + nearest neighbor]
        B3 --> B4[Rute, jarak, estimasi waktu; pembanding Dijkstra]
    end
    A5 --> D[Dashboard Streamlit + peta Folium]
    B4 --> D
```

---

## 6. Model Machine Learning

| | MobileNetV2 | HOG + LinearSVC |
|---|---|---|
| Jenis | Deep learning, transfer learning | AI klasik |
| Masukan | Potongan 224 × 224, `preprocess_input` MobileNetV2 (rentang [-1, 1]) | Potongan keabuan 128 × 128 |
| Arsitektur | MobileNetV2 tanpa lapisan atas (bobot ImageNet, **dibekukan**) → global average pooling → Dropout 0,30 → Dense 4 softmax; 2.263.108 parameter, **5.124 dilatih** | HOG (9 orientasi, sel 8×8, blok 2×2, L2-Hys) = **8.100 fitur** → StandardScaler → LinearSVC |
| Pelatihan | Adam (10⁻³), sparse categorical crossentropy, batch 16, maksimum **5 epoch**, EarlyStopping (kesabaran 2), ModelCheckpoint | C = 1,0; `class_weight="balanced"`; toleransi 10⁻³; maksimum 2.000 iterasi |
| Ketidakseimbangan kelas | Bobot kelas w(c) = N/(K·n(c)): 1,777; 1,447; 0,801; 0,668 | `class_weight="balanced"` |
| Ukuran | 9,23 MB | 0,43 MB |

Lingkungan: Google Colab, **CPU**, seed 42, Python 3.13, TensorFlow 2.21, scikit-learn 1.6.1, scikit-image 0.25.2, OSMnx 2.2.0.

### Hasil pada data uji (n = 2.399)

| Model | Akurasi | Presisi | Recall | F1 | Latih (s) | Inferensi (s) | Ukuran (MB) |
|---|---|---|---|---|---|---|---|
| MobileNetV2 | 0,7503 | 0,7561 | 0,7503 | 0,7482 | 1.932,96 | 66,891 | 9,23 |
| HOG-SVM | 0,6882 | 0,6867 | 0,6882 | 0,6873 | 101,73 | 0,231 | 0,43 |

Presisi, recall, dan F1 adalah rata-rata tertimbang. F1 makro: MobileNetV2 0,7217; HOG-SVM 0,6387.

**Catatan waktu.** Inferensi HOG-SVM belum termasuk ekstraksi fitur (124,56 detik untuk 15.918 potongan). Waktu MobileNetV2 sudah mencakup pembacaan, dekode, dan pengubahan ukuran citra. Dengan menambahkan ekstraksi HOG, total pelatihan HOG-SVM 226,29 detik, tetap sekitar 8,5 kali lebih cepat.

MobileNetV2 mencapai loss validasi terendah pada epoch keempat (0,5758; akurasi validasi 77,97%), lalu naik pada epoch kelima (0,6055), sehingga bobot epoch keempat dipulihkan untuk pengujian.

### Kinerja per kelas

| Kelas | n | P (MNv2) | R (MNv2) | F1 (MNv2) | P (SVM) | R (SVM) | F1 (SVM) |
|---|---|---|---|---|---|---|---|
| Alligator cracking | 335 | 0,58 | 0,65 | 0,61 | 0,35 | 0,34 | 0,35 |
| Lateral cracking | 457 | 0,71 | 0,74 | 0,73 | 0,72 | 0,69 | 0,71 |
| Longitudinal cracking | 707 | 0,82 | 0,63 | 0,71 | 0,72 | 0,75 | 0,73 |
| Pothole | 900 | 0,80 | 0,89 | 0,84 | 0,77 | 0,77 | 0,77 |
| Rata-rata makro | | 0,73 | 0,73 | 0,72 | 0,64 | 0,64 | 0,64 |

Matriks konfusi MobileNetV2 (baris = label aktual; kolom = prediksi: alligator, lateral, longitudinal, pothole), 1.800 benar dari 2.399:

| Aktual \ Prediksi | Alligator | Lateral | Longitudinal | Pothole |
|---|---|---|---|---|
| Alligator | 218 | 14 | 37 | 66 |
| Lateral | 18 | 337 | 41 | 61 |
| Longitudinal | 101 | 87 | 443 | 76 |
| Pothole | 42 | 34 | 22 | 802 |

Matriks konfusi HOG-SVM (1.651 benar dari 2.399):

| Aktual \ Prediksi | Alligator | Lateral | Longitudinal | Pothole |
|---|---|---|---|---|
| Alligator | 114 | 24 | 88 | 109 |
| Lateral | 32 | 317 | 54 | 54 |
| Longitudinal | 92 | 41 | 531 | 43 |
| Pothole | 86 | 57 | 68 | 689 |

### Validasi silang

`StratifiedGroupKFold` 5 lipatan (seed 42, grup = foto asli) pada data latih + validasi (13.519 potongan dari 2.819 foto asli), lipatan identik untuk kedua model, tanpa data uji. Karena backbone dibekukan, yang divalidasi adalah kepala klasifikasi MobileNetV2 (Dropout 0,30 + Dense softmax, Adam 10⁻³, batch 128, maksimum 5 epoch) di atas embedding 1.280 dimensi.

| Model | Akurasi (rerata ± SD) | F1 makro (rerata ± SD) |
|---|---|---|
| MobileNetV2 | 76,12 ± 1,46% | 73,71 ± 0,98% |
| HOG-SVM | 69,66 ± 0,83% | 65,03 ± 1,49% |

MobileNetV2 lebih tinggi pada kelima lipatan. Pada prediksi out-of-fold, selisih akurasi **6,50 poin** dengan interval kepercayaan 95% bootstrap per foto asli (5.000 pengulangan) **[5,11; 7,88]**, tidak memuat nol.

### Pembahasan

- MobileNetV2 unggul 6,21 poin akurasi pada data uji, tetapi tidak merata: **HOG-SVM lebih baik pada longitudinal cracking** (F1 0,73 berbanding 0,71; recall 0,75 berbanding 0,63).
- Kedua model paling andal pada pothole dan paling lemah pada **alligator cracking** (F1 0,61 dan 0,35). HOG-SVM hampir gagal pada kelas ini. Polanya berupa jaringan garis tepi yang mudah tercampur dengan retak memanjang, retak melintang, atau tepi lubang.
- HOG-SVM cocok sebagai *baseline* cepat atau penyaring awal tanpa GPU; MobileNetV2 lebih tepat bila akurasi diutamakan.

---

## 7. Komponen AI Klasik: A-Star

| Elemen | Rincian |
|---|---|
| Graf | Kota Kendari, jaringan `drive` OSMnx: 13.250 simpul, 30.658 ruas, terhubung lemah |
| Bobot | Panjang ruas (meter) |
| Heuristik | Jarak Haversine (lingkaran besar); tidak pernah melebihi panjang jalan sebenarnya (*admissible*) |
| Pemetaan titik | Tiap titik di-*snap* ke simpul terdekat; jarak snap 2,53–93,11 m (batas 500 m) |
| Urutan kunjungan | *Nearest neighbor* (55 evaluasi kandidat): dari posisi saat ini, A-Star dihitung ke semua titik tersisa dan yang terdekat dipilih |
| Pembanding | Dijkstra pada urutan kunjungan yang sama |
| Pengukuran waktu | Satu kali pemanasan, lima pengulangan, urutan A-Star dan Dijkstra digilir; dilaporkan median |

**Urutan rute:** titik awal → P02 → P01 → P03 → P05 → P04 → P06 → P07 → P08 → P09 → P10.

| Dari | Ke | Jarak (km) | Simpul |
|---|---|---|---|
| Titik awal | P02 | 0,000 | 1 |
| P02 | P01 | 0,899 | 10 |
| P01 | P03 | 2,896 | 26 |
| P03 | P05 | 0,761 | 6 |
| P05 | P04 | 0,192 | 2 |
| P04 | P06 | 0,520 | 6 |
| P06 | P07 | 0,408 | 7 |
| P07 | P08 | 0,247 | 3 |
| P08 | P09 | 0,153 | 4 |
| P09 | P10 | 0,114 | 3 |
| **Total** | | **6,190** | **59** |

| Algoritma | Jarak total | Median waktu komputasi |
|---|---|---|
| **A-Star** | 6,190454 km | **0,001353 s** |
| Dijkstra | 6,190454 km | 0,008094 s |

Jarak identik (selisih 0 km) sesuai sifat optimal A-Star berheuristik *admissible*. A-Star sekitar 5,98 kali lebih cepat, tetapi selisih mutlaknya kecil (sekitar 6,7 milidetik) dan hanya berasal dari satu graf dengan 11 titik. Estimasi waktu tempuh dengan **asumsi** 30 km/jam: 12,38 menit, tanpa kemacetan nyata.

Titik awal dan P02 jatuh pada simpul yang sama, sehingga ruas pertama berjarak 0 km.

---

## 8. Etika dan Keberlanjutan

**Privasi dan perlindungan data.** Citra jalan dapat memuat wajah, pelat kendaraan, atau aktivitas warga, dan citra jalan yang padat dapat mengancam privasi kelompok orang (Franchi dkk., 2025). Bila sistem dipakai pada data lapangan, informasi pribadi harus dikaburkan sebelum disimpan atau dibagikan sesuai **UU No. 27 Tahun 2022** tentang Pelindungan Data Pribadi. Koordinat GPS petugas dan lokasi inspeksi diperlakukan sebagai data terbatas.

**Bias dan keterwakilan data.** Dataset tidak seimbang (pothole 5.980 potongan, alligator 2.236) dan belum tentu mewakili cuaca, pencahayaan, serta jenis perkerasan di Sulawesi Tenggara. Mitigasi: pembagian terstratifikasi per foto asli, bobot kelas, dan pelaporan kinerja per kelas secara terbuka.

**Risiko salah prediksi.** *False negative* (kerusakan berat terbaca ringan) dapat menunda perbaikan; *false positive* menyebabkan kunjungan sia-sia. Alligator cracking adalah kelas yang paling sering salah. Mitigasi: keluaran model hanya mendukung keputusan dan keputusan akhir ada pada petugas.

**Transparansi.** Sumber koordinat survei dan asumsi kecepatan 30 km/jam dinyatakan terang; klaim hanya diajukan untuk hasil yang benar-benar dijalankan. Dataset Roboflow (MIT) dan data OpenStreetMap (ODbL) dipakai sesuai lisensi dan atribusinya.

**Keselarasan dengan SDGs**

| SDG | Target | Kontribusi |
|---|---|---|
| **SDG 9** Industri, inovasi, dan infrastruktur (utama) | 9.1 Infrastruktur berkualitas, andal, dan tangguh | Pengenalan jenis kerusakan otomatis untuk pemeliharaan jalan berbasis data |
| **SDG 11** Kota dan permukiman berkelanjutan | 11.2 Sistem transportasi yang aman dan berkelanjutan | Rute inspeksi lebih efisien di jaringan jalan Kendari |
| **SDG 3** Kehidupan sehat dan sejahtera | 3.6 Pengurangan korban kecelakaan lalu lintas | Pengenalan dini lubang dan retakan yang berpotensi menyebabkan kecelakaan |

Keberlanjutan teknis: seluruh pelatihan dan inferensi berjalan di CPU dengan model ringan, tanpa GPU.

---

## 9. Menjalankan

```bash
pip install -r requirements.txt
streamlit run app.py
```

Pastikan berkas berikut ada: `models/mobilenetv2_final.keras`, `models/hog_svm_final.joblib`, `astar/kendari_road_network.graphml`.

Notebook eksperimen dijalankan di Google Colab dari atas ke bawah (seed 42, CPU-only).

---

## 10. Struktur Repositori

```
.
├── app.py                  aplikasi Streamlit
├── models/                 mobilenetv2_final.keras, hog_svm_final.joblib
├── astar/                  kendari_road_network.graphml
├── Data/                   SUMBER_DATA.md
├── dokumen/                bahan_paper.md, draft paper (PDF)
├── laporan/                tabel, confusion matrix, A-Star vs Dijkstra
├── notebooks/              notebook eksperimen
├── class_names.json
├── experiment_config.json
├── requirements.txt
└── AI_USAGE.md             pernyataan penggunaan AI
```

---

## 11. Dokumen

- [Laporan hasil evaluasi](https://github.com/salsabilahfilsa421-hue/Dashboard_UAS_KB/blob/main/laporan/README.md)
- [Sumber dan metadata data](https://github.com/salsabilahfilsa421-hue/Dashboard_UAS_KB/blob/main/Data/SUMBER_DATA.md)
- [Bahan paper](https://github.com/salsabilahfilsa421-hue/Dashboard_UAS_KB/blob/main/dokumen/bahan_paper.md)
- [Pernyataan penggunaan AI](AI_USAGE.md)

---

## 12. Keterbatasan

1. MobileNetV2 dilatih singkat (lima epoch) dengan **backbone beku**, tanpa augmentasi tambahan dan fine-tuning. Validasi silangnya hanya mencakup kepala klasifikasi di atas embedding beku; epoch terbaik selalu jatuh pada epoch kelima sehingga kepala tersebut mungkin belum konvergen penuh. Belum ada pengulangan pelatihan penuh dengan seed berbeda.
2. Klasifikasi dikerjakan pada **potongan hasil anotasi**, bukan hasil deteksi otomatis.
3. **Titik inspeksi berasal dari survei GPS dan belum terhubung langsung dengan hasil klasifikasi tiap potongan**, karena dataset citra tidak menyertakan koordinat. Waktu tempuh memakai asumsi 30 km/jam tanpa kemacetan nyata.
4. *Nearest neighbor* bersifat heuristik dan tidak menjamin urutan kunjungan terpendek secara global; hanya jalur pada tiap ruas yang dijamin optimal.
5. Dataset belum tentu mewakili kondisi jalan Sulawesi Tenggara.
6. Data inspeksi di Streamlit Community Cloud bersifat sementara.

---

## 13. Pemetaan ke Panduan Proyek

| Komponen wajib | Lokasi |
|---|---|
| 1. Analisis masalah | Bagian 3 |
| 2. Model ML (2 algoritma, split latih/uji, validasi silang, confusion matrix, presisi/recall/F1) | Bagian 4 dan 6 |
| 3. Komponen AI klasik (pencarian A-Star) | Bagian 7 |
| 4. Etika dan keberlanjutan (bias, privasi, risiko, SDGs) | Bagian 8 |
| 5. Aplikasi sederhana | Dashboard Streamlit (bagian 1, 2, dan 9) |
| Draft paper | `dokumen/` |
| Pernyataan penggunaan AI | `AI_USAGE.md` |

---

## 14. Rujukan Utama

- Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). MobileNetV2: Inverted residuals and linear bottlenecks. *CVPR*, 4510–4520. https://doi.org/10.1109/CVPR.2018.00474
- Dalal, N., & Triggs, B. (2005). Histograms of oriented gradients for human detection. *CVPR*, 1, 886–893. https://doi.org/10.1109/CVPR.2005.177
- Hart, P. E., Nilsson, N. J., & Raphael, B. (1968). A formal basis for the heuristic determination of minimum cost paths. *IEEE Transactions on Systems Science and Cybernetics, 4*(2), 100–107. https://doi.org/10.1109/TSSC.1968.300136
- Dijkstra, E. W. (1959). A note on two problems in connexion with graphs. *Numerische Mathematik, 1*(1), 269–271. https://doi.org/10.1007/BF01386390
- Boeing, G. (2017). OSMnx: New methods for acquiring, constructing, analyzing, and visualizing complex street networks. *Computers, Environment and Urban Systems, 65*, 126–139. https://doi.org/10.1016/j.compenvurbsys.2017.05.004
- Arya, D., Maeda, H., Ghosh, S. K., Toshniwal, D., & Sekimoto, Y. (2024). RDD2022: A multi-national image dataset for automatic road damage detection. *Geoscience Data Journal, 11*(4), 846–862. https://doi.org/10.1002/gdj3.260
- Kantor. (2023). *Road Damage Indonesia* (versi 2) [Dataset]. Roboflow Universe. https://universe.roboflow.com/kantor-uskvs/road-damage-indonesia/dataset/2
- Muhamad, N. (2025, 7 Desember). Sebaran jalan kabupaten/kota RI yang rusak berat pada 2024. *Databoks Katadata*.
- Republik Indonesia. (2022). *Undang-Undang Nomor 27 Tahun 2022 tentang Pelindungan Data Pribadi.*

Dashboard : 
https://dashboardkerusakanjalansulawesitenggara.streamlit.app/
