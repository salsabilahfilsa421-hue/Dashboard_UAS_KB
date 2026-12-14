ROAD DAMAGE INTELLIGENCE — PAKET DASHBOARD STREAMLIT
====================================================

ISI PROYEK
- app.py
- requirements.txt
- models/mobilenetv2_final.keras
- models/hog_svm_final.joblib
- astar/kendari_road_network.graphml
- class_names.json
- experiment_config.json
- .streamlit/config.toml
- data/ dibuat otomatis saat aplikasi pertama dijalankan

FITUR
1. Overview sistem dan ringkasan inspeksi.
2. AI Detection: unggah foto, pilih crop persegi, masukkan koordinat GPS,
   lalu bandingkan prediksi MobileNetV2 dan HOG-SVM.
3. Peta Kerusakan: tampilkan catatan inspeksi yang tersimpan.
4. Optimasi Rute A-Star:
   - pilih sumber label prediksi (MobileNetV2 atau HOG-SVM);
   - filter kelas prediksi yang menjadi kandidat titik tujuan;
   - pilih titik awal dan tujuan;
   - hitung setiap lintasan menggunakan A-Star pada jaringan jalan Kendari.
5. Database Inspeksi: lihat dan unduh catatan sebagai CSV.
6. Etika & SDGs: bias data, privasi, risiko salah prediksi, mitigasi, SDG 9
   dan SDG 11.
7. Informasi Model dan status metadata cross-validation.

CATATAN METODOLOGI
- MobileNetV2 menggunakan input RGB 224x224, resize bilinear TensorFlow,
  lalu mobilenet_v2.preprocess_input.
- HOG-SVM menggunakan grayscale 128x128, HOG 9 orientasi, cell 8x8,
  block 2x2, StandardScaler, dan LinearSVC.
- Crop inferensi dibatasi persegi untuk mendekati bentuk adaptive crop
  pada data pelatihan. Pengguna perlu memilih area kerusakan beserta
  sedikit konteks di sekitarnya.
- Kelas prediksi dipakai untuk memfilter kandidat titik inspeksi. A-Star
  kemudian menghitung lintasan di jaringan jalan. Filter kelas bukan
  penilaian tingkat keparahan kerusakan.
- Urutan kunjungan multi-titik menggunakan nearest-neighbor greedy;
  setiap ruas antartitik dihitung dengan A-Star. Ini bukan jaminan optimum
  global untuk persoalan TSP.
- Jaringan jalan pada paket ini hanya mencakup area Kendari. Catatan GPS
  di luar cakupan tersebut tidak digunakan untuk perhitungan rute.
- Estimasi waktu menggunakan kecepatan asumsi pengguna, bukan data lalu
  lintas real-time.
- Foto unggahan tidak disimpan oleh fungsi database; aplikasi menyimpan
  nama file, koordinat, prediksi, skor output MobileNetV2, dan catatan.
  Tetap hindari data foto atau lokasi yang bersifat pribadi/sensitif.

PENTING: STATUS MODEL DAN CROSS-VALIDATION
Artefak model dalam ZIP ini merupakan model yang diekspor sebelum
eksperimen StratifiedGroupKFold 5-Fold dijalankan. Karena itu:
1. Jalankan notebook revisi CV sampai selesai.
2. Pastikan hasil CV dan evaluasi test set independen berhasil dibuat.
3. Ganti file berikut dengan artefak terbaru dari notebook:
   - models/mobilenetv2_final.keras
   - models/hog_svm_final.joblib
   - class_names.json
   - experiment_config.json
4. Periksa halaman Informasi Model. Status cross-validation harus terbaca
   dari konfigurasi terbaru sebelum mengklaim dashboard memakai model
   final hasil cross-validation.

JALANKAN LOKAL
1. Ekstrak ZIP.
2. Masuk ke folder road_damage_dashboard.
3. Buat environment Python 3.11.
4. Jalankan:
   python -m pip install -r requirements.txt
   python -m streamlit run app.py

DEPLOY KE STREAMLIT COMMUNITY CLOUD
1. Buat repository GitHub baru.
2. Upload seluruh isi folder road_damage_dashboard ke root repository,
   bukan ZIP sebagai satu file.
3. Pastikan app.py sejajar dengan requirements.txt.
4. Buka https://share.streamlit.io/ dan pilih repository.
5. Main file path: app.py.
6. Pilih Python 3.11 pada Advanced settings jika opsi tersedia.
7. Deploy dan periksa Logs jika instalasi gagal.

PENYIMPANAN
Database SQLite dibuat otomatis di data/road_damage.db. Penyimpanan lokal
Streamlit Community Cloud dapat bersifat sementara saat instance dibangun
ulang atau dihentikan. Untuk penyimpanan permanen, gunakan database eksternal
dan atur aksesnya dengan aman.
