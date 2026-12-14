ROAD DAMAGE INTELLIGENCE — PAKET DEPLOY STREAMLIT

ISI PROYEK
- app.py
- integrasi.py (tingkat keparahan dan A-Star berbobot hasil klasifikasi ML)
- requirements.txt (sudah ditambahkan TensorFlow dan Keras)
- models/mobilenetv2_final.keras
- models/hog_svm_final.joblib
- astar/kendari_road_network.graphml
- class_names.json
- experiment_config.json
- data/ dibuat otomatis oleh aplikasi saat pertama dijalankan

DEPLOY KE STREAMLIT COMMUNITY CLOUD
1. Ekstrak ZIP ini di komputer.
2. Buat repository GitHub baru.
3. Upload seluruh ISI folder road_damage_dashboard ke repository (jangan upload ZIP sebagai satu file).
4. Pastikan file app.py berada di root repository, sejajar dengan requirements.txt.
5. Buka https://share.streamlit.io/ lalu pilih repository tersebut.
6. Main file path: app.py.
7. Pada Advanced settings, pilih Python 3.11.
8. Klik Deploy dan tunggu proses instalasi dependensi selesai.

INTEGRASI ML DAN A-STAR
- Setiap jenis kerusakan punya warna sendiri pada peta (integrasi.py, CLASS_STYLE):
    Merah  : pothole (lubang)
    Kuning : alligator cracking (retak kulit buaya)
    Hijau  : longitudinal cracking (retak memanjang)
    Ungu   : lateral cracking (retak melintang)
- Kelas juga diubah menjadi tingkat keparahan (CLASS_SEVERITY) untuk bobot A-Star:
    Kritis 3 : pothole | Parah 2 : alligator cracking | Ringan 1 : retak memanjang/melintang
- Peta: titik diwarnai per jenis kerusakan, lengkap dengan legenda.
- A-Star: tiap titik rusak dipetakan ke ruas jalan terdekat. Biaya ruas =
  panjang x (1 + k x bobot keparahan), k diatur di halaman Optimasi Rute
  A-Star (k = 0 berarti A-Star murni jarak).
- Urutan kunjungan dapat memprioritaskan kerusakan yang lebih berat.
- Sidebar "Model acuan peta & rute" memilih MobileNetV2 atau HOG-SVM sebagai
  sumber keparahan, sehingga rute kedua model dapat dibandingkan.
- Untuk mengubah warna atau kriteria keparahan, edit CLASS_STYLE, SEVERITY,
  dan CLASS_SEVERITY di integrasi.py.
- Pemetaan titik ke ruas memakai ruas jalan terdekat dari koordinat GPS.
- pyarrow dipin ke 21.0.0 karena pyarrow terbaru tidak kompatibel dengan numpy 1.26.4.

CATATAN PENTING
- Jangan menghapus folder models/ atau astar/.
- Jangan mengganti nama file model maupun GraphML.
- TensorFlow 2.21.0 dan Keras 3.15.1 ditambahkan karena app.py memuat model .keras.
- SQLite dibuat otomatis di data/road_damage.db. Penyimpanan lokal Streamlit Community Cloud bersifat sementara; data inspeksi dapat hilang ketika instance dibangun ulang atau dihentikan. Untuk penyimpanan permanen, pindahkan database ke layanan database eksternal.
- File GraphML sekitar 12.8 MB dan model MobileNetV2 sekitar 9.7 MB; keduanya masih di bawah batas ukuran satu file GitHub 100 MB.
- Jika instalasi gagal, buka Manage app > Logs dan periksa pesan error paling awal.

JALANKAN LOKAL
python -m pip install -r requirements.txt
python -m streamlit run app.py
