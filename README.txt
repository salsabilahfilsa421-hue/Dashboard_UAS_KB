ROAD DAMAGE INTELLIGENCE — PAKET DEPLOY STREAMLIT

ISI PROYEK
- app.py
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
