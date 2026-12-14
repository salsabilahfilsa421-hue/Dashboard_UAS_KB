# Hasil Evaluasi

Disusun dari keluaran tersimpan notebook penelitian (2.399 data uji).

![Confusion matrix](figures/confusion_matrix.png)

![Perbandingan model](figures/model_comparison.png)

![A-Star vs Dijkstra](figures/astar_vs_dijkstra.png)

Catatan:
- Precision, recall, dan F1 pada tabel perbandingan adalah rata-rata tertimbang, kecuali yang bertanda macro.
- Waktu inferensi tidak sebanding langsung: HOG-SVM belum termasuk ekstraksi fitur (124,56 detik untuk seluruh 15.918 potongan).
- Waktu rute adalah median lima pengulangan pada satu graf (13.250 node) dengan 11 titik.
- Validasi silang 5-fold per foto asli: MobileNetV2 76,12 ± 1,46% dan HOG-SVM 69,66 ± 0,83% (lihat `cross_validation.csv`).
