# Laporan Hasil Evaluasi

Disusun dari keluaran tersimpan notebook penelitian (2.399 data uji).

![Confusion matrix](figures/confusion_matrix.png)

![Perbandingan model](figures/model_comparison.png)

![A-Star vs Dijkstra](figures/astar_vs_dijkstra.png)

Catatan:
- Precision, recall, dan F1 pada tabel perbandingan adalah rata-rata tertimbang, kecuali yang bertanda macro.
- Waktu inferensi tidak sebanding langsung: HOG-SVM belum termasuk ekstraksi fitur (113,83 detik untuk seluruh 15.918 potongan).
- Waktu rute adalah median lima pengulangan pada satu graf dengan 11 titik.
