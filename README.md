# TrashCAN Vision Studio — YOLOv8-Seg

**Segmentasi Instans Sampah Bawah Laut yang Berpotensi Membahayakan Penyelam Menggunakan YOLOv8-Seg pada Dataset TrashCAN-Instance**

Noor Khalisa · UAS Pengolahan Citra Digital · Teknologi Informasi, Universitas Lambung Mangkurat.

## Tujuan

Mengidentifikasi secara visual objek tali (`trash_rope`) dan jaring (`trash_net`) pada citra bawah laut menggunakan segmentasi instans. Prototipe Streamlit menampilkan mask, prediksi, fitur bentuk, dan evaluasi terhadap anotasi acuan jika tersedia. Prototipe ini bukan alat penilaian risiko keselamatan penyelam.

## Struktur repository

```text
trashcan-yolov8-seg/
├── README.md
├── app.py
├── requirements.txt
├── JALANKAN_STREAMLIT.bat
├── .streamlit/config.toml
├── .gitignore
├── .gitattributes
├── best_E1.pt ... best_E5.pt
├── notebooks/Notebook_TrashCAN_Final_UAS.ipynb
└── results/
    ├── comparison_five_experiments_validation.csv
    ├── comparison_five_experiments_per_class_validation.csv
    ├── ranking_five_experiments_validation.csv
    ├── final_dataset_summary.csv
    ├── source_split_summary.csv
    ├── augmented_pool_split_summary.csv
    └── evaluation_final_E4/
```

Bobot setiap eksperimen harus sesuai dengan namanya. E4 adalah pilihan utama. `best.pt` lama adalah duplikat E1 dan tidak digunakan. Bobot E5 dilacak menggunakan Git LFS. Apabila nama berkas berakhiran `(1)`, versi aplikasi terbaru juga dapat membacanya.

## Dataset dan metode

- Sumber: [TrashCan 1.0 (versi Instance)](https://doi.org/10.13020/g1gx-y834), [halaman laboratorium](https://irvlab.cs.umn.edu/resources/trashcan). Unduh dari sumber resmi dan ikuti ketentuan penggunaannya.
- Dari 4.991 citra sumber hasil audit, terdapat 214 citra positif dan 4.777 negatif. Pool augmentasi dibentuk sebelum pembagian berdasarkan kelompok video. Semua versi satu sumber mengikuti subset induknya; audit tidak menemukan irisan video/parent antarsubset.
- Training: 3.000 berkas (2.760 positif, 240 negatif); validation: 958 citra; test: 440 citra. Validation dan test menggunakan view 00; E5 memakai CLAHE pada training dan validation.
- Anotasi COCO dikonversi ke poligon YOLO. Model menghasilkan mask per instans untuk evaluasi dan ekstraksi fitur bentuk (area, keliling, rasio aspek).

## Hasil eksperimen

| Eksperimen | Model / konfigurasi | Mask mAP50 validation (%) | Mask mAP50–95 validation (%) |
|---|---|---:|---:|
| E1 | YOLOv8n-Seg 640 | 13,0070 | 5,0629 |
| E2 | YOLOv8n-Seg 960 | 12,9392 | 3,9691 |
| E3 | YOLOv8s-Seg 640 | 11,2845 | 5,1607 |
| E4 | YOLOv8s-Seg 640 tanpa Mosaic | 19,0131 | 8,7328 |
| E5 | E4 + CLAHE | 12,3126 | 4,3215 |

Hasil asli validasi tersimpan pada `results/comparison_five_experiments_validation.csv`.

E4 dipilih berdasarkan mask mAP50–95 validation. Pada 440 citra test, mask mAP50 = 24,3653% dan mask mAP50–95 = 7,7644% (evaluasi instans, confidence minimum 0,001).

| Kelas | Precision piksel | Recall piksel | IoU piksel | Dice |
|---|---:|---:|---:|---:|
| Tali | 0,33% | 1,11% | 0,26% | 0,51% |
| Jaring | 32,64% | 61,16% | 27,04% | 42,57% |

Evaluasi agregat piksel menggunakan confidence 0,25. Rata-rata waktu inferensi per citra CPU dari pengujian piksel adalah 502,99 ms. Hasil lebih baik untuk jaring daripada tali, tetapi kesalahan prediksi masih besar. E1 pernah dievaluasi pada test sebagai evaluasi pendahuluan; independensi holdout akhir terbatas. E2 juga berbeda dalam batch dan versi training sehingga perbandingan bukan isolasi resolusi murni.

Ringkasan dan rincian evaluasi akhir tersimpan pada `results/evaluation_final_E4/`.

### Contoh hasil visual

Visualisasi hasil dapat dilihat pada subfolder `report_visualizations/` dan `poster/` dalam `results/evaluation_final_E4/`.

Contoh jaring terbaik pada test memiliki IoU 87,68% dan Dice 93,44%; angka ini bukan nilai agregat test. Citra sumber: TrashCan 1.0. Visualisasi penelitian berasal dari hasil eksekusi notebook.

## Menjalankan GUI secara lokal (Windows)

Gunakan Python 3.10 atau 3.11. Buka terminal pada folder repository.

```powershell
py -3.10 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Jika Python 3.11 yang tersedia, ganti `py -3.10` menjadi `py -3.11`. Versi Ultralytics mengikuti evaluasi E4; versi dependensi lain adalah konfigurasi instalasi yang disarankan, belum dikunci terhadap lingkungan asli GUI.

Jika mengambil repository menggunakan Git, pastikan Git LFS tersedia:

```powershell
git lfs install
git lfs pull
```

Pastikan `best_E1.pt` sampai `best_E5.pt` tersedia di folder utama. Aplikasi memilih E4 secara default jika bobotnya tersedia. CSV `comparison_five_experiments_per_class_validation.csv` dapat diletakkan di `results/` atau folder utama.

Jalankan:

```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

Unggah citra JPG/JPEG/PNG. Untuk evaluasi piksel per citra, unggah pula label YOLO-Seg `.txt` dengan nama dasar yang sama. Citra dan label dapat diambil dari pasangan `images/test` dan `labels/test` pada dataset hasil penelitian. Pengaturan E4: resolusi 640, confidence 0,25. GUI juga dapat membandingkan E1–E5, menampilkan fitur bentuk, dan mengunduh hasil. Gunakan pasangan citra dan anotasi yang benar. Performa GUI dihitung per citra dan tidak sama dengan mAP dataset.

## Notebook dan reproduksi

Buka `notebooks/TrashCAN_Final_UAS.ipynb` di Google Colab. Notebook menyimpan kode E1–E5, audit data, evaluasi akhir, serta output historis; tidak perlu menjalankan ulang hanya untuk membaca hasilnya.

Untuk eksekusi, siapkan data TrashCAN versi Instance di `MyDrive/TrashCAN/instance_version` dengan struktur `train/`, `val/`, `instances_train_trashcan.json`, dan `instances_val_trashcan.json`. Sesuaikan path jika lokasi berbeda. Bagian 0 dan 25–26 memerlukan file hasil asli dari `MyDrive/TrashCAN_YOLO_PCD_AUG_ALL_GROUP_SPLIT` (lihat daftar file pada sel bagian 0), dan bagian visualisasi tertentu juga membutuhkan bobot model serta gambar. Sel historis dilindungi `JALANKAN_HISTORI`; aktifkan hanya untuk reproduksi yang disengaja, dengan memeriksa setiap path, konfigurasi, dependensi, dan folder output terlebih dahulu. Notebook historis bukan skrip Run All yang mandiri: beberapa sel memakai direktori eksperimen yang ditetapkan secara eksplisit dan versi runtime berbeda. Dataset lengkap dan manifest tidak perlu diunggah. Folder `results/` ditujukan untuk hasil asli evaluasi dari Google Drive. Notebook memuat hasil eksekusi historis, bukan pengganti seluruh berkas sumber yang diperlukan untuk reproduksi.

## Batasan

Aplikasi adalah prototipe edukasi untuk analisis citra, bukan sistem keselamatan penyelaman. Confidence bukan tingkat bahaya. Tidak terdeteksinya objek tidak membuktikan ketiadaan objek. Gunakan dataset dan bobot sesuai ketentuan lisensi sumber; repository tidak mengubah hak atas dataset atau pustaka pihak ketiga.
