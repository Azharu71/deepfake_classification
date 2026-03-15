# Deepfake Detection dengan ResNet50

Proyek ini adalah implementasi model _Deep Learning_ untuk mendeteksi gambar _Deepfake_ (Real vs Fake) menggunakan arsitektur **ResNet50** yang telah dilatih sebelumnya (pre-trained) pada dataset ImageNet. Proyek ini dibangun menggunakan **TensorFlow** dan **Keras**.

Proyek ini dikembangkan di lingkungan Google Colab (seperti terlihat pada file `.ipynb`) dan dikonversi menjadi file Python standar.

Merupakan proyek dari tugas akhir praktikum Pengolahan sinyal digital berupa responsi.

## 🚀 Fitur Utama

1. **Otomasi Unduh Dataset**: Skrip secara otomatis mengunduh dataset dari Google Drive dan mengekstraknya menggunakan `gdown`.
2. **Transfer Learning dengan ResNet50**: Memanfaatkan model _pre-trained_ ResNet50 untuk ekstraksi fitur (feature extraction). Sebagian layer awal dibekukan (_frozen_), sementara layer yang lebih dalam (termasuk Batch Normalization) dilatih ulang (_fine-tuned_).
3. **Augmentasi Data**: Termasuk penerapan `ImageDataGenerator` untuk memanipulasi gambar saat proses training (rescale, zoom, horizontal flip) demi mengurangi potensi _overfitting_.
4. **Evaluasi Model Komprehensif**: Terintegrasi evaluasi performa model menggunakan visualisasi grafik History Training (Loss dan Accuracy), Visualisasi Klasifikasi Report dari `scikit-learn`, serta Confusion Matrix berbasis `seaborn`.

## 🛠️ Persyaratan

Sebelum menjalankan skrip atau notebook, pastikan Anda telah menginstal paket library yang diperlukan. Anda dapat menginstalnya dengan menjalankan perintah berikut:

```bash
pip install -r requirements.txt
```

## 💻 Cara Menjalankan

### Menggunakan Python Script

1. Clone repositori ini ke komputer Anda.
   ```bash
   git clone <URL_REPOSITORY_ANDA>
   cd <NAMA_FOLDER_REPOSITORY>
   ```
2. Jalankan skrip Python:
   ```bash
   python responsi.py
   ```
   > **Catatan:** Skrip `responsi.py` akan otomatis mengunduh dataset (sekitar file .zip dari GDrive), mengekstrak ke folder `Dataset1/`, serta melatih model dan menyelediki metrik evaluasinya. Sangat disarankan untuk menjalankannya pada sistem dengan GPU atau menggunakan Google Colab jika resource komputer tidak memadai.

### Menggunakan Jupyter Notebook / Google Colab

1. Anda dapat mengimpor atau mengunggah file `Responsi.ipynb` langsung ke [Google Colab](https://colab.research.google.com/).
2. Jalankan cell secara berurutan.

## 🧠 Arsitektur Model Modifikasi (Fine-Tuning)

Model ResNet50 standar ditambahkan dengan **classification head** khusus:

- `GlobalAveragePooling2D()`: Untuk menyederhanakan data dari konvolusi sebelumnya.
- `Dense(512, activation='relu')`: Hidden layer tambahan agar model mampu mengenali pola kompleks (deepfake).
- `Dropout(0.3)`: Regulasi untuk menghindari overfitting.
- `Dense(256, activation='relu')`: Hidden layer kedua.
- `Dense(1, activation='sigmoid')`: Output klasifikasi biner, dengan keluaran berupa peluang di mana _0_ (Real) dan _1_ (Fake).

Optimalisasi pada kompilasi model memanfaatkan:

- **Optimizer**: `Adam` (Learning Rate = `0.00001`)
- **Loss Function**: `binary_crossentropy`
- **Callbacks**: `ModelCheckpoint` untuk menyimpan model terbaik dan `EarlyStopping` (patience=5) untuk menghentikan loop pelatihan jika model sudah mencapai kualitas maksimum (menghindari waktu terbuang / overfitting).

## 📈 Evaluasi

Di akhir epoch, skrip akan menampilkan laporan komprehensif metrik evaluasi seperti:

- **Akurasi & Loss Testing**
- **Classification Report** (Precision, Recall, F1-Score)

  ![Classification Report](doc/classification_report.png)

- **Confusion Matrix** (visualisasi _heatmap_ oleh Seaborn)

  ![Confusion Matrix](doc/confussion_matrix.png)

- Memvisualisasikan perbandingan label prediksi dengan label aktual pada sampel data _testing_.

  ![Result Sample](doc/result_sample.png)

# Documented by gemini
