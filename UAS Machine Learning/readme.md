# 🖊️ Klasifikasi Pensil Mekanik vs Pensil Kayu

Proyek machine learning dan deep learning untuk mengklasifikasikan gambar pensil menjadi dua kategori: **Pensil Mekanik** dan **Pensil Kayu**. Proyek ini membandingkan performa enam model — tiga model Machine Learning klasik dan tiga arsitektur Deep Learning — menggunakan fitur HOG dan transfer learning.

---

## 📁 Struktur Dataset

Dataset berisi gambar dua kelas:
- `pensil_mekanik/`
- `pensil_kayu/`

Dataset dibagi dengan rasio **70% Train / 15% Validasi / 15% Test** menggunakan `splitfolders`. Data latih diperbanyak dengan augmentasi (rotasi, flip, zoom, brightness) dan diseimbangkan antar kelas.

---

## ⚙️ Cara Menjalankan Program

### Prasyarat

Pastikan lingkungan yang digunakan adalah **Google Colab** dengan akses ke Google Drive.

### 1. Install Dependensi

```bash
pip install tensorflow split-folders scikit-learn scikit-image opencv-python matplotlib seaborn
```

### 2. Mount Google Drive

```python
from google.colab import drive
drive.mount('/content/drive')
```

Pastikan dataset berada di path:
```
/content/drive/MyDrive/Dataset/
├── pensil_mekanik/
└── pensil_kayu/
```

### 3. Jalankan Notebook Secara Berurutan

Jalankan setiap sel notebook `UAS_ML_Final.ipynb` dari atas ke bawah dengan urutan:

| Langkah | Deskripsi |
|---------|-----------|
| **1** | Split dataset (train/val/test) |
| **2** | Augmentasi data latih |
| **3** | Balancing kelas |
| **4** | Ekstraksi fitur HOG + persiapan generator Deep Learning |
| **5** | Pelatihan model ML (SVM, Random Forest, KNN) |
| **6** | Pelatihan model DL (Custom CNN, MobileNetV2, ResNet50) |
| **7** | Evaluasi & visualisasi hasil |

---

## 📊 Hasil Utama Model

### Model Machine Learning (Fitur HOG)

| Model | Metode Fitur | Keterangan |
|-------|-------------|------------|
| **SVM** | HOG + kernel RBF | Model klasik berbasis margin |
| **Random Forest** | HOG + 100 estimator | Ensemble berbasis pohon keputusan |
| **KNN** | HOG + k=5 | Klasifikasi berbasis kemiripan tetangga |

### Model Deep Learning

| Model | Arsitektur | Metode |
|-------|-----------|--------|
| **Custom CNN** | 2 Conv Layer + Dense | Dilatih dari awal |
| **MobileNetV2** | Transfer Learning (ImageNet) | Base layer dibekukan |
| **ResNet50** | Transfer Learning (ImageNet) | Base layer dibekukan |

### Visualisasi yang Dihasilkan

- **Confusion Matrix** — untuk semua 6 model
- **Classification Report** — precision, recall, F1-score per kelas
- **Kurva Akurasi & Loss** — training vs validasi (khusus MobileNetV2)
- **Grad-CAM** — peta perhatian visual model MobileNetV2 pada area yang diprediksi

> 📌 **Catatan:** Model MobileNetV2 menunjukkan performa terbaik di antara model Deep Learning berdasarkan akurasi validasi, dengan early stopping pada `patience=3` untuk mencegah overfitting. Model terbaik disimpan otomatis ke file `.h5`.

---

## 🛠️ Teknologi yang Digunakan

- **Python** — Google Colab
- **TensorFlow / Keras** — Deep Learning
- **Scikit-learn** — Machine Learning & Evaluasi
- **Scikit-image** — Ekstraksi fitur HOG
- **OpenCV** — Pemrosesan gambar & Grad-CAM
- **Matplotlib / Seaborn** — Visualisasi