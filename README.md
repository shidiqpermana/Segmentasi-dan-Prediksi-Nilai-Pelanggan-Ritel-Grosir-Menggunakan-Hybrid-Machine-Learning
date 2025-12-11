# Wholesale Customers ML Analysis - Streamlit App

Aplikasi Streamlit untuk analisis dataset Wholesale Customers menggunakan 3 model machine learning: ANN, KNN, dan K-Means.

## Fitur

### 🧠 ANN (Artificial Neural Network)
- Load Data & EDA Singkat
- Preprocessing (Encoding & Scaling)
- Definisi Model (Arsitektur yang dapat dikustomisasi)
- Training Process
- Visualisasi Grafik (Loss/Accuracy)
- Evaluasi Akhir dengan confusion matrix dan feature importance

### 🔍 KNN (K-Nearest Neighbors)
- Load Data → Split → Scale
- Cari K Optimal menggunakan cross-validation
- Evaluasi dengan classification report dan confusion matrix
- Prediksi Baru untuk data input pengguna

### 🎯 K-Means Clustering
- Penjelasan Dataset dan Preprocessing
- Analisis Grafik Elbow dan Silhouette Score untuk pemilihan k
- Visualisasi PCA Cluster
- Tabel Profiling Cluster dan Interpretasi Bisnisnya
- Rekomendasi Strategi untuk setiap segmen

## Instalasi

1. Install dependencies:
```bash
pip install -r requirements.txt
```

## Menjalankan Aplikasi

```bash
streamlit run app.py
```

Aplikasi akan terbuka di browser default pada `http://localhost:8501`

## Struktur File

- `app.py` - Main Streamlit application dengan model selection
- `ann_model.py` - Implementasi ANN
- `knn_model.py` - Implementasi KNN
- `kmeans_model.py` - Implementasi K-Means
- `Wholesale customers data.csv` - Dataset
- `requirements.txt` - Dependencies

## Dataset

Dataset Wholesale Customers berisi:
- **Channel**: 1 = Horeca (Hotel/Restaurant/Cafe), 2 = Retail
- **Region**: 1 = Lisbon, 2 = Oporto, 3 = Other
- **Features Numerik**: Fresh, Milk, Grocery, Frozen, Detergents_Paper, Delicassen

## Penggunaan

1. Jalankan aplikasi dengan `streamlit run app.py`
2. Pilih model yang ingin digunakan dari sidebar
3. Ikuti langkah-langkah yang ditampilkan untuk setiap model
4. Untuk KNN dan ANN, Anda dapat melakukan prediksi dengan data baru
5. Untuk K-Means, analisis cluster dan rekomendasi strategi akan ditampilkan

