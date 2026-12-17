# 🎓 Sistem Prediksi Status Akademik & Kelulusan Mahasiswa

Aplikasi web berbasis **Data Mining (Supervised Classification)** untuk memprediksi potensi status akademik mahasiswa (**Dropout**, **Enrolled**, atau **Graduate**) serta membandingkan performa beberapa algoritma klasifikasi. Proyek ini dibuat sebagai bagian dari Tugas Akhir mata kuliah Data Mining.

## 🌐 Demo Aplikasi
* **Live App (Streamlit Community Cloud):** https://student-dropout-prediction-app-jnw3lrffaaekcukmvwarld.streamlit.app/

---

## 📊 Sumber Dataset
* **Sumber:** UCI Machine Learning Repository (*Predict Students' Dropout and Academic Success*)
* **ID Dataset:** 697
* **Link Dataset:** https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success
* **Target Kelas:** `Dropout` (0), `Enrolled` (1), `Graduate` (2)

---

## 🤖 Algoritma & Metodologi
1. **Preprocessing Data:** Pembersihan data, *encoding* label target, pembagian data latih dan data uji (*train-test split*), serta penanganan ketidakseimbangan kelas menggunakan **SMOTE**.
2. **Pemodelan Klasifikasi:**
   * **Random Forest** (dengan *Hyperparameter Tuning* menggunakan `GridSearchCV` — model rekomendasi)
   * **XGBoost**
   * **Decision Tree**
3. **Evaluasi Model:** Perbandingan metrik akurasi dan *feature importance* untuk melihat 10 faktor paling berpengaruh terhadap kelulusan/dropout mahasiswa.

---

## 📂 Struktur File Repository
```text
├── 01_preprocessing.ipynb      # Notebook Google Colab: preprocessing & SMOTE
├── 02_modeling.ipynb           # Notebook Google Colab: pelatihan, tuning, & evaluasi model
├── app.py                      # Script utama aplikasi web Streamlit
├── requirements.txt            # Daftar library Python yang dibutuhkan
├── README.md                   # Dokumentasi proyek
├── model_rf_tuned.pkl          # Model Random Forest hasil tuning
├── model_xgboost.pkl           # Model XGBoost
├── model_dt.pkl                # Model Decision Tree
├── feature_columns.pkl         # Daftar urutan kolom fitur
├── feature_medians.pkl         # Nilai median fitur untuk default input manual
├── hasil_perbandingan.csv      # Tabel ringkasan performa ketiga model
└── sample_uji.csv              # Contoh dataset uji untuk fitur Batch Prediction (Upload CSV)
```

---

## ✨ Fitur Aplikasi
* **Tab 1 — Simulasi Prediksi Mahasiswa:**
  * **Input Manual (1 Mahasiswa):** Memasukkan profil dan capaian akademik mahasiswa untuk melihat prediksi status beserta grafik probabilitasnya.
  * **Upload File CSV (Batch Prediction):** Memprediksi banyak data mahasiswa sekaligus (misalnya menggunakan `sample_uji.csv`) dan mengunduh hasilnya dalam format CSV.
* **Tab 2 — Perbandingan Performa Model:**
  * Tabel dan grafik perbandingan akurasi antara Random Forest, XGBoost, dan Decision Tree.
  * Grafik **10 Faktor Paling Berpengaruh (*Feature Importance*)** dari model Random Forest.

---

## 🚀 Cara Menjalankan Secara Lokal
1. *Clone* repository ini:
   ```bash
   git clone [https://github.com/](https://github.com/)[username-kamu]/student-dropout-prediction-app.git
   cd student-dropout-prediction-app
   ```
2. Pastikan menggunakan **Python 3.11** (agar kompatibel dengan `scikit-learn==1.6.1`).
3. Instal semua dependensi:
   ```bash
   pip install -r requirements.txt
   ```
4. Jalankan aplikasi Streamlit:
   ```bash
   streamlit run app.py
   ```
