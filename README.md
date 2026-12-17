# 🎓 Sistem Prediksi Status Akademik & Kelulusan Mahasiswa

Aplikasi web interaktif berbasis **Data Mining (Supervised Machine Learning - Multiclass Classification)** untuk memprediksi status akademik mahasiswa (**Dropout**, **Enrolled**, atau **Graduate**) serta membandingkan performa algoritma klasifikasi.

> **Demo Aplikasi (Streamlit):** *(https://student-dropout-prediction-app-jnw3lrffaaekcukmvwarld.streamlit.app/)*

---

## 📌 Latar Belakang & Tujuan
Fenomena *student dropout* (putus kuliah) berdampak besar terhadap keberhasilan studi mahasiswa dan institusi pendidikan. Proyek ini bertujuan untuk:
1. Membangun model klasifikasi *multiclass* guna memprediksi potensi status akhir mahasiswa secara dini.
2. Membandingkan performa tiga algoritma klasifikasi: **Random Forest**, **XGBoost**, dan **Decision Tree**.
3. Menyediakan antarmuka web interaktif untuk simulasi prediksi data mahasiswa baru (input manual maupun *batch* CSV).

---

## 📂 Dataset
* **Sumber:** UCI Machine Learning Repository (*Predict Students' Dropout and Academic Success*)
* **Jumlah Data:** 4.424 baris data mahasiswa
* **Target Kelas:**
  * `0` — **Dropout** (Putus Kuliah)
  * `1` — **Enrolled** (Masih Aktif Kuliah)
  * `2` — **Graduate** (Lulus)

---

## ⚙️ Metodologi & Alur Proyek
1. **Preprocessing Data (`01_preprocessing.ipynb`)**
   * Pembersihan nama kolom dan *Label Encoding* pada variabel target.
   * Pembagian data menjadi 80% data latih (*train*) dan 20% data uji (*test*) menggunakan *stratified split*.
   * Penanganan ketidakseimbangan kelas (*class imbalance*) pada data latih menggunakan **SMOTE**.
2. **Pemodelan & Evaluasi (`02_modeling.ipynb`)**
   * Pelatihan dan perbandingan 3 algoritma: **Random Forest**, **XGBoost**, dan **Decision Tree**.
   * Evaluasi menggunakan *Accuracy*, *Classification Report*, *Confusion Matrix*, *5-Fold Cross Validation*, dan *Feature Importance*.
   * Optimasi model terbaik (*Random Forest*) menggunakan **GridSearchCV** (*Hyperparameter Tuning*).
3. **Deployment (`app.py`)**
   * Penyimpanan artefak model menggunakan `joblib` (`.pkl`).
   * Pembuatan aplikasi web dengan **Streamlit** dan *hosting* gratis melalui **Streamlit Community Cloud**.

---

## 🚀 Fitur Aplikasi Web
* **Tab 1 — Simulasi Prediksi Mahasiswa:**
  * *Input Manual:* Memasukkan data akademik 1 mahasiswa untuk melihat hasil prediksi dan grafik probabilitas tiap kelas.
  * *Upload CSV (Batch Prediction):* Mengunggah file CSV (seperti `sample_uji.csv`) untuk memprediksi banyak data sekaligus dan mengunduh hasilnya.
* **Tab 2 — Perbandingan Performa Model:**
  * Tabel & grafik batang perbandingan akurasi antar-algoritma.
  * Visualisasi 10 fitur paling berpengaruh (*Feature Importance* dari Random Forest).

---

## 🗂️ Struktur File Repository
* `app.py` — Kode utama aplikasi web Streamlit
* `requirements.txt` — Daftar *library* Python yang dibutuhkan
* `model_rf_tuned.pkl` — Model Random Forest hasil *hyperparameter tuning*
* `model_xgboost.pkl` — Model XGBoost
* `model_dt.pkl` — Model Decision Tree
* `feature_columns.pkl` — Urutan nama kolom fitur
* `feature_medians.pkl` — Nilai median tiap fitur (nilai *default* input manual)
* `hasil_perbandingan.csv` — Tabel ringkasan akurasi model
* `sample_uji.csv` — Contoh file CSV untuk demo fitur *batch prediction*

---

## 💻 Cara Menjalankan secara Lokal (Opsional)
```bash
pip install -r requirements.txt
streamlit run app.py
