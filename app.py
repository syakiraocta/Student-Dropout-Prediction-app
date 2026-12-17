import streamlit as st
import pandas as pd
import joblib

# Konfigurasi Halaman Web
st.set_page_config(
    page_title="Prediksi Kelulusan Mahasiswa",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 Sistem Prediksi Status Akademik & Kelulusan Mahasiswa")
st.markdown(
    "Aplikasi berbasis **Data Mining (Supervised Classification)** untuk memprediksi potensi status mahasiswa "
    "(**Dropout**, **Enrolled**, atau **Graduate**) serta membandingkan performa algoritma klasifikasi."
)

# Memuat Model & Artefak
@st.cache_resource
def load_assets():
    rf_model = joblib.load('model_rf_tuned.pkl')
    xgb_model = joblib.load('model_xgboost.pkl')
    dt_model = joblib.load('model_dt.pkl')
    features = joblib.load('feature_columns.pkl')
    medians = joblib.load('feature_medians.pkl')
    comparison_df = pd.read_csv('hasil_perbandingan.csv')
    return rf_model, xgb_model, dt_model, features, medians, comparison_df

try:
    rf_model, xgb_model, dt_model, feature_cols, feature_medians, df_comp = load_assets()
except Exception as e:
    st.error(f"Gagal memuat file model. Pastikan semua file .pkl dan .csv berada di repository yang sama. Detail: {e}")
    st.stop()

target_names = ['Dropout', 'Enrolled', 'Graduate']

# Navigasi 2 Tab Utama
tab1, tab2 = st.tabs(["📊 Simulasi Prediksi Mahasiswa", "📈 Perbandingan Performa Model"])

# ==========================================
# TAB 1: SIMULASI PREDIKSI (INPUT MANUAL & CSV)
# ==========================================
with tab1:
    st.subheader("Uji Coba Prediksi Status Mahasiswa Baru")

    col_model, col_mode = st.columns(2)
    with col_model:
        pilihan_model = st.selectbox(
            "1. Pilih Algoritma Model:",
            ("Random Forest (Tuned - Rekomendasi)", "XGBoost", "Decision Tree")
        )
    with col_mode:
        mode_input = st.radio(
            "2. Pilih Metode Input Data:",
            ["Input Manual (1 Mahasiswa)", "Upload File CSV (Batch Prediction)"],
            horizontal=True
        )

    if "Random Forest" in pilihan_model:
        active_model = rf_model
    elif pilihan_model == "XGBoost":
        active_model = xgb_model
    else:
        active_model = dt_model

    st.markdown("---")

    # --- MODE A: INPUT MANUAL ---
    if mode_input == "Input Manual (1 Mahasiswa)":
        st.info("Masukkan profil dan capaian akademik mahasiswa di bawah ini (fitur lainnya otomatis menggunakan nilai median dataset):")

        col1, col2, col3 = st.columns(3)
        with col1:
            age = st.number_input("Usia Saat Mendaftar (Age at enrollment)", min_value=17, max_value=70, value=20)
            admission_grade = st.number_input("Nilai Ujian Masuk (0 - 200)", min_value=0.0, max_value=200.0, value=125.0)
            tuition = st.selectbox("Pembayaran SPP Lancar?", options=[1, 0], format_func=lambda x: "1 - Ya (Lancar)" if x == 1 else "0 - Tidak (Menunggak)")
        with col2:
            sem1_approved = st.number_input("Jumlah Mata Kuliah Lulus Sem 1", min_value=0, max_value=30, value=5)
            sem1_grade = st.number_input("Rata-rata Nilai Semester 1 (0 - 20)", min_value=0.0, max_value=20.0, value=12.5)
            scholarship = st.selectbox("Penerima Beasiswa?", options=[0, 1], format_func=lambda x: "1 - Ya" if x == 1 else "0 - Tidak")
        with col3:
            sem2_approved = st.number_input("Jumlah Mata Kuliah Lulus Sem 2", min_value=0, max_value=30, value=5)
            sem2_grade = st.number_input("Rata-rata Nilai Semester 2 (0 - 20)", min_value=0.0, max_value=20.0, value=13.0)
            debtor = st.selectbox("Memiliki Tunggakan Hutang?", options=[0, 1], format_func=lambda x: "1 - Ya" if x == 1 else "0 - Tidak")

        if st.button("🔍 Prediksi Status Mahasiswa", type="primary"):
            # Buat 1 baris data dengan nilai default median dari data training
            input_data = pd.DataFrame([feature_medians])[feature_cols]

            # Update nilai sesuai input pengguna
            mapping_input = {
                'Age at enrollment': age,
                'Admission grade': admission_grade,
                'Tuition fees up to date': tuition,
                'Curricular units 1st sem (approved)': sem1_approved,
                'Curricular units 1st sem (grade)': sem1_grade,
                'Scholarship holder': scholarship,
                'Curricular units 2nd sem (approved)': sem2_approved,
                'Curricular units 2nd sem (grade)': sem2_grade,
                'Debtor': debtor
            }
            for col_name, val in mapping_input.items():
                if col_name in input_data.columns:
                    input_data[col_name] = val

            # Eksekusi Prediksi & Probabilitas
            pred_idx = active_model.predict(input_data)[0]
            proba = active_model.predict_proba(input_data)[0]
            hasil_label = target_names[pred_idx]

            st.markdown("### Hasil Analisis Prediksi")
            if hasil_label == "Graduate":
                st.success(f"**Status Diprediksi: {hasil_label} (Lulus)**")
            elif hasil_label == "Enrolled":
                st.warning(f"**Status Diprediksi: {hasil_label} (Masih Aktif Kuliah)**")
            else:
                st.error(f"**Status Diprediksi: {hasil_label} (Berisiko Putus Kuliah)**")

            # Grafik & Tabel Probabilitas
            proba_df = pd.DataFrame({
                'Kategori Status': target_names,
                'Probabilitas (%)': [round(p * 100, 2) for p in proba]
            })

            c_res1, c_res2 = st.columns([1, 2])
            with c_res1:
                st.dataframe(proba_df, use_container_width=True, hide_index=True)
            with c_res2:
                st.bar_chart(proba_df.set_index('Kategori Status'))

    # --- MODE B: UPLOAD CSV ---
    else:
        st.info("Unggah file CSV (seperti `sample_uji.csv`) yang memiliki kolom fitur sama dengan data uji.")
        uploaded_file = st.file_uploader("Pilih file CSV", type=["csv"])

        if uploaded_file is not None:
            df_upload = pd.read_csv(uploaded_file)

            # Hapus kolom target jika kebetulan ikut terunggah
            if 'Target_encoded' in df_upload.columns:
                df_upload = df_upload.drop(columns=['Target_encoded'])

            # Validasi kelengkapan kolom
            missing_cols = [c for c in feature_cols if c not in df_upload.columns]
            if missing_cols:
                st.error(f"Kolom berikut tidak ditemukan di file CSV: {missing_cols}")
            else:
                df_ready = df_upload[feature_cols]
                preds = active_model.predict(df_ready)
                probas = active_model.predict_proba(df_ready)

                df_hasil = df_upload.copy()
                df_hasil.insert(0, 'Hasil_Prediksi', [target_names[i] for i in preds])
                df_hasil.insert(1, 'Tingkat_Keyakinan (%)', [round(max(p) * 100, 2) for p in probas])

                st.success(f"Berhasil memprediksi **{len(df_hasil)}** data mahasiswa menggunakan **{pilihan_model}**!")
                st.dataframe(df_hasil, use_container_width=True)

                # Tombol Download Hasil
                csv_out = df_hasil.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Download Hasil Prediksi (CSV)",
                    data=csv_out,
                    file_name="hasil_prediksi_mahasiswa.csv",
                    mime="text/csv"
                )

# ==========================================
# TAB 2: PERBANDINGAN PERFORMA MODEL
# ==========================================
with tab2:
    st.subheader("Evaluasi & Perbandingan Algoritma Klasifikasi")
    st.write("Perbandingan performa ketiga algoritma yang diuji menggunakan dataset uji (*test set*):")

    col_t1, col_t2 = st.columns([1, 2])
    with col_t1:
        st.dataframe(df_comp, use_container_width=True, hide_index=True)
    with col_t2:
        df_plot = df_comp.copy()
        df_plot['Akurasi (%)'] = df_plot['Akurasi'].str.replace('%', '').astype(float)
        st.bar_chart(df_plot.set_index('Algoritma')['Akurasi (%)'])

    st.markdown("---")
    st.subheader("10 Faktor Paling Berpengaruh (Feature Importance - Random Forest)")
    st.write("Variabel berikut memiliki bobot kontribusi terbesar dalam menentukan kelulusan atau risiko dropout mahasiswa:")

    importances = pd.Series(rf_model.feature_importances_, index=feature_cols).sort_values(ascending=False).head(10)
    st.bar_chart(importances)
