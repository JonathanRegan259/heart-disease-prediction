import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Prediksi Penyakit Jantung",
    page_icon="❤️",
    layout="centered"
)

@st.cache_resource
def load_artifacts():
    model = joblib.load("model_lr.pkl")
    scaler = joblib.load("scaler.pkl")
    selected_features = joblib.load("selected_features.pkl")
    return model, scaler, selected_features

try:
    model, scaler, selected_features = load_artifacts()
except FileNotFoundError:
    st.error(
        "File model tidak ditemukan. Pastikan `model_lr.pkl`, `scaler.pkl`, "
        "dan `selected_features.pkl` berada di folder yang sama dengan app.py."
    )
    st.stop()

st.title("❤️ Prediksi Penyakit Jantung")
st.write(
    "Aplikasi ini memprediksi kemungkinan seseorang menderita penyakit jantung "
    "berdasarkan data medis, menggunakan model **Logistic Regression** "
)
st.divider()

st.subheader("Masukkan Data Pasien")

with st.form("form_prediksi"):
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Usia (age)", min_value=1, max_value=120, value=50)

        sex = st.selectbox(
            "Jenis Kelamin (sex)",
            options=[1, 0],
            format_func=lambda x: "Laki-laki" if x == 1 else "Perempuan"
        )

        cp = st.selectbox(
            "Tipe Nyeri Dada (cp)",
            options=[0, 1, 2, 3],
            format_func=lambda x: {
                0: "0 - Typical angina",
                1: "1 - Atypical angina",
                2: "2 - Non-anginal pain",
                3: "3 - Asymptomatic"
            }[x]
        )

        trestbps = st.number_input(
            "Tekanan Darah Istirahat / trestbps (mm Hg)",
            min_value=50, max_value=250, value=120
        )

        chol = st.number_input(
            "Kolesterol Serum / chol (mg/dl)",
            min_value=100, max_value=600, value=200
        )

        thalach = st.number_input(
            "Detak Jantung Maksimal / thalach",
            min_value=60, max_value=250, value=150
        )

    with col2:
        exang = st.selectbox(
            "Angina akibat Olahraga (exang)",
            options=[0, 1],
            format_func=lambda x: "Ya" if x == 1 else "Tidak"
        )

        oldpeak = st.number_input(
            "ST Depression (oldpeak)",
            min_value=0.0, max_value=10.0, value=1.0, step=0.1, format="%.1f"
        )

        slope = st.selectbox(
            "Slope Segmen ST (slope)",
            options=[0, 1, 2],
            format_func=lambda x: {
                0: "0 - Upsloping",
                1: "1 - Flat",
                2: "2 - Downsloping"
            }[x]
        )

        ca = st.selectbox(
            "Jumlah Pembuluh Darah Utama (ca)",
            options=[0, 1, 2, 3, 4]
        )

        thal = st.selectbox(
            "Thalassemia (thal)",
            options=[0, 1, 2, 3],
            format_func=lambda x: {
                0: "0 - Tidak diketahui",
                1: "1 - Fixed defect",
                2: "2 - Normal",
                3: "3 - Reversible defect"
            }[x]
        )

    submitted = st.form_submit_button("🔍 Prediksi", use_container_width=True)

if submitted:
    input_dict = {
        "age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol,
        "thalach": thalach, "exang": exang, "oldpeak": oldpeak,
        "slope": slope, "ca": ca, "thal": thal
    }
    input_df = pd.DataFrame([input_dict])[selected_features]

    input_scaled = scaler.transform(input_df)

    prediction = model.predict(input_scaled)[0]
    proba = model.predict_proba(input_scaled)[0]

    st.divider()
    st.subheader("Hasil Prediksi")

    if prediction == 1:
        st.error(f"⚠️ Pasien **berisiko terkena penyakit jantung** "
                 f"(probabilitas: {proba[1]*100:.1f}%)")
    else:
        st.success(f"✅ Pasien **tidak terindikasi penyakit jantung** "
                   f"(probabilitas sehat: {proba[0]*100:.1f}%)")

    st.write("Detail probabilitas:")
    st.progress(float(proba[1]))
    st.write(f"- Probabilitas Sakit (1): {proba[1]*100:.2f}%")
    st.write(f"- Probabilitas Sehat (0): {proba[0]*100:.2f}%")

    st.caption(
        "Catatan: Hasil ini adalah prediksi berbasis machine learning dan "
        "**bukan diagnosis medis**. Silakan konsultasikan dengan dokter untuk "
        "diagnosis dan penanganan lebih lanjut."
    )

st.divider()
st.caption("Model: Logistic Regression (tuned) — dilatih pada dataset heart.csv")