import streamlit as st
import pandas as pd
import joblib

# Konfigurasi Halaman
st.set_page_config(
    page_title="SportNusa Retail - Stockout Risk Predictor",
    page_icon="👟",
    layout="centered"
)

# Load Model .joblib
@st.cache_resource
def load_model():
    return joblib.load('rf_nike_stockout.joblib')

model = load_model()

# Header User Interface
st.title("👟 Prediksi Risiko Kekosongan Stok (Out-of-Stock)")
st.markdown("**SportNusa Retail** — Sistem Pendukung Keputusan Tim *Inventory & Merchandising* menggunakan algoritma **Random Forest**.")
st.divider()

# Form Input Spesifikasi Produk (SKU)
st.subheader("Masukkan Spesifikasi Produk (SKU)")

col1, col2 = st.columns(2)

with col1:
    brand_name = st.selectbox("Sub-Merek (Brand)", ["Nike", "Jordan"])
    category = st.selectbox("Kategori Produk", ["FOOTWEAR", "APPAREL", "EQUIPMENT"])
    gender_segment = st.selectbox(
        "Segmen Gender",
        ["MEN", "WOMEN", "MEN|WOMEN", "BOYS|GIRLS", "BOYS", "GIRLS", "Unknown"]
    )
    sport_tags = st.selectbox(
        "Kategori Olahraga (Sport Tags)",
        [
            "Lifestyle", "Basketball", "Running", "Training & Gym",
            "Football", "Golf", "Tennis", "Skateboarding", "Outdoor|Lifestyle|Explore|Hiking"
        ]
    )

with col2:
    price_local = st.number_input(
        "Harga Lokal (IDR)",
        min_value=100000,
        max_value=15000000,
        value=1500000,
        step=50000
    )
    discount_pct = st.slider(
        "Persentase Diskon (%)",
        min_value=0.0,
        max_value=50.0,
        value=0.0,
        step=1.0
    )
    size_label = st.text_input(
        "Ukuran (Size Label)",
        value="42",
        help="Contoh sepatu: 38, 40, 42, 44, 47.5 | Contoh pakaian: S, M, L, XL, XXL"
    )

st.divider()

# Tombol Prediksi
if st.button("🔍 Analisis Risiko Stok", use_container_width=True, type="primary"):
    # Susun input ke DataFrame sesuai struktur fitur saat training
    input_data = pd.DataFrame([{
        'price_local': float(price_local),
        'discount_pct': float(discount_pct),
        'gender_segment': gender_segment,
        'category': category,
        'brand_name': brand_name,
        'sport_tags': sport_tags,
        'size_label': size_label.strip()
    }])

    # Prediksi kelas & probabilitas
    prediction = model.predict(input_data)[0]
    proba = model.predict_proba(input_data)[0]
    oos_prob = proba[1] * 100
    avail_prob = proba[0] * 100

    st.subheader("Hasil Prediksi Model")
    
    if prediction == 1:
        st.error(f"⚠️ **BERISIKO TINGGI OUT OF STOCK (Habis)** — Probabilitas: **{oos_prob:.1f}%**")
        st.info("💡 **Rekomendasi Tindakan:** Segera prioritaskan pemesanan ulang (*restock*) ke pemasok untuk SKU dan ukuran ini sebelum stok kosong di gudang.")
    else:
        st.success(f"✅ **STOK AMAN (Available)** — Probabilitas Tersedia: **{avail_prob:.1f}%** (Risiko Habis: {oos_prob:.1f}%)")
        st.info("💡 **Rekomendasi Tindakan:** Tingkat ketersediaan stok tergolong aman. Lanjutkan pemantauan berkala.")

    # Tampilkan ringkasan data yang diuji
    with st.expander("Lihat Detail Input Data SKU"):
        st.dataframe(input_data, use_container_width=True)