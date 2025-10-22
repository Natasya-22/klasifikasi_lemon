import streamlit as st
import pandas as pd
import joblib

model= joblib.load("model_klasifikasi_melon.joblib")

st.set_page_config(
	page_title= "Belajar Klasifikasi Melon",
	page_icon=":lemon:"
)

st.title("Belajar Klasifikasi Melon")
st.markdown("Aplikasi untuk memprediksi kualitas Melon")

diameter=st.slider("Diameter", 40.0, 70.0, 55.0)
berat=st.slider("Berat", 60.0, 150.0, 100.0)
tebal_kulit=st.slider("Tebal Kulit", 2.0, 7.0, 5.0)
kadar_gula=st.slider("Kadar Gula", 5.0, 9.0, 7.0)
asal_daerah=st.pills("Asal Daerah",["California", "Malang", "Medan"], default="Medan")
musim_panen=st.pills("Musim Panen",["Puncak", "Akhir", "Awal"], default="Puncak")
warna=st.pills("Warna",["Hijau pekat", "Kuning kehijauan", "Kuning cerah"], default="Hijau pekat")

if st.button("prediksi", type="primary"):
	data_baru= pd.DataFrame([[diameter, berat, tebal_kulit, kadar_gula, asal_daerah, musim_panen, warna]], 
                        columns=["diameter", "berat", "tebal_kulit", "kadar_gula", "asal_daerah", "musim_panen", "warna"])
	prediksi= model.predict(data_baru)[0]
	presentase = max(model.predict_proba(data_baru)[0])
	st.success(f"Model memprediksi {prediksi} dengan tingkat keyakinan {presentase*100:.2f}%")
	st.balloons()

st.divider()
st.caption("Dibuat Oleh **Natasya Destiana Lestari**")