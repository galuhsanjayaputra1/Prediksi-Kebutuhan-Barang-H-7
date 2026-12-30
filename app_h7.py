"""Frontend lokal yang mengakses backend API; run streamlit run app_h7.py."""
import os
from datetime import date
import hashlib
import requests
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Demand Forecast H+7",layout="wide",page_icon="📦")
API=os.environ.get("FORECAST_API_URL","http://127.0.0.1:8000").rstrip("/")
st.title("Demand Forecast H+7")
st.caption("Prediksi kebutuhan mingguan per produk dan gudang · Prototipe penelitian historis")
st.info("Unggah riwayat permintaan aktual. Prediksi bukan sisa stok; pasangan baru atau tidak aktif dapat tidak memenuhi syarat.")
file=st.file_uploader("Dataset CSV atau ZIP",type=["csv","zip"])
origin=st.date_input("Tanggal origin (hari Minggu)",value=date(2016,12,18))
complete=st.checkbox("Riwayat lengkap hingga akhir tanggal origin")
identity=(hashlib.sha256(file.getvalue()).hexdigest(),str(origin)) if file else None
if st.session_state.get("identity")!=identity:
    st.session_state.pop("prediction",None)
    st.session_state["identity"]=identity
if st.button("Prediksi 7 hari",type="primary",disabled=file is None or not complete):
    try:
        with st.spinner("Backend memproses riwayat..."):
            r=requests.post(f"{API}/predict",files={"file":(file.name,file.getvalue(),"application/octet-stream")},
                            data={"origin":str(origin),"complete":"true"},timeout=180)
            r.raise_for_status()
            st.session_state["prediction"]=r.json()
    except requests.RequestException as e:
        st.session_state.pop("prediction",None)
        detail=""
        if getattr(e,"response",None) is not None:
            try: detail=e.response.json().get("detail","")
            except ValueError: pass
        st.error(f"Prediksi gagal. Pastikan backend aktif. {detail or e}")
if "prediction" in st.session_state:
    result=st.session_state.prediction
    df=pd.DataFrame(result["data"])
    if result["test_wape_pct"]>=result["test_baseline_wape_pct"]:
        st.warning("Pada holdout historis, model terpilih belum mengungguli baseline terbaik berdasarkan WAPE. Jangan gunakan sebagai keputusan stok otomatis.")
    st.subheader(f"Hasil H+7 · {result['model']}")
    a,b,c=st.columns(3)
    a.metric("Total kebutuhan (unit)",f"{df.Predicted_Demand_7d.sum():,.0f}")
    b.metric("Pasangan eligible",len(df))
    c.metric("Gudang",df.Warehouse.nunique())
    st.bar_chart(df.groupby("Warehouse").Predicted_Demand_7d.sum())
    wh=st.multiselect("Filter gudang",sorted(df.Warehouse.unique()))
    sku=st.text_input("Cari kode produk")
    view=df.copy()
    if wh: view=view[view.Warehouse.isin(wh)]
    if sku: view=view[view.Product_Code.str.contains(sku,case=False,regex=False)]
    st.dataframe(view,hide_index=True)
    st.download_button("Unduh prediksi CSV",df.to_csv(index=False).encode(),"prediksi_h7.csv","text/csv")
    st.subheader("Rekomendasi persediaan")
    if not view.empty:
        idx=st.selectbox("Produk / gudang",view.index,format_func=lambda i:f"{view.loc[i,'Product_Code']} · {view.loc[i,'Warehouse']}")
        demand=float(view.loc[idx,"Predicted_Demand_7d"])
        st.write(f"Permintaan diprediksi: {demand:,.2f} unit")
        a,b,c=st.columns(3)
        stock=a.number_input("Stok tersedia",min_value=0.0,step=1.0)
        incoming=b.number_input("Barang masuk tepat waktu",min_value=0.0,step=1.0)
        safety=c.number_input("Safety stock",min_value=0.0,step=1.0)
        if st.button("Hitung tambahan stok"):
            try:
                r=requests.post(f"{API}/recommend",json={"demand":demand,"stock":stock,"incoming":incoming,"safety":safety},timeout=30)
                r.raise_for_status()
                st.metric("Rekomendasi unit tambahan",r.json()["recommended_additional_units"])
            except requests.RequestException as e:
                st.error(f"Perhitungan gagal: {e}")
    with st.expander("Audit input"): st.json(result["audit"])
