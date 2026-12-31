from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy.integrate import odeint

st.set_page_config(page_title="Predator-Prey | Alga & Rotifera", page_icon="🔬", layout="wide")
st.markdown("""<style>
.block-container{padding-top:2.5rem;max-width:1200px}
.hero{background:linear-gradient(120deg,#0f172a,#0f766e);color:#fff;padding:1.6rem 2rem;border-radius:14px;margin-bottom:1.2rem}
.hero h1{color:#fff;font-size:1.8rem;margin:0;padding:0}
.hero p{margin:.4rem 0 0;opacity:.85}
[data-testid="stMetric"]{background:#fff;border:1px solid #e2e8f0;border-radius:12px;padding:.8rem 1rem}
</style>
<div class="hero"><h1>Dinamika Populasi Alga Hijau dan Rotifera</h1>
<p>Simulasi Lotka-Volterra dengan data kemostat · Fadhly Muhammad Fachrezi · 301240001</p></div>""",
            unsafe_allow_html=True)

@st.cache_data
def muat():
    df = pd.read_csv(Path(__file__).parent / "data" / "rotifers-algae.csv").iloc[:, :3]
    df.columns = ["hari", "alga", "rotifera"]
    return df

df = muat()
PRESET = {"Utama (hari 0-197)": (0.9706, 0.0957, 1.3815, 1.0608, (0, 197)),
          "Jendela terbaik (hari 80-110)": (1.1802, 0.0758, 1.2551, 0.7295, (80, 110))}
KUNCI = ("a", "b", "d", "g", "hari")

def pakai_preset():
    for k, v in zip(KUNCI, PRESET[st.session_state.preset]):
        st.session_state[k] = v

if "a" not in st.session_state:
    st.session_state.preset = next(iter(PRESET))
    pakai_preset()

with st.sidebar:
    st.header("Pengaturan")
    st.selectbox("Preset parameter", PRESET, key="preset", on_change=pakai_preset)
    st.slider("Rentang hari", 0, 197, key="hari")
    st.slider("α · pertumbuhan alga", 0.01, 3.0, step=0.0001, format="%.4f", key="a")
    st.slider("β · laju pemangsaan", 0.001, 0.3, step=0.0001, format="%.4f", key="b")
    st.slider("δ · pertumbuhan rotifera", 0.01, 4.0, step=0.0001, format="%.4f", key="d")
    st.slider("γ · kematian rotifera", 0.01, 3.0, step=0.0001, format="%.4f", key="g")
    st.button("Kembalikan ke preset", on_click=pakai_preset, width="stretch")

a, b, d, g = (st.session_state[k] for k in KUNCI[:4])
awal, akhir = st.session_state.hari
w = df[df.hari.between(awal, akhir)]
if len(w) < 3:
    st.warning("Pilih rentang minimal 3 hari.")
    st.stop()

def model(z, t):
    x, y = z
    return [a*x - b*x*y, d*x*y - g*y]

sim = odeint(model, w[["alga", "rotifera"]].values[0], w.hari.values, mxstep=10000)
r = [np.corrcoef(sim[:, i], w[n])[0, 1] for i, n in enumerate(["alga", "rotifera"])]

for col, (nama, nilai) in zip(st.columns(4), [
        ("Korelasi alga", f"{r[0]:.2f}"), ("Korelasi rotifera", f"{r[1]:.2f}"),
        ("Titik seimbang alga", f"{g/d:.2f}"), ("Titik seimbang rotifera", f"{a/b:.1f}")]):
    col.metric(nama, nilai)

def rapikan(fig, tinggi):
    fig.update_layout(height=tinggi, template="plotly_white", margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", y=1.12))
    return fig

tab1, tab2, tab3, tab4 = st.tabs(["Deret waktu", "Phase portrait", "Data", "Tentang model"])

with tab1:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06)
    for i, (n, warna) in enumerate([("alga", "#16a34a"), ("rotifera", "#ea580c")]):
        fig.add_scatter(x=w.hari, y=w[n], name=f"Data {n}", line=dict(color=warna, dash="dash"), row=i+1, col=1)
        fig.add_scatter(x=w.hari, y=sim[:, i], name=f"Simulasi {n}", line=dict(color="#1e3a8a"),
                        showlegend=i == 0, legendgroup="sim", row=i+1, col=1)
    fig.data[1].name = "Simulasi"
    fig.update_yaxes(title_text="Alga (juta sel/ml)", row=1, col=1)
    fig.update_yaxes(title_text="Rotifera (ekor/ml)", row=2, col=1)
    fig.update_xaxes(title_text="Hari ke-", row=2, col=1)
    st.plotly_chart(rapikan(fig, 540), width="stretch")

with tab2:
    fase = go.Figure()
    fase.add_scatter(x=w.alga, y=w.rotifera, mode="lines+markers", name="Data",
                     line=dict(color="#94a3b8", dash="dot"))
    fase.add_scatter(x=sim[:, 0], y=sim[:, 1], name="Simulasi", line=dict(color="#0f766e", width=3))
    fase.add_scatter(x=[g/d], y=[a/b], mode="markers", name="Keseimbangan",
                     marker=dict(symbol="star", size=16, color="#dc2626"))
    fase.update_layout(xaxis_title="Alga (juta sel/ml)", yaxis_title="Rotifera (ekor/ml)")
    st.plotly_chart(rapikan(fase, 520), width="stretch")
    st.info("Orbit model tertutup (center): ukurannya bergantung pada nilai awal, sehingga bukan limit cycle.")

with tab3:
    hasil = w.assign(sim_alga=sim[:, 0], sim_rotifera=sim[:, 1])
    st.dataframe(hasil, width="stretch", hide_index=True)
    st.download_button("Unduh CSV", hasil.to_csv(index=False), "hasil_simulasi.csv", "text/csv")

with tab4:
    st.latex(r"\frac{dx}{dt}=\alpha x-\beta xy \qquad \frac{dy}{dt}=\delta xy-\gamma y")
    st.write("x adalah alga (mangsa) dan y adalah rotifera (predator).")
    st.write("Keterbatasan: fase simulasi tidak sinkron dengan data pada seluruh 197 hari. "
             "Jendela hari 80-110 dipilih sebagai bagian yang paling cocok.")
    st.caption("Sumber data: Blasius dkk. (2019), doi:10.6084/m9.figshare.10045976.v1")
