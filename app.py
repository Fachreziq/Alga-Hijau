import numpy as np, pandas as pd, matplotlib.pyplot as plt, streamlit as st
from scipy.integrate import odeint

st.set_page_config(page_title="TA-13 Predator-Prey", layout="wide")
st.title("Simulasi Lotka-Volterra: Alga vs Rotifera")
st.caption("Fadhly Muhammad Fachrezi (301240001). Data: Blasius dkk. (2019)")

df = pd.read_csv("data/rotifers-algae.csv").iloc[:, :3]
df.columns = ["hari", "alga", "rotifera"]

awal, akhir = st.sidebar.slider("Rentang hari", 0, 197, (0, 197))
a = st.sidebar.slider("alpha", 0.01, 3.0, 0.971, 0.001, format="%.3f")
b = st.sidebar.slider("beta", 0.001, 0.3, 0.096, 0.001, format="%.3f")
d = st.sidebar.slider("delta", 0.01, 4.0, 1.381, 0.001, format="%.3f")
g = st.sidebar.slider("gamma", 0.01, 3.0, 1.061, 0.001, format="%.3f")

w = df[(df.hari >= awal) & (df.hari <= akhir)]
if len(w) < 3:
    st.warning("Pilih rentang minimal 3 hari.")
    st.stop()

def model(z, t):
    x, y = z
    return [a*x - b*x*y, d*x*y - g*y]

sim = odeint(model, w[["alga", "rotifera"]].values[0], w.hari.values, mxstep=5000)

fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
for i, n in enumerate(["alga", "rotifera"]):
    ax[i].plot(w.hari, w[n], "--", label="Data asli")
    ax[i].plot(w.hari, sim[:, i], label="Simulasi")
    ax[i].set_ylabel(n)
    ax[i].legend()
st.pyplot(fig)

c1, c2 = st.columns(2)
c1.metric("Korelasi alga", f"{np.corrcoef(sim[:,0], w.alga)[0,1]:.2f}")
c2.metric("Korelasi rotifera", f"{np.corrcoef(sim[:,1], w.rotifera)[0,1]:.2f}")

f2, p = plt.subplots(figsize=(5, 4))
p.plot(w.alga, w.rotifera, "o--", color="gray", label="Data")
p.plot(sim[:, 0], sim[:, 1], label="Simulasi")
p.set_xlabel("Alga"); p.set_ylabel("Rotifera"); p.set_title("Phase Portrait"); p.legend()
st.pyplot(f2)
