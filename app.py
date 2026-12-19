import numpy as np
import joblib
import streamlit as st

st.set_page_config(page_title="Re-entrant honeycomb surrogate", layout="centered")

@st.cache_resource
def load_models():
    return joblib.load("surrogate_models.joblib")

m = load_models()
r = m["ranges"]
L = 10.0

st.title("Re-entrant honeycomb: surrogate model")
st.write("Choose a unit-cell design. The surrogate (Gaussian process, trained on "
         "finite-element data) predicts its Poisson's ratio, stiffness and density.")

theta = st.slider("Re-entrant angle θ (degrees)", float(r["theta"][0]), float(r["theta"][1]), 40.0, 0.1)
HL    = st.slider("Wall ratio H/L",               float(r["HL"][0]),    float(r["HL"][1]),    2.5, 0.01)
t     = st.slider("Strut thickness t (mm)",       float(r["t"][0]),     float(r["t"][1]),     1.0, 0.01)

gap = HL*L - 2*L*np.sin(np.radians(theta)) - t
if gap < 0.5:
    st.error(f"Not buildable: the two tips are only {gap:.2f} mm apart (need at least 0.5 mm). "
             "Lower θ or raise H/L.")
    st.stop()

x = [[theta, HL, t]]
nu      = m["nu"].predict(x)[0]
E_y     = np.exp(m["logE"].predict(x)[0])
density = m["density"].predict(x)[0]

c1, c2, c3 = st.columns(3)
c1.metric("Poisson's ratio ν_yx", f"{nu:.3f}")
c2.metric("Stiffness E_y (MPa)",   f"{E_y:.2f}")
c3.metric("Relative density",      f"{density:.3f}")

st.caption(f"Design: L = {L} mm, H = {HL*L:.2f} mm, θ = {theta:.1f}°, t = {t:.2f} mm. "
           "Material PLA (E = 3.5 GPa, ν = 0.36), plane stress, loading in y. "
           "Valid only inside the slider ranges.")
