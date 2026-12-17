"""Streamlit demo: estimate a car's CO2 emissions from its specifications.

Run:  streamlit run app.py   (after: python src/train.py)
"""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "src"))
from data import FUEL_TYPES, TRANS_TYPES, load_dataset  # noqa: E402

st.set_page_config(page_title="CO2 emissions predictor", page_icon="🚗")


@st.cache_resource
def load_model():
    path = ROOT / "models" / "co2_model_specs.joblib"
    if not path.exists():
        st.error("Model not found. Run `python src/train.py` first.")
        st.stop()
    return joblib.load(path)


@st.cache_data
def load_data():
    return load_dataset()


model, df = load_model(), load_data()
metrics = json.loads((ROOT / "reports" / "metrics.json").read_text())
best = metrics["feature_sets"]["specs"]["best"]
test_mae = metrics["feature_sets"]["specs"]["models"][best]["test"]["MAE"]

st.title("🚗 Car CO2 emissions predictor")
st.caption(f"{best} trained on {metrics['n_train']:,} cars (Canada, 2015-2025). "
           f"Average error on unseen {metrics['test_year']} cars: ±{test_mae:.0f} g/km.")

col1, col2 = st.columns(2)
with col1:
    make = st.selectbox("Make", sorted(df.make.unique()), index=sorted(df.make.unique()).index("Toyota"))
    vehicle_class = st.selectbox("Vehicle class", sorted(df.vehicle_class.unique()))
    fuel = st.selectbox("Fuel", list(FUEL_TYPES), format_func=FUEL_TYPES.get)
    year = st.slider("Model year", 2015, 2027, 2026)
with col2:
    engine = st.slider("Engine size (L)", 0.9, 8.0, 2.0, 0.1)
    cylinders = st.select_slider("Cylinders", options=sorted(df.cylinders.unique()), value=4)
    trans = st.selectbox("Transmission", list(TRANS_TYPES), format_func=TRANS_TYPES.get)
    gears = 0 if trans == "AV" else st.slider("Gears", 4, 10, 8)

car = pd.DataFrame([{
    "make": make, "vehicle_class": vehicle_class, "trans_type": trans, "fuel_type": fuel,
    "model_year": year, "engine_size_l": engine, "cylinders": cylinders, "gears": gears,
}])
co2 = float(model.predict(car)[0])

st.metric("Estimated CO2 emissions", f"{co2:.0f} g/km")
avg = df[df.vehicle_class == vehicle_class].co2_g_km.mean()
st.write(f"Average for **{vehicle_class}** in the data: {avg:.0f} g/km "
         f"({'above' if co2 > avg else 'below'} average by {abs(co2 - avg):.0f} g/km).")

with st.expander("Closest real cars in the data"):
    similar = df[(df.vehicle_class == vehicle_class) & (df.fuel_type == fuel)].copy()
    similar["gap"] = (similar.engine_size_l - engine).abs()
    st.dataframe(similar.sort_values(["gap", "model_year"], ascending=[True, False])
                 .head(10)[["model_year", "make", "model", "engine_size_l", "transmission", "co2_g_km"]],
                 hide_index=True)
