import pickle

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Smog Guard", page_icon="🌫️", layout="wide")

st.markdown("""
<style>
.hero {padding: 28px 32px; border-radius: 22px; color: white; margin-bottom: 18px;}
.hero h1 {color: white; margin: 0; font-size: 2.4rem;}
.hero p {margin: 6px 0 0; font-size: 1.1rem;}
.card {background: #ffffff; color: #1d2b3a; border-radius: 16px; padding: 18px 20px;
       border-top: 6px solid; box-shadow: 0 6px 18px rgba(20,40,80,.12); margin-bottom: 14px;}
.card b {display: block; font-size: 2rem;}
</style>
""", unsafe_allow_html=True)

COLORS = {"Safe": "#1f9d6b", "Caution": "#d98a00", "Dangerous": "#c93c4a"}
ADVICE = {
    "Safe": "Air is fine. Enjoy outdoor activities.",
    "Caution": "Reduce long or heavy outdoor activity.",
    "Dangerous": "Stay indoors, wear a mask outside and keep windows closed.",
}


def level(pm):
    return "Safe" if pm <= 35 else "Caution" if pm <= 55 else "Dangerous"


@st.cache_resource
def load_model():
    with open("smog_model.pkl", "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_data():
    return pd.read_csv("smog_data.csv", parse_dates=["date"])


def card(column, title, value, color):
    column.markdown(f'<div class="card" style="border-color:{color}">{title}<b>{value}</b></div>',
                    unsafe_allow_html=True)


try:
    m, df = load_model(), load_data()
except FileNotFoundError:
    st.error("Put smog_model.pkl and smog_data.csv in the same folder as app.py.")
    st.stop()

today = pd.Timestamp.now(tz="Asia/Karachi").tz_localize(None).normalize()
usable = df[df["date"] <= today].dropna(subset=m["features"])
latest = usable.iloc[[-1]]
day = latest["date"].iloc[0]


def prepare(frame):
    return m["scaler"].transform(m["imputer"].transform(frame[m["features"]]))


st.sidebar.header("What-if weather")
st.sidebar.caption("Change the next day's weather and watch the forecast.")
inputs = latest.copy()
for col, label, top in [("next_wind", "Wind (km/h)", 60.0),
                        ("next_rain", "Rain (mm)", 100.0),
                        ("next_temp", "Temperature (°C)", 50.0)]:
    start = float(min(max(inputs[col].iloc[0], 0.0), top))
    inputs[col] = st.sidebar.slider(label, 0.0, top, start)

row = prepare(inputs)
forecast = max(float(m["regression"].predict(row)[0]), 0.0)
risk = m["tree"].predict(row)[0]
color = COLORS[risk]

st.markdown(f'<div class="hero" style="background:linear-gradient(120deg,#23395d,{color})">'
            f'<h1>🌫️ Smog Guard</h1><p>Next day risk: <strong>{risk}</strong>. {ADVICE[risk]}</p></div>',
            unsafe_allow_html=True)

if day < today:
    st.warning(f"The data ends on {day:%d %b %Y}. Download a new CSV for a current forecast.")

now_pm = latest["pm25"].iloc[0]
knn_risk = m["knn"].predict(row)[0]
a, b, c, d = st.columns(4)
card(a, f"PM2.5 on {day:%d %b}", f"{now_pm:.0f}", COLORS[level(now_pm)])
card(b, "Next day PM2.5", f"{forecast:.0f}", COLORS[level(forecast)])
card(c, "Decision Tree risk", risk, color)
card(d, "KNN risk", knn_risk, COLORS[knn_risk])

tab1, tab2, tab3 = st.tabs(["📈 Trend", "🔍 Similar days", "📊 Monthly pattern"])
past = df[df["date"] < today].dropna(subset=["target"])

with tab1:
    days = st.slider("Days to show", 30, 365, 90)
    st.area_chart(usable.tail(days).set_index("date")["pm25"], color="#4c78a8")

with tab2:
    train_rows = past.iloc[:m["knn"].n_samples_fit_]
    _, idx = m["knn"].kneighbors(row)
    near = train_rows.iloc[idx[0]]
    st.dataframe(pd.DataFrame({
        "Date": near["date"].dt.strftime("%d %b %Y").values,
        "PM2.5 that day": near["pm25"].round().values,
        "Next day PM2.5": near["target"].round().values,
        "Next day risk": near["target"].map(level).values,
    }), hide_index=True)

with tab3:
    monthly = past.groupby("month")["pm25"].mean()
    monthly.index = [f"{i:02d}" for i in monthly.index]
    st.bar_chart(monthly, color="#7b61c9")
    st.caption("Average PM2.5 for each month (01 = January).")

st.caption("Data: Open-Meteo model estimates, not ground sensor readings.")
