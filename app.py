import streamlit as st
import pandas as pd
import numpy as np
import requests
from datetime import datetime
from math import isnan
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.linear_model import LogisticRegression

st.set_page_config(page_title="Heat & Air-Quality Risk Advisor", page_icon="🌡️", layout="wide")

# ---------------------- Utilities ----------------------

def geocode_city(city_name: str):
    """Use Open-Meteo geocoding API to convert a city name to lat/lon."""
    url = "https://geocoding-api.open-meteo.com/v1/search"
    params = {"name": city_name, "count": 1, "language": "en", "format": "json"}
    r = requests.get(url, params=params, timeout=15)
    r.raise_for_status()
    js = r.json()
    if not js.get("results"):
        return None
    item = js["results"][0]
    return {
        "name": item.get("name"),
        "lat": item.get("latitude"),
        "lon": item.get("longitude"),
        "country": item.get("country")
    }

def fetch_weather(lat: float, lon: float, past_hours: int = 0, hours_ahead: int = 24):
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": "temperature_2m,relative_humidity_2m,apparent_temperature,wind_speed_10m",
        "current": "temperature_2m,relative_humidity_2m,apparent_temperature,wind_speed_10m",
        "timezone": "auto",
        "past_hours": past_hours,
        "forecast_hours": hours_ahead
    }
    r = requests.get(url, params=params, timeout=20)
    r.raise_for_status()
    return r.json()

def fetch_air_quality(lat: float, lon: float, hours_ahead: int = 24):
    url = "https://air-quality-api.open-meteo.com/v1/air-quality"
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": "pm10,pm2_5,ozone,uv_index",
        "current": "pm10,pm2_5,ozone,uv_index",
        "timezone": "auto",
        "forecast_hours": hours_ahead
    }
    r = requests.get(url, params=params, timeout=20)
    r.raise_for_status()
    return r.json()

def f_to_c(f): return (f - 32.0) * 5.0/9.0
def c_to_f(c): return c * 9.0/5.0 + 32.0

def heat_index_fahrenheit(T_f: float, RH: float) -> float:
    T = T_f
    R = RH
    HI = (-42.379 + 2.04901523*T + 10.14333127*R 
          - 0.22475541*T*R - 0.00683783*T*T - 0.05481717*R*R 
          + 0.00122874*T*T*R + 0.00085282*T*R*R - 0.00000199*T*T*R*R)
    if R < 13 and 80 <= T <= 112:
        adj = ((13 - R)/4) * np.sqrt((17 - abs(T-95.))/17)
        HI -= adj
    elif R > 85 and 80 <= T <= 87:
        HI += 0.02 * (R - 85) * (87 - T)
    return HI

def heat_risk_category(hi_c: float) -> str:
    if hi_c < 27: 
        return "Low"
    elif hi_c < 32.2: 
        return "Caution"
    elif hi_c < 39.4: 
        return "Extreme Caution"
    elif hi_c < 51.1: 
        return "Danger"
    else:
        return "Extreme Danger"

AQI_BREAKPOINTS_PM25 = [
    (0, 30,   0, 50),
    (31, 60,  51, 100),
    (61, 90,  101, 200),
    (91, 120, 201, 300),
    (121, 250,301, 400),
    (251, 10000,401, 500),
]
AQI_BREAKPOINTS_PM10 = [
    (0, 50,   0, 50),
    (51, 100, 51, 100),
    (101, 250,101, 200),
    (251, 350,201, 300),
    (351, 430,301, 400),
    (431, 10000,401, 500),
]

def _aqi_subindex(Cp, breakpoints):
    for (Clow, Chigh, Ilow, Ihigh) in breakpoints:
        if Clow <= Cp <= Chigh:
            return (Ihigh - Ilow)/(Chigh - Clow) * (Cp - Clow) + Ilow
    return None

def india_aqi(pm25: float, pm10: float):
    sub25 = _aqi_subindex(pm25, AQI_BREAKPOINTS_PM25) if pm25 is not None else None
    sub10 = _aqi_subindex(pm10, AQI_BREAKPOINTS_PM10) if pm10 is not None else None
    candidates = [(sub25, "PM2.5"), (sub10, "PM10")]
    candidates = [(v, n) for v, n in candidates if v is not None]
    if not candidates:
        return None, "Unknown", None, None, None
    aqi, dom = max(candidates, key=lambda x: x[0])
    cat = aqi_category(aqi)
    return round(aqi), cat, dom, (round(sub25) if sub25 is not None else None), (round(sub10) if sub10 is not None else None)

def aqi_category(aqi: float) -> str:
    if aqi <= 50: return "Good"
    if aqi <= 100: return "Satisfactory"
    if aqi <= 200: return "Moderate"
    if aqi <= 300: return "Poor"
    if aqi <= 400: return "Very Poor"
    return "Severe"

def train_heat_model(n_samples: int = 4000, seed: int = 42):
    rng = np.random.default_rng(seed)
    temps_c = rng.uniform(24, 48, n_samples)
    rhs = rng.uniform(20, 100, n_samples)
    X = np.column_stack([temps_c, rhs])
    labels = []
    for t, rh in X:
        hi_c = f_to_c(heat_index_fahrenheit(c_to_f(t), rh))
        labels.append(heat_risk_category(hi_c))
    y_labels = np.array(labels)
    classes = ["Low", "Caution", "Extreme Caution", "Danger", "Extreme Danger"]
    y = np.array([classes.index(lbl) for lbl in y_labels])
    clf = LogisticRegression(max_iter=500, multi_class="multinomial")
    clf.fit(X, y)
    return clf, classes

@st.cache_resource
def get_model():
    return train_heat_model()

def load_guidelines():
    heat = open("data/guidelines/heat_safety.txt", "r", encoding="utf-8").read()
    air  = open("data/guidelines/air_quality.txt", "r", encoding="utf-8").read()
    docs = [("heat", heat), ("air", air)]
    vec = TfidfVectorizer(ngram_range=(1,2), min_df=1)
    X = vec.fit_transform([d[1] for d in docs])
    return docs, vec, X

@st.cache_resource
def get_advisor():
    return load_guidelines()

def ask_advisor(query: str):
    docs, vec, X = get_advisor()
    qv = vec.transform([query])
    sims = cosine_similarity(qv, X).flatten()
    idx = sims.argmax()
    tag, text = docs[idx]
    lines = [ln.strip("- ").strip() for ln in text.strip().splitlines() if ln.strip() and not ln.startswith("#")]
    top = lines[:6]
    return f"Based on your question, here are key tips ({tag}):\n- " + "\n- ".join(top)

# ---------------------- UI ----------------------

st.title("🌡️ Real-Time Heat & Air-Quality Risk Advisor")
st.caption("India-ready. No API keys. Educational use — not a medical device.")

colA, colB = st.columns([2,1])
with colA:
    city = st.text_input("Enter your city/town (e.g., Chennai, Delhi, Coimbatore):", value="Chennai")
with colB:
    hours = st.slider("Forecast hours", min_value=6, max_value=24, value=12, step=1)

go = st.button("Analyze Risk")

if go:
    try:
        place = geocode_city(city)
        if not place:
            st.error("Couldn't geocode that place. Try a bigger nearby city or check spelling.")
        else:
            st.success(f"Using {place['name']}, {place['country']} (lat={place['lat']:.2f}, lon={place['lon']:.2f})")
            wx = fetch_weather(place["lat"], place["lon"], hours_ahead=hours)
            aq = fetch_air_quality(place["lat"], place["lon"], hours_ahead=hours)
            
            cur = wx.get("current", {})
            cur_aq = aq.get("current", {})
            temp_c = cur.get("temperature_2m")
            rh = cur.get("relative_humidity_2m")
            pm25 = cur_aq.get("pm2_5")
            pm10 = cur_aq.get("pm10")
            uv = cur_aq.get("uv_index")

            hi_c = float(f_to_c(heat_index_fahrenheit(c_to_f(temp_c), rh))) if (temp_c is not None and rh is not None) else None
            risk = heat_risk_category(hi_c) if hi_c is not None else "Unknown"
            aqi_val, aqi_cat, dom, sub25, sub10 = india_aqi(pm25, pm10)

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Temp (°C)", f"{temp_c:.1f}" if temp_c is not None else "—")
            col2.metric("Rel Humidity (%)", f"{rh:.0f}" if rh is not None else "—")
            col3.metric("Heat Index (°C)", f"{hi_c:.1f}" if hi_c is not None else "—")
            col4.metric("Heat Risk", risk)

            col5, col6, col7, col8 = st.columns(4)
            col5.metric("PM2.5 (µg/m³)", f"{pm25:.0f}" if pm25 is not None else "—")
            col6.metric("PM10 (µg/m³)", f"{pm10:.0f}" if pm10 is not None else "—")
            col7.metric("India AQI", f"{aqi_val} ({aqi_cat})" if aqi_val is not None else "—")
            col8.metric("Dominant", dom if dom else "—")

            # Forecast hourly
            ht = wx["hourly"]["time"]
            htemp = wx["hourly"]["temperature_2m"]
            hrh = wx["hourly"]["relative_humidity_2m"]

            rows = []
            clf, classes = get_model()
            for ts, temp, humidity in zip(ht, htemp, hrh):
                hi = f_to_c(heat_index_fahrenheit(c_to_f(temp), humidity))
                cls_idx = int(clf.predict(np.array([[temp, humidity]]))[0])
                cls_lbl = classes[cls_idx]
                rows.append({
                    "time": ts,
                    "temp_C": temp,
                    "RH_%": humidity,
                    "heat_index_C": hi,
                    "risk_ml": cls_lbl
                })
            df = pd.DataFrame(rows)

            fig = plt.figure()
            plt.plot(pd.to_datetime(df["time"]), df["heat_index_C"], label="Heat Index (°C)")
            plt.title("Hourly Heat Index (next hours)")
            plt.xlabel("Time")
            plt.ylabel("Heat Index (°C)")
            plt.xticks(rotation=25)
            plt.grid(True, linestyle="--", alpha=0.3)
            st.pyplot(fig)

            st.subheader("Hourly forecast (truncated)")
            st.dataframe(df.head(hours))

            csv_bytes = df.to_csv(index=False).encode("utf-8")
            st.download_button("Download hourly CSV", data=csv_bytes, file_name="hourly_heat_risk.csv", mime="text/csv")

            st.subheader("Actionable Advice")
            tips = []
            if risk in ["Extreme Caution", "Danger", "Extreme Danger"]:
                tips.append("Stay hydrated and limit strenuous outdoor activity during peak afternoon hours.")
            if aqi_val is not None and aqi_val >= 201:
                tips.append("Air quality is Poor or worse — consider a well-fitting mask (N95) outdoors and keep windows closed during peak hours.")
            if uv is not None and uv >= 6:
                tips.append("UV index is high — seek shade and use sun protection.")
            if not tips:
                tips.append("Conditions currently manageable. Still follow standard precautions for heat and air quality.")
            st.markdown("\n".join([f"- {t}" for t in tips]))

            st.subheader("Ask a question about heat/air safety")
            q = st.text_input("Type your question (e.g., 'What to do during heat exhaustion?')")
            if q:
                ans = ask_advisor(q)
                st.info(ans)

    except Exception as e:
        st.exception(e)
else:
    st.info("Enter a city and click **Analyze Risk** to begin.")

