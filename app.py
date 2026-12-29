"""Car price prediction app.   Run:  streamlit run app.py"""
import html, json
from pathlib import Path
import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

HERE = Path(__file__).parent
MODEL_FILE = HERE / "car_price_model.joblib"                 # saved by notebook 03
DATA_FILE = HERE / "Model_mapped_dataset.csv"    # dropdown lists and market figures
RATES_FILE = HERE / "rates.json"                             # written by admin.py
SPECS = ["Bodytype", "Fueltype", "Transmission"]            # chosen independently of the model

st.set_page_config(page_title="Car Price Estimator", page_icon="🚗", layout="wide")
st.markdown("""<style>
#MainMenu, footer, header {visibility:hidden}
.stApp {background:linear-gradient(180deg,#eef3ff,#f8faff)}
.block-container {max-width:1280px; padding-top:1.5rem}
.hero, .card {background:linear-gradient(135deg,#111c3a,#1e3a8a 70%,#1d4ed8); border:1px solid #2b4a9b; border-radius:18px; color:#fff}
.hero {padding:30px 36px; margin-bottom:18px}
.hero h1 {color:#fff; margin:0; padding:0; font-size:2.2rem}
.chip {display:inline-block; margin:12px 8px 0 0; padding:5px 14px; border-radius:20px; background:rgba(255,255,255,.13); font-size:.85rem}
.card {padding:24px 26px}
.big {font-size:3rem; font-weight:800; line-height:1.2}
.row {display:flex; gap:12px; margin-top:14px}
.row > div {flex:1}
.mid {text-align:center}
.right {text-align:right}
.bar {position:relative; height:10px; border-radius:6px; margin-top:8px; background:linear-gradient(90deg,#f87171,#fbbf24,#34d399,#fbbf24,#f87171)}
.bar i {position:absolute; top:-5px; width:4px; height:20px; border-radius:2px; background:#fff}
.box, .stat {border-radius:12px; padding:12px 14px}
.box {background:rgba(255,255,255,.08); border:1px solid rgba(255,255,255,.18)}
.stat {background:#fff; border:1px solid #dbe4f5}
.stat b {display:block; font-size:1.3rem; color:#0f172a}
.stat {color:#64748b; font-size:.8rem}
div.stButton > button {width:100%; height:3.2rem; border:0; border-radius:12px; font-weight:700; color:#fff; background:linear-gradient(90deg,#2563eb,#06b6d4)}
.st-key-inputs {background:rgba(37,99,235,.07); border:1px solid rgba(37,99,235,.22) !important; border-radius:18px}
.st-key-inputs [data-baseweb="select"] > div, .st-key-inputs [data-baseweb="input"],
.st-key-inputs [data-baseweb="base-input"], .st-key-inputs [data-testid="stNumberInputContainer"],
.st-key-inputs input, .st-key-inputs button[data-testid^="stNumberInput"] {background-color:rgba(219,234,254,.65) !important; color:#0f172a !important}
.st-key-inputs [data-baseweb="select"] > div, .st-key-inputs [data-testid="stNumberInputContainer"] {border:1px solid rgba(37,99,235,.28) !important; border-radius:10px}
.step {display:flex; align-items:center; gap:12px; margin:8px 0; font-size:1.2rem; font-weight:700; color:#0f172a}
.step span {display:flex; align-items:center; justify-content:center; width:36px; height:36px; border-radius:50%; color:#fff;
  background:linear-gradient(135deg,#2563eb,#06b6d4); box-shadow:0 0 0 5px rgba(37,99,235,.15), 0 4px 10px rgba(37,99,235,.35)}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def load_model(modified):
    return joblib.load(MODEL_FILE)


@st.cache_data
def load_data(modified):
    cols = ["Month", "Brand", "Model", "District", "Condition", "YearofManufacture", "Enginecapacity", "Price"] + SPECS
    df = pd.read_csv(DATA_FILE, usecols=cols, low_memory=False).dropna()
    for c in ["Month", "YearofManufacture", "Enginecapacity", "Price"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna()
    for c in ["Brand", "Model", "District", "Condition"] + SPECS:
        df[c] = df[c].astype(str).str.strip()
    df[["Brand", "Model"]] = df[["Brand", "Model"]].apply(lambda s: s.str.upper())
    return df[df["Price"].between(100_001, 999_999_999)
              & df["Enginecapacity"].between(201, 4999)
              & ~df["Brand"].str.startswith("OTHER") & ~df["Model"].str.startswith("OTHER")]


def estimate_prices(cars, b, rates):
    """Price of each car in the list. Same steps as estimate_price() in notebook 03."""
    x = pd.DataFrame(cars)
    for name, value in rates.items():
        x[name] = value
    x["Vehicle_Age"] = (b["latest_month"] // 100 - x["YearofManufacture"]).clip(lower=0)
    x["Mileage_per_Year"] = x["Mileage"] / x["Vehicle_Age"].clip(lower=1)
    x["Brand_Group"], x["Model_Group"], x["District_Group"] = x["Brand"], x["Model"], x["District"]
    fallback = {"Brand_Group": "RARE_BRAND", "Model_Group": "RARE_MODEL", "District_Group": "OTHER"}
    for c in b["cat_features"]:
        known = b["categories"][c]
        other = fallback[c] if fallback.get(c) in known else known[0]
        x[c] = pd.Categorical(x[c].where(x[c].isin(known), other), categories=known)
    return np.exp(b["model"].predict(x[b["features"]]))


def step(number, title):
    st.markdown(f'<div class="step"><span>{number}</span>{title}</div>', unsafe_allow_html=True)


def money(v):
    return f"LKR {v / 1e6:.2f}M"


def line_chart(data, x, title, current):
    base = alt.Chart(data).encode(x=alt.X(x, title=title, scale=alt.Scale(zero=False)),
                                  y=alt.Y("Price", title="LKR millions"))
    dot = base.transform_filter(alt.datum[x] == current).mark_point(size=140, filled=True, color="#fb923c")
    st.altair_chart(base.mark_line(color="#2563eb", strokeWidth=3) + dot, width="stretch")


# ---------------- load files ----------------
for f in (MODEL_FILE, DATA_FILE):
    if not f.exists():
        st.error(f"File not found: put {f.name} next to app.py")
        st.stop()
bundle = load_model(MODEL_FILE.stat().st_mtime)
data = load_data(DATA_FILE.stat().st_mtime)
data = data[data["Brand"].isin(bundle["categories"]["Brand_Group"]) & data["Model"].isin(bundle["categories"]["Model_Group"])]
rates = json.loads(RATES_FILE.read_text()) if RATES_FILE.exists() else bundle["latest_rates"]
latest = str(bundle["latest_month"])

st.markdown(f"""<div class="hero"><h1>What is your car worth today?</h1>
<div>Pick your car, add a few details and get a market price estimate with a lower and upper range.</div>
<span class="chip">⚡ {bundle['model_name']} model</span></div>""", unsafe_allow_html=True)

left, right = st.columns([1.15, 1], gap="large")

# ---------------- inputs ----------------
with left, st.container(border=True, key="inputs"):
    step(1, "Your car")
    a, b = st.columns(2)
    brand = a.selectbox("Brand", sorted(data["Brand"].unique()), index=None, placeholder="Select brand")
    of_brand = data[data["Brand"] == brand]
    model = b.selectbox("Model", sorted(of_brand["Model"].unique()), index=None, placeholder="Select model",
                        key=f"model_{brand}", disabled=not brand)
    of_model = of_brand[of_brand["Model"] == model]

    step(2, "Specifications")
    linked = {}
    for col, name, label in zip(st.columns(3), SPECS, ["Body type", "Fuel type", "Transmission"]):
        linked[name] = col.selectbox(label, data[name].value_counts().index.tolist(), key=name)

    a, b = st.columns(2)
    latest_year = int(latest[:4])
    engine = a.number_input("Engine capacity (cc)", 201, 4999, 1500, step=100)
    year = b.number_input("Year of manufacture", 1950, latest_year, latest_year - 8)

    step(3, "Condition, usage & location")
    a, b, c = st.columns(3)
    condition = a.selectbox("Condition", data["Condition"].value_counts().index)
    mileage = b.number_input("Mileage (km)", 0, 999_999, 60_000, step=5_000)
    districts = sorted(data["District"].unique())
    district = c.selectbox("District", districts, index=districts.index("Colombo") if "Colombo" in districts else 0)

    if st.button("Get my car's price →"):
        if brand and model:
            st.session_state.car = {"Brand": brand, "Model": model, **linked, "YearofManufacture": year,
                                    "Enginecapacity": engine, "Mileage": int(mileage), "District": district,
                                    "Condition": condition}
        else:
            st.warning("Please select the brand and model.")

# ---------------- result ----------------
car = st.session_state.get("car")
with right:
    if not car:
        st.markdown('<div class="card mid"><div class="big">🚗</div>Your estimate will appear here.</div>', unsafe_allow_html=True)
        st.stop()

    price = float(estimate_prices([car], bundle, rates)[0])
    low, high = price * bundle["range_bounds"][np.digitize(price, bundle["range_edges"])]
    spot = min(max((price - low) / max(high - low, 1), 0), 1) * 100
    title = html.escape(f"{car['YearofManufacture']} {car['Brand']} {car['Model']} · {car['Enginecapacity']:,} cc · "
                        f"{car['Fueltype']} · {car['Transmission']}")
    st.markdown(f"""<div class="card"><small>ESTIMATED MARKET PRICE</small><div><b>{title}</b></div>
<div class="big">{money(price)}</div><small>≈ LKR {price:,.0f}</small>
<div class="row"><div>Low<br><b>{money(low)}</b></div><div class="mid">Most likely<br><b>{money(price)}</b></div><div class="right">High<br><b>{money(high)}</b></div></div>
<div class="bar"><i style="left:{spot:.0f}%"></i></div>
<div class="row"><div class="box"><small>LOWER SIDE</small><br><b style="color:#fca5a5">− LKR {price - low:,.0f} ({low / price - 1:.0%})</b></div>
<div class="box"><small>UPPER SIDE</small><br><b style="color:#86efac">+ LKR {high - price:,.0f} (+{high / price - 1:.0%})</b></div></div>
<div class="row"><small>About 8 of 10 comparable cars are expected inside this range. It is an estimate of the asking price.</small></div></div>""",
                unsafe_allow_html=True)

    # similar adverts: same model and year, last 12 months of the data
    months = sorted(data["Month"].unique())[-12:]
    similar = data[(data["Brand"] == car["Brand"]) & (data["Model"] == car["Model"])
                   & (data["YearofManufacture"] == car["YearofManufacture"]) & data["Month"].isin(months)]["Price"]
    if len(similar):
        q1, med, q3 = similar.quantile([0.25, 0.5, 0.75])
        median_text, spread = money(med), f"{q1 / 1e6:.1f}–{q3 / 1e6:.1f}M"
    else:
        median_text = spread = "–"
    st.markdown(f"""<div class="row"><div class="stat">MARKET MEDIAN<b>{median_text}</b>all mileages</div>
<div class="stat">TYPICAL SPREAD<b>{spread}</b>middle 50% of adverts</div></div>""", unsafe_allow_html=True)

# ---------------- what changes the price ----------------
with st.container(border=True):
    st.markdown("#### 🔍 What changes the price?")
    st.caption("The same model run again with only one thing changed.")
    tab_km, tab_year = st.tabs(["Mileage", "Year of manufacture"])
    with tab_km:
        kms = sorted(set(range(0, 300_001, 10_000)) | {car["Mileage"]})
        prices = estimate_prices([{**car, "Mileage": k} for k in kms], bundle, rates)
        line_chart(pd.DataFrame({"Mileage": kms, "Price": prices / 1e6}), "Mileage", "Mileage (km)", car["Mileage"])
    with tab_year:
        y = car["YearofManufacture"]
        span = list(range(y - 6, min(y + 6, int(latest[:4])) + 1))
        prices = estimate_prices([{**car, "YearofManufacture": v} for v in span], bundle, rates)
        line_chart(pd.DataFrame({"Year": span, "Price": prices / 1e6}), "Year", "Year of manufacture", y)