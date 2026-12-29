"""Backend page to set the latest rates.   Run on your own computer only:
   streamlit run admin.py --server.address localhost --server.port 8502"""
import json
from datetime import date
from pathlib import Path
import joblib
import streamlit as st

HERE = Path(__file__).parent
RATES_FILE = HERE / "rates.json"

st.set_page_config(page_title="Rate settings", page_icon="⚙️")
st.title("⚙️ Latest rates")

bundle = joblib.load(HERE / "car_price_model.joblib")
rates = json.loads(RATES_FILE.read_text()) if RATES_FILE.exists() else bundle["latest_rates"]

usd = st.number_input("USD rate (LKR, monthly average)", 1.0, 2000.0, float(rates["USD_Rate"]), format="%.2f")
awlr = st.number_input("AWLR (%, monthly average)", 0.0, 100.0, float(rates["AWLR_Rate"]), format="%.2f")

if st.button("Save rates", type="primary"):
    RATES_FILE.write_text(json.dumps({"USD_Rate": usd, "AWLR_Rate": awlr, "updated": str(date.today())}))
    st.success("Saved. The app uses these rates from the next estimate.")

if "updated" in rates:
    st.caption(f"Last updated: {rates['updated']}")
