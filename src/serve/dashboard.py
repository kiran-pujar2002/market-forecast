import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go
from streamlit_autorefresh import st_autorefresh
from datetime import datetime, time
import pytz
import os
import requests
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="OptionEdge Pro", page_icon="📈", layout="wide")

# Auto-refresh every 60 seconds
st_autorefresh(interval=60000, key="market_refresh")

# --- API URL DETECTION ---
try:
    API_URL = st.secrets["API_URL"]
except Exception:
    API_URL = "http://127.0.0.1:8000"

# --- EMAIL CONFIGURATION ---
SENDER_EMAIL = os.getenv("EMAIL_USER")
SENDER_PASSWORD = os.getenv("EMAIL_PASS")
RECEIVER_EMAIL = os.getenv("EMAIL_USER")

def send_email_alert(signal_type, strike, price, time_str):
    try:
        if not SENDER_EMAIL or not SENDER_PASSWORD:
            return False
        msg = MIMEMultipart()
        msg['From'] = SENDER_EMAIL
        msg['To'] = RECEIVER_EMAIL
        msg['Subject'] = f"🚨 TRADE ALERT: {signal_type} NIFTY {strike}"
        body = f"Signal: {signal_type}\nStrike: {strike} (ITM)\nTime: {time_str} IST\nPrice: {price}"
        msg.attach(MIMEText(body, 'plain'))
        server = smtplib.SMTP('smtp.gmail.com', 587)
        server.starttls()
        server.login(SENDER_EMAIL, SENDER_PASSWORD)
        server.sendmail(SENDER_EMAIL, RECEIVER_EMAIL, msg.as_string())
        server.quit()
        return True
    except Exception:
        return False

# --- NSE TRADING HOLIDAYS (2026) ---
NSE_HOLIDAYS = ["2026-01-26", "2026-02-17", "2026-03-03", "2026-03-26", "2026-03-31", "2026-04-03", "2026-04-14", "2026-05-01", "2026-05-28", "2026-06-26", "2026-09-14", "2026-10-02", "2026-10-20", "2026-11-10", "2026-11-24", "2026-12-25"]

# --- DOMAIN DATABASE ---
DOMAIN_STOCKS = {
    "Defence": ["HAL.NS", "BEL.NS", "BDL.NS", "MAZDOCK.NS"],
    "IT & Tech": ["TCS.NS", "INFY.NS", "HCLTECH.NS", "WIPRO.NS"],
    "Banking & Finance": ["HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS", "BAJFINANCE.NS"],
    "Auto": ["TATAMOTORS.NS", "MARUTI.NS", "M&M.NS", "BAJAJ-AUTO.NS"],
    "Green Energy": ["TATAPOWER.NS", "ADANIGREEN.NS", "SUZLON.NS", "NHPC.NS"]
}

# --- CUSTOM CSS ---
st.markdown("""
<style>
    .trade-box-buy { background-color: #0F3A2C; padding: 20px; border-radius: 10px; border: 2px solid #1DB954; }
    .trade-box-sell { background-color: #3A0F0F; padding: 20px; border-radius: 10px; border: 2px solid #E74C3C; }
    .trade-box-wait { background-color: #2C2C2C; padding: 20px; border-radius: 10px; border: 2px solid #F1C40F; }
    .trade-box-rsi { background-color: #3A0F0F; padding: 20px; border-radius: 10px; border: 2px solid #E74C3C; }
    .trade-box-premium { background-color: #1E2329; padding: 20px; border-radius: 10px; border: 2px solid #9B59B6; }
    .warning-banner { background-color: #E74C3C; color: white; padding: 15px; border-radius: 10px; text-align: center; font-weight: bold; margin-bottom: 20px; }
    h1, h2, h3 { color: #FFFFFF; }
    .rule-list { font-size: 14px; color: #DDDDDD; margin-top: 10px; }
</style>
""", unsafe_allow_html=True)

col_head, col_toggle = st.columns([3, 1])
with col_head: st.markdown("### OptionEdge Pro | Professional Rules Engine")
with col_toggle: email_alerts = st.toggle("📧 Enable Email Alerts")
st.divider()

# --- TIME & HOLIDAY CHECK (IST) ---
ist = pytz.timezone('Asia/Kolkata')
now = datetime.now(ist)
current_time = now.time()
time_string = now.strftime("%H:%M:%S")
today_str = now.strftime("%Y-%m-%d")
is_holiday = today_str in NSE_HOLIDAYS

open_start, open_end = time(9, 15), time(9, 45)
is_opening_zone = open_start <= current_time <= open_end
is_market_closed = (current_time > time(15, 15) or current_time < time(9, 15)) or is_holiday

# --- FETCH DATA (Daily for 200 EMA) ---
@st.cache_data(ttl=3600, show_spinner=False)
def fetch_daily_data():
    return yf.download("^NSEI", period="2y", interval="1d", multi_level_index=False)

@st.cache_data(ttl=60, show_spinner=False)
def fetch_intraday_data():
    return yf.download("^NSEI", period="5d", interval="15m", multi_level_index=False)

with st.spinner("Fetching daily & intraday data..."):
    df_daily = fetch_daily_data()
    df_intraday = fetch_intraday_data()

if not df_daily.empty and not df_intraday.empty:
    # --- CALCULATE DAILY INDICATORS ---
    df_daily['EMA_50'] = df_daily['Close'].ewm(span=50, adjust=False).mean()
    df_daily['EMA_200'] = df_daily['Close'].ewm(span=200, adjust=False).mean()
    
    daily_latest = df_daily.iloc[-1]
    daily_price = daily_latest['Close']
    daily_ema50 = daily_latest['EMA_50']
    daily_ema200 = daily_latest['EMA_200']
    
    # Rule 1: Trend Detection
    is_bullish_trend = (daily_price > daily_ema50) and (daily_ema50 > daily_ema200)
    is_bearish_trend = (daily_price < daily_ema50) and (daily_ema50 < daily_ema200)
    
    # --- CALCULATE INTRADAY INDICATORS ---
    df_intraday['EMA_20'] = df_intraday['Close'].ewm(span=20, adjust=False).mean()
    df_intraday['EMA_50'] = df_intraday['Close'].ewm(span=50, adjust=False).mean()
    
    latest = df_intraday.iloc[-1]
    current_price = round(latest['Close'], 2)
    intraday_ema20 = latest['EMA_20']
    intraday_ema50 = latest['EMA_50']
    
    # Distance from 20 EMA
    distance_from_ema20 = abs(current_price - intraday_ema20) / intraday_ema20
    
    # Rule 2 & 3: Pullback & Candle Confirmation
    # Check if price is near EMA 20 or 50 (within 0.3%)
    is_near_ema = (abs(current_price - intraday_ema20) / intraday_ema20 <= 0.003) or \
                  (abs(current_price - intraday_ema50) / intraday_ema50 <= 0.003)
    
    # Simple candle confirmation (Green candle for Buy, Red for Sell)
    is_bullish_candle = latest['Close'] > latest['Open']
    is_bearish_candle = latest['Close'] < latest['Open']
    
    atm_strike = round(current_price / 50) * 50
    itm_call_strike = atm_strike - 50 
    itm_put_strike = atm_strike + 50  
    
    # --- MAIN TABS ---
    tab_intraday, tab_selling, tab_sector = st.tabs(["⚡ Rules Engine", "🏦 Premium Selling", "🏛️ Sector Research"])
    
    # ==========================================
    # TAB 1: RULES ENGINE
    # ==========================================
    with tab_intraday:
        if current_time >= time(14, 45) and current_time < time(15, 15):
            st.markdown('<div class="warning-banner">🚨 WARNING: IT IS AFTER 2:45 PM. SQUARE OFF ALL OPEN POSITIONS.</div>', unsafe_allow_html=True)

        col_chart, col_signal = st.columns([2, 1])
        
        with col_chart:
            st.markdown("#### 📈 Market Overview (15m NIFTY + EMAs)")
            fig = go.Figure()
            fig.add_trace(go.Candlestick(x=df_intraday.index, open=df_intraday['Open'], high=df_intraday['High'], low=df_intraday['Low'], close=df_intraday['Close'], name="NIFTY"))
            fig.add_trace(go.Scatter(x=df_intraday.index, y=df_intraday['EMA_20'], line=dict(color='orange', width=1.5), name="20 EMA"))
            fig.add_trace(go.Scatter(x=df_intraday.index, y=df_intraday['EMA_50'], line=dict(color='blue', width=1.5), name="50 EMA"))
            fig.update_layout(height=450, margin=dict(l=0, r=0, t=30, b=0), xaxis_rangeslider_visible=False, template="plotly_dark")
            st.plotly_chart(fig, use_container_width=True)

        with col_signal:
            st.markdown("#### 🏆 Trade Signal")
            
            if is_market_closed:
                st.markdown(f'<div class="trade-box-wait"><h4>🔴 MARKET CLOSED</h4></div>', unsafe_allow_html=True)
            elif is_opening_zone:
                st.markdown(f'<div class="trade-box-wait"><h4>⏳ OPENING VOLATILITY</h4><p>Wait until 9:45 AM.</p></div>', unsafe_allow_html=True)
            else:
                # Check if trend is clear
                if not is_bullish_trend and not is_bearish_trend:
                    st.markdown(f'<div class="trade-box-wait"><h4>⏳ NO CLEAR TREND</h4><p>Daily 50 EMA and 200 EMA are conflicting. DO NOT TRADE.</p></div>', unsafe_allow_html=True)
                
                # BULLISH SETUP
                elif is_bullish_trend:
                    if is_near_ema and is_bullish_candle:
                        # Calculate Risk/Reward
                        stop_loss = round(latest['Low'] - 10, 2) # Swing low - buffer
                        risk = current_price - stop_loss
                        target = round(current_price + (risk * 2), 2) # 1:2 RR
                        
                        st.markdown(f"""
                        <div class="trade-box-buy">
                            <h4>🏆 HIGH PROBABILITY BUY</h4>
                            <h1 style="color: #1DB954;">BUY CALL</h1>
                            <p style="color: #AAA; font-size: 14px;">Signal: <b>{latest.name.strftime('%H:%M')} IST</b></p>
                            <p style="color: #FFF;">Trend: <b>BULLISH</b> (Price > 50 > 200 EMA)</p>
                            <p style="color: #FFF;">Entry: <b>₹{current_price}</b></p>
                            <p style="color: #FFF;">Stop Loss: <b style="color: #E74C3C;">₹{stop_loss}</b></p>
                            <p style="color: #FFF;">Target: <b style="color: #1DB954;">₹{target}</b></p>
                            <p style="color: #FFF;">R:R Ratio: <b>1:2</b></p>
                            <p style="color: #FFF;">Strike: <b>{itm_call_strike} CE (ITM)</b></p>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        if email_alerts:
                            if st.button("📧 Send BUY Alert"):
                                if send_email_alert("BUY CALL", itm_call_strike, current_price, time_string):
                                    st.success("Email Sent!")
                    else:
                        reason = "Waiting for pullback to 20/50 EMA." if not is_near_ema else "Waiting for Bullish Candle."
                        st.markdown(f'<div class="trade-box-wait"><h4>⏳ WAITING FOR BUY</h4><p>{reason}</p></div>', unsafe_allow_html=True)
                        
                # BEARISH SETUP
                elif is_bearish_trend:
                    if is_near_ema and is_bearish_candle:
                        stop_loss = round(latest['High'] + 10, 2) # Swing high + buffer
                        risk = stop_loss - current_price
                        target = round(current_price - (risk * 2), 2) # 1:2 RR
                        
                        st.markdown(f"""
                        <div class="trade-box-sell">
                            <h4>🏆 HIGH PROBABILITY SELL</h4>
                            <h1 style="color: #E74C3C;">BUY PUT</h1>
                            <p style="color: #AAA; font-size: 14px;">Signal: <b>{latest.name.strftime('%H:%M')} IST</b></p>
                            <p style="color: #FFF;">Trend: <b>BEARISH</b> (Price < 50 < 200 EMA)</p>
                            <p style="color: #FFF;">Entry: <b>₹{current_price}</b></p>
                            <p style="color: #FFF;">Stop Loss: <b style="color: #E74C3C;">₹{stop_loss}</b></p>
                            <p style="color: #FFF;">Target: <b style="color: #1DB954;">₹{target}</b></p>
                            <p style="color: #FFF;">R:R Ratio: <b>1:2</b></p>
                            <p style="color: #FFF;">Strike: <b>{itm_put_strike} PE (ITM)</b></p>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        if email_alerts:
                            if st.button("📧 Send SELL Alert"):
                                if send_email_alert("BUY PUT", itm_put_strike, current_price, time_string):
                                    st.success("Email Sent!")
                    else:
                        reason = "Waiting for pullback to 20/50 EMA." if not is_near_ema else "Waiting for Bearish Candle."
                        st.markdown(f'<div class="trade-box-wait"><h4>⏳ WAITING FOR SELL</h4><p>{reason}</p></div>', unsafe_allow_html=True)

            # Rule 6: Risk Management Reminder
            st.markdown("""
            <div class="rule-list">
            <b>Risk Rules:</b><br>
            • Risk only 0.5% - 1% of capital.<br>
            • Max 2 trades per day.<br>
            • Stop after 2 consecutive losses.<br>
            </div>
            """, unsafe_allow_html=True)

    # ==========================================
    # TAB 2: PREMIUM SELLING
    # ==========================================
    with tab_selling:
        st.markdown("#### 🏦 Option Selling (Theta Decay)")
        st.info("This strategy requires a range-bound market. Only sell when the daily trend is NEUTRAL.")
        safe_call_strike = atm_strike + 500
        safe_put_strike = atm_strike - 500
        
        if not is_bullish_trend and not is_bearish_trend and not is_market_closed:
            st.markdown(f'<div class="trade-box-premium"><h4>🏦 SELL STRATEGY</h4><p style="color: #1DB954;"><b>SELL {safe_call_strike} CE</b></p><p style="color: #1DB954;"><b>SELL {safe_put_strike} PE</b></p></div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="trade-box-wait"><h4>⏳ WAITING</h4><p>Market is trending. Do not sell options.</p></div>', unsafe_allow_html=True)

    # ==========================================
    # TAB 3: SECTOR RESEARCH
    # ==========================================
    with tab_sector:
        st.markdown("#### 🏛️ Sector & Domain Research")
        selected_domain = st.selectbox("Select a Sector", options=list(DOMAIN_STOCKS.keys()))
        if selected_domain:
            cols = st.columns(len(DOMAIN_STOCKS[selected_domain]))
            for idx, stock in enumerate(DOMAIN_STOCKS[selected_domain]):
                with cols[idx]:
                    st.markdown(f"**{stock}**")
                    try:
                        res = requests.post(f"{API_URL}/predict", json={"ticker": stock, "horizon": 252})
                        if res.status_code == 200:
                            result = res.json()
                            color = "#1DB954" if result['direction'] == "UP" else "#E74C3C"
                            st.markdown(f"<h3 style='color:{color}; margin:0;'>{result['direction']}</h3>", unsafe_allow_html=True)
                            st.caption(f"Confidence: {result['confidence']*100:.1f}%")
                            st.markdown(f"**Target:** ₹{result['target_price']}")
                    except Exception: st.error("API Error")

else:
    st.error("Could not fetch live market data.")

# --- BOTTOM METRICS & JOURNAL ---
st.divider()
c1, c2, c3, c4 = st.columns(4)
with c1: st.metric("NIFTY LTP", f"{current_price if not df_intraday.empty else 'N/A'}")
with c2: st.metric("Daily Trend", "BULLISH" if is_bullish_trend else ("BEARISH" if is_bearish_trend else "NEUTRAL"))
with c3: st.metric("Time (IST)", time_string)
with c4:
    status = "MARKET HOLIDAY" if is_holiday else ("OPENING VOLATILITY" if is_opening_zone else ("MARKET CLOSED" if is_market_closed else "TRADEABLE"))
    st.metric("Intraday Status", status)

st.divider()
st.subheader("📝 My Trade Journal")
LOG_FILE = "trade_journal.csv"

if os.path.exists(LOG_FILE):
    df_log = pd.read_csv(LOG_FILE)
    today = datetime.now(ist).strftime("%Y-%m-%d")
    trades_today = len(df_log[df_log['Date'] == today])
    
    if trades_today >= 2:
        st.warning(f"🛑 STOP TRADING: You have already logged {trades_today} trades today. Rule 6 says max 2 trades.")
    elif trades_today == 1:
        st.info(f"ℹ️ You have logged {trades_today} trade today. One more left before you must stop.")
    
    j1, j2, j3 = st.columns(3)
    j1.metric("Total Trades", len(df_log))
    j2.metric("Win Rate", f"{(len(df_log[df_log['Result'] == 'WIN']) / len(df_log)) * 100:.1f}%")
    j3.metric("Total Net PnL", f"₹{df_log['Net PnL'].sum():.2f}")
    st.dataframe(df_log, use_container_width=True)
else:
    st.info("No trades logged yet.")

with st.form("trade_log_form"):
    st.markdown("**Log a New Trade**")
    f1, f2, f3 = st.columns(3)
    with f1:
        trade_date = st.date_input("Date")
        instrument = st.text_input("Instrument")
    with f2:
        entry_price = st.number_input("Entry Price (₹)", min_value=0.0, step=0.05)
        exit_price = st.number_input("Exit Price (₹)", min_value=0.0, step=0.05)
    with f3:
        qty = st.number_input("Quantity (Lots)", min_value=1, value=1)
        net_pnl = st.number_input("Net PnL (₹)", step=1.0)
    reason = st.selectbox("Reason for Exit", ["Target Hit", "Stop Loss Hit", "Manual Exit", "Time Exit"])
    submitted = st.form_submit_button("Save Trade to Journal")
    if submitted:
        result = "WIN" if net_pnl > 0 else "LOSS"
        new_trade = pd.DataFrame([{"Date": trade_date.strftime("%Y-%m-%d"), "Instrument": instrument, "Entry": entry_price, "Exit": exit_price, "Qty": qty * 65, "Net PnL": net_pnl, "Result": result, "Reason": reason}])
        if os.path.exists(LOG_FILE): new_trade.to_csv(LOG_FILE, mode='a', header=False, index=False)
        else: new_trade.to_csv(LOG_FILE, mode='w', header=True, index=False)
        st.success("Trade saved!"); st.rerun()

st.caption("Built by Kiran Halepujari | Rules-Based Institutional Engine")