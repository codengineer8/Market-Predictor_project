import streamlit as st
import yfinance as yf
import pandas as pd
import pandas_ta as ta
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, VotingClassifier
from sklearn.metrics import accuracy_score
from sklearn.calibration import CalibratedClassifierCV

# 1. Page Configuration
st.set_page_config(page_title="Advanced Quant Desk", layout="wide")
st.title("⚡ Hyper-Optimized Market Predictor")

# 2. Sidebar Configuration
st.sidebar.header("⚙️ Strategy Settings")
ticker = st.sidebar.text_input("Asset Ticker", "BTC-USD")
time_horizon = st.sidebar.selectbox("Historical Training Data", [ "1y", "2y", "5y", "10y"])

if st.sidebar.button("Execute Quantitative Run"):
    with st.spinner(f"Extracting and engineering {ticker} dataset..."):
        
        # --- 1. DATA ACQUISITION ---
        data = yf.Ticker(ticker).history(period=time_horizon)
        
        # Safeguard: Check if Yahoo Finance actually returned any data
        if data.empty:
            st.error(f"❌ Ticker '{ticker}' not found or returned empty data. Check syntax (e.g., AAPL, TSLA, ETH-USD).")
        else:
            # --- 2. ADVANCED FEATURE ENGINEERING ---
            # Trend Clues
            data["3_Day_Mean"] = data["Close"].rolling(window=3).mean()
            data["7_Day_Roc"] = ta.roc(data["Close"], length=7) # Rate of Change
            
            # Momentum Clues
            data["RSI"] = ta.rsi(data["Close"], length=14)
            
            # SAFE IMPLEMENTATION: Extract MACD by its physical position (Column 0)
            macd_df = ta.macd(data["Close"], fast=12, slow=26, signal=9)
            if macd_df is not None and not macd_df.empty:
                data["MACD"] = macd_df.iloc[:, 0]
            
            # SAFE IMPLEMENTATION: Extract Bollinger Bands by physical position (Lower=0, Upper=2)
            bbands_df = ta.bbands(data["Close"], length=20, std=2)
            if bbands_df is not None and not bbands_df.empty:
                data["BB_Upper_Gap"] = bbands_df.iloc[:, 2] - data["Close"]
                data["BB_Lower_Gap"] = data["Close"] - bbands_df.iloc[:, 0]
            
            # Volume Clues
            data["Volume_7_Day_Avg"] = data["Volume"].rolling(window=7).mean()
            data["Volume_Ratio"] = data["Volume"] / data["Volume_7_Day_Avg"]
            
            # Define exact tracking predictors
            predictors = [
                "Close", "3_Day_Mean", "7_Day_Roc", "RSI", 
                "MACD", "BB_Upper_Gap", "BB_Lower_Gap", "Volume_Ratio"
            ]
            
            # Drop early rows where rolling window parameters aren't fully formed yet
            data = data.dropna(subset=predictors)
            
            # Safeguard: Ensure we still have a valid statistical matrix after dropping rows
            if len(data) < 100:
                st.error("❌ Insufficient data array depth remaining after processing indicator pipelines.")
            else:
                # --- 3. EXTRACT TODAY'S LIVE DATA Snapshots ---
                todays_data = data[predictors].iloc[-1:]

                # --- 4. CREATE HISTORICAL TARGETS (The Multi-Day Horizon) ---
           # Shifting by -5 asks: "Is the price higher 5 days from now?" 
        # This smooths out random daily noise and dramatically increases accuracy.
                data["Future_Close"] = data["Close"].shift(-5)
                data["Target"] = (data["Future_Close"] > data["Close"]).astype(int)
        
        # Drop the last 5 rows ONLY for the training pool because those days haven't happened yet
                ml_data = data.dropna(subset=["Future_Close"])
                
               
                
                # --- 5. CHRONOLOGICAL TRAIN/TEST SPLIT (80/20) ---
                split = int(len(ml_data) * 0.8)
                train = ml_data.iloc[:split]
                test = ml_data.iloc[split:] 
             # --- 6. THE PURE-TREE COMMITTEE ---
        rf = RandomForestClassifier(n_estimators=150, min_samples_split=75, random_state=1)
        hgb = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=31, random_state=1)
        
        arrogant_committee = VotingClassifier(
            estimators=[('Random Forest', rf), ('Hist Gradient Boost', hgb)],
            voting='soft'
        )
        
        # THE CURE: Probability Calibration
        # We wrap the arrogant committee in a lie-detector. 
        # cv=5 means it takes 5 mock exams to prove its confidence is real before finalizing.
        model = CalibratedClassifierCV(estimator=arrogant_committee, method='sigmoid', cv=5)
        
        model.fit(train[predictors], train["Target"])
                
            # --- 7. TOMORROW'S FORECAST (Calculated first to set the benchmark) ---
        future_probabilities = model.predict_proba(todays_data)
        confidence_down = future_probabilities[0][0]
        confidence_up = future_probabilities[0][1]
        
        # Figure out which way the AI is leaning and its exact confidence
        is_bullish = confidence_up > confidence_down
        max_conf = max(confidence_up, confidence_down)
        
        # --- 8. DYNAMIC HISTORICAL BACKTESTING (The Lie-Detector) ---
        # 1. The Baseline
        test_predictions = model.predict(test[predictors])
        baseline_accuracy = accuracy_score(test["Target"], test_predictions)
        
        # 2. The Dynamic Sniper
        test_probabilities = model.predict_proba(test[predictors])
        
        # Align our historical search with whatever direction the AI chose for tomorrow
        if is_bullish:
            hist_conf_array = test_probabilities[:, 1] # Look at historical UP confidence
            target_condition = 1 # A win means the market actually went UP
        else:
            hist_conf_array = test_probabilities[:, 0] # Look at historical DOWN confidence
            target_condition = 0 # A win means the market actually went DOWN
            
        results = pd.DataFrame({
            "Actual_Result": test["Target"].values,
            "Direction_Confidence": hist_conf_array
        })
        
        # Create our +/- 5% search bucket based on tomorrow's confidence
        lower_bound = max_conf - 0.05
        upper_bound = max_conf + 0.05
        
        similar_trades = results[(results["Direction_Confidence"] >= lower_bound) & 
                                 (results["Direction_Confidence"] <= upper_bound)]
                                 
        if len(similar_trades) > 0:
            sniper_accuracy = len(similar_trades[similar_trades["Actual_Result"] == target_condition]) / len(similar_trades)
            total_sniper_trades = len(similar_trades)
        else:
            sniper_accuracy = 0.0
            total_sniper_trades = 0

       # --- 9. DASHBOARD UI RENDERING ---
        st.markdown("---")
        col1, col2, col3, col4, col5 = st.columns(5) 
        
        # Shortened titles so Streamlit stops truncating them with "..."
        col1.metric("Ticker", ticker)
        col2.metric("Base Win", f"{baseline_accuracy * 100:.1f}%")
        
        # Dynamically updates but stays short
        col3.metric(f"~{max_conf * 100:.0f}% Hist. Win", f"{sniper_accuracy * 100:.1f}%", f"{total_sniper_trades} matches")
        
        col4.metric("AI Conf", f"{max_conf * 100:.1f}%")
        
        if confidence_up >= 0.60:
            col5.metric("Signal", "BUY 🟢")
        elif confidence_down >= 0.60:
            col5.metric("Signal", "SELL 🔴")
        else:
            col5.metric("Signal", "HOLD 🟡")
            
        st.subheader("Historical Context")
        st.line_chart(ml_data["Close"])