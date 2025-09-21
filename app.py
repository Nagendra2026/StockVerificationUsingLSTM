import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
import os
import joblib
import streamlit as st

# -----------------------------------------
# Functions
# -----------------------------------------

def get_stock_data(stock, start, end):
    try:
        data = yf.download(stock, start=start, end=end)
        if data.empty:
            raise ValueError("No stock data found. Check the stock symbol or date range.")
        return data['Close']
    except Exception as e:
        st.error(f"Error fetching stock data: {e}")
        return None

def build_model():
    return RandomForestRegressor(n_estimators=100, random_state=42)

def prepare_data(stock_data):
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(stock_data.values.reshape(-1, 1))

    training_data_len = int(len(scaled_data) * 0.67)
    x_train, y_train, x_test, y_test = [], [], [], []

    window_size = 30
    for i in range(window_size, training_data_len):
        x_train.append(scaled_data[i-window_size:i, 0])
        y_train.append(scaled_data[i, 0])

    for i in range(training_data_len, len(scaled_data) - window_size):
        x_test.append(scaled_data[i-window_size:i, 0])
        y_test.append(scaled_data[i, 0])

    x_train, y_train = np.array(x_train), np.array(y_train)
    x_test, y_test = np.array(x_test), np.array(y_test)

    return x_train, y_train, x_test, y_test, scaler, training_data_len, scaled_data, window_size

def forecast_future(model, last_sequence, forecast_days, scaler, window_size):
    future_predictions = []
    current_sequence = last_sequence.copy()

    for _ in range(forecast_days):
        current_input = current_sequence.reshape(1, -1)
        pred = model.predict(current_input)[0]
        future_predictions.append(pred)
        current_sequence = np.append(current_sequence[1:], pred)

    future_predictions = np.array(future_predictions).reshape(-1, 1)
    return scaler.inverse_transform(future_predictions)

def plot_predictions(stock_data, predicted_price, prediction_date, forecast_range):
    plt.figure(figsize=(14, 6))
    plt.title(f'Model Forecast starting {prediction_date.date()}', fontsize=16)
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Close Price USD ($)', fontsize=12)

    # Historical
    plt.plot(stock_data.index, stock_data.values, label='Actual Close Price', color='blue')

    # Future dates
    forecast_dates = pd.date_range(start=prediction_date, periods=forecast_range, freq='B')
    plt.plot(forecast_dates, predicted_price.flatten(), label='Forecasted Price',
             linestyle='dashed', marker='o', color='green')

    plt.axvline(x=prediction_date, color='red', linestyle='--', linewidth=2, label='Prediction Start')

    plt.xlim([stock_data.index[0], forecast_dates[-1] + timedelta(days=1)])
    plt.legend(loc='upper left')
    plt.grid(True)

    st.pyplot(plt)


# -----------------------------------------
# Streamlit App
# -----------------------------------------
st.title("📈 Stock Price Forecasting App")

# User inputs
stock_name = st.text_input("Enter Stock Symbol (e.g., AAPL, TSLA, MSFT):", "AAPL")
prediction_date = st.date_input("Select Prediction Start Date:", datetime.today())
forecast_range = st.slider("Number of Days to Forecast:", 1, 30, 5)

if st.button("Predict"):
    with st.spinner("Fetching and training model..."):
        end_date = prediction_date + timedelta(days=1)
        start_date = end_date - timedelta(days=365 * 5)

        stock_data = get_stock_data(stock_name, start_date, end_date)

        if stock_data is not None:
            # Save historical data
            csv_filename = f"{stock_name}_historical_data.csv"
            stock_data.to_csv(csv_filename)

            # Prepare data
            x_train, y_train, x_test, y_test, scaler, training_data_len, scaled_data, window_size = prepare_data(stock_data)

            model_filename = f"{stock_name}_rf_model.joblib"
            if os.path.exists(model_filename):
                model = joblib.load(model_filename)
            else:
                model = build_model()
                model.fit(x_train, y_train)
                joblib.dump(model, model_filename)

            # Forecast
            last_sequence = scaled_data[-window_size:].flatten()
            predicted_price = forecast_future(model, last_sequence, forecast_range, scaler, window_size)

            # Display results
            st.success(f"Predicted Closing Price after {forecast_range} days: **${predicted_price[-1][0]:.2f}**")

            st.subheader("📊 Historical vs Forecasted Prices")
            plot_predictions(stock_data, predicted_price, pd.to_datetime(prediction_date), forecast_range)

            st.subheader("📜 Historical Data Preview")
            st.dataframe(stock_data.tail(10))
            st.download_button(
                label="Download Historical Data",
                data=stock_data.to_csv().encode('utf-8'),
                file_name=csv_filename,
                mime="text/csv"
            )
