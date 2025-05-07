# Import necessary libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
import os
import joblib
from flask import Flask, request, render_template, send_from_directory, jsonify

app = Flask(__name__)

# Function to fetch stock data
def get_stock_data(stock, start, end):
    try:
        data = yf.download(stock, start=start, end=end)
        if data.empty:
            raise ValueError("No stock data found. Check the stock symbol or date range.")
        return data['Close']
    except Exception as e:
        print(f"Error fetching stock data: {e}")
        return None

# Function to build a model
def build_model():
    # Using Random Forest as it's good for time series forecasting
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    return model

# Function to prepare data for training
def prepare_data(stock_data):
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(stock_data.values.reshape(-1, 1))

    training_data_len = int(len(scaled_data) * 0.67)
    x_train, y_train, x_test, y_test = [], [], [], []
    
    # Use 30 days of data to predict the next day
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

# Function to forecast next 'n' days
def forecast_future(model, last_sequence, forecast_days, scaler, window_size):
    future_predictions = []
    current_sequence = last_sequence.copy()

    for _ in range(forecast_days):
        # Reshape for prediction
        current_input = current_sequence.reshape(1, -1)
        # Make prediction
        pred = model.predict(current_input)[0]
        future_predictions.append(pred)

        # Update sequence for next prediction
        current_sequence = np.append(current_sequence[1:], pred)

    future_predictions = np.array(future_predictions).reshape(-1, 1)
    return scaler.inverse_transform(future_predictions)

# Function to plot actual vs predicted prices
def plot_predictions(stock_data, predicted_price, prediction_date, forecast_range):
    import pandas as pd
    plt.figure(figsize=(14, 6))
    plt.title(f'Model Forecast starting {prediction_date.date()}', fontsize=16)
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Close Price USD ($)', fontsize=12)

    # Plot historical data
    plt.plot(stock_data.index, stock_data.values, label='Actual Close Price', color='blue')

    # Generate future business days
    forecast_dates = pd.date_range(start=prediction_date, periods=forecast_range, freq='B')

    # Plot predicted prices
    plt.plot(forecast_dates, predicted_price.flatten(), label='Forecasted Price', linestyle='dashed', marker='o', color='green')

    # Vertical line for forecast start
    plt.axvline(x=prediction_date, color='red', linestyle='--', linewidth=2, label='Prediction Start')

    # ❗ Extend x-axis limits
    plt.xlim([stock_data.index[0], forecast_dates[-1] + timedelta(days=1)])

    plt.legend(loc='upper left')
    plt.grid(True)

    # Save plot
    output_path = os.path.join('static', 'plot.png')
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    return output_path



@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    stock_name = data.get('symbol')
    prediction_date_str = data.get('prediction_date')
    forecast_range = int(data.get('days', 1))

    try:
        prediction_date = datetime.strptime(prediction_date_str, '%Y-%m-%d')
    except ValueError:
        return jsonify({"error": "Invalid date format! Please use YYYY-MM-DD."})

    end_date = prediction_date + timedelta(days=1)
    start_date = end_date - timedelta(days=365 * 5)
    stock_data = get_stock_data(stock_name, start_date, end_date)

    if stock_data is None:
        return jsonify({"error": "Failed to fetch stock data."})

    csv_filename = f"{stock_name}_historical_data.csv"
    stock_data.to_csv(os.path.join("static", csv_filename))

    x_train, y_train, x_test, y_test, scaler, training_data_len, scaled_data, window_size = prepare_data(stock_data)
    model_filename = os.path.join("static", f"{stock_name}_rf_model.joblib")

    if os.path.exists(model_filename):
        model = joblib.load(model_filename)
    else:
        model = build_model()
        model.fit(x_train, y_train)
        joblib.dump(model, model_filename)

    last_sequence = scaled_data[-window_size:].flatten()
    predicted_price = forecast_future(model, last_sequence, forecast_range, scaler, window_size)

    plot_path = plot_predictions(stock_data, predicted_price, prediction_date, forecast_range)

    return jsonify({
        "predicted_price": float(round(predicted_price[-1][0], 2)),
        "labels": [str(d.date()) for d in stock_data.index[-30:]],
        "actual_prices": [float(p) for p in stock_data[-30:].values.flatten()],
        "image": f"{plot_path}?v={datetime.now().timestamp()}"

})


if __name__ == '__main__':
    app.run(debug=True)