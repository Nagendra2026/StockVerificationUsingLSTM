# Stock Price Predictor

A web application for predicting stock prices using machine learning.

## Features

- Fetch historical stock data using Yahoo Finance API
- Predict future stock prices using Random Forest Regression
- Visualize historical and predicted stock prices
- Customizable forecast range (1 day, 5 days, 1 week, 1 month)

## Technologies Used

- Python
- Flask
- scikit-learn
- pandas
- numpy
- matplotlib
- yfinance
- HTML/CSS/JavaScript
- Chart.js

## Setup and Installation

1. Clone the repository
2. Install dependencies: `pip install -r requirements.txt`
3. Run the application: `python app.py`
4. Access the application at http://localhost:5000
5. Access the app from https://stockverificationusinglstm-z2bdi6wxt7gpaxvced5g2k.streamlit.app/
## Usage

1. Enter a stock symbol (e.g., AAPL, MSFT, GOOGL)
2. Select a prediction start date
3. Choose a forecast range
4. Click "Predict Price" to see the results

## Project Structure

- `app.py`: Main Flask application
- `templates/index.html`: Frontend interface
- `static/`: Directory for generated files (plots, models, data)

## License

MIT
