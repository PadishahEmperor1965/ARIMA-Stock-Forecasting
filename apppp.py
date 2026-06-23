import streamlit as st
import pandas as pd
import yfinance as yf
import plotly.graph_objects as go

from pmdarima import auto_arima
from datetime import datetime

st.set_page_config(
    page_title="ARIMA Stock Forecast",
    layout="wide"
)

st.title("📈 Indian Stock Forecasting using Auto-ARIMA")

stocks = {
    "Reliance Industries": "RELIANCE.NS",
    "TCS": "TCS.NS",
    "Infosys": "INFY.NS",
    "HDFC Bank": "HDFCBANK.NS",
    "ICICI Bank": "ICICIBANK.NS",
    "SBI": "SBIN.NS",
    "L&T": "LT.NS",
    "ITC": "ITC.NS",
    "Bharti Airtel": "BHARTIARTL.NS",
    "Axis Bank": "AXISBANK.NS"
}

stock_name = st.selectbox(
    "Select Stock",
    list(stocks.keys())
)

ticker = stocks[stock_name]

if st.button("Generate Forecast"):

    with st.spinner("Downloading data and fitting model..."):

        data = yf.download(
            ticker,
            period="5y",
            auto_adjust=True,
            progress=False
        )

        if data.empty:
            st.error("No data available.")
            st.stop()

        close = data["Close"]

        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]

        close = close.dropna()

        st.subheader("Historical Data")

        st.dataframe(
            close.tail(10)
        )

        model = auto_arima(
            close,
            seasonal=False,
            trace=False,
            suppress_warnings=True,
            error_action="ignore"
        )

        st.success(
            f"Selected ARIMA Order: {model.order}"
        )

        target_date = pd.Timestamp(
            "2027-06-30"
        )

        forecast_steps = (
            target_date - close.index[-1]
        ).days

        if forecast_steps < 30:
            forecast_steps = 30

        forecast, conf_int = model.predict(
            n_periods=forecast_steps,
            return_conf_int=True
        )

        forecast_dates = pd.date_range(
            start=close.index[-1] + pd.Timedelta(days=1),
            periods=forecast_steps
        )

        forecast_df = pd.DataFrame({
            "Date": forecast_dates,
            "Forecast": forecast,
            "Lower95": conf_int[:, 0],
            "Upper95": conf_int[:, 1]
        })

        june2027 = forecast_df[
            forecast_df["Date"].dt.strftime("%Y-%m")
            == "2027-06"
        ]

        st.subheader("June 2027 Forecast")

        st.dataframe(june2027)

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=close.index,
                y=close.values,
                mode="lines",
                name="Historical"
            )
        )

        fig.add_trace(
            go.Scatter(
                x=forecast_df["Date"],
                y=forecast_df["Forecast"],
                mode="lines",
                name="Forecast"
            )
        )

        fig.add_trace(
            go.Scatter(
                x=forecast_df["Date"],
                y=forecast_df["Upper95"],
                line=dict(width=0),
                showlegend=False
            )
        )

        fig.add_trace(
            go.Scatter(
                x=forecast_df["Date"],
                y=forecast_df["Lower95"],
                fill="tonexty",
                line=dict(width=0),
                name="95% Confidence Interval"
            )
        )

        fig.update_layout(
            title=f"{stock_name} Forecast to June 2027",
            xaxis_title="Date",
            yaxis_title="Price"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        csv = june2027.to_csv(
            index=False
        )

        st.download_button(
            "Download June 2027 Forecast",
            csv,
            file_name=f"{ticker}_June2027.csv",
            mime="text/csv"
        )
