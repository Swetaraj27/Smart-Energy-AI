
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ----------------------------------
# 1. PAGE CONFIGURATION
# ----------------------------------

st.set_page_config(
    page_title="Smart Energy AI",
    page_icon="⚡",
    layout="wide"
)

# ----------------------------------
# 2. CUSTOM STYLING
# ----------------------------------

st.markdown("""
<style>
    .main {
        background-color: #0b1120;
    }
    .block-container {
        padding-top: 2rem;
    }
    .metric-card {
        background: #17243a;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #263750;
    }
    h1, h2, h3 {
        color: #e6edf7;
    }
</style>
""", unsafe_allow_html=True)

# ----------------------------------
# 3. LOAD PROJECT FILES
# ----------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

@st.cache_resource
def load_models():
    rf = joblib.load(MODEL_DIR / "random_forest.pkl")
    lr = joblib.load(MODEL_DIR / "linear_regression.pkl")
    iso = joblib.load(MODEL_DIR / "isolation_forest.pkl")

    with open(MODEL_DIR / "features.json", "r") as f:
        features = json.load(f)

    return rf, lr, iso, features


@st.cache_data
def load_data():
    energy = pd.read_csv(
        BASE_DIR / "hourly_data.csv",
        index_col=0,
        parse_dates=True
    )

    forecast = pd.read_csv(
        BASE_DIR / "forecast_results.csv",
        index_col=0,
        parse_dates=True
    )

    energy = energy.sort_index()
    forecast = forecast.sort_index()

    return energy, forecast


try:
    rf_model, lr_model, iso_model, features = load_models()
    hourly_df, forecast_df = load_data()

except Exception as e:
    st.error(f"Unable to load project files: {e}")
    st.stop()


# ----------------------------------
# 4. SIDEBAR NAVIGATION
# ----------------------------------

st.sidebar.title("⚡ Smart Energy AI")
st.sidebar.caption("Intelligent Energy Analytics")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Demand Forecasting",
        "Anomaly Detection",
        "Model Performance"
    ]
)

st.sidebar.divider()
st.sidebar.info(
    "Machine Learning powered electricity "
    "forecasting and anomaly detection."
)


# ----------------------------------
# 5. OVERVIEW PAGE
# ----------------------------------

if page == "Overview":

    st.title("⚡ Smart Energy AI")
    st.subheader("Smart Electricity Monitoring & Analytics")

    st.write(
        "An intelligent system for electricity demand "
        "forecasting and unusual consumption detection."
    )

    total_records = len(hourly_df)

    total_energy = hourly_df[
        "Global_active_power"
    ].sum()

    avg_power = hourly_df[
        "Global_active_power"
    ].mean()

    anomaly_count = (
        hourly_df["Anomaly"] == -1
    ).sum()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Records", f"{total_records:,}")
    col2.metric("Total Hourly Readings", f"{total_energy:,.2f}")
    col3.metric("Average Power", f"{avg_power:.2f} kW")
    col4.metric("Anomalies Detected", f"{anomaly_count:,}")

    st.divider()

    st.subheader("Electricity Consumption Trend")

    fig = px.line(
        hourly_df,
        x=hourly_df.index,
        y="Global_active_power",
        title="Historical Electricity Consumption",
        labels={
            "x": "Date",
            "Global_active_power": "Power (kW)"
        }
    )

    fig.update_layout(template="plotly_dark")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Dataset Preview")
    st.dataframe(hourly_df.tail(10), use_container_width=True)


# ----------------------------------
# 6. DEMAND FORECASTING PAGE
# ----------------------------------

elif page == "Demand Forecasting":

    st.title("📈 Electricity Demand Forecasting")

    st.write(
        "Random Forest Regressor predicts the next hourly "
        "electricity consumption using historical patterns."
    )

    # Recreate the same training features
    power = hourly_df["Global_active_power"]

    model_df = pd.DataFrame(index=hourly_df.index)

    model_df["target"] = power.shift(-1)
    model_df["hour"] = model_df.index.hour
    model_df["day"] = model_df.index.day
    model_df["day_of_week"] = model_df.index.dayofweek
    model_df["month"] = model_df.index.month

    model_df["lag_1"] = power.shift(1)
    model_df["lag_24"] = power.shift(24)
    model_df["lag_168"] = power.shift(168)

    model_df["rolling_24"] = power.rolling(24).mean()
    model_df["rolling_168"] = power.rolling(168).mean()

    model_df = model_df.dropna()

    latest_features = model_df[features].iloc[[-1]]

    prediction = rf_model.predict(latest_features)[0]

    st.subheader("Next Hour Demand Prediction")

    col1, col2 = st.columns(2)

    col1.metric(
        "Predicted Electricity Demand",
        f"{prediction:.3f} kW"
    )

    col2.metric(
        "Latest Recorded Consumption",
        f"{power.iloc[-1]:.3f} kW"
    )

    st.caption(
        "This is a one-step-ahead prediction using the "
        "latest available historical features."
    )

    st.divider()

    st.subheader("Actual vs Predicted Consumption")

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=forecast_df.index[:168],
        y=forecast_df["Actual"].iloc[:168],
        name="Actual Consumption",
        mode="lines"
    ))

    fig.add_trace(go.Scatter(
        x=forecast_df.index[:168],
        y=forecast_df["Predicted"].iloc[:168],
        name="Predicted Consumption",
        mode="lines"
    ))

    fig.update_layout(
        template="plotly_dark",
        xaxis_title="Date",
        yaxis_title="Power (kW)",
        hovermode="x unified"
    )

    st.plotly_chart(fig, use_container_width=True)


# ----------------------------------
# 7. ANOMALY DETECTION PAGE
# ----------------------------------

elif page == "Anomaly Detection":

    st.title("🚨 Electricity Anomaly Detection")

    st.write(
        "Isolation Forest identifies unusual electricity "
        "consumption patterns in the historical dataset."
    )

    anomaly_data = hourly_df.copy()

    normal_count = (
        anomaly_data["Anomaly"] == 1
    ).sum()

    abnormal_count = (
        anomaly_data["Anomaly"] == -1
    ).sum()

    anomaly_percentage = (
        abnormal_count / len(anomaly_data)
    ) * 100

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Observations", f"{len(anomaly_data):,}")
    col2.metric("Normal Readings", f"{normal_count:,}")
    col3.metric("Anomalies", f"{abnormal_count:,}")

    st.metric(
        "Detected Anomaly Percentage",
        f"{anomaly_percentage:.2f}%"
    )

    st.divider()

    st.subheader("Detected Unusual Consumption")

    normal = anomaly_data[
        anomaly_data["Anomaly"] == 1
    ]

    anomalies = anomaly_data[
        anomaly_data["Anomaly"] == -1
    ]

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=normal.index,
        y=normal["Global_active_power"],
        mode="lines",
        name="Normal Consumption",
        line=dict(color="#36a2eb")
    ))

    fig.add_trace(go.Scatter(
        x=anomalies.index,
        y=anomalies["Global_active_power"],
        mode="markers",
        name="Detected Anomalies",
        marker=dict(color="red", size=6)
    ))

    fig.update_layout(
        template="plotly_dark",
        xaxis_title="Date",
        yaxis_title="Power (kW)",
        hovermode="x unified"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Anomaly Records")

    st.dataframe(
        anomalies[["Global_active_power"]].tail(100),
        use_container_width=True
    )


# ----------------------------------
# 8. MODEL PERFORMANCE PAGE
# ----------------------------------

elif page == "Model Performance":

    st.title("📊 Machine Learning Model Performance")

    st.write(
        "Comparison of Linear Regression and Random Forest "
        "using the saved test predictions."
    )

    actual = forecast_df["Actual"]
    predicted = forecast_df["Predicted"]

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted)

    col1, col2, col3 = st.columns(3)

    col1.metric("Random Forest MAE", f"{mae:.4f}")
    col2.metric("Random Forest RMSE", f"{rmse:.4f}")
    col3.metric("Random Forest R²", f"{r2:.4f}")

    comparison = pd.DataFrame({
        "Model": ["Linear Regression", "Random Forest"],
        "MAE": [0.4753, 0.4051],
        "RMSE": [0.6295, 0.5650],
        "R2 Score": [0.2507, 0.3966]
    })

    st.subheader("Model Comparison")
    st.dataframe(comparison, use_container_width=True)

    st.subheader("MAE Comparison")

    fig = px.bar(
        comparison,
        x="Model",
        y="MAE",
        color="Model",
        title="Mean Absolute Error Comparison"
    )

    fig.update_layout(template="plotly_dark")
    st.plotly_chart(fig, use_container_width=True)

    st.success(
        "Random Forest performed better than Linear Regression "
        "on the evaluated test dataset."
    )


# ----------------------------------
# 9. FOOTER
# ----------------------------------

st.divider()

st.caption(
    "Smart Energy AI | Machine Learning Project | "
    "Electricity Demand Forecasting & Anomaly Detection"
)
