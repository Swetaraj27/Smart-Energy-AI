# ⚡ Smart Energy AI

### Intelligent Electricity Demand Forecasting and Anomaly Detection System

Smart Energy AI is a Machine Learning-based application that analyzes historical electricity consumption data, forecasts future electricity demand, and detects unusual electricity consumption patterns.

## 🚀 Live Demo

[Explore Smart Energy AI](https://smart-energy-ai-gpj3sre52zacntp4sxyg9j.streamlit.app)

## ✨ Key Features

- **Electricity Demand Forecasting:** Predicts next-hour electricity consumption using Random Forest Regressor.
- **Anomaly Detection:** Identifies unusual electricity consumption patterns using Isolation Forest.
- **Data Visualization:** Displays historical electricity consumption trends.
- **Model Comparison:** Compares Linear Regression and Random Forest performance.
- **Interactive Dashboard:** Built using Streamlit.

## 🛠️ Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Plotly
- Streamlit
- Joblib
- GitHub

## 🤖 Machine Learning Models

1. Linear Regression
2. Random Forest Regressor
3. Isolation Forest

## 📊 Model Performance

| Model | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Linear Regression | 0.4753 | 0.6295 | 0.2507 |
| Random Forest | 0.4051 | 0.5650 | 0.3966 |

Random Forest performed better than Linear Regression on the test dataset.

## 🚨 Anomaly Detection Results

- Total Observations: 34,589
- Normal Observations: 33,985
- Detected Anomalies: 604
- Anomaly Percentage: 1.75%

*Anomalies represent unusual consumption patterns and do not necessarily indicate confirmed faults or electricity theft.*

## 📂 Project Structure

```text
Smart-Energy-AI/
│
├── app.py
├── hourly_data.csv
├── forecast_results.csv
├── requirements.txt
├── .gitignore
│
└── models/
    ├── random_forest.pkl
    ├── linear_regression.pkl
    ├── isolation_forest.pkl
    └── features.json
```

## ⚙️ Run Locally

**1. Clone the repository**

```bash
git clone https://github.com/Swetaraj27/Smart-Energy-AI.git
```

**2. Navigate to the project folder**

```bash
cd Smart-Energy-AI
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the application**

```bash
streamlit run app.py
```

## 📚 Dataset

Individual Household Electric Power Consumption dataset from the UCI Machine Learning Repository.

[Dataset Link](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption)

## 🎯 Project Objective

To demonstrate how machine learning can forecast electricity demand and identify unusual consumption patterns through an interactive analytics dashboard.

## 👩‍💻 Developed By

**Sweta Raj**

B.Tech – Computer Science and Engineering
