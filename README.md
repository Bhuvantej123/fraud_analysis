# 🏦 Banking Fraud Analysis & Detection Dashboard

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Interactive-red.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A comprehensive, end-to-end data analysis solution for detecting and visualizing fraudulent banking transactions. This project combines synthetic data generation, statistical anomaly detection, and interactive visualization to provide deep insights into fraud patterns.

![Fraud Analysis Preview](fraud_dashboard_preview.png)

---

## 📊 Project Overview

This project is designed to simulate a real-world banking environment where fraudulent activities are hidden within thousands of legitimate transactions. It provides tools for security analysts to identify high-risk customers, locations, and time-based patterns.

### Core Components
1.  **`generate_dataset.py`**: A robust data engine that creates a synthetic dataset of 5,000 transactions with embedded fraud patterns based on realistic rules (e.g., late-night transfers, high-value outliers).
2.  **`app.py`**: A premium, interactive Streamlit dashboard featuring 10+ dynamic charts, customizable filters, and real-time KPI tracking.
3.  **`fraud_dashboard.py`**: A static report generator that produces a high-resolution, multi-panel dashboard image (`output/fraud_dashboard.png`) for offline reporting.

---

## ✨ Key Features

-   **Interactive Filtering**: Filter data by date range, transaction type (TRANSFER, CASH_OUT, PAYMENT, etc.), and amount range.
-   **Statistical Anomaly Detection**: Implementation of a **Z-Score** method (Mean + 3σ) to flag suspicious transaction amounts.
-   **Temporal Analysis**: Weekly trends and a detailed **Day x Hour Heatmap** to identify peak fraud hours.
-   **Risk Profiling**: Automatic identification of **Top 10 High-Risk Customers** and high-risk geographic locations.
-   **Cyber Aesthetics**: A sleek, dark-mode interface designed for high-end security operations centers (SOC).

---

## 🛠️ Fraud Detection Methodology

The system uses a combination of rule-based generation and statistical detection:

### 1. Generation Rules (The "Attacker")
Fraudulent transactions are injected using specific behavioral triggers:
-   **High Value**: Transactions > Rs. 80,000 have a 70% chance of being fraud.
-   **Night Owls**: Transfers and Cash Outs between 1 AM and 4 AM are heavily weighted as fraudulent.
-   **Random Spikes**: 5% of all transactions are randomly assigned as fraud with 2x-5x amount multipliers.

### 2. Detection Logic (The "Defender")
The dashboard calculates a dynamic threshold based on the entire dataset's distribution:
```python
def detect_anomalies(df):
    mu, sigma = df['amount'].mean(), df['amount'].std()
    threshold = mu + 3 * sigma
    df['is_anomaly'] = (df['amount'] > threshold).astype(int)
    return df, threshold
```

---

## 💻 Important Code Snippets

### A. Synthetic Data Generation Logic
*Found in `generate_dataset.py`*
```python
# Specific Fraud Rule: High value transfers at night
if hour in [1, 2, 3, 4] and t_type in ['TRANSFER', 'CASH_OUT'] and random.random() < 0.4:
    is_fraud = 1
    amount = round(amount * random.uniform(1.5, 4), 2)
```

### B. Interactive KPI Rendering
*Found in `app.py`*
```python
def render_kpis(df, threshold):
    fraud_df = df[df['is_fraud'] == 1]
    # ... calculation of rates ...
    cols = st.columns(6)
    for col, (label, value, color, icon) in zip(cols, kpis):
        with col:
            st.markdown(f"""
            <div class="kpi-card" style="border-color: {color}33;">
                <div style="font-size:1.5rem">{icon}</div>
                <p class="kpi-value" style="color:{color}">{value}</p>
                <p class="kpi-label">{label}</p>
            </div>
            """, unsafe_allow_html=True)
```

### C. Multi-Panel Dashboard Construction
*Found in `fraud_dashboard.py`*
```python
# Complex GridSpec for static report generation
gs = gridspec.GridSpec(4, 4, figure=fig, hspace=0.48, wspace=0.38)
ax_heat = fig.add_subplot(gs[2, 2:4]) # Spanning multiple columns
im = ax_heat.imshow(heat_data.values, aspect='auto', cmap='YlOrRd')
```

---

## 🚀 Getting Started

### 1. Prerequisites
Ensure you have Python 3.8+ installed. Install the dependencies:
```bash
pip install -r requirements.txt
```

### 2. Generate Data
Create the synthetic banking dataset:
```bash
python generate_dataset.py
```

### 3. Launch Interactive Dashboard
Run the Streamlit application:
```bash
streamlit run app.py
```

### 4. Generate Static Report
Create the high-resolution PNG dashboard:
```bash
python fraud_dashboard.py
```

---

## 📋 Requirements
- `pandas`: Data manipulation and analysis.
- `numpy`: Numerical operations.
- `matplotlib`: Core visualization engine.
- `seaborn`: Statistical data visualization.
- `streamlit`: Web dashboard framework.

---

## 📁 Project Structure
```text
fraud_analysis/
├── data/                       # CSV storage
├── output/                     # Generated reports (PNG)
├── app.py                      # Main Streamlit application
├── fraud_dashboard.py          # Static report generator
├── generate_dataset.py         # Synthetic data engine
├── requirements.txt            # Dependency list
└── README.md                   # Project documentation
```

Developed with ❤️ for Financial Security Analysis.
