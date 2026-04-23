# Foot Traffic Forecasting Case Study

## Overview
This project evaluates whether daily foot traffic data can be used to forecast quarterly KPIs for retail companies, specifically revenue and same-store sales (SSS).

The goal is to determine if this data contains useful signal that could support investment decisions, particularly ahead of earnings.

---

## Setup

Create a virtual environment and install dependencies:

```bash
python3 -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

---

## Run Analysis

Run the data analysis script:

```bash
python Part_1_Data_Analysis_Script.py
```

This will:
- aggregate daily foot traffic into quarterly features  
- build simple regression models  
- evaluate performance  
- generate `forecast_results.csv`  

---

## Run App

Start the Streamlit application:

```bash
streamlit run Part_2_Web_Application.py
```

In the app:
- upload `forecast_results.csv`
- select a ticker  
- view predicted vs actual KPIs  
- review forecast performance  

---

## Key Notes

- A simple linear model was used to test whether foot traffic contains predictive signal  
- Results show moderate signal for revenue and very weak signal for SSS  
- Forecast accuracy varies across tickers, with stronger results for larger retailers  

---

## Project Files

```
Part_1_Data_Analysis_Script.py   # data processing and modeling
Part_2_Web_Application.py        # Streamlit app
requirements.txt                 # dependencies
summary.md                       # portfolio manager recommendation
```

---

## Assumptions & Limitations

- Foot traffic is treated as a proxy for customer demand  
- The analysis is performed in-sample (no train/test split)  
- The model does not account for pricing, promotions, or product mix  
- Aggregating data across states may introduce noise  

---

## Summary

See `summary.md` for the full portfolio manager recommendation and interpretation of results.
