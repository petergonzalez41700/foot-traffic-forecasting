import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


#We first want to load in our data this being the foot traffic and reported actuals dataset
foot = pd.read_csv("foot_traffic.csv")
actuals = pd.read_csv("reported_actuals.csv")


#Give date time values to our dates to make it usable
foot["date"] = pd.to_datetime(foot["date"])
actuals["earnings_date"] = pd.to_datetime(actuals["earnings_date"])

#Mapping dates to fiscal quarter not calendar quarter hence why we have q1 -> Feb-Apr q2 -> May-Aug, etc
def get_fiscal_quarter(dt):
    m = dt.month
    y = dt.year
    if m in [2, 3, 4]:
        return f"{y}-Q1"
    elif m in [5, 6, 7]:
        return f"{y}-Q2"
    elif m in [8, 9, 10]:
        return f"{y}-Q3"
    else:
        return f"{y}-Q4"

#Apply each date to a fiscal quarter
foot["quarter"] = foot["date"].apply(get_fiscal_quarter)



#Aggregate daily traffic into quarterly metrics since KPIs are reported quarterly

#Summing across states to get total traffic per company (treating states as components of overall demand)

#Also included avg and volatility to capture consistency vs spikes in traffic
quarterly = (
    foot.groupby(["ticker", "quarter"], as_index=False)
    .agg(
        quarterly_traffic=("foot_traffic", "sum"),
        avg_daily_traffic=("foot_traffic", "mean"),
        traffic_volatility=("foot_traffic", "std"),
        max_daily_traffic=("foot_traffic", "max"),
        min_daily_traffic=("foot_traffic", "min")
    )
    .sort_values(["ticker", "quarter"])
)



#Add growth features to capture the trends rather than the raw traffic levels since it can vary alot by company size
#Helps normalize differences between large and small retailers

quarterly["traffic_qoq_growth"] = quarterly.groupby("ticker")["quarterly_traffic"].pct_change()
quarterly["traffic_yoy_growth"] = quarterly.groupby("ticker")["quarterly_traffic"].pct_change(4)
quarterly["avg_daily_qoq_growth"] = quarterly.groupby("ticker")["avg_daily_traffic"].pct_change()
quarterly["volatility_qoq_growth"] = quarterly.groupby("ticker")["traffic_volatility"].pct_change()



#Joining traffic features with reported data and handling bad data and cleans up any infinite values that we get from calculating growth
final = actuals.merge(quarterly, on=["ticker", "quarter"], how="left")
final = final.replace([np.inf, -np.inf], np.nan)

feature_cols = [
    "quarterly_traffic",
    "avg_daily_traffic",
    "traffic_volatility",
    "max_daily_traffic",
    "min_daily_traffic",
    "traffic_qoq_growth",
    "traffic_yoy_growth",
    "avg_daily_qoq_growth",
    "volatility_qoq_growth"
]

#Fill missing values by ticker to avoid dropping data
for col in feature_cols:
    final[col] = final.groupby("ticker")[col].transform(lambda x: x.fillna(x.median()))

final[feature_cols] = final[feature_cols].fillna(0)


#This is where we train our model using linear regression and to see if theres a predictive signal
X = final[feature_cols]
y_rev = final["reported_revenue_mm"]
y_sss = final["reported_sss_pct"]

#Used a simple linear model to test if traffic contains signal
#Prioritizing interpretability over complexity for this initial analysis
rev_model = LinearRegression()
sss_model = LinearRegression()

rev_model.fit(X, y_rev)
sss_model.fit(X, y_sss)

final["pred_revenue_mm"] = rev_model.predict(X)
final["pred_sss_pct"] = sss_model.predict(X)

#Evaluates how the prediction did compared to the actual data values
def print_metrics(y_true, y_pred, label):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    r2 = r2_score(y_true, y_pred)
    print(f"\n{label}")
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R2: {r2:.3f}")

print_metrics(final["reported_revenue_mm"], final["pred_revenue_mm"], "Revenue Forecast")
print_metrics(final["reported_sss_pct"], final["pred_sss_pct"], "SSS Forecast")

#Metrics from my run
#Revenue Forecast
#MAE: 18558.01
#RMSE: 31530.93
#R2: 0.191

#SSS Forecast
#MAE: 2.16
#RMSE: 2.74
#R2: 0.017

#Revenue shows some signal from traffic, but SSS is mostly noise and not well explained by traffic alone, look at R-squared values

#Based on the results, foot traffic is more useful for predicting revenue than SSS.
#Traffic reflects customer volume, which directly impacts total sales.
#SSS depends on additional factors like pricing and promotions, which are not captured in this data.

#Results vary by company, works better for bigger retailers and less consistent for smaller ones

#Saves the results for our Part 2 Web Application
final.to_csv("forecast_results.csv", index=False)

print("\nSaved file: forecast_results.csv")
print("\nColumns in forecast_results.csv:")
print(final.columns.tolist())