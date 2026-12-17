# 📊 Retail Demand Forecasting & Sales Planning

**A data analytics and machine learning capstone using the Walmart M5 Forecasting dataset**  
**Tools:** Python · Pandas · NumPy · Scikit-learn · Time Series Analysis · Plotly

---

## 📌 Project Overview

Retail Demand Forecasting & Sales Planning is an end-to-end data analytics and machine learning project built using the **Walmart M5 Forecasting dataset**. The project studies historical daily product demand across Walmart stores and departments, explores calendar and price-related patterns, and develops machine learning models to forecast future unit sales.

The original item-store sales data is aggregated into a daily **store-department-level** dataset. Calendar events, SNAP availability and weekly selling-price information are added to the analysis. Time-based features are then created to train and evaluate forecasting models without randomly shuffling the dates.

The selected Random Forest model is used to generate a **28-day recursive demand forecast**. The results are presented through an interactive, standalone HTML dashboard with filters for state, store and department.

The project is intended to support demand analysis and sales planning. It does not directly calculate inventory quantities or reorder recommendations because stock on hand, supplier lead times and replenishment costs are not included in the dataset.

---

## 🎯 Objectives

| No. | Objective |
|---|---|
| 1 | Analyze Walmart's historical daily unit sales. |
| 2 | Understand demand patterns across stores, departments and states. |
| 3 | Explore weekly, monthly, seasonal and holiday-related demand patterns. |
| 4 | Study calendar events, SNAP availability and selling-price information. |
| 5 | Aggregate item-store sales into daily store-department demand. |
| 6 | Perform data cleaning, quality checks and feature engineering. |
| 7 | Build time-aware baseline and machine learning forecasting models. |
| 8 | Compare models using validation data and select the best-performing approach. |
| 9 | Evaluate the selected model on a separate final test period. |
| 10 | Generate a 28-day forecast and communicate results through an interactive dashboard. |

---

## 📂 Dataset

**Dataset:** [M5 Forecasting Accuracy – Walmart](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data)  
**Original source:** Walmart historical retail sales data, published through the Kaggle M5 Forecasting Accuracy competition.

The notebook uses three main CSV files:

| File | Purpose |
|---|---|
| `sales_train_evaluation.csv` | Daily unit sales for each item-store combination, stored in day columns (`d_1` to `d_1941`). |
| `calendar.csv` | Calendar dates, weekdays, months, years, events and state-level SNAP indicators. |
| `sell_prices.csv` | Weekly selling prices for items at individual stores. |

### Dataset Composition

| Description | Count |
|---|---:|
| Item-store records in the sales file | 30,490 |
| Unique items | 3,049 |
| Stores | 10 |
| States | 3 (CA, TX and WI) |
| Product categories | 3 |
| Departments | 7 |
| Store-department series after aggregation | 70 |
| Daily store-department observations | 135,870 |

### Main Fields Used

| Field | Description |
|---|---|
| `date` | Calendar date of the observation. |
| `store_id` | Walmart store identifier. |
| `dept_id` | Department identifier. |
| `cat_id` | Product category. |
| `state_id` | State in which the store operates. |
| `units` | Total units sold for a store-department on a given date; this is the forecasting target. |
| `event_name_1`, `event_type_1` | Main calendar event and event type. |
| `snap_active` | SNAP availability indicator matched to the store's state. |
| `average_item_price` | Average of the available item prices for a store-department-week. |
| `price_range` | Difference between the highest and lowest available item prices in that store-department-week. |

**Analysis level:** The forecasting target is **daily units sold at store-department level**. It is not revenue, stock on hand or an individual-SKU forecast.

---

## 🛠️ Technologies Used

| Category | Technology |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Exploratory Data Analysis | Pandas, Matplotlib, Seaborn |
| Time Series Analysis | Statsmodels |
| Machine Learning | Scikit-learn |
| Model Preparation | Scikit-learn Pipelines, Imputation, One-Hot Encoding, Scaling |
| Model Validation and Tuning | TimeSeriesSplit, RandomizedSearchCV |
| Model Interpretation | Permutation Importance |
| Development Environment | Jupyter Notebook |
| Interactive Dashboard | Plotly, HTML, CSS and JavaScript |
| Version Control | Git & GitHub |

---

## 🔄 Project Workflow

The project follows a chronological forecasting workflow, starting with the raw M5 files and ending with model evaluation, a 28-day forecast and business-facing visualizations.

### Workflow Steps

| Step | Process |
|---|---|
| 1 | Collect and inspect the Walmart M5 dataset. |
| 2 | Read the sales data in chunks and aggregate item sales. |
| 3 | Create the daily store-department analysis table. |
| 4 | Join calendar, event, SNAP and weekly price information. |
| 5 | Check missing values, duplicates and data ranges. |
| 6 | Perform exploratory data analysis and time-series checks. |
| 7 | Create lag, rolling-average and calendar features. |
| 8 | Split the data chronologically into training, validation and test periods. |
| 9 | Train baseline and machine learning forecasting models. |
| 10 | Compare validation results and select the forecasting method. |
| 11 | Evaluate the selected model on the final test period. |
| 12 | Generate the next 28 days of recursive forecasts. |
| 13 | Export results and build the interactive HTML dashboard. |

### Workflow Diagram

```mermaid
flowchart TD
    A[Walmart M5 Raw Data] --> B[Data Inspection and Cleaning]
    B --> C[Aggregate Item Sales to Store-Department-Day]
    C --> D[Calendar, Event, SNAP and Price Features]
    D --> E[Exploratory Data Analysis]
    E --> F[Lag, Rolling and Calendar Feature Engineering]
    F --> G[Chronological Train / Validation / Test Split]
    G --> H[Baseline and ML Model Training]
    H --> I[Validation Model Comparison]
    I --> J[Final Test Evaluation]
    J --> K[Recursive 28-Day Forecast]
    K --> L[Interactive HTML Dashboard and Business Insights]
```

---

## 🔍 Exploratory Data Analysis

The exploratory analysis is used to understand the demand patterns before building the forecasting models. It includes:

- Overall daily and monthly unit-sales trends.
- Demand patterns by weekday and month.
- Store-wise and department-wise demand comparisons.
- Distribution, skewness and kurtosis of daily unit sales.
- Correlation checks across selected numerical features.
- Weekly seasonal decomposition and an Augmented Dickey-Fuller stationarity check.
- Comparison of demand around calendar events and SNAP availability.

These checks help identify useful patterns for feature engineering. They are descriptive analyses and do not establish that an event, price or SNAP indicator caused a change in demand.

---

## ⚙️ Feature Engineering

The forecasting dataset includes historical demand, calendar information, store and department identifiers, SNAP availability and aggregated weekly price features.

### Main Forecasting Features

| Feature Group | Examples | Purpose |
|---|---|---|
| Lag Features | `lag_1`, `lag_7`, `lag_14`, `lag_28`, `lag_364` | Capture recent demand and recurring weekly or annual patterns. |
| Rolling Features | `rolling_mean_7`, `rolling_mean_14`, `rolling_mean_28` | Represent recent average demand. |
| Calendar Features | Day of week, day of month, month, year, week of year, weekend flag | Capture calendar-driven demand patterns. |
| Event Features | Event flag and event type | Represent dates with calendar events. |
| SNAP Feature | `snap_active` | Represent SNAP availability for the store's state. |
| Price Features | Average item price and price range | Include weekly price context at store-department level. |
| Store and Department | `store_id`, `dept_id` | Allow the models to learn differences across locations and departments. |

Rolling features are shifted so that the value being predicted is not included in its own input features. Store and department identifiers are encoded as categorical variables rather than treated as continuous measurements.

---

## 🤖 Machine Learning

The project compares simple forecasting baselines with regression and tree-based machine learning models. This helps check whether a more complex model improves on straightforward historical-demand methods.

### Baseline Forecasting Methods

- Naive forecast using the previous day's sales.
- 7-day moving average.
- Weekly seasonal naive forecast.
- Annual seasonal naive forecast.

### Machine Learning Models

- Linear Regression
- Decision Tree Regressor (hyperparameter-tuned)
- Random Forest Regressor
- Gradient Boosting Regressor

### Model Training Approach

- Data is split by time rather than randomly shuffled.
- `TimeSeriesSplit` is used for time-aware cross-validation during Decision Tree tuning.
- Preprocessing is handled through Scikit-learn pipelines.
- Missing numerical and categorical values are handled through imputation.
- Categorical store and department fields are one-hot encoded.
- Numerical scaling is applied where appropriate for the Linear Regression pipeline.
- The model is selected using validation WAPE; the final test period is kept separate from model selection.

---

## 📈 Model Evaluation

The models are evaluated using the following regression metrics:

| Metric | Meaning |
|---|---|
| MAE | Mean Absolute Error; average absolute difference between actual and predicted units. |
| MSE | Mean Squared Error; average squared prediction error. |
| RMSE | Root Mean Squared Error; error metric expressed in the target's unit scale. |
| R² Score | Indicates how much variation in the target is explained by the model. |
| WAPE | Weighted Absolute Percentage Error; total absolute error divided by total actual units. |

### Validation Model Comparison

The following results are from the project's validation-period export. Lower WAPE indicates lower aggregate forecast error.

| Model | MAE | RMSE | R² | WAPE |
|---|---:|---:|---:|---:|
| **Random Forest** | **58.80** | **95.81** | **0.9790** | **9.74%** |
| Gradient Boosting | 67.61 | 108.73 | 0.9729 | 11.20% |
| Linear Regression | 69.85 | 115.23 | 0.9696 | 11.57% |
| Decision Tree (tuned) | 73.43 | 121.36 | 0.9663 | 12.16% |
| Weekly seasonal naive | 95.24 | 163.73 | 0.9386 | 15.77% |
| Annual seasonal naive | 119.49 | 230.49 | 0.8784 | 19.79% |
| 7-day moving average | 124.56 | 205.85 | 0.9030 | 20.63% |
| Naive (previous day) | 171.53 | 299.42 | 0.7948 | 28.40% |

### Final Test Performance

After selecting Random Forest using the validation results, the model was evaluated on the separate final 28-day test period.

| Metric | Final Test Result |
|---|---:|
| MAE | 63.07 units |
| RMSE | 105.72 units |
| R² Score | 0.9749 |
| WAPE | **10.04%** |

**Selected model:** Random Forest. It achieved the lowest validation WAPE among the compared methods and recorded a 10.04% WAPE on the final test period. The MAE and RMSE values are measured in units sold per store-department-date observation, not in currency.

---

## 🔮 28-Day Demand Forecast

The selected Random Forest model is used to generate a recursive 28-day forecast for each of the 70 store-department series.

| Forecast Detail | Value |
|---|---|
| Forecast start date | 23 May 2016 |
| Forecast end date | 19 June 2016 |
| Forecast horizon | 28 days |
| Store-department series | 70 |
| Forecast records | 1,960 |
| Total forecast units | Approximately 1,244,231 |

The forecast covers the historical M5 competition horizon. It is a backtesting and planning exercise using historical data, not a current or live Walmart forecast.

### Forecast by Department

The largest projected department totals in this forecast window are:

| Department | Forecast Units |
|---|---:|
| FOODS_3 | 567,093 |
| HOUSEHOLD_1 | 230,143 |
| FOODS_2 | 164,784 |

These values represent predicted units for the specified 28-day period. They should not be interpreted as inventory requirements without additional stock, lead-time and replenishment information.

---

## 📊 Interactive HTML Dashboard

An interactive dashboard was created using **Plotly, HTML, CSS and JavaScript**. It is delivered as a standalone HTML file and can be opened in a modern web browser. It does not require Power BI Desktop.

### Dashboard Features

- KPI cards for historical units, test WAPE, validation WAPE and forecast units.
- Monthly historical demand trend.
- Actual vs predicted units for the final test period.
- 28-day forecast by department.
- 28-day forecast by store.
- Validation model comparison by WAPE.
- Top feature-importance chart.
- Store-by-department forecast-accuracy heatmap.
- Interactive filters for state, store and department.

### Open the Dashboard

[**Open the Interactive Walmart Demand Forecasting Dashboard**](./Walmart_Retail_Demand_Forecasting_Dashboard.html)

Keep the HTML file in the same repository folder as this README, or update the relative link if it is stored in another folder. The dashboard includes its charting library and project data, so it can be opened as a single file.

---

## 💡 Key Findings

- Random Forest achieved the best validation result among the tested models, with a WAPE of **9.74%**.
- On the separate final test period, Random Forest achieved a WAPE of **10.04%**.
- The 7-day rolling average was the most important feature in the exported feature-importance results, followed by `lag_28`, `lag_1` and `lag_7`.
- FOODS_3 had the largest projected department demand in the 28-day forecast window.
- Forecast accuracy differs by store and department, so the overall WAPE should be reviewed alongside the detailed accuracy heatmap.

Feature importance indicates predictive usefulness within the fitted model. It does not prove that a feature caused demand to increase or decrease.

---

## 🚀 Future Scope

The project can be extended through:

- Product-level forecasting instead of only store-department-level forecasting.
- Rolling-origin evaluation across multiple validation and test windows.
- Additional forecasting algorithms such as LightGBM, XGBoost or dedicated time-series models.
- Integration of on-hand inventory, supplier lead times and replenishment costs.
- Safety-stock and reorder-point calculations using operational inventory data.
- Automated forecast refresh and model monitoring.
- Deployment as a Streamlit application or a connected business-intelligence solution.

---

## ⚠️ Project Scope and Limitations

- The sales history and forecast dates belong to the historical M5 competition dataset (2011–2016).
- The target is **units sold**, not revenue, profit or inventory on hand.
- Forecasts are generated at store-department level, not for each individual product.
- The price feature is an average of available item prices at store-department-week level; it is not a sales-weighted transaction price.
- Recursive multi-day forecasts can accumulate prediction error as forecasted values are fed into later steps.
- WAPE is calculated across all records, so departments with larger sales volumes have more influence on the overall score.
- Feature importance is not evidence of causation.
- Operational inventory recommendations would require current stock, supplier lead times, service-level targets and replenishment constraints.

---

## 📚 Skills Demonstrated

- Data Loading and Large CSV Processing
- Data Cleaning and Data Quality Checks
- Data Aggregation and Transformation
- Exploratory Data Analysis
- Statistical and Time Series Analysis
- Calendar and Price Feature Engineering
- Lag and Rolling-Window Feature Creation
- Time-Based Train, Validation and Test Splitting
- Scikit-learn Pipelines and Preprocessing
- Regression Modeling
- Hyperparameter Tuning and Time-Series Cross-Validation
- Forecast Evaluation using MAE, RMSE, R² and WAPE
- Model Interpretation using Permutation Importance
- Recursive Multi-Step Forecasting
- Interactive Data Visualization
- Business Analysis and Data Storytelling
- Git and GitHub

---

## 👨‍💻 Author

**Uday Garg**  
Data Analytics | Machine Learning | Business Analytics

---

## ⭐ Conclusion

This project demonstrates how historical retail sales, calendar information and price data can be transformed into a structured demand-forecasting workflow using Python and machine learning. By aggregating item-level sales into store-department demand, engineering time-based features and evaluating models chronologically, the project produces a measurable 28-day forecast and an interactive dashboard for exploring the results.

The work provides practical experience in data preprocessing, exploratory analysis, time-series feature engineering, regression modeling, forecast evaluation and business-focused data visualization. It also highlights an important planning principle: demand forecasts are useful inputs to inventory decisions, but reliable replenishment recommendations require inventory and supply-chain data in addition to sales history.

---

## 📎 Dataset Attribution

Dataset: [M5 Forecasting Accuracy Competition – Kaggle](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data). The source data is attributed to Walmart and made available through the competition. Download and use the source files in accordance with the competition's dataset terms.
