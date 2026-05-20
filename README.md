# 📺 Advertising Sales Predictor

> ML pipeline to predict product sales from TV, Radio, and Newspaper advertising spend — EDA, preprocessing, model comparison, and future sales forecasting.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange?logo=scikit-learn)
![Plotly](https://img.shields.io/badge/Plotly-Visualization-purple?logo=plotly)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

---

## 📌 Project Overview

This project predicts **product sales** based on advertising budgets across three media channels: **TV, Radio, and Newspaper**. Using the classic Advertising dataset (200 observations), it demonstrates a full ML workflow from raw data to future sales forecasting.

Random Forest significantly outperforms Linear Regression on this dataset, achieving an R² of **0.981**.

---

## 📁 Project Structure

```
advertising-sales-ml/
│
├── Advertising.csv               # Raw dataset
├── Advertising_clean.csv         # Cleaned dataset
├── model_results.csv             # Model evaluation metrics
├── future_sales.csv              # Future sales predictions
│
├── sales_data_cleaning.py        # Data cleaning pipeline
├── eda_plots_advanced.py         # Styled EDA visualizations
├── data_split.py                 # Train/test split
├── models_training.py            # Model training, comparison & forecasting
│
└── plots/                        # Generated charts (PNG)
    ├── correlation_heatmap.png
    ├── pair_plot.png
    ├── TV_vs_Sales.png
    ├── Radio_vs_Sales.png
    ├── Newspaper_vs_Sales.png
    ├── TV_distribution.png
    ├── Radio_distribution.png
    ├── Newspaper_distribution.png
    └── Sales_distribution.png
```

---

## 🔍 Dataset

| Feature | Type | Description |
|---|---|---|
| `TV` | Numeric | TV advertising budget ($ thousands) |
| `Radio` | Numeric | Radio advertising budget ($ thousands) |
| `Newspaper` | Numeric | Newspaper advertising budget ($ thousands) |
| `Sales` | Numeric (Target) | Product units sold (thousands) |

---

## ⚙️ Pipeline Steps

### 1. Data Cleaning (`sales_data_cleaning.py`)
- Dropped unnamed index column
- Removed duplicates
- Applied missing value threshold (>30% → drop column)
- Coerced all columns to numeric, dropped invalid rows

### 2. Exploratory Data Analysis (`eda_plots_advanced.py`)
- **Correlation heatmap** — TV is the strongest predictor (r = 0.78); Newspaper is weakest (r = 0.23)
- **Pair plot** — clear linear trend between TV and Sales; Radio shows moderate positive relationship
- **Scatter plots with OLS trendline** — per channel vs Sales
- **Distribution plots** — Sales is approximately normally distributed; TV is uniform; Newspaper is right-skewed

### 3. Model Training & Comparison (`models_training.py`)

Two regression models trained on 80/20 train-test split (`random_state=42`):

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression | 1.461 | 1.782 | 0.899 |
| **Random Forest** | **0.620** | **0.769** | **0.981** ✅ |

> **Best Model: Random Forest** (R² = 0.981)

### 4. Future Sales Forecasting
Random Forest used to forecast sales for new ad spend scenarios:

```python
# Example: TV=200, Radio=40, Newspaper=50
Predicted Sales: ~20.4 (thousands of units)
```

---

## 📊 Key EDA Insights

| Finding | Detail |
|---|---|
| TV is the dominant driver | r = 0.78 with Sales |
| Radio has moderate impact | r = 0.58 with Sales |
| Newspaper is a weak predictor | r = 0.23, high variance |
| Sales is normally distributed | Mean ~14, range 2–27 |
| No multicollinearity concern | TV ↔ Radio = 0.05 |

---

## 🚀 Getting Started

### Prerequisites
```bash
pip install pandas scikit-learn plotly kaleido numpy
```

### Run the Pipeline
```bash
# Step 1: Clean data
python sales_data_cleaning.py

# Step 2: EDA
python eda_plots_advanced.py

# Step 3: Train models & forecast
python models_training.py
```

---

## 🛠️ Tech Stack

- **Python 3.10+**
- **Pandas** — data manipulation
- **Scikit-learn** — modeling & evaluation
- **Plotly** — interactive dark-themed visualizations
- **NumPy** — numerical operations

---

## 👤 Author

**Shad Ali Shah**  
MPhil Economics | Machine Learning & Data Analytics  
[Portfolio](https://shad-ali-canvas.lovable.app/#top)

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).
