import pandas as pd

# Load the CSV file
df = pd.read_csv('Advertising.csv')

# Display basic information
print(df.head())
print(df.shape)
print(df.info())

"""
sales_data_cleaning.py

Clean and prepare Advertising dataset.
Author: Shad Ali Shah
"""

import pandas as pd


def load_data(path: str) -> pd.DataFrame:
    """Load CSV into DataFrame."""
    return pd.read_csv(path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean dataset for modeling."""
    
    # Drop unnecessary index column
    df = df.drop(columns=['Unnamed: 0'], errors='ignore')
    
    # Remove duplicates
    df = df.drop_duplicates()
    
    # Ensure numeric types
    cols = ['TV', 'Radio', 'Newspaper', 'Sales']
    df[cols] = df[cols].apply(pd.to_numeric, errors='coerce')
    
    # Drop any invalid rows (if coercion introduces NaNs)
    df = df.dropna()
    
    return df


def main():
    df = load_data("Advertising.csv")
    df_clean = clean_data(df)
    
    print(f"[INFO] Cleaned shape: {df_clean.shape}")
    
    df_clean.to_csv("Advertising_clean.csv", index=False)
    print("[SUCCESS] Cleaned dataset saved.")


if __name__ == "__main__":
    main()
def drop_high_missing_columns(df, threshold=0.3):
    """Drop columns with missing ratio above threshold."""
    return df.loc[:, df.isnull().mean() <= threshold]


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean dataset for modeling."""
    
    # Apply missing threshold rule
    df = drop_high_missing_columns(df, threshold=0.3)
    
    # Drop unnecessary index column
    df = df.drop(columns=['Unnamed: 0'], errors='ignore')
    
    # Remove duplicates
    df = df.drop_duplicates()
    
    # Ensure numeric types
    cols = ['TV', 'Radio', 'Newspaper', 'Sales']
    df[cols] = df[cols].apply(pd.to_numeric, errors='coerce')
    
    # Drop invalid rows
    df = df.dropna()
    
    return df

# Check Missing % Per Column
missing_ratio = df.isnull().mean()
print("\n[Missing % per column]\n", missing_ratio)

# 2. Show Columns That Will Be Dropped
threshold = 0.3

cols_to_drop = missing_ratio[missing_ratio > threshold].index
print("\n[Columns to DROP (>30% missing)]:\n", list(cols_to_drop))

# Show Columns That Will Be Kept
cols_to_keep = missing_ratio[missing_ratio <= threshold].index
print("\n[Columns to KEEP]:\n", list(cols_to_keep))

# EDA Analysis

"""
eda_plots_advanced.py

Styled EDA plots (interactive + PNG export)
Author: Shad Ali Shah
"""

import pandas as pd
import plotly.express as px
import plotly.io as pio

pio.renderers.default = "browser"


# ---------- Global Style ----------
def apply_style(fig):
    """Apply consistent styling to all plots."""
    fig.update_layout(
        template="plotly_dark",  # modern clean theme
        font=dict(size=16),
        title=dict(font=dict(size=22)),
        width=900,
        height=600
    )
    return fig


# ---------- Load ----------
def load_data(path):
    return pd.read_csv(path)


# ---------- Scatter ----------
def plot_scatter(df):
    features = ['TV', 'Radio', 'Newspaper']
    colors = ['#FF6F61', '#00C49F', '#FFA500']

    for col, color in zip(features, colors):
        fig = px.scatter(
            df,
            x=col,
            y='Sales',
            color_discrete_sequence=[color],
            title=f"{col} vs Sales",
            trendline="ols"
        )

        fig = apply_style(fig)

        fig.write_image(f"{col}_vs_Sales.png", scale=2)  # PNG
        fig.show()


# ---------- Correlation ----------
def plot_correlation(df):
    corr = df.corr()

    fig = px.imshow(
        corr,
        text_auto=True,
        color_continuous_scale='RdBu_r',  # strong contrast
        title="Correlation Heatmap"
    )

    fig = apply_style(fig)

    fig.write_image("correlation_heatmap.png", scale=2)
    fig.show()


# ---------- Pair Plot ----------
def plot_pair(df):
    fig = px.scatter_matrix(
        df,
        dimensions=['TV', 'Radio', 'Newspaper', 'Sales'],
        color='Sales',
        color_continuous_scale='viridis',
        title="Pair Plot"
    )

    fig = apply_style(fig)

    fig.write_image("pair_plot.png", scale=2)
    fig.show()


# ---------- Distribution ----------
def plot_distribution(df):
    colors = ['#636EFA', '#EF553B', '#00CC96', '#AB63FA']
    
    for col, color in zip(df.columns, colors):
        fig = px.histogram(
            df,
            x=col,
            nbins=30,
            color_discrete_sequence=[color],
            title=f"{col} Distribution"
        )

        fig = apply_style(fig)

        fig.write_image(f"{col}_distribution.png", scale=2)
        fig.show()


# ---------- Main ----------
def main():
    df = load_data("Advertising_clean.csv")

    plot_scatter(df)
    plot_correlation(df)
    plot_pair(df)
    plot_distribution(df)


if __name__ == "__main__":
    main()
# Train-Test Split
"""
data_split.py

Split dataset into training and testing sets.
Author: Shad Ali Shah
"""

import pandas as pd
from sklearn.model_selection import train_test_split


def split_data(df):
    """
    Split dataset into features (X) and target (y),
    then into training and test sets.
    """
    
    # Features (inputs) and target (output)
    X = df[['TV', 'Radio', 'Newspaper']]
    y = df['Sales']
    
    # Split (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )
    
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    df = pd.read_csv("Advertising_clean.csv")
    
    X_train, X_test, y_train, y_test = split_data(df)
    
    print(f"X_train: {X_train.shape}")
    print(f"X_test : {X_test.shape}")
    print(f"y_train: {y_train.shape}")
    print(f"y_test : {y_test.shape}")
# Comparison of Linear Regression and Random Forest
"""
models_training.py

Train and evaluate Linear Regression & Random Forest models.
Author: Shad Ali Shah
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
import numpy as np


# ---------- Load ----------
df = pd.read_csv("Advertising_clean.csv")

X = df[['TV', 'Radio', 'Newspaper']]
y = df['Sales']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# ---------- Metrics Function ----------
def evaluate(y_true, y_pred):
    """Return standard regression metrics."""
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    
    return mae, mse, rmse, r2


# =========================
# ✅ Linear Regression
# =========================
lr = LinearRegression()
lr.fit(X_train, y_train)

y_pred_lr = lr.predict(X_test)

lr_mae, lr_mse, lr_rmse, lr_r2 = evaluate(y_test, y_pred_lr)


# =========================
# 🌲 Random Forest
# =========================
rf = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)
rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)

rf_mae, rf_mse, rf_rmse, rf_r2 = evaluate(y_test, y_pred_rf)


# =========================
# ✅ Results Comparison
# =========================
print("\n=== Model Performance Comparison ===")

print("\n[Linear Regression]")
print(f"MAE : {lr_mae:.4f}")
print(f"MSE : {lr_mse:.4f}")
print(f"RMSE: {lr_rmse:.4f}")
print(f"R²  : {lr_r2:.4f}")

print("\n[Random Forest]")
print(f"MAE : {rf_mae:.4f}")
print(f"MSE : {rf_mse:.4f}")
print(f"RMSE: {rf_rmse:.4f}")
print(f"R²  : {rf_r2:.4f}")


# ---------- Best Model ----------
best = "Linear Regression" if lr_r2 > rf_r2 else "Random Forest"

print(f"\n✅ Best Model: {best}")
# ---------- Save Results ----------
results = pd.DataFrame({
    "Model": ["Linear Regression", "Random Forest"],
    "MAE": [lr_mae, rf_mae],
    "MSE": [lr_mse, rf_mse],
    "RMSE": [lr_rmse, rf_rmse],
    "R2": [lr_r2, rf_r2]
})

results.to_csv("model_results.csv", index=False)

print("\n✅ Results saved as 'model_results.csv'")

# Now the best model is random forest so we can predict future sales on this model.
from sklearn.ensemble import RandomForestRegressor

rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
new_data = [[200, 40, 50]]  # [TV, Radio, Newspaper]

pred = rf.predict(new_data)

print(f"Prediction: {pred[0]:.2f}")
future_ads = [
    [150, 30, 20],
    [300, 50, 60]
]

predictions = rf.predict(future_ads)

print(predictions)

import pandas as pd

future_ads = pd.DataFrame({
    "TV": [200],
    "Radio": [40],
    "Newspaper": [50]
})

future_ads["Predicted_Sales"] = rf.predict(future_ads)

future_ads.to_csv("future_sales.csv", index=False)
