"""
house_price_model_fixed.py
End-to-end House Price Prediction + Future Forecasting
(Adjusted for your dataset)

Author: ChatGPT
"""

import pandas as pd
import numpy as np
import os
import joblib
from datetime import datetime
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.arima.model import ARIMA
import matplotlib.pyplot as plt

#################### CONFIG ####################
DATA_PATH = "1c664045-61bf-47a0-ae8e-3e06d6f825e4.csv"   # your original CSV
CLEAN_PATH = "House_clean.csv"  # cleaned dataset will be saved here
MODEL_DIR = "models"
if not os.path.exists(MODEL_DIR):
    os.makedirs(MODEL_DIR)

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

#################### LOAD + CLEAN ####################
def load_and_clean_data(path=DATA_PATH):
    df = pd.read_csv(path)

    # Rename columns to match program
    df = df.rename(columns={
        "area": "area_sqft",
        "bhk": "bedrooms",
        "bathroom": "bathrooms",
        "location": "neighborhood"
    })

    # Fill missing numeric values
    df['bathrooms'] = df['bathrooms'].fillna(df['bathrooms'].median())
    df['age'] = df['age'].fillna(df['age'].median())

    # Add synthetic sale dates if missing
    if "date_sold" not in df.columns:
        df['date_sold'] = pd.date_range(start="2010-01-01", periods=len(df), freq="M")

    # Add latitude/longitude (dummy example if not in data)
    if "latitude" not in df.columns:
        df['latitude'] = np.random.uniform(12.8, 13.2, size=len(df))
        df['longitude'] = np.random.uniform(80.0, 80.4, size=len(df))

    # Save cleaned dataset
    df.to_csv(CLEAN_PATH, index=False)
    print(f"✅ Cleaned dataset saved as {CLEAN_PATH}")

    return df

#################### GEO + TIME FEATURES ####################
def haversine_distance(lat1, lon1, lat2, lon2):
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2.0)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2.0)**2
    c = 2 * np.arcsin(np.sqrt(a))
    return R * c

def add_features(df):
    # Time features
    df['year'] = df['date_sold'].dt.year
    df['month'] = df['date_sold'].dt.month
    df['year_month'] = df['date_sold'].dt.to_period('M').astype(str)

    # Geo feature: distance to city center (Chennai coords as example)
    cx, cy = 13.0827, 80.2707
    df['distance_to_center_km'] = haversine_distance(df['latitude'], df['longitude'], cx, cy)

    # Inflation adjustment (4% yearly baseline)
    base_year = df['year'].max()
    df['inflation_factor'] = ((1 + 0.04) ** (base_year - df['year']))
    df['price_inflation_adjusted'] = df['price'] * df['inflation_factor']

    return df

#################### MODEL PIPELINE ####################
def build_pipeline(categorical_cols, numeric_cols):
    numeric_transformer = Pipeline(steps=[('scaler', StandardScaler())])
    categorical_transformer = Pipeline(steps=[('onehot', OneHotEncoder(handle_unknown='ignore', sparse=False))])
    preprocessor = ColumnTransformer([
        ('num', numeric_transformer, numeric_cols),
        ('cat', categorical_transformer, categorical_cols)
    ])
    return preprocessor

def train_model(df, target_col='price_inflation_adjusted'):
    df = df.copy()

    # Features
    feature_cols = ['area_sqft', 'bedrooms', 'bathrooms', 'distance_to_center_km', 'year', 'month']
    categorical_cols = ['neighborhood', 'status', 'builder']
    numeric_cols = [c for c in feature_cols if c not in categorical_cols]

    # Extra features
    df['area_per_bedroom'] = df['area_sqft'] / df['bedrooms'].replace(0, 1)
    df['bathroom_ratio'] = df['bathrooms'] / df['bedrooms'].replace(0, 1)
    numeric_cols += ['area_per_bedroom', 'bathroom_ratio']

    X = df[feature_cols + ['area_per_bedroom', 'bathroom_ratio'] + categorical_cols]
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_SEED)

    preprocessor = build_pipeline(categorical_cols, numeric_cols)

    rf = RandomForestRegressor(random_state=RANDOM_SEED, n_estimators=200, n_jobs=-1)
    pipeline = Pipeline([('preprocessor', preprocessor), ('model', rf)])

    # Grid search
    param_grid = {'model__n_estimators': [100, 200], 'model__max_depth': [10, 20, None]}
    grid = GridSearchCV(pipeline, param_grid, cv=3, scoring='neg_mean_absolute_error', verbose=1)
    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_
    y_pred = best_model.predict(X_test)

    results = {
        'mae': mean_absolute_error(y_test, y_pred),
        'rmse': mean_squared_error(y_test, y_pred, squared=False),
        'r2': r2_score(y_test, y_pred)
    }
    print("✅ Supervised model results:", results)

    joblib.dump(best_model, os.path.join(MODEL_DIR, 'price_model.joblib'))
    return best_model, results

#################### FORECASTING ####################
def build_monthly_series(df, price_col='price_inflation_adjusted'):
    ts = df.groupby('year_month')[price_col].median().reset_index()
    ts['date'] = pd.to_datetime(ts['year_month'] + "-01")
    ts = ts.set_index('date').asfreq('MS')
    ts = ts[price_col].interpolate()
    ts.name = 'median_price'
    return ts

def train_arima(ts, periods=12):
    model = ARIMA(ts, order=(1,1,1))
    fitted = model.fit()
    forecast = fitted.get_forecast(steps=periods)
    pred = forecast.predicted_mean
    conf = forecast.conf_int()
    return fitted, pred, conf

#################### MAIN ####################
if __name__ == "__main__":
    print("🔹 Loading & cleaning data...")
    df = load_and_clean_data(DATA_PATH)
    df = add_features(df)

    print("🔹 Training supervised model...")
    model, results = train_model(df)

    print("🔹 Building forecast...")
    ts = build_monthly_series(df)
    fitted, pred, conf = train_arima(ts, 24)

    forecast_df = pd.DataFrame({
        'forecast': pred,
        'lower_ci': conf.iloc[:,0],
        'upper_ci': conf.iloc[:,1]
    })
    forecast_df.to_csv(os.path.join(MODEL_DIR, 'price_forecast.csv'))

    plt.figure(figsize=(10,5))
    ts.plot(label="Historical")
    pred.plot(label="Forecast")
    plt.fill_between(conf.index, conf.iloc[:,0], conf.iloc[:,1], alpha=0.2)
    plt.legend()
    plt.title("House Price Forecast")
    plt.savefig(os.path.join(MODEL_DIR, "forecast.png"))

    print("✅ Pipeline complete. Cleaned dataset, model, and forecast saved.")
