import os
import pandas as pd
import numpy as np
from math import sqrt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

# ==================================================
# Config
# ==================================================
CSV_FOLDER = r"C:\Users\Tarukesh Saravanan\OneDrive\Desktop\house"
DATA_FILE = "House_clean.csv"
DATA_PATH = os.path.join(CSV_FOLDER, DATA_FILE)

# ==================================================
# Load & Clean Data
# ==================================================
def load_and_clean_data(path=DATA_PATH):
    df = pd.read_csv(path)
    df = df.rename(columns={
        "area": "area_sqft",
        "bhk": "bedrooms",
        "bathroom": "bathrooms",
        "location": "neighborhood"
    })
    df['bathrooms'] = df['bathrooms'].fillna(df['bathrooms'].median())
    df['year'] = pd.to_datetime(df['date_sold'], errors='coerce').dt.year.fillna(2020).astype(int)
    df['month'] = pd.to_datetime(df['date_sold'], errors='coerce').dt.month.fillna(1).astype(int)
    df['price_inflation_adjusted'] = df['price'] * ((1+0.04) ** (df['year'].max() - df['year']))
    return df

# ==================================================
# Train Model
# ==================================================
def train_model(df):
    feature_cols = ['area_sqft','bedrooms','bathrooms','year','month']
    X = df[feature_cols]
    y = df['price_inflation_adjusted']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model

# ==================================================
# Forecast Table & Graph with 5% Growth
# ==================================================
def future_forecast_with_growth(model, df, years=[2025,2026,2027], growth_rate=0.05):
    if "neighborhood" in df.columns:
        top_localities = df.groupby("neighborhood")['price'].mean().sort_values(ascending=False).head(5).index.tolist()
    else:
        top_localities = ["T. Nagar", "Adyar", "Velachery", "Anna Nagar", "OMR"]

    base_house = {"area_sqft": 1500, "bedrooms": 3, "bathrooms": 2}
    forecast_data = []

    for loc in top_localities:
        future_samples = pd.DataFrame([{
            "area_sqft": base_house["area_sqft"],
            "bedrooms": base_house["bedrooms"],
            "bathrooms": base_house["bathrooms"],
            "year": y,
            "month": 1
        } for y in years])

        predictions = list(model.predict(future_samples))

        # Apply minimum 5% growth
        for i in range(1, len(predictions)):
            min_price = predictions[i-1] * (1 + growth_rate)
            if predictions[i] < min_price:
                predictions[i] = min_price

        # Differences
        diff_26_25 = predictions[1] - predictions[0]
        diff_27_26 = predictions[2] - predictions[1]

        forecast_data.append({
            "Locality": loc,
            "2025": int(predictions[0]),
            "2026": int(predictions[1]),
            "2027": int(predictions[2]),
            "Δ 26-25": int(diff_26_25),
            "Δ 27-26": int(diff_27_26)
        })

    df_forecast = pd.DataFrame(forecast_data)

    print("\n" + "="*75)
    print("🔹 Future Price Forecast Table (Chennai Localities, 1500 sqft, 3 BHK)")
    print(df_forecast.to_string(index=False))
    print("="*75 + "\n")

    # Graph
    plt.figure(figsize=(10,6))
    colors = plt.cm.viridis(np.linspace(0,1,len(df_forecast)))

    for idx, row in df_forecast.iterrows():
        plt.plot(years, [row['2025'], row['2026'], row['2027']],
                 marker='o', linewidth=3, color=colors[idx], label=row['Locality'])
        for i in range(len(years)-1):
            mid_x = (years[i]+years[i+1])/2
            mid_y = (row[str(years[i])] + row[str(years[i+1])])/2
            delta = row["Δ 26-25"] if i==0 else row["Δ 27-26"]
            plt.text(mid_x, mid_y + 5000, f"+{int(delta):,}", ha='center', color='red')

    plt.title("Future House Price Forecast (5% Minimum Growth)", fontsize=14, fontweight='bold')
    plt.xlabel("Year")
    plt.ylabel("Predicted Price (₹)")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(title="Localities")
    plt.tight_layout()
    plt.show()


# ==================================================
# Main
# ==================================================
if __name__ == "__main__":
    df = load_and_clean_data()
    model = train_model(df)
    future_forecast_with_growth(model, df)
