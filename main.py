# ==============================
# HOUSE PRICE PREDICTION PROJECT
# ==============================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ------------------------------
# CREATE SYNTHETIC DATASET
# ------------------------------

np.random.seed(42)

num_samples = 500

areas = np.random.randint(500, 5000, num_samples)
bedrooms = np.random.randint(1, 6, num_samples)
bathrooms = np.random.randint(1, 5, num_samples)
parking = np.random.randint(0, 3, num_samples)
age = np.random.randint(1, 30, num_samples)

locations = np.random.choice(
    ['Urban', 'Semi-Urban', 'Rural'],
    num_samples
)

furnishing = np.random.choice(
    ['Furnished', 'Semi-Furnished', 'Unfurnished'],
    num_samples
)

# Price generation logic
price = (
    areas * 3000 +
    bedrooms * 500000 +
    bathrooms * 300000 +
    parking * 200000 -
    age * 10000 +
    np.random.randint(-500000, 500000, num_samples)
)

# Create DataFrame
df = pd.DataFrame({
    'Area': areas,
    'Bedrooms': bedrooms,
    'Bathrooms': bathrooms,
    'Parking': parking,
    'Age': age,
    'Location': locations,
    'Furnishing': furnishing,
    'Price': price
})

# Save dataset
df.to_csv("housing_data.csv", index=False)

print("Dataset created successfully!\n")

# ------------------------------
# DATA PREVIEW
# ------------------------------

print(df.head())

# ------------------------------
# DATA CLEANING
# ------------------------------

print("\nMissing Values:")
print(df.isnull().sum())

# ------------------------------
# ENCODING CATEGORICAL FEATURES
# ------------------------------

encoder = LabelEncoder()

df['Location'] = encoder.fit_transform(df['Location'])
df['Furnishing'] = encoder.fit_transform(df['Furnishing'])

# ------------------------------
# FEATURE SELECTION
# ------------------------------

X = df.drop('Price', axis=1)
y = df['Price']

# ------------------------------
# TRAIN TEST SPLIT
# ------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ------------------------------
# LINEAR REGRESSION MODEL
# ------------------------------

lr_model = LinearRegression()

lr_model.fit(X_train, y_train)

lr_predictions = lr_model.predict(X_test)

# ------------------------------
# RANDOM FOREST MODEL
# ------------------------------

rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_predictions = rf_model.predict(X_test)

# ------------------------------
# EVALUATION FUNCTION
# ------------------------------

def evaluate_model(name, y_test, predictions):

    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    r2 = r2_score(y_test, predictions)

    print(f"\n{name} Performance")
    print("-" * 20)
    print(f"MAE : {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R2 Score: {r2:.4f}")

# Evaluate models
evaluate_model(
    "Linear Regression",
    y_test,
    lr_predictions
)

evaluate_model(
    "Random Forest",
    y_test,
    rf_predictions
)

# ------------------------------
# SAMPLE PREDICTION
# ------------------------------

sample_house = pd.DataFrame({
    'Area': [2500],
    'Bedrooms': [3],
    'Bathrooms': [2],
    'Parking': [1],
    'Age': [5],
    'Location': [2],
    'Furnishing': [1]
})

predicted_price = rf_model.predict(sample_house)

print("\nPredicted House Price:")
print(f"₹ {predicted_price[0]:,.2f}")

# ------------------------------
# VISUALIZATION
# ------------------------------

# Correlation heatmap
plt.figure(figsize=(10, 6))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap='coolwarm'
)

plt.title("Correlation Heatmap")
plt.savefig("correlation_heatmap.png")
plt.show()

# Actual vs Predicted
plt.figure(figsize=(8, 6))

plt.scatter(y_test, rf_predictions)

plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")

plt.title("Actual vs Predicted Prices")

plt.savefig("actual_vs_predicted.png")

plt.show()