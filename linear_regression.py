from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "house_prices.csv"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH)
print("Dataset shape:", df.shape)
print("\nFirst five rows:\n", df.head())
print("\nMissing values:\n", df.isnull().sum())

target = "price_usd"
features = ["area_sqft", "bedrooms", "bathrooms",
            "house_age_years", "location_score", "garage_spaces"]

# Simple linear regression: use one predictor (area).
X_simple = df[["area_sqft"]]
y = df[target]
X_train_s, X_test_s, y_train, y_test = train_test_split(
    X_simple, y, test_size=0.20, random_state=42
)
simple_model = LinearRegression()
simple_model.fit(X_train_s, y_train)
simple_pred = simple_model.predict(X_test_s)

# Multiple linear regression: use all six predictors.
X = df[features]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)
multiple_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("regressor", LinearRegression())
])
multiple_model.fit(X_train, y_train)
multiple_pred = multiple_model.predict(X_test)
reg = multiple_model.named_steps["regressor"]

def metrics(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "MSE": mean_squared_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted)
    }

results = pd.DataFrame([
    {"Model": "Simple Linear Regression", **metrics(
        y_test, simple_pred)},
    {"Model": "Multiple Linear Regression", **metrics(
        y_test, multiple_pred)}
])
results.to_csv(OUT / "model_metrics.csv", index=False)
print("\nEvaluation metrics:\n", results.to_string(index=False))

# Save coefficients in interpretable form.
coef_df = pd.DataFrame({
    "Feature": features,
    "Coefficient": reg.coef_
})
coef_df.loc[len(coef_df)] = ["Intercept", reg.intercept_]
coef_df.to_csv(OUT / "multiple_regression_coefficients.csv", index=False)
print("\nMultiple regression coefficients:\n", coef_df.to_string(index=False))

# Plot 1: simple regression line and test data.
order = np.argsort(X_test_s["area_sqft"].values)
plt.figure(figsize=(9, 6))
plt.scatter(X_test_s["area_sqft"], y_test, alpha=0.55, label="Actual test data")
plt.plot(X_test_s["area_sqft"].values[order],
         simple_pred[order], linewidth=2, label="Regression line")
plt.xlabel("Area (square feet)")
plt.ylabel("House price (USD)")
plt.title("Simple Linear Regression: House Price vs Area")
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "simple_regression_line.png", dpi=160)
plt.close()

# Plot 2: actual vs predicted for multiple regression.
plt.figure(figsize=(8, 6))
plt.scatter(y_test, multiple_pred, alpha=0.6)
low = min(y_test.min(), multiple_pred.min())
high = max(y_test.max(), multiple_pred.max())
plt.plot([low, high], [low, high], linestyle="--", linewidth=2,
         label="Ideal prediction")
plt.xlabel("Actual house price (USD)")
plt.ylabel("Predicted house price (USD)")
plt.title("Multiple Linear Regression: Actual vs Predicted")
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "actual_vs_predicted.png", dpi=160)
plt.close()

# Plot 3: residual distribution.
residuals = y_test - multiple_pred
plt.figure(figsize=(8, 6))
plt.hist(residuals, bins=25, edgecolor="black")
plt.xlabel("Residual (actual - predicted) in USD")
plt.ylabel("Frequency")
plt.title("Residual Distribution: Multiple Linear Regression")
plt.tight_layout()
plt.savefig(OUT / "residual_distribution.png", dpi=160)
plt.close()

print("\nSaved plots and result CSV files in:", OUT)
print("\nInterpretation:")
print(f"- Simple model R²: {r2_score(y_test, simple_pred):.4f}")
print(f"- Multiple model R²: {r2_score(y_test, multiple_pred):.4f}")
print("- A positive coefficient means the predicted price increases as that feature")
print("  increases, holding the other included features constant.")
print("- A negative coefficient means the predicted price decreases, holding")
print("  the other included features constant.")
