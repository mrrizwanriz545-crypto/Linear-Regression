# Task 3: Linear Regression

## Objective
Implement and understand simple and multiple linear regression using Python,
Pandas, Scikit-learn, and Matplotlib.

## Dataset
`data/house_prices.csv` is a reproducible synthetic house-price dataset with
600 rows. It contains area, bedrooms, bathrooms, house age, location score,
garage spaces, and house price. It is generated for this learning task and is
not real property-market data.

## Models
- **Simple Linear Regression:** predicts house price using only `area_sqft`.
- **Multiple Linear Regression:** predicts house price using six input features.

## Workflow
1. Load and inspect the CSV dataset.
2. Check missing values.
3. Split data into 80% training and 20% testing sets.
4. Train the regression models with Scikit-learn.
5. Evaluate with MAE, MSE, RMSE, and R².
6. Save coefficients and visualizations in `outputs/`.

## Run on Windows (PowerShell)
```powershell
cd path\to\Task_3_Linear_Regression
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
py linear_regression.py
```

If PowerShell blocks activation, run the script using:
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe linear_regression.py
```

## Output files
After running the script:
- `outputs/model_metrics.csv` — evaluation metrics for both models.
- `outputs/multiple_regression_coefficients.csv` — learned coefficients.
- `outputs/simple_regression_line.png` — simple model regression line.
- `outputs/actual_vs_predicted.png` — multiple model predictions vs actual values.
- `outputs/residual_distribution.png` — residual distribution.

## Understanding the metrics
- **MAE:** average absolute prediction error; lower is better.
- **MSE:** average squared prediction error; lower is better and larger errors
  receive a stronger penalty.
- **RMSE:** square root of MSE, expressed in the target's units.
- **R²:** proportion of target variance explained by the model; closer to 1 is
  generally better. It can be negative when predictions are worse than a
  baseline that always predicts the test-set mean.

## Coefficient interpretation
A coefficient estimates the expected change in predicted house price for a
one-unit increase in that feature, while other included features are held
constant. The intercept is the model's predicted target when all predictors
are zero; this may not have a useful real-world interpretation.

## Important note
This is an educational regression exercise using synthetic data. Results are
for demonstrating the workflow, not for making real property valuations.
