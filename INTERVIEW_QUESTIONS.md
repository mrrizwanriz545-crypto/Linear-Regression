# Task 3 - Linear Regression: Interview Questions and Answers

1. **What assumptions does linear regression make?**
   - A linear relationship between predictors and the target.
   - Independent observations/errors.
   - Constant error variance (homoscedasticity).
   - Residuals are approximately normally distributed for common statistical
     inference procedures.
   - No perfect multicollinearity among predictors.

2. **How do you interpret the coefficients?**
   A coefficient represents the expected change in the predicted target for a
   one-unit increase in that feature, keeping the other predictors constant.
   A positive value indicates an increase; a negative value indicates a decrease.

3. **What is R² score and its significance?**
   R² measures the proportion of variation in the target explained by the model.
   A value closer to 1 indicates a better fit on the evaluated data. It should
   be considered alongside error metrics and test-set performance.

4. **When would you prefer MSE over MAE?**
   When larger errors should be penalized more heavily. Squaring errors gives
   large mistakes greater influence. MAE is often easier to interpret and is
   less sensitive to outliers.

5. **How do you detect multicollinearity?**
   Inspect predictor correlation matrices and calculate the Variance Inflation
   Factor (VIF). High VIF values can indicate that predictors are strongly
   related to one another.

6. **What is the difference between simple and multiple regression?**
   Simple linear regression uses one predictor; multiple linear regression uses
   two or more predictors to estimate the target.

7. **Can linear regression be used for classification?**
   It is designed for predicting continuous values, not class probabilities.
   Logistic regression or another classification model is generally preferred
   for classification tasks.

8. **What happens if you violate regression assumptions?**
   Coefficients may become unstable or misleading, standard errors and
   statistical tests may be unreliable, and predictions may perform poorly.
   The impact depends on which assumption is violated.
