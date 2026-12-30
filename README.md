# E-commerce sales forecasting

A notebook that forecasts the daily quantity sold per product from 541,909 rows of online retail transactions, using CatBoost.

## What the notebook does

1. Cleans the transactions: missing values, cancellations, unusual stock codes and outliers.
2. Aggregates sales by product and day.
3. Trains a CatBoost regressor on the log of the quantity, validating on the last weeks of the data rather than a random split.
4. Tunes depth and regularisation with Bayesian optimisation (GPyOpt).
5. Explains the model with SHAP.
6. Adds product and calendar features and compares against the baseline.

## Results

From the saved notebook outputs, on the held-out weeks:

| Model | CatBoost score (R²) | Median absolute error (units) |
|---|---|---|
| Baseline features | 0.21 | 4.8 |
| With engineered features | 0.46 | 4.1 |

## Run it

Open `Main.ipynb` in Jupyter. The data file (`data.csv`) is not included, so place your own copy beside the notebook.

Libraries: pandas, NumPy, CatBoost, scikit-learn, GPyOpt, SHAP, matplotlib, seaborn. The notebook sets `np.float = float` because it uses an older alias that current NumPy has removed.
