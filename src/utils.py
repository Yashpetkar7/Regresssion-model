import numpy as np


def regression_metrics(y_true, y_pred):
    """
    Compute regression evaluation metrics from scratch.

    Parameters
    ----------
    y_true : array-like — actual values
    y_pred : array-like — predicted values

    Returns
    -------
    dict with keys: mse, rmse, mae, r2
    """
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)

    mse = np.mean((y_true - y_pred) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_true - y_pred))

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0.0

    return {"mse": mse, "rmse": rmse, "mae": mae, "r2": r2}


def format_currency(value):
    """Format a number as USD currency string."""
    return f"${value:,.2f}"


def format_equation(slope, intercept):
    """Return a readable linear equation string."""
    sign = "+" if intercept >= 0 else "-"
    return f"Salary = {slope:,.2f} x YearsExperience {sign} {abs(intercept):,.2f}"
