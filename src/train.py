import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for saving plots
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def main():
    # ── 1) Load dataset ──────────────────────────────────────────────
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(BASE_DIR, "data", "salary_data.csv")
    df = pd.read_csv(data_path)

    print("=" * 50)
    print("  LINEAR REGRESSION — Salary Predictor")
    print("=" * 50)
    print(f"\nDataset loaded: {len(df)} rows")
    print(f"Columns: {list(df.columns)}")
    print(f"\n{df.describe().round(2)}")

    # ── 2) Features & Target ─────────────────────────────────────────
    X = df[["YearsExperience"]]
    y = df["Salary"]

    # ── 3) Train-Test Split (80/20) ──────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"\nTrain size: {len(X_train)} | Test size: {len(X_test)}")

    # ── 4) Train Model ───────────────────────────────────────────────
    model = LinearRegression()
    model.fit(X_train, y_train)

    # ── 5) Predictions ───────────────────────────────────────────────
    y_pred = model.predict(X_test)

    # ── 6) Evaluation Metrics ────────────────────────────────────────
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    slope = model.coef_[0]
    intercept = model.intercept_

    print("\n" + "=" * 50)
    print("  MODEL RESULTS")
    print("=" * 50)
    print(f"\n  Equation:  Salary = {slope:,.2f} x YearsExperience + {intercept:,.2f}")
    print(f"\n  Slope (m):       {slope:,.2f}")
    print(f"  Intercept (b):   {intercept:,.2f}")
    print(f"\n  MSE:   {mse:,.2f}")
    print(f"  RMSE:  {rmse:,.2f}")
    print(f"  MAE:   {mae:,.2f}")
    print(f"  R2 Score: {r2:.4f}")
    print()

    # ── 7) Create plots directory ────────────────────────────────────
    plots_dir = os.path.join(BASE_DIR, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    # ── 8) Plot 1: Scatter + Best Fit Line ───────────────────────────
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(X, y, color="#2196F3", edgecolors="white", s=80, label="Actual Data", zorder=3)

    X_line = pd.DataFrame(
        np.linspace(X["YearsExperience"].min(), X["YearsExperience"].max(), 100),
        columns=["YearsExperience"]
    )
    y_line = model.predict(X_line)
    ax.plot(X_line, y_line, color="#F44336", linewidth=2.5,
            label=f"Best Fit: y = {slope:,.0f}x + {intercept:,.0f}")

    ax.set_title("Salary vs Years of Experience", fontsize=16, fontweight="bold")
    ax.set_xlabel("Years of Experience", fontsize=13)
    ax.set_ylabel("Salary ($)", fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "scatter_fit.png"), dpi=150)
    print(f"  Plot saved: plots/scatter_fit.png")
    plt.close(fig)

    # ── 9) Plot 2: Residual Plot ─────────────────────────────────────
    residuals = y_test.values - y_pred
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(y_pred, residuals, color="#9C27B0", edgecolors="white", s=80, zorder=3)
    ax.axhline(0, color="#F44336", linewidth=2, linestyle="--")
    ax.set_title("Residual Plot", fontsize=16, fontweight="bold")
    ax.set_xlabel("Predicted Salary ($)", fontsize=13)
    ax.set_ylabel("Residual (Actual - Predicted)", fontsize=13)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "residuals.png"), dpi=150)
    print(f"  Plot saved: plots/residuals.png")
    plt.close(fig)

    # ── 10) Plot 3: Distribution of Salary ───────────────────────────
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.histplot(y, kde=True, color="#4CAF50", ax=ax, bins=10)
    ax.set_title("Distribution of Salary", fontsize=16, fontweight="bold")
    ax.set_xlabel("Salary ($)", fontsize=13)
    ax.set_ylabel("Count", fontsize=13)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "distribution.png"), dpi=150)
    print(f"  Plot saved: plots/distribution.png")
    plt.close(fig)

    # ── 11) Save Model ───────────────────────────────────────────────
    models_dir = os.path.join(BASE_DIR, "models")
    os.makedirs(models_dir, exist_ok=True)
    model_path = os.path.join(models_dir, "linear_regression.joblib")
    joblib.dump(model, model_path)
    print(f"\n  Model saved: models/linear_regression.joblib")

    # ── 12) Save metrics to file (for Streamlit app) ─────────────────
    metrics = {
        "slope": slope,
        "intercept": intercept,
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "train_size": len(X_train),
        "test_size": len(X_test),
    }
    joblib.dump(metrics, os.path.join(models_dir, "metrics.joblib"))
    print(f"  Metrics saved: models/metrics.joblib")
    print("\n" + "=" * 50)
    print("  TRAINING COMPLETE — Ready for predictions!")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    main()
