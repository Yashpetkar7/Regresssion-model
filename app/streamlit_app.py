import os
import sys
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# ── Resolve paths ────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "linear_regression.joblib")
METRICS_PATH = os.path.join(BASE_DIR, "models", "metrics.joblib")
DATA_PATH = os.path.join(BASE_DIR, "data", "salary_data.csv")


# ── Page config ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="Salary Predictor — Linear Regression",
    page_icon="📈",
    layout="wide",
)


@st.cache_resource
def load_model():
    """Load the trained model from disk."""
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics():
    """Load saved metrics."""
    if not os.path.exists(METRICS_PATH):
        return None
    return joblib.load(METRICS_PATH)


@st.cache_data
def load_data():
    """Load the training dataset."""
    if not os.path.exists(DATA_PATH):
        return None
    return pd.read_csv(DATA_PATH)


def main():
    # ── Header ───────────────────────────────────────────────────────
    st.title("📈 Salary Predictor")
    st.markdown("**Predict salary based on years of experience** using Linear Regression")
    st.markdown("---")

    # ── Load everything ──────────────────────────────────────────────
    model = load_model()
    metrics = load_metrics()
    df = load_data()

    if model is None:
        st.error("⚠️ Model not found! Run `python src/train.py` first to train the model.")
        st.stop()

    slope = model.coef_[0]
    intercept = model.intercept_

    # ── Sidebar: Input ───────────────────────────────────────────────
    st.sidebar.header("🎛️ Input Parameters")
    
    input_mode = st.sidebar.radio(
        "Input Mode",
        ["Slider", "Manual Entry", "Multiple Predictions"],
        help="Choose how to input values"
    )
    
    years_list = []
    
    if input_mode == "Slider":
        years = st.sidebar.slider(
            "Years of Experience",
            min_value=0.0,
            max_value=20.0,
            value=5.0,
            step=0.1,
        )
        years_list = [years]
    elif input_mode == "Manual Entry":
        years = st.sidebar.number_input(
            "Years of Experience",
            min_value=0.0,
            max_value=50.0,
            value=5.0,
            step=0.5,
        )
        years_list = [years]
    else:  # Multiple Predictions
        years_input = st.sidebar.text_area(
            "Enter multiple years (one per line)",
            value="1.0\n3.0\n5.0\n7.0\n10.0",
            height=150
        )
        try:
            years_list = [float(y.strip()) for y in years_input.split('\n') if y.strip()]
            if not years_list:
                years_list = [5.0]
        except ValueError:
            st.sidebar.error("Please enter valid numbers")
            years_list = [5.0]
        years = years_list[0]  # For display
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📐 Model Equation")
    sign = "+" if intercept >= 0 else "-"
    st.sidebar.code(f"Salary = {slope:,.2f} × Years {sign} {abs(intercept):,.2f}")
    
    # Graph customization options
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🎨 Graph Options")
    show_data_points = st.sidebar.checkbox("Show Training Data", value=True)
    show_confidence = st.sidebar.checkbox("Show Confidence Band", value=False)
    graph_style = st.sidebar.selectbox("Graph Style", ["Default", "Dark", "Minimal"])

    # ── Predictions ───────────────────────────────────────────────────
    predictions = []
    for y in years_list:
        pred = model.predict(pd.DataFrame([[y]], columns=["YearsExperience"]))[0]
        predictions.append({"Years": y, "Predicted_Salary": pred})
    
    prediction = predictions[0]["Predicted_Salary"]

    # Display metrics
    if len(predictions) == 1:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("🗓️ Years of Experience", f"{years:.1f}")
        with col2:
            st.metric("💰 Predicted Salary", f"${prediction:,.0f}")
        with col3:
            if metrics:
                st.metric("📊 Model Accuracy (R²)", f"{metrics['r2']:.4f}")
    else:
        st.subheader("📊 Multiple Predictions")
        pred_df = pd.DataFrame(predictions)
        pred_df["Predicted_Salary"] = pred_df["Predicted_Salary"].apply(lambda x: f"${x:,.2f}")
        st.dataframe(pred_df, width="stretch")
        
        if metrics:
            st.metric("📊 Model Accuracy (R²)", f"{metrics['r2']:.4f}")

    st.markdown("---")

    # ── Two-column layout: Chart + Metrics ───────────────────────────
    chart_col, metrics_col = st.columns([2, 1])

    with chart_col:
        st.subheader("📉 Interactive Salary Prediction Graph")

        # Apply graph style
        if graph_style == "Dark":
            plt.style.use('dark_background')
        elif graph_style == "Minimal":
            plt.style.use('seaborn-v0_8-whitegrid')
        else:
            plt.style.use('default')

        fig, ax = plt.subplots(figsize=(10, 6))

        # Training data points
        if show_data_points and df is not None:
            ax.scatter(
                df["YearsExperience"], df["Salary"],
                color="#2196F3", edgecolors="white", s=80,
                label="Training Data", zorder=3, alpha=0.7
            )

        # Best fit line
        x_min = 0 if df is None else max(0, df["YearsExperience"].min() - 1)
        x_max = 20 if df is None else min(20, df["YearsExperience"].max() + 2)
        x_range = pd.DataFrame(
            np.linspace(x_min, x_max, 100),
            columns=["YearsExperience"]
        )
        y_range = model.predict(x_range)
        ax.plot(x_range, y_range, color="#F44336", linewidth=3,
                label=f"Best Fit: y = {slope:,.0f}x + {intercept:,.0f}", zorder=2)

        # Confidence band (optional)
        if show_confidence:
            std_error = 7000  # Approximate from RMSE
            ax.fill_between(
                x_range["YearsExperience"], 
                y_range - 1.96 * std_error, 
                y_range + 1.96 * std_error,
                alpha=0.2, color="#F44336", label="95% Confidence Interval"
            )

        # User's prediction points
        colors = ['#FFD700', '#FF69B4', '#00CED1', '#32CD32', '#FF8C00']
        for idx, pred in enumerate(predictions):
            color = colors[idx % len(colors)]
            marker = "*" if idx == 0 else "D"
            size = 250 if idx == 0 else 150
            ax.scatter(
                [pred["Years"]], [pred["Predicted_Salary"]],
                color=color, edgecolors="black", s=size,
                marker=marker, zorder=5, 
                label=f"Prediction: {pred['Years']:.1f} yrs → ${pred['Predicted_Salary']:,.0f}"
            )

        ax.set_title("Salary Prediction Model", fontsize=16, fontweight="bold")
        ax.set_xlabel("Years of Experience", fontsize=13)
        ax.set_ylabel("Salary ($)", fontsize=13)
        ax.legend(fontsize=9, loc='upper left')
        ax.grid(True, alpha=0.3)
        
        # Format y-axis as currency
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1000:.0f}K'))
        
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        
        # Reset style
        plt.style.use('default')

    with metrics_col:
        st.subheader("📋 Model Performance")
        if metrics:
            st.markdown(f"""
| Metric | Value |
|--------|-------|
| **MSE** | {metrics['mse']:,.2f} |
| **RMSE** | ${metrics['rmse']:,.2f} |
| **MAE** | ${metrics['mae']:,.2f} |
| **R² Score** | {metrics['r2']:.4f} |
| **Train Size** | {metrics['train_size']} samples |
| **Test Size** | {metrics['test_size']} samples |
""")
            
            # Performance interpretation
            st.markdown("#### 🎯 Model Quality")
            r2 = metrics['r2']
            if r2 > 0.9:
                st.success(f"✅ Excellent fit! ({r2:.1%} variance explained)")
            elif r2 > 0.7:
                st.info(f"✓ Good fit ({r2:.1%} variance explained)")
            else:
                st.warning(f"⚠️ Moderate fit ({r2:.1%} variance explained)")
        else:
            st.warning("Metrics file not found.")

        st.markdown("---")
        st.subheader("🧮 Prediction Calculator")
        
        # Quick calculation tool
        calc_years = st.number_input("Calculate for:", min_value=0.0, max_value=30.0, value=2.5, step=0.5, key="calc")
        calc_pred = model.predict(pd.DataFrame([[calc_years]], columns=["YearsExperience"]))[0]
        st.code(f"{calc_years} years → ${calc_pred:,.2f}")
        
        st.markdown("---")
        st.subheader("ℹ️ About")
        st.markdown("""
**Algorithm:** Linear Regression (OLS)

**How it works:**
1. Learns best-fit line from 30 data points
2. Minimizes sum of squared errors
3. Predicts: `y = mx + b`

**Use cases:**
- Salary estimation
- Budget planning
- Career progression analysis
""")

    # ── Data preview ─────────────────────────────────────────────────
    st.markdown("---")
    
    # Additional visualizations
    viz_col1, viz_col2 = st.columns(2)
    
    with viz_col1:
        with st.expander("📊 Residual Analysis"):
            if df is not None and metrics:
                fig2, ax2 = plt.subplots(figsize=(8, 5))
                
                # Create residuals for all data
                all_pred = model.predict(df[["YearsExperience"]])
                residuals = df["Salary"] - all_pred
                
                ax2.scatter(all_pred, residuals, color="#9C27B0", alpha=0.6, edgecolors="white", s=60)
                ax2.axhline(0, color="#F44336", linewidth=2, linestyle="--", label="Zero Error")
                ax2.set_title("Residual Plot: Prediction Errors", fontsize=14, fontweight="bold")
                ax2.set_xlabel("Predicted Salary ($)", fontsize=11)
                ax2.set_ylabel("Residual (Actual - Predicted)", fontsize=11)
                ax2.grid(True, alpha=0.3)
                ax2.legend()
                fig2.tight_layout()
                st.pyplot(fig2)
                plt.close(fig2)
                
                st.caption("Residuals should be randomly scattered around zero line for good fit")
    
    with viz_col2:
        with st.expander("📈 Distribution Analysis"):
            if df is not None:
                fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(8, 3))
                
                # Years distribution
                ax3a.hist(df["YearsExperience"], bins=10, color="#4CAF50", edgecolor="white", alpha=0.7)
                ax3a.axvline(years, color="red", linestyle="--", linewidth=2, label=f"Your Input: {years:.1f}")
                ax3a.set_title("Years Distribution", fontsize=11, fontweight="bold")
                ax3a.set_xlabel("Years")
                ax3a.set_ylabel("Frequency")
                ax3a.legend(fontsize=8)
                ax3a.grid(True, alpha=0.3)
                
                # Salary distribution
                ax3b.hist(df["Salary"], bins=10, color="#FF9800", edgecolor="white", alpha=0.7)
                ax3b.axvline(prediction, color="red", linestyle="--", linewidth=2, label=f"Your Prediction")
                ax3b.set_title("Salary Distribution", fontsize=11, fontweight="bold")
                ax3b.set_xlabel("Salary ($)")
                ax3b.set_ylabel("Frequency")
                ax3b.legend(fontsize=8)
                ax3b.grid(True, alpha=0.3)
                
                fig3.tight_layout()
                st.pyplot(fig3)
                plt.close(fig3)
    
    st.markdown("---")
    with st.expander("📊 View Training Data"):
        if df is not None:
            st.dataframe(df, width="stretch")
        else:
            st.warning("Dataset not found.")


if __name__ == "__main__":
    main()
