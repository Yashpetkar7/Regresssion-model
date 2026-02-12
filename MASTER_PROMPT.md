# MASTER PROMPT — Linear Regression Prediction Project (Full Build)

---

## 🎯 PROJECT GOAL

Build a **complete, production-style Linear Regression ML project** that:

- Uses a **real-world dataset** (Salary prediction based on Years of Experience)
- Performs **Exploratory Data Analysis (EDA)** with visualizations
- Trains a **Linear Regression model** with proper train/test split
- Evaluates with **MSE, RMSE, MAE, R²**
- Provides an **interactive web app** (Streamlit) where anyone can input a value and get a prediction
- Saves/loads the trained model
- Is clean, beginner-friendly, and portfolio-worthy

---

## 📊 DATASET

**Salary Prediction Dataset** — Predict salary based on years of experience.

| Column              | Type    | Role    |
|---------------------|---------|---------|
| YearsExperience     | float   | Input X |
| Salary              | float   | Target y|

30 realistic data points covering 1.1 to 10.5 years of experience.

**Why this dataset?**

- Real-world relevance (everyone understands salary vs experience)
- Perfect for single-variable linear regression
- Has realistic noise (not a perfect line)
- Great for visualization

---

## 🏗️ FINAL PROJECT STRUCTURE

```text
linear-regression-1feature/
│
├── data/
│   └── salary_data.csv              ← Real-world dataset
│
├── models/
│   └── linear_regression.joblib     ← Saved trained model
│
├── notebooks/
│   └── eda.ipynb                    ← Exploratory Data Analysis
│
├── src/
│   ├── train.py                     ← Training pipeline
│   ├── predict.py                   ← CLI prediction
│   └── utils.py                     ← Helper functions
│
├── app/
│   └── streamlit_app.py             ← Interactive web UI
│
├── plots/                           ← Saved plot images
│   ├── scatter_fit.png
│   ├── residuals.png
│   └── distribution.png
│
├── requirements.txt
├── README.md
└── MASTER_PROMPT.md                 ← This file
```

---

## 🔧 TECH STACK

| Tool         | Purpose                          |
|--------------|----------------------------------|
| Python 3.x   | Core language                    |
| pandas       | Data loading & manipulation      |
| numpy        | Numerical operations             |
| scikit-learn | Model training & evaluation      |
| matplotlib   | Static plots                     |
| seaborn      | Beautiful statistical plots      |
| joblib       | Model save/load                  |
| Streamlit    | Interactive web dashboard        |

---

## 📋 SESSION-WISE BUILD PLAN

### SESSION 1: Data + EDA

- [x] Create realistic salary dataset (30 rows)
- [x] Build Jupyter notebook for EDA:
  - Data shape, dtypes, describe(), null check
  - Distribution plots (histogram)
  - Scatter plot (X vs y)
  - Correlation analysis
  - Outlier detection (box plot)

### SESSION 2: Model Training + Evaluation

- [x] Upgrade train.py with:
  - Proper data loading from salary_data.csv
  - 80/20 train-test split
  - LinearRegression training
  - Full metrics: MSE, RMSE, MAE, R²
  - Scatter + best fit line plot (saved to plots/)
  - Residual plot (saved to plots/)
  - Model saving to models/
  - Summary printed to console

### SESSION 3: Streamlit Web App

- [x] Build streamlit_app.py:
  - Load saved model
  - Sidebar with slider for years of experience (1-15)
  - Show prediction in big text
  - Show model equation: y = mx + b
  - Show metrics summary
  - Interactive scatter plot with user's point highlighted
  - About section explaining the model

### SESSION 4: Polish

- [x] Update README with full instructions
- [x] Update requirements.txt
- [x] Ensure everything runs end-to-end

---

## 🎨 PLATFORM RECOMMENDATION

| Need                    | Platform             | Why                                          |
|-------------------------|----------------------|----------------------------------------------|
| Code Editor             | VS Code              | You're already here, best for Python/ML      |
| Interactive EDA         | Jupyter in VS Code   | See data inline, run cells                   |
| Web Demo                | Streamlit            | 1 Python file → full web app, no HTML needed |
| Sharing (optional)      | Streamlit Cloud      | Free hosting for demo                        |

**Streamlit is the winner** because:

- Zero frontend knowledge needed
- Write Python → get a web app
- Built-in widgets (sliders, buttons, charts)
- Free deployment on Streamlit Cloud
- Perfect for ML demos and portfolios

---

## ✅ REQUIREMENTS SUMMARY

```text
numpy
pandas
scikit-learn
matplotlib
seaborn
joblib
streamlit
```

---

## 🚀 HOW TO RUN (Final)

```bash
# 1. Setup
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 2. Train model
python src/train.py

# 3. CLI prediction
python src/predict.py

# 4. Launch web app
streamlit run app/streamlit_app.py
```

---

*This prompt was auto-generated to guide session-wise development of the project.*
