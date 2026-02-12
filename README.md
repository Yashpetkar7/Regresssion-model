# Salary Predictor — Linear Regression (1 Feature)

Predict **salary** based on **years of experience** using a Linear Regression model.

Includes a full training pipeline, evaluation metrics, visualizations, and an **interactive Streamlit web app**.

---

## Features

- Real-world salary dataset (30 data points)
- Train/test split (80/20) with scikit-learn
- Evaluation: MSE, RMSE, MAE, R²
- 3 auto-generated plots (scatter fit, residuals, distribution)
- CLI predictor (terminal-based)
- **Streamlit web dashboard** with interactive slider

---

## Folder Structure

```text
linear-regression-1feature/
├── app/
│   └── streamlit_app.py          ← Interactive web UI
├── data/
│   └── salary_data.csv           ← Dataset
├── models/
│   ├── linear_regression.joblib  ← Saved model (after training)
│   └── metrics.joblib            ← Saved metrics
├── plots/
│   ├── scatter_fit.png           ← Regression line plot
│   ├── residuals.png             ← Residual plot
│   └── distribution.png          ← Salary distribution
├── src/
│   ├── train.py                  ← Training pipeline
│   ├── predict.py                ← CLI prediction
│   └── utils.py                  ← Helper functions
├── requirements.txt
├── README.md
└── MASTER_PROMPT.md
```

---

## Quick Start

### 1. Create virtual environment

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Mac/Linux
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Train the model

```bash
python src/train.py
```

This will:

- Load the salary dataset
- Train a Linear Regression model
- Print metrics (MSE, RMSE, MAE, R²)
- Save 3 plots to `plots/`
- Save the model to `models/`

### 4. Predict via terminal

```bash
python src/predict.py
```

Enter years of experience and get a predicted salary.

### 5. Launch the web app

```bash
streamlit run app/streamlit_app.py
```

Opens an interactive dashboard in your browser where you can slide the years of experience and see the predicted salary in real time.

---

## Dataset

| Column           | Type  | Description              |
|------------------|-------|--------------------------|
| YearsExperience  | float | Years of work experience |
| Salary           | float | Annual salary ($)        |

30 rows covering 1.1 to 10.5 years of experience.

---

## Tech Stack

| Tool         | Purpose                     |
|--------------|-----------------------------|
| Python       | Core language               |
| pandas       | Data manipulation           |
| scikit-learn | Model training & evaluation |
| matplotlib   | Static plots                |
| seaborn      | Distribution plots          |
| joblib       | Model serialization         |
| Streamlit    | Interactive web dashboard   |
