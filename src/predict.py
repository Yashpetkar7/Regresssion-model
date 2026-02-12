import os
import joblib
import numpy as np
import pandas as pd


def main():
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(BASE_DIR, "models", "linear_regression.joblib")

    if not os.path.exists(model_path):
        print("ERROR: Model not found. Run 'python src/train.py' first.")
        return

    model = joblib.load(model_path)
    slope = model.coef_[0]
    intercept = model.intercept_

    print("\n" + "=" * 50)
    print("  LINEAR REGRESSION — Salary Predictor")
    print("=" * 50)
    print(f"\n  Model equation: Salary = {slope:,.2f} x Years + {intercept:,.2f}")
    print()

    while True:
        try:
            user_input = input("  Enter years of experience (or 'q' to quit): ").strip()
            if user_input.lower() == "q":
                print("\n  Goodbye!\n")
                break

            x_value = float(user_input)
            if x_value < 0:
                print("  Warning: Years of experience cannot be negative.\n")
                continue

            X = pd.DataFrame([[x_value]], columns=["YearsExperience"])
            prediction = model.predict(X)[0]

            print(f"\n  +-------------------------------------+")
            print(f"  |  Years of Experience: {x_value:<14.1f}|")
            print(f"  |  Predicted Salary:    ${prediction:>12,.2f} |")
            print(f"  +-------------------------------------+\n")

        except ValueError:
            print("  Warning: Please enter a valid number.\n")


if __name__ == "__main__":
    main()
