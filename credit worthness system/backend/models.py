import numpy as np
import pandas as pd

class CreditRiskModel:

    def predict(self, df):

        df = df.copy()

        # Ensure required columns exist
        required_cols = ["customer_id", "income", "existing_debt"]
        for col in required_cols:
            if col not in df.columns:
                raise ValueError(f"Missing required column: {col}")

        # Debt-to-Income Ratio
        df["debt_to_income"] = (df["existing_debt"] / df["income"]) * 100

        # Credit Score Calculation (example logic)
        df["credit_score"] = (
            750
            - df["debt_to_income"] * 1.5
            + np.random.normal(0, 15, len(df))
        ).clip(300, 850)

        # Risk Category
        conditions = [
            df["credit_score"] >= 700,
            df["credit_score"].between(600, 699),
            df["credit_score"] < 600
        ]
        choices = ["Low Risk", "Medium Risk", "High Risk"]

        df["risk_category"] = np.select(conditions, choices)

        # Loan Decision
        df["loan_decision"] = np.where(
            (df["credit_score"] >= 700) & (df["debt_to_income"] < 40),
            "APPROVED",
            "REJECTED"
        )

        return df