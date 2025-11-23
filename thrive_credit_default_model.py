
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, classification_report


def generate_synthetic_credit_data(n=5000):
    """FAKE synthetic credit dataset.

    Replace with real data from:
    - Kaggle "Give Me Some Credit" / "Home Credit Default Risk"
    - Internal loan tapes (via SQL/Redshift/MySQL/Metabase export)
    """
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {
            "income": rng.normal(60000, 15000, n),
            "credit_score": rng.normal(680, 50, n),
            "utilization": rng.uniform(0, 1, n),
            "dti": rng.uniform(0, 1, n),
            "loan_amount": rng.normal(8000, 2000, n),
            "tenure_months": rng.integers(1, 60, n),
        }
    )

    logits = (
        -4.5
        + 0.003 * (df["loan_amount"] / 1000)
        + 2.8 * df["utilization"]
        + 2.0 * df["dti"]
        - 0.004 * df["credit_score"]
        + 0.01 * (df["tenure_months"] > 36)
    )
    probs = 1 / (1 + np.exp(-logits))
    df["default"] = rng.binomial(1, probs)
    return df


def main():
    df = generate_synthetic_credit_data()
    X = df.drop("default", axis=1)
    y = df["default"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    model = GradientBoostingClassifier()
    model.fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, proba)

    print(f"AUC: {auc:.3f}")
    print(classification_report(y_test, proba > 0.5))


if __name__ == "__main__":
    main()
