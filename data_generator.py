"""
Synthetic Customer Churn Data Generator
Generates realistic telecom customer data with churn labels.
"""

import numpy as np
import pandas as pd

RANDOM_SEED = 42
N_CUSTOMERS = 1200


def generate_customer_data(n: int = N_CUSTOMERS, seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # --- Demographics ---
    senior_citizen = rng.choice([0, 1], size=n, p=[0.84, 0.16])
    partner = rng.choice(["Yes", "No"], size=n, p=[0.48, 0.52])
    dependents = np.where(
        partner == "Yes",
        rng.choice(["Yes", "No"], size=n, p=[0.46, 0.54]),
        rng.choice(["Yes", "No"], size=n, p=[0.17, 0.83]),
    )

    # --- Contract & Billing ---
    contract_type = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n,
        p=[0.55, 0.21, 0.24],
    )
    paperless_billing = rng.choice(["Yes", "No"], size=n, p=[0.59, 0.41])
    payment_method = rng.choice(
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
        size=n,
        p=[0.34, 0.23, 0.22, 0.21],
    )

    # --- Services ---
    internet_service = rng.choice(
        ["DSL", "Fiber optic", "No"],
        size=n,
        p=[0.34, 0.44, 0.22],
    )
    phone_service = rng.choice(["Yes", "No"], size=n, p=[0.90, 0.10])
    multiple_lines = np.where(
        phone_service == "Yes",
        rng.choice(["Yes", "No"], size=n, p=[0.48, 0.52]),
        "No phone service",
    )

    def internet_addon(p_yes: float) -> np.ndarray:
        return np.where(
            internet_service != "No",
            rng.choice(["Yes", "No"], size=n, p=[p_yes, 1 - p_yes]),
            "No internet service",
        )

    online_security = internet_addon(0.29)
    tech_support = internet_addon(0.29)
    streaming_tv = internet_addon(0.38)
    streaming_movies = internet_addon(0.39)

    # --- Tenure (months active) ---
    # Month-to-month customers skew shorter tenure
    tenure_base = np.where(
        contract_type == "Month-to-month",
        rng.integers(1, 36, size=n),
        np.where(
            contract_type == "One year",
            rng.integers(12, 60, size=n),
            rng.integers(24, 72, size=n),
        ),
    ).astype(float)
    tenure_months = np.clip(tenure_base + rng.normal(0, 2, size=n), 1, 72).astype(int)

    # --- Charges ---
    base_charge = np.where(internet_service == "Fiber optic", 70, np.where(internet_service == "DSL", 45, 20)).astype(float)
    addon_charge = (
        (online_security == "Yes").astype(float) * 8
        + (tech_support == "Yes").astype(float) * 8
        + (streaming_tv == "Yes").astype(float) * 8
        + (streaming_movies == "Yes").astype(float) * 8
        + (multiple_lines == "Yes").astype(float) * 11
        + (phone_service == "Yes").astype(float) * 5
    )
    monthly_charges = np.round(base_charge + addon_charge + rng.normal(0, 3, size=n), 2)
    monthly_charges = np.clip(monthly_charges, 18.25, 118.75)
    total_charges = np.round(monthly_charges * tenure_months + rng.normal(0, 20, size=n), 2)
    total_charges = np.clip(total_charges, 18.8, 8684.8)

    # --- Churn probability (logistic model) ---
    log_odds = (
        -1.2
        + 0.04 * senior_citizen
        - 0.04 * tenure_months
        + 0.02 * (monthly_charges - 60)
        + 1.2 * (contract_type == "Month-to-month")
        + 0.5 * (contract_type == "One year")
        + 0.5 * (payment_method == "Electronic check")
        + 0.4 * (internet_service == "Fiber optic")
        - 0.6 * (online_security == "Yes")
        - 0.5 * (tech_support == "Yes")
        + 0.2 * (paperless_billing == "Yes")
        - 0.3 * (partner == "Yes")
        - 0.2 * (dependents == "Yes")
    )
    churn_prob = 1 / (1 + np.exp(-log_odds))
    churn = (rng.random(size=n) < churn_prob).astype(int)

    customer_id = [f"CUST-{str(i).zfill(5)}" for i in range(1, n + 1)]

    df = pd.DataFrame(
        {
            "customer_id": customer_id,
            "senior_citizen": senior_citizen,
            "partner": partner,
            "dependents": dependents,
            "tenure_months": tenure_months,
            "phone_service": phone_service,
            "multiple_lines": multiple_lines,
            "internet_service": internet_service,
            "online_security": online_security,
            "tech_support": tech_support,
            "streaming_tv": streaming_tv,
            "streaming_movies": streaming_movies,
            "contract_type": contract_type,
            "paperless_billing": paperless_billing,
            "payment_method": payment_method,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "churn": churn,
        }
    )

    return df


def main() -> None:
    print("Generating synthetic customer data...")
    df = generate_customer_data()
    output_path = "customer_data.csv"
    df.to_csv(output_path, index=False)
    churn_rate = df["churn"].mean() * 100
    print(f"  Rows generated : {len(df):,}")
    print(f"  Churn rate     : {churn_rate:.1f}%")
    print(f"  Saved to       : {output_path}")


if __name__ == "__main__":
    main()
