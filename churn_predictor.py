"""
Customer Churn Predictor
Loads data, preprocesses, trains multiple ML models, evaluates, and saves the best model.
"""

import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

warnings.filterwarnings("ignore")
RANDOM_SEED = 42
PLOTS_DIR = "plots"
MODEL_PATH = "churn_model.pkl"


# ---------------------------------------------------------------------------
# Data loading & preprocessing
# ---------------------------------------------------------------------------

def load_data(path: str = "customer_data.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"Loaded {len(df):,} rows, {df.shape[1]} columns")
    return df


def preprocess(df: pd.DataFrame):
    """Return (X, y, feature_names, preprocessed_df)."""
    data = df.copy()

    # Drop identifier
    data.drop(columns=["customer_id"], inplace=True, errors="ignore")

    # Fill any rare nulls
    data.fillna(data.median(numeric_only=True), inplace=True)

    y = data.pop("churn").values

    # Encode all categoricals
    cat_cols = data.select_dtypes(include="object").columns.tolist()
    le = LabelEncoder()
    for col in cat_cols:
        data[col] = le.fit_transform(data[col].astype(str))

    feature_names = data.columns.tolist()
    X = data.values
    return X, y, feature_names, data


# ---------------------------------------------------------------------------
# EDA visualisations
# ---------------------------------------------------------------------------

def run_eda(df: pd.DataFrame) -> None:
    os.makedirs(PLOTS_DIR, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="muted")

    # 1. Churn distribution
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df["churn"].value_counts()
    ax.bar(["Retained", "Churned"], counts.values, color=["#4C9BE8", "#E85D4C"])
    ax.set_title("Customer Churn Distribution", fontsize=14, fontweight="bold")
    ax.set_ylabel("Count")
    for i, v in enumerate(counts.values):
        ax.text(i, v + 5, str(v), ha="center", fontweight="bold")
    plt.tight_layout()
    fig.savefig(f"{PLOTS_DIR}/churn_distribution.png", dpi=120)
    plt.close(fig)

    # 2. Tenure vs Churn
    fig, ax = plt.subplots(figsize=(8, 4))
    for label, color in [(0, "#4C9BE8"), (1, "#E85D4C")]:
        subset = df[df["churn"] == label]["tenure_months"]
        ax.hist(subset, bins=30, alpha=0.6, color=color, label="Retained" if label == 0 else "Churned")
    ax.set_title("Tenure Distribution by Churn", fontsize=14, fontweight="bold")
    ax.set_xlabel("Tenure (months)")
    ax.set_ylabel("Count")
    ax.legend()
    plt.tight_layout()
    fig.savefig(f"{PLOTS_DIR}/tenure_vs_churn.png", dpi=120)
    plt.close(fig)

    # 3. Monthly charges vs Churn
    fig, ax = plt.subplots(figsize=(8, 4))
    for label, color in [(0, "#4C9BE8"), (1, "#E85D4C")]:
        subset = df[df["churn"] == label]["monthly_charges"]
        ax.hist(subset, bins=30, alpha=0.6, color=color, label="Retained" if label == 0 else "Churned")
    ax.set_title("Monthly Charges Distribution by Churn", fontsize=14, fontweight="bold")
    ax.set_xlabel("Monthly Charges ($)")
    ax.set_ylabel("Count")
    ax.legend()
    plt.tight_layout()
    fig.savefig(f"{PLOTS_DIR}/charges_vs_churn.png", dpi=120)
    plt.close(fig)

    # 4. Contract type churn rate
    fig, ax = plt.subplots(figsize=(7, 4))
    ct_churn = df.groupby("contract_type")["churn"].mean().sort_values(ascending=False) * 100
    bars = ax.bar(ct_churn.index, ct_churn.values, color=["#E85D4C", "#F5A623", "#4C9BE8"])
    ax.set_title("Churn Rate by Contract Type", fontsize=14, fontweight="bold")
    ax.set_ylabel("Churn Rate (%)")
    for bar, val in zip(bars, ct_churn.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5, f"{val:.1f}%", ha="center")
    plt.tight_layout()
    fig.savefig(f"{PLOTS_DIR}/contract_churn.png", dpi=120)
    plt.close(fig)

    # 5. Correlation heatmap (numeric)
    numeric_df = df.select_dtypes(include=[np.number])
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(numeric_df.corr(), annot=True, fmt=".2f", cmap="RdYlBu_r", ax=ax, linewidths=0.5)
    ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(f"{PLOTS_DIR}/correlation_heatmap.png", dpi=120)
    plt.close(fig)

    print(f"EDA plots saved to '{PLOTS_DIR}/'")


# ---------------------------------------------------------------------------
# Model training & evaluation
# ---------------------------------------------------------------------------

MODELS = {
    "Logistic Regression": Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)),
        ]
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, max_depth=8, random_state=RANDOM_SEED, n_jobs=-1
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=200, learning_rate=0.05, max_depth=4, random_state=RANDOM_SEED
    ),
}


def evaluate_model(name: str, model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    return {
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_prob),
        "y_pred": y_pred,
        "y_prob": y_prob,
    }


def plot_roc_curves(results: list, y_test) -> None:
    os.makedirs(PLOTS_DIR, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = ["#4C9BE8", "#E85D4C", "#2CA02C"]
    for res, color in zip(results, colors):
        fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{res['model']} (AUC={res['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves", fontsize=14, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    fig.savefig(f"{PLOTS_DIR}/roc_curves.png", dpi=120)
    plt.close(fig)


def plot_confusion_matrix(name: str, y_test, y_pred) -> None:
    os.makedirs(PLOTS_DIR, exist_ok=True)
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", ax=ax,
        xticklabels=["Retained", "Churned"],
        yticklabels=["Retained", "Churned"],
    )
    ax.set_title(f"Confusion Matrix — {name}", fontsize=12, fontweight="bold")
    ax.set_ylabel("Actual")
    ax.set_xlabel("Predicted")
    plt.tight_layout()
    safe_name = name.lower().replace(" ", "_")
    fig.savefig(f"{PLOTS_DIR}/confusion_{safe_name}.png", dpi=120)
    plt.close(fig)


def plot_feature_importance(model, feature_names: list, model_name: str) -> None:
    os.makedirs(PLOTS_DIR, exist_ok=True)
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "named_steps"):
        clf = model.named_steps.get("clf")
        if hasattr(clf, "coef_"):
            importances = np.abs(clf.coef_[0])
        else:
            return
    else:
        return

    indices = np.argsort(importances)[::-1][:15]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(
        [feature_names[i] for i in indices[::-1]],
        importances[indices[::-1]],
        color="#4C9BE8",
    )
    ax.set_title(f"Feature Importance — {model_name}", fontsize=14, fontweight="bold")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    fig.savefig(f"{PLOTS_DIR}/feature_importance.png", dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    print("\n" + "=" * 60)
    print("  CUSTOMER CHURN PREDICTOR")
    print("=" * 60)

    # Load & preprocess
    df = load_data()
    run_eda(df)
    X, y, feature_names, _ = preprocess(df)

    print(f"\nFeature count : {len(feature_names)}")
    print(f"Class balance : {y.mean()*100:.1f}% churn")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )

    # Train & evaluate
    print("\nTraining models...")
    results = []
    trained_models = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

    for name, model in MODELS.items():
        model.fit(X_train, y_train)
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1")
        res = evaluate_model(name, model, X_test, y_test)
        res["cv_f1_mean"] = cv_scores.mean()
        res["cv_f1_std"] = cv_scores.std()
        results.append(res)
        trained_models[name] = model
        print(
            f"  {name:<25} Acc={res['accuracy']:.3f}  F1={res['f1']:.3f}"
            f"  AUC={res['roc_auc']:.3f}  CV-F1={cv_scores.mean():.3f}±{cv_scores.std():.3f}"
        )

    # Plots
    plot_roc_curves(results, y_test)
    for res in results:
        plot_confusion_matrix(res["model"], y_test, res["y_pred"])

    # Best model by ROC-AUC
    best = max(results, key=lambda r: r["roc_auc"])
    best_model = trained_models[best["model"]]
    plot_feature_importance(best_model, feature_names, best["model"])

    print(f"\nBest model     : {best['model']}")
    print(f"  Accuracy     : {best['accuracy']:.4f}")
    print(f"  Precision    : {best['precision']:.4f}")
    print(f"  Recall       : {best['recall']:.4f}")
    print(f"  F1-score     : {best['f1']:.4f}")
    print(f"  ROC-AUC      : {best['roc_auc']:.4f}")

    print(f"\nClassification Report ({best['model']}):")
    print(classification_report(y_test, best["y_pred"], target_names=["Retained", "Churned"]))

    # Save artefacts
    payload = {
        "model": best_model,
        "model_name": best["model"],
        "feature_names": feature_names,
        "metrics": {k: v for k, v in best.items() if k not in ("y_pred", "y_prob")},
        "all_results": [
            {k: v for k, v in r.items() if k not in ("y_pred", "y_prob")} for r in results
        ],
    }
    joblib.dump(payload, MODEL_PATH)
    print(f"\nModel saved to : {MODEL_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()
