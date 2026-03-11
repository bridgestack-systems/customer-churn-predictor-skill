"""
Customer Churn Analytics Dashboard
Streamlit app for interactive churn analysis and prediction.
"""

import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.preprocessing import LabelEncoder

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Customer Churn Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
CATEGORICAL_OPTIONS = {
    "contract_type": ["Month-to-month", "One year", "Two year"],
    "payment_method": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
    "internet_service": ["DSL", "Fiber optic", "No"],
    "phone_service": ["Yes", "No"],
    "multiple_lines": ["Yes", "No", "No phone service"],
    "online_security": ["Yes", "No", "No internet service"],
    "tech_support": ["Yes", "No", "No internet service"],
    "streaming_tv": ["Yes", "No", "No internet service"],
    "streaming_movies": ["Yes", "No", "No internet service"],
    "paperless_billing": ["Yes", "No"],
    "partner": ["Yes", "No"],
    "dependents": ["Yes", "No"],
}


@st.cache_resource
def load_model(path: str = "churn_model.pkl"):
    if not os.path.exists(path):
        return None
    return joblib.load(path)


@st.cache_data
def load_data(path: str = "customer_data.csv"):
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


def preprocess_input(input_dict: dict, feature_names: list) -> np.ndarray:
    """Encode a single customer record to match the trained model's feature space."""
    row = {}
    le = LabelEncoder()
    for feat in feature_names:
        val = input_dict.get(feat, 0)
        if feat in CATEGORICAL_OPTIONS:
            options = CATEGORICAL_OPTIONS[feat]
            le.fit(options)
            row[feat] = le.transform([val])[0]
        else:
            row[feat] = val
    return np.array([[row[f] for f in feature_names]])


# ---------------------------------------------------------------------------
# Load assets
# ---------------------------------------------------------------------------
model_payload = load_model()
df = load_data()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.image(
    "https://img.icons8.com/fluency/96/combo-chart.png",
    width=80,
)
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to",
    ["📊 Overview", "🔍 EDA & Insights", "🤖 Model Performance", "🎯 Predict Churn"],
)
st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Customer Churn Analytics**\n\nPowered by Scikit-learn · Streamlit"
)

# ---------------------------------------------------------------------------
# Guard: missing artefacts
# ---------------------------------------------------------------------------
if model_payload is None or df is None:
    st.error(
        "⚠️  Required files not found. Please run the pipeline first:\n\n"
        "```bash\npython data_generator.py\npython churn_predictor.py\n```"
    )
    st.stop()

model = model_payload["model"]
feature_names = model_payload["feature_names"]
all_results = model_payload["all_results"]
best_metrics = model_payload["metrics"]
model_name = model_payload["model_name"]

# ---------------------------------------------------------------------------
# PAGE 1 — Overview
# ---------------------------------------------------------------------------
if page == "📊 Overview":
    st.title("📊 Customer Churn Analytics Dashboard")
    st.markdown(
        "Real-time insights into customer retention. Understand who is at risk and why."
    )
    st.markdown("---")

    total = len(df)
    churned = df["churn"].sum()
    retained = total - churned
    churn_rate = churned / total * 100
    avg_tenure = df["tenure_months"].mean()
    avg_monthly = df["monthly_charges"].mean()

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Customers", f"{total:,}")
    c2.metric("Churned", f"{churned:,}", delta=f"{churn_rate:.1f}%", delta_color="inverse")
    c3.metric("Retained", f"{retained:,}")
    c4.metric("Avg. Tenure", f"{avg_tenure:.1f} mo")
    c5.metric("Avg. Monthly Charge", f"${avg_monthly:.2f}")

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Churn Breakdown")
        fig = px.pie(
            values=[retained, churned],
            names=["Retained", "Churned"],
            color_discrete_sequence=["#4C9BE8", "#E85D4C"],
            hole=0.45,
        )
        fig.update_traces(textposition="outside", textinfo="percent+label")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Churn Rate by Contract Type")
        ct = df.groupby("contract_type")["churn"].mean().reset_index()
        ct["churn"] *= 100
        ct.columns = ["Contract Type", "Churn Rate (%)"]
        fig2 = px.bar(
            ct,
            x="Contract Type",
            y="Churn Rate (%)",
            color="Churn Rate (%)",
            color_continuous_scale="RdYlGn_r",
            text_auto=".1f",
        )
        fig2.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig2, use_container_width=True)

    # Monthly revenue at risk
    st.subheader("Monthly Revenue at Risk by Contract Type")
    at_risk = df[df["churn"] == 1].groupby("contract_type")["monthly_charges"].sum().reset_index()
    at_risk.columns = ["Contract Type", "Revenue at Risk ($)"]
    fig3 = px.bar(
        at_risk,
        x="Contract Type",
        y="Revenue at Risk ($)",
        color="Contract Type",
        color_discrete_sequence=["#E85D4C", "#F5A623", "#4C9BE8"],
        text_auto=",.0f",
    )
    st.plotly_chart(fig3, use_container_width=True)


# ---------------------------------------------------------------------------
# PAGE 2 — EDA & Insights
# ---------------------------------------------------------------------------
elif page == "🔍 EDA & Insights":
    st.title("🔍 Exploratory Data Analysis")
    st.markdown("Understand customer behaviour patterns and churn drivers.")
    st.markdown("---")

    tab1, tab2, tab3, tab4 = st.tabs(["Tenure", "Charges", "Services", "Demographics"])

    with tab1:
        st.subheader("Tenure Distribution by Churn Status")
        fig = px.histogram(
            df,
            x="tenure_months",
            color=df["churn"].map({0: "Retained", 1: "Churned"}),
            nbins=36,
            barmode="overlay",
            opacity=0.7,
            color_discrete_map={"Retained": "#4C9BE8", "Churned": "#E85D4C"},
            labels={"tenure_months": "Tenure (months)", "color": "Status"},
        )
        st.plotly_chart(fig, use_container_width=True)
        st.info(
            "**Insight:** Customers with shorter tenures churn significantly more. "
            "Early engagement programmes could reduce churn in the first 12 months."
        )

    with tab2:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Monthly Charges vs Churn")
            fig = px.box(
                df,
                x=df["churn"].map({0: "Retained", 1: "Churned"}),
                y="monthly_charges",
                color=df["churn"].map({0: "Retained", 1: "Churned"}),
                color_discrete_map={"Retained": "#4C9BE8", "Churned": "#E85D4C"},
                labels={"x": "Status", "monthly_charges": "Monthly Charges ($)"},
            )
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            st.subheader("Total Charges vs Churn")
            fig = px.box(
                df,
                x=df["churn"].map({0: "Retained", 1: "Churned"}),
                y="total_charges",
                color=df["churn"].map({0: "Retained", 1: "Churned"}),
                color_discrete_map={"Retained": "#4C9BE8", "Churned": "#E85D4C"},
                labels={"x": "Status", "total_charges": "Total Charges ($)"},
            )
            st.plotly_chart(fig, use_container_width=True)
        st.info(
            "**Insight:** Churned customers tend to have higher monthly charges "
            "but lower total charges — consistent with shorter tenure."
        )

    with tab3:
        service_cols = [
            "internet_service", "phone_service", "online_security",
            "tech_support", "streaming_tv", "streaming_movies",
        ]
        st.subheader("Churn Rate by Service")
        rows = []
        for col in service_cols:
            for val in df[col].unique():
                rate = df[df[col] == val]["churn"].mean() * 100
                rows.append({"Service": col.replace("_", " ").title(), "Value": val, "Churn Rate (%)": rate})
        service_df = pd.DataFrame(rows)
        fig = px.bar(
            service_df,
            x="Service",
            y="Churn Rate (%)",
            color="Value",
            barmode="group",
            text_auto=".1f",
        )
        st.plotly_chart(fig, use_container_width=True)
        st.info(
            "**Insight:** Customers without online security or tech support show "
            "markedly higher churn — these add-ons improve stickiness."
        )

    with tab4:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Senior Citizen Churn Rate")
            sen = df.groupby("senior_citizen")["churn"].mean().reset_index()
            sen["senior_citizen"] = sen["senior_citizen"].map({0: "Non-Senior", 1: "Senior"})
            sen["churn"] *= 100
            fig = px.bar(
                sen, x="senior_citizen", y="churn",
                color="senior_citizen",
                color_discrete_sequence=["#4C9BE8", "#E85D4C"],
                labels={"senior_citizen": "", "churn": "Churn Rate (%)"},
                text_auto=".1f",
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            st.subheader("Partner / Dependents Churn Rate")
            dem_rows = []
            for col in ["partner", "dependents"]:
                for val in ["Yes", "No"]:
                    rate = df[df[col] == val]["churn"].mean() * 100
                    dem_rows.append({"Category": col.title(), "Value": val, "Churn Rate (%)": rate})
            dem_df = pd.DataFrame(dem_rows)
            fig = px.bar(
                dem_df, x="Category", y="Churn Rate (%)", color="Value",
                barmode="group", text_auto=".1f",
                color_discrete_sequence=["#4C9BE8", "#E85D4C"],
            )
            st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------------
# PAGE 3 — Model Performance
# ---------------------------------------------------------------------------
elif page == "🤖 Model Performance":
    st.title("🤖 Model Performance")
    st.markdown("Comparison of trained classifiers and evaluation metrics.")
    st.markdown("---")

    # Metrics table
    st.subheader("Model Comparison")
    metrics_df = pd.DataFrame(all_results)[
        ["model", "accuracy", "precision", "recall", "f1", "roc_auc", "cv_f1_mean", "cv_f1_std"]
    ]
    metrics_df.columns = [
        "Model", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC",
        "CV F1 Mean", "CV F1 Std",
    ]
    metrics_df = metrics_df.set_index("Model")

    def highlight_best(s):
        is_max = s == s.max()
        return ["background-color: #d4edda; font-weight: bold" if v else "" for v in is_max]

    st.dataframe(
        metrics_df.style.apply(highlight_best).format("{:.4f}"),
        use_container_width=True,
    )

    st.markdown(f"✅ **Best model**: {model_name} (highest ROC-AUC)")
    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Metric Radar Chart")
        metric_keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
        fig = go.Figure()
        colors = ["#4C9BE8", "#E85D4C", "#2CA02C"]
        for res, color in zip(all_results, colors):
            vals = [res[k] for k in metric_keys] + [res[metric_keys[0]]]
            fig.add_trace(
                go.Scatterpolar(
                    r=vals,
                    theta=metric_keys + [metric_keys[0]],
                    fill="toself",
                    name=res["model"],
                    line_color=color,
                    opacity=0.7,
                )
            )
        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            showlegend=True,
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Feature Importance")
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
        elif hasattr(model, "named_steps"):
            clf = model.named_steps.get("clf")
            importances = np.abs(clf.coef_[0]) if hasattr(clf, "coef_") else None
        else:
            importances = None

        if importances is not None:
            top_n = 15
            idx = np.argsort(importances)[::-1][:top_n]
            imp_df = pd.DataFrame(
                {"Feature": [feature_names[i] for i in idx], "Importance": importances[idx]}
            ).sort_values("Importance")
            fig = px.bar(
                imp_df, x="Importance", y="Feature", orientation="h",
                color="Importance", color_continuous_scale="Blues",
                title=f"Top {top_n} Features — {model_name}",
            )
            fig.update_layout(coloraxis_showscale=False, yaxis_title="")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Feature importance not available for this model type.")


# ---------------------------------------------------------------------------
# PAGE 4 — Predict Churn
# ---------------------------------------------------------------------------
elif page == "🎯 Predict Churn":
    st.title("🎯 Churn Probability Predictor")
    st.markdown(
        "Enter customer details to get an instant churn risk score powered by the trained model."
    )
    st.markdown("---")

    with st.form("prediction_form"):
        st.subheader("Customer Profile")
        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown("**Account Details**")
            tenure_months = st.slider("Tenure (months)", 1, 72, 24)
            monthly_charges = st.slider("Monthly Charges ($)", 18, 119, 65)
            total_charges = st.number_input(
                "Total Charges ($)", min_value=18.0, max_value=8685.0,
                value=float(tenure_months * monthly_charges),
            )
            contract_type = st.selectbox("Contract Type", CATEGORICAL_OPTIONS["contract_type"])
            payment_method = st.selectbox("Payment Method", CATEGORICAL_OPTIONS["payment_method"])
            paperless_billing = st.selectbox("Paperless Billing", CATEGORICAL_OPTIONS["paperless_billing"])

        with c2:
            st.markdown("**Services**")
            internet_service = st.selectbox("Internet Service", CATEGORICAL_OPTIONS["internet_service"])
            phone_service = st.selectbox("Phone Service", CATEGORICAL_OPTIONS["phone_service"])
            multiple_lines = st.selectbox("Multiple Lines", CATEGORICAL_OPTIONS["multiple_lines"])
            online_security = st.selectbox("Online Security", CATEGORICAL_OPTIONS["online_security"])
            tech_support = st.selectbox("Tech Support", CATEGORICAL_OPTIONS["tech_support"])
            streaming_tv = st.selectbox("Streaming TV", CATEGORICAL_OPTIONS["streaming_tv"])
            streaming_movies = st.selectbox("Streaming Movies", CATEGORICAL_OPTIONS["streaming_movies"])

        with c3:
            st.markdown("**Demographics**")
            senior_citizen = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x else "No")
            partner = st.selectbox("Has Partner", CATEGORICAL_OPTIONS["partner"])
            dependents = st.selectbox("Has Dependents", CATEGORICAL_OPTIONS["dependents"])

        submitted = st.form_submit_button("🔮 Predict Churn Risk", use_container_width=True)

    if submitted:
        input_dict = {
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
        }

        X_input = preprocess_input(input_dict, feature_names)
        prob = model.predict_proba(X_input)[0][1]
        prediction = "Likely to Churn" if prob >= 0.5 else "Likely to Retain"
        risk_level = "🔴 HIGH" if prob >= 0.65 else ("🟡 MEDIUM" if prob >= 0.35 else "🟢 LOW")

        st.markdown("---")
        r1, r2, r3 = st.columns(3)
        r1.metric("Churn Probability", f"{prob*100:.1f}%")
        r2.metric("Prediction", prediction)
        r3.metric("Risk Level", risk_level)

        # Gauge chart
        fig = go.Figure(
            go.Indicator(
                mode="gauge+number+delta",
                value=prob * 100,
                delta={"reference": 50, "valueformat": ".1f"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#E85D4C" if prob >= 0.5 else "#4C9BE8"},
                    "steps": [
                        {"range": [0, 35], "color": "#d4edda"},
                        {"range": [35, 65], "color": "#fff3cd"},
                        {"range": [65, 100], "color": "#f8d7da"},
                    ],
                    "threshold": {
                        "line": {"color": "black", "width": 3},
                        "thickness": 0.75,
                        "value": 50,
                    },
                },
                title={"text": "Churn Risk Score (%)"},
                number={"suffix": "%"},
            )
        )
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)

        # Recommendations
        st.subheader("💡 Recommended Actions")
        recs = []
        if contract_type == "Month-to-month":
            recs.append("Offer a discounted **annual or two-year contract** to lock in the customer.")
        if payment_method == "Electronic check":
            recs.append("Encourage **automatic bank transfer or credit card** payment to reduce friction.")
        if online_security == "No" and internet_service != "No":
            recs.append("Promote **Online Security** add-on — it significantly reduces churn risk.")
        if tech_support == "No" and internet_service != "No":
            recs.append("Offer a complimentary **Tech Support** trial to improve satisfaction.")
        if tenure_months < 12:
            recs.append("Customer is in the **high-risk early tenure window** — prioritise onboarding calls.")
        if monthly_charges > 80:
            recs.append("High charges detected — consider a **loyalty discount or bundle offer**.")
        if not recs:
            recs.append("This customer shows strong retention signals — maintain current engagement.")
        for rec in recs:
            st.markdown(f"- {rec}")
