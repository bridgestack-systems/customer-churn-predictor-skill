# Customer Churn Prediction System

A production-ready machine learning pipeline that predicts customer churn for a telecom company — from synthetic data generation through model training to an interactive Streamlit dashboard.

---

## Project Structure

```
customer-churn-predictor/
├── data_generator.py      # Synthetic dataset generator
├── churn_predictor.py     # ML training pipeline
├── dashboard.py           # Streamlit analytics dashboard
├── requirements.txt       # Python dependencies
├── customer_data.csv      # Generated (after running data_generator.py)
├── churn_model.pkl        # Trained model (after running churn_predictor.py)
└── plots/                 # EDA & model evaluation charts (auto-created)
```

---

## Quickstart

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate synthetic data
```bash
python data_generator.py
```
Produces `customer_data.csv` with 1 200 rows and a realistic ~27% churn rate.

### 3. Train models & evaluate
```bash
python churn_predictor.py
```
- Runs exploratory data analysis and saves plots to `plots/`
- Trains Logistic Regression, Random Forest, and Gradient Boosting
- Prints a full classification report for the best model
- Saves the best model to `churn_model.pkl`

### 4. Launch the dashboard
```bash
streamlit run dashboard.py
```
Open `http://localhost:8501` in your browser.

---

## Dashboard Pages

| Page | Description |
|---|---|
| **Overview** | KPI cards, churn breakdown pie, revenue-at-risk chart |
| **EDA & Insights** | Interactive charts for tenure, charges, services, demographics |
| **Model Performance** | Metric comparison table, radar chart, feature importance |
| **Predict Churn** | Form-based single-customer predictor with gauge and recommendations |

---

## Key Findings

1. **Contract type is the strongest predictor.** Month-to-month customers churn at ~42%, compared to ~11% on annual contracts and ~2% on two-year contracts.

2. **Short tenure = high risk.** Over 60% of churned customers leave within the first 18 months. Targeted onboarding programmes are the highest-leverage intervention.

3. **Fibre-optic customers churn more.** Higher monthly charges and unmet expectations appear to drive dissatisfaction despite faster speeds.

4. **Online security and tech support are retention multipliers.** Customers with neither add-on churn at nearly twice the rate of those with both.

5. **Electronic check payers are at elevated risk.** Switching them to automatic payment reduces churn by reducing friction and missed payments.

### Model Performance (held-out test set)

| Model | Accuracy | F1-Score | ROC-AUC |
|---|---|---|---|
| Logistic Regression | 0.783 | 0.435 | 0.762 |
| Random Forest | 0.746 | 0.344 | 0.745 |
| Gradient Boosting | 0.729 | 0.330 | 0.712 |

> Logistic Regression achieved the highest ROC-AUC on this dataset and was selected as the production model. The moderate F1 reflects real-world class imbalance (~26% churn) — ROC-AUC is the primary evaluation metric for ranking predictions.

---

## Screenshot Description

**Overview Page** — Five KPI cards across the top (total customers, churned, retained, average tenure, average monthly charge), a donut chart breaking down churn percentage, and a bar chart showing monthly revenue at risk by contract type.

**EDA Page** — Tabbed layout with overlapping histograms (tenure by churn status), box plots (monthly and total charges), a grouped bar chart of churn rates across all services, and demographic breakdowns for senior citizens and family status.

**Model Performance Page** — A styled comparison table with best-value cells highlighted in green, a polar radar chart overlaying all three models across five metrics, and a horizontal bar chart of the top 15 most important features.

**Predict Page** — A three-column form for account details, services, and demographics. After submission, three metric cards (probability, prediction, risk level) appear above a colour-coded gauge chart. Context-aware recommendations (e.g. "offer an annual contract", "promote online security") are rendered below.

---

## Tech Stack

- **Data** — NumPy, Pandas
- **ML** — Scikit-learn (Logistic Regression, Random Forest, Gradient Boosting)
- **Visualisation** — Plotly, Matplotlib, Seaborn
- **Dashboard** — Streamlit
- **Persistence** — Joblib
