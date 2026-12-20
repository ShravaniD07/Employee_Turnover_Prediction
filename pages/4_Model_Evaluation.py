
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# -----------------------------------------
# PAGE CONFIGURATION
# -----------------------------------------

st.set_page_config(
    page_title="Model Evaluation | ER Intelligence",
    page_icon="📈",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parents[1]

# -----------------------------------------
# LOAD CSS
# -----------------------------------------

css_file = BASE_DIR / "assets" / "style.css"

if css_file.exists():
    with open(css_file, encoding="utf-8") as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )

# -----------------------------------------
# HEADER
# -----------------------------------------

st.title("Machine Learning Model Evaluation")

st.write(
    "Compare Decision Tree and Random Forest models using "
    "test-set performance, precision, recall, F1-score, "
    "ROC-AUC, and stratified cross-validation."
)

st.divider()

# -----------------------------------------
# ACTUAL EVALUATION RESULTS
# -----------------------------------------

metrics = pd.DataFrame({
    "Model": ["Decision Tree", "Random Forest"],
    "Accuracy": [0.98272138, 0.98574514],
    "Precision": [0.96373057, 0.99191375],
    "Recall": [0.93467337, 0.92462312],
    "F1 Score": [0.94897959, 0.95708713],
    "CV Mean F1": [0.937869, 0.942842],
    "CV Std F1": [0.005946, 0.009807],
    "ROC-AUC": [0.982, 0.987]
})

# -----------------------------------------
# KPI CARDS
# -----------------------------------------

st.subheader("Best Performing Model")

best_model = metrics.loc[
    metrics["F1 Score"].idxmax()
]

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Leading Model",
    best_model["Model"]
)

col2.metric(
    "Best Test Accuracy",
    f"{metrics['Accuracy'].max() * 100:.2f}%"
)

col3.metric(
    "Best F1 Score",
    f"{metrics['F1 Score'].max() * 100:.2f}%"
)

col4.metric(
    "Best ROC-AUC",
    f"{metrics['ROC-AUC'].max():.3f}"
)

st.divider()

# -----------------------------------------
# MODEL COMPARISON TABLE
# -----------------------------------------

st.subheader("Performance Comparison")

display_metrics = metrics.copy()

for column in [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "CV Mean F1"
]:
    display_metrics[column] = (
        display_metrics[column] * 100
    ).round(2)

display_metrics["CV Std F1"] = (
    display_metrics["CV Std F1"] * 100
).round(3)

display_metrics["ROC-AUC"] = (
    display_metrics["ROC-AUC"]
).round(3)

st.dataframe(
    display_metrics,
    use_container_width=True,
    hide_index=True
)

st.caption(
    "Percentage metrics are displayed on a 0–100 scale. "
    "ROC-AUC is displayed on a 0–1 scale."
)

st.divider()

# -----------------------------------------
# METRIC COMPARISON CHART
# -----------------------------------------

st.subheader("Model Performance Across Metrics")

comparison_data = metrics.melt(
    id_vars="Model",
    value_vars=[
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "CV Mean F1"
    ],
    var_name="Metric",
    value_name="Score"
)

comparison_data["Score"] *= 100

fig1 = px.bar(
    comparison_data,
    x="Metric",
    y="Score",
    color="Model",
    barmode="group",
    text_auto=".2f",
    color_discrete_map={
        "Decision Tree": "#3B82F6",
        "Random Forest": "#0F766E"
    },
    title="Decision Tree vs Random Forest"
)

fig1.update_layout(
    height=500,
    yaxis_title="Score (%)",
    xaxis_title="Evaluation Metric",
    legend_title="Model",
    yaxis_range=[85, 100]
)

st.plotly_chart(
    fig1,
    use_container_width=True
)

st.caption(
    "The y-axis starts at 85%, so small differences appear "
    "visually larger than they would on a zero-based axis."
)

st.divider()

# -----------------------------------------
# CONFUSION MATRICES
# -----------------------------------------

st.subheader("Confusion Matrix Analysis")

st.write(
    "The target class is employee turnover: "
    "0 = Stayed and 1 = Left."
)

# Actual matrices based on your recorded test results
dt_cm = [[1903, 14], [26, 372]]
rf_cm = [[1914, 3], [30, 368]]

col1, col2 = st.columns(2)

with col1:

    st.markdown("### Decision Tree")

    fig2 = px.imshow(
        dt_cm,
        text_auto=True,
        color_continuous_scale="Blues",
        labels={
            "x": "Predicted Class",
            "y": "Actual Class",
            "color": "Employees"
        },
        x=["Stayed (0)", "Left (1)"],
        y=["Stayed (0)", "Left (1)"]
    )

    fig2.update_layout(
        height=400,
        title="Decision Tree Confusion Matrix"
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

with col2:

    st.markdown("### Random Forest")

    fig3 = px.imshow(
        rf_cm,
        text_auto=True,
        color_continuous_scale="Greens",
        labels={
            "x": "Predicted Class",
            "y": "Actual Class",
            "color": "Employees"
        },
        x=["Stayed (0)", "Left (1)"],
        y=["Stayed (0)", "Left (1)"]
    )

    fig3.update_layout(
        height=400,
        title="Random Forest Confusion Matrix"
    )

    st.plotly_chart(
        fig3,
        use_container_width=True
    )

st.info(
    "False Negative = an employee who actually left but was "
    "predicted to stay. False Positive = an employee who stayed "
    "but was predicted to leave."
)

st.divider()

# -----------------------------------------
# ROC-AUC COMPARISON
# -----------------------------------------

st.subheader("ROC-AUC Comparison")

auc_data = metrics[["Model", "ROC-AUC"]].copy()

fig4 = px.bar(
    auc_data,
    x="Model",
    y="ROC-AUC",
    color="Model",
    text_auto=".3f",
    color_discrete_map={
        "Decision Tree": "#3B82F6",
        "Random Forest": "#0F766E"
    },
    title="Area Under the ROC Curve"
)

fig4.update_layout(
    height=400,
    yaxis_title="ROC-AUC",
    yaxis_range=[0, 1],
    showlegend=False
)

st.plotly_chart(
    fig4,
    use_container_width=True
)

st.caption(
    "ROC-AUC values are from your notebook evaluation. "
    "This chart compares the AUC scores; it is not the ROC curve itself."
)

st.divider()

# -----------------------------------------
# CROSS VALIDATION
# -----------------------------------------

st.subheader("5-Fold Stratified Cross-Validation")

cv_data = metrics[
    ["Model", "CV Mean F1", "CV Std F1"]
].copy()

cv_data["CV Mean F1"] *= 100
cv_data["CV Std F1"] *= 100

fig5 = go.Figure()

for _, row in cv_data.iterrows():

    fig5.add_trace(
        go.Bar(
            x=[row["Model"]],
            y=[row["CV Mean F1"]],
            name=row["Model"],
            error_y={
                "type": "data",
                "array": [row["CV Std F1"]],
                "visible": True
            }
        )
    )

fig5.update_layout(
    title="Cross-Validation Mean F1 with Standard Deviation",
    yaxis_title="Mean F1 Score (%)",
    height=450,
    barmode="group"
)

st.plotly_chart(
    fig5,
    use_container_width=True
)

st.caption(
    "A smaller standard deviation indicates more consistent "
    "F1 scores across the five folds."
)

st.divider()

# -----------------------------------------
# EVALUATION SUMMARY
# -----------------------------------------

st.subheader("Evaluation Summary")

st.markdown("""
**Random Forest**

- Highest test accuracy.
- Highest precision.
- Highest F1-score.
- Slightly higher cross-validation mean F1.
- Highest ROC-AUC.

**Decision Tree**

- Slightly higher recall.
- Lower cross-validation standard deviation.
- Simpler model structure that is easier to visualize and explain.

**Overall:** Random Forest is the leading model based on the current
evaluation results. Decision Tree remains useful when interpretability
and identifying more employees who leave are priorities.
""")

st.warning(
    "These are previously recorded notebook results. "
    "The dashboard displays them without retraining the models."
)

# -----------------------------------------
# DOWNLOAD RESULTS
# -----------------------------------------

st.subheader("Download Evaluation Results")

st.download_button(
    label="Download Model Comparison CSV",
    data=metrics.to_csv(index=False).encode("utf-8"),
    file_name="employee_turnover_model_comparison.csv",
    mime="text/csv"
)

st.caption(
    "Employee Retention Intelligence | Model Evaluation"
)
