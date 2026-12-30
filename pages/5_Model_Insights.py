
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
from pathlib import Path

# -----------------------------------------
# PAGE CONFIGURATION
# -----------------------------------------

st.set_page_config(
    page_title="Model Insights | ER Intelligence",
    page_icon="🧠",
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
# LOAD TRAINED MODEL
# -----------------------------------------

@st.cache_resource
def load_model():

    return joblib.load(
        BASE_DIR / "models\employee_turnover_model.pkl"
    )

model = load_model()

# -----------------------------------------
# LOAD DATASET
# -----------------------------------------

@st.cache_data
def load_data():

    df = pd.read_csv(BASE_DIR / "dataset\employee_data.csv")

    df = df.drop_duplicates().copy()

    df["department"] = df["department"].fillna("Unknown")
    df["salary"] = df["salary"].fillna("Unknown")

    return df

df = load_data()

# -----------------------------------------
# EXTRACT RANDOM FOREST
# -----------------------------------------

rf_model = model.named_steps["classifier"]

preprocessor = model.named_steps["preprocessor"]

feature_names = preprocessor.get_feature_names_out()

importance_values = rf_model.feature_importances_

# -----------------------------------------
# FEATURE IMPORTANCE DATAFRAME
# -----------------------------------------

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance_values
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
).reset_index(drop=True)

importance_df["Importance Percentage"] = (
    importance_df["Importance"] * 100
)

# -----------------------------------------
# CLEAN FEATURE LABELS
# -----------------------------------------

importance_df["Display Feature"] = (
    importance_df["Feature"]
    .str.replace("num__", "", regex=False)
    .str.replace("bin__", "", regex=False)
    .str.replace("cat__", "", regex=False)
)

# -----------------------------------------
# HEADER
# -----------------------------------------

st.title("Model Insights & Explainability")

st.write(
    "Understand which employee characteristics contribute "
    "most to the Random Forest model's turnover predictions "
    "and explore patterns in historical employee data."
)

st.divider()

# -----------------------------------------
# MODEL INFORMATION
# -----------------------------------------

st.subheader("Model Information")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Selected Model",
    "Random Forest"
)

col2.metric(
    "Number of Trees",
    rf_model.n_estimators
)

col3.metric(
    "Model Features",
    len(feature_names)
)

st.caption(
    "Insights are extracted from the saved preprocessing "
    "pipeline and trained Random Forest model."
)

st.divider()

# -----------------------------------------
# TOP FEATURES
# -----------------------------------------

st.subheader("Top Influential Features")

top_n = st.slider(
    "Number of features to display",
    min_value=5,
    max_value=min(20, len(importance_df)),
    value=min(10, len(importance_df))
)

top_features = importance_df.head(top_n)

fig1 = px.bar(
    top_features.sort_values(
        "Importance Percentage",
        ascending=True
    ),
    x="Importance Percentage",
    y="Display Feature",
    orientation="h",
    color="Importance Percentage",
    color_continuous_scale="Blues",
    text_auto=".2f",
    labels={
        "Importance Percentage": "Importance (%)",
        "Display Feature": "Feature"
    },
    title=f"Top {top_n} Random Forest Features"
)

fig1.update_layout(
    height=max(450, top_n * 35),
    yaxis_title="",
    xaxis_title="Feature Importance (%)"
)

st.plotly_chart(
    fig1,
    use_container_width=True
)

st.divider()

# -----------------------------------------
# TOP 3 FEATURE CARDS
# -----------------------------------------

st.subheader("Leading Model Features")

col1, col2, col3 = st.columns(3)

for col, (_, row) in zip(
    [col1, col2, col3],
    importance_df.head(3).iterrows()
):

    with col:

        st.metric(
            label=row["Display Feature"],
            value=f"{row['Importance Percentage']:.2f}%"
        )

st.caption(
    "Importance values are relative to this fitted Random Forest "
    "model and sum to approximately 100%. They do not represent "
    "the percentage of employees affected by a feature."
)

st.divider()

# -----------------------------------------
# FEATURE IMPORTANCE TABLE
# -----------------------------------------

st.subheader("Feature Importance Ranking")

display_df = importance_df[
    [
        "Display Feature",
        "Importance",
        "Importance Percentage"
    ]
].copy()

display_df.index = range(1, len(display_df) + 1)

st.dataframe(
    display_df.style.format({
        "Importance": "{:.4f}",
        "Importance Percentage": "{:.2f}%"
    }),
    use_container_width=True
)

st.download_button(
    label="Download Feature Importance CSV",
    data=importance_df.to_csv(index=False).encode("utf-8"),
    file_name="random_forest_feature_importance.csv",
    mime="text/csv"
)

st.divider()

# -----------------------------------------
# HISTORICAL DATA INSIGHTS
# -----------------------------------------

st.subheader("Historical Employee Patterns")

st.write(
    "Explore how selected employee characteristics differ "
    "between employees who stayed and employees who left."
)

# -----------------------------------------
# SATISFACTION DISTRIBUTION
# -----------------------------------------

col1, col2 = st.columns(2)

with col1:

    fig2 = px.histogram(
        df,
        x="satisfaction_level",
        color="quit",
        barmode="overlay",
        histnorm="probability density",
        opacity=0.65,
        nbins=25,
        color_discrete_map={
            0: "#2563EB",
            1: "#F97316"
        },
        labels={
            "satisfaction_level": "Satisfaction Level",
            "quit": "Employee Status"
        },
        title="Satisfaction Level Distribution"
    )

    fig2.update_layout(height=400)

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

with col2:

    satisfaction_summary = (
        df.groupby("quit")["satisfaction_level"]
        .median()
        .reset_index(name="Median Satisfaction")
    )

    satisfaction_summary["Status"] = satisfaction_summary[
        "quit"
    ].map({
        0: "Stayed",
        1: "Left"
    })

    fig3 = px.bar(
        satisfaction_summary,
        x="Status",
        y="Median Satisfaction",
        color="Status",
        text_auto=".3f",
        color_discrete_map={
            "Stayed": "#2563EB",
            "Left": "#F97316"
        },
        title="Median Satisfaction by Status"
    )

    fig3.update_layout(height=400)

    st.plotly_chart(
        fig3,
        use_container_width=True
    )

st.divider()

# -----------------------------------------
# PROJECT DISTRIBUTION
# -----------------------------------------

st.subheader("Project Workload Patterns")

project_summary = (
    df.groupby("number_project")["quit"]
    .mean()
    .mul(100)
    .reset_index(name="Turnover Rate")
)

fig4 = px.bar(
    project_summary,
    x="number_project",
    y="Turnover Rate",
    color="Turnover Rate",
    color_continuous_scale="Oranges",
    text_auto=".2f",
    title="Historical Turnover by Number of Projects"
)

fig4.update_layout(
    height=450,
    xaxis_title="Number of Projects",
    yaxis_title="Turnover Rate (%)"
)

st.plotly_chart(
    fig4,
    use_container_width=True
)

st.divider()

# -----------------------------------------
# MONTHLY HOURS DISTRIBUTION
# -----------------------------------------

st.subheader("Monthly Working Hours")

fig5 = px.box(
    df,
    x="quit",
    y="average_montly_hours",
    color="quit",
    points="outliers",
    color_discrete_map={
        0: "#2563EB",
        1: "#F97316"
    },
    labels={
        "quit": "Employee Status",
        "average_montly_hours": "Average Monthly Hours"
    },
    title="Working Hours Distribution by Employee Status"
)

fig5.update_layout(
    height=450,
    xaxis={
        "tickmode": "array",
        "tickvals": [0, 1],
        "ticktext": ["Stayed", "Left"]
    }
)

st.plotly_chart(
    fig5,
    use_container_width=True
)

st.divider()

# -----------------------------------------
# TENURE PATTERN
# -----------------------------------------

st.subheader("Employee Tenure Patterns")

tenure_summary = (
    df.groupby("time_spend_company")["quit"]
    .mean()
    .mul(100)
    .reset_index(name="Turnover Rate")
)

fig6 = px.line(
    tenure_summary,
    x="time_spend_company",
    y="Turnover Rate",
    markers=True,
    title="Historical Turnover by Years at Company",
    labels={
        "time_spend_company": "Years at Company",
        "Turnover Rate": "Turnover Rate (%)"
    }
)

fig6.update_layout(height=400)

st.plotly_chart(
    fig6,
    use_container_width=True
)

st.divider()

# -----------------------------------------
# INTERPRETATION
# -----------------------------------------

st.subheader("How to Interpret These Insights")

st.markdown("""
**Feature Importance**

Random Forest feature importance indicates how much each input
feature contributes to the model's tree-based decision process.

**Historical Patterns**

Charts compare employee characteristics between employees who
stayed and those who left. They show associations in the dataset,
not proof that a particular factor caused employee turnover.

**Model Limitations**

- Feature importance does not explain an individual prediction.
- Correlated features can share or redistribute importance.
- Historical data may contain bias or limitations.
- Predictions should not be used alone to make employment decisions.
""")

st.warning(
    "This page combines model-relative feature importance "
    "with descriptive analysis of historical employee data. "
    "The charts do not establish causation."
)

st.divider()

st.caption(
    "Employee Retention Intelligence | Model Insights"
)
