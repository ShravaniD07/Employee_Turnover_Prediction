
import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="Employee Risk Analysis",
    page_icon="⚠️",
    layout="wide"
)

st.title("⚠️ Employee Risk Analysis")
st.write(
    "Analyse predicted employee attrition risk from bulk "
    "prediction results and identify areas where HR attention "
    "may be useful."
)

st.divider()

# 1. Check whether bulk predictions are available
if "bulk_predictions" not in st.session_state:
    st.warning(
        "No prediction results found. Please visit the "
        "Bulk Prediction page, upload an employee CSV, "
        "and generate predictions first."
    )
    st.stop()

df = st.session_state["bulk_predictions"].copy()

# 2. Find the probability column
probability_column = "Turnover Probability (%)"

if probability_column not in df.columns:
    st.error(
        "Turnover Probability (%) was not found. "
        "Please check your Bulk Prediction page."
    )
    st.stop()

# 3. Clean probability values
df[probability_column] = pd.to_numeric(
    df[probability_column],
    errors="coerce"
)

df = df.dropna(subset=[probability_column]).copy()

if df.empty:
    st.warning("No valid prediction probabilities are available.")
    st.stop()

# Convert decimal probabilities into percentages if required
if df[probability_column].between(0, 1).all():
    df[probability_column] *= 100

df[probability_column] = df[probability_column].clip(0, 100)

# 4. Assign risk categories
def assign_risk(probability):
    if probability >= 70:
        return "High Risk"
    elif probability >= 40:
        return "Medium Risk"
    else:
        return "Low Risk"

df["Risk Level"] = df[probability_column].apply(assign_risk)

# 5. Calculate risk counts
total = len(df)

high = (df["Risk Level"] == "High Risk").sum()
medium = (df["Risk Level"] == "Medium Risk").sum()
low = (df["Risk Level"] == "Low Risk").sum()

high_percentage = high / total * 100
medium_percentage = medium / total * 100
low_percentage = low / total * 100

# --------------------------------------------------
# SECTION 1: OVERALL RISK DISTRIBUTION
# --------------------------------------------------

st.subheader("1. Employee Risk Distribution")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Employees", total)
col2.metric("High Risk", high, f"{high_percentage:.1f}%")
col3.metric("Medium Risk", medium, f"{medium_percentage:.1f}%")
col4.metric("Low Risk", low, f"{low_percentage:.1f}%")

risk_chart = pd.DataFrame({
    "Risk Level": ["High Risk", "Medium Risk", "Low Risk"],
    "Employees": [high, medium, low]
})

st.bar_chart(
    risk_chart.set_index("Risk Level")
)

st.divider()

# --------------------------------------------------
# SECTION 2: DEPARTMENT-WISE RISK ANALYSIS
# --------------------------------------------------

st.subheader("2. Department-wise Risk Analysis")

if "department" in df.columns:

    department_summary = df.pivot_table(
        index="department",
        columns="Risk Level",
        values=probability_column,
        aggfunc="count",
        fill_value=0
    )

    # Ensure all risk categories are present
    for category in ["High Risk", "Medium Risk", "Low Risk"]:
        if category not in department_summary.columns:
            department_summary[category] = 0

    department_summary = department_summary[
        ["High Risk", "Medium Risk", "Low Risk"]
    ]

    department_summary["Total Employees"] = (
        department_summary.sum(axis=1)
    )

    department_summary["High Risk %"] = (
        department_summary["High Risk"]
        / department_summary["Total Employees"] * 100
    )

    department_summary = department_summary.sort_values(
        "High Risk %",
        ascending=False
    )

    st.write(
        "Compare the percentage of employees predicted to be "
        "at high risk across different departments."
    )

    st.bar_chart(
        department_summary[["High Risk %"]]
    )

    st.write("Department-wise employee risk breakdown")

    st.dataframe(
        department_summary.style.format({
            "High Risk %": "{:.1f}%"
        }),
        use_container_width=True
    )

    highest_department = department_summary.index[0]
    highest_department_percentage = department_summary.iloc[0]["High Risk %"]

    st.info(
        f"{highest_department} has the highest percentage of "
        f"predicted high-risk employees "
        f"({highest_department_percentage:.1f}%). "
        "HR may review the department's workload, employee "
        "feedback and retention practices."
    )

    st.write("Risk category comparison by department")

    st.bar_chart(
        department_summary[
            ["High Risk", "Medium Risk", "Low Risk"]
        ]
    )

else:
    st.info(
        "Department-wise analysis is unavailable because "
        "the uploaded CSV does not contain a Department column."
    )

st.divider()

# --------------------------------------------------
# SECTION 3: FACTORS ASSOCIATED WITH HIGHER RISK
# --------------------------------------------------

st.subheader("3. Factors Associated with Higher Risk")

st.write(
    "Explore employee characteristics in the uploaded data "
    "that may be associated with higher predicted risk. "
    "These comparisons do not establish causation."
)

# Check whether overtime information is available
if "OverTime" in df.columns:

    st.markdown("**Overtime comparison**")

    overtime_summary = pd.crosstab(
        df["OverTime"],
        df["Risk Level"]
    )

    for category in ["High Risk", "Medium Risk", "Low Risk"]:
        if category not in overtime_summary.columns:
            overtime_summary[category] = 0

    st.bar_chart(
        overtime_summary[
            ["High Risk", "Medium Risk", "Low Risk"]
        ]
    )

    st.write("Overtime distribution by risk category")

    high_risk_overtime = df[
        (df["Risk Level"] == "High Risk")
        & (df["OverTime"].astype(str).str.lower() == "yes")
    ]

    if high > 0:
        overtime_percentage = (
            len(high_risk_overtime) / high * 100
        )

        st.write(
            f"{overtime_percentage:.1f}% of employees classified "
            "as high risk have overtime recorded as Yes."
        )

else:
    st.info(
        "Overtime analysis is unavailable because the uploaded "
        "CSV does not contain an OverTime column."
    )

# Check whether job satisfaction information is available
if "JobSatisfaction" in df.columns:

    st.markdown("**Job satisfaction comparison**")

    satisfaction_data = df.copy()

    satisfaction_data["JobSatisfaction"] = pd.to_numeric(
        satisfaction_data["JobSatisfaction"],
        errors="coerce"
    )

    satisfaction_summary = satisfaction_data.groupby(
        "Risk Level"
    )["JobSatisfaction"].mean().reindex(
        ["High Risk", "Medium Risk", "Low Risk"]
    )

    st.bar_chart(satisfaction_summary)

    st.caption(
        "Average job satisfaction score by predicted risk category."
    )

st.divider()

# --------------------------------------------------
# SECTION 4: HR RETENTION RECOMMENDATIONS
# --------------------------------------------------

st.subheader("4. HR Retention Recommendations")

st.write(
    "Suggestions based on patterns found in the uploaded "
    "employee prediction results."
)

if high_percentage >= 30:
    st.warning(
        f"{high_percentage:.1f}% of uploaded employees are "
        "classified as high risk. HR could review retention "
        "strategies and investigate possible workload, "
        "satisfaction or career-development concerns."
    )

else:
    st.success(
        f"{high_percentage:.1f}% of uploaded employees are "
        "classified as high risk. HR can continue monitoring "
        "employee feedback and retention patterns."
    )

if "Department" in df.columns and high > 0:

    st.markdown("**Department-level action**")

    st.write(
        f"Review the working conditions and employee feedback "
        f"in {highest_department}, where the highest percentage "
        "of uploaded employees has been classified as high risk."
    )

if "OverTime" in df.columns and high > 0:

    if len(high_risk_overtime) / high >= 0.5:

        st.markdown("**Workload review**")

        st.write(
            "A considerable proportion of high-risk employees "
            "have overtime recorded. HR could review workload "
            "distribution, staffing and work-life balance."
        )

if "JobSatisfaction" in df.columns:

    high_satisfaction = satisfaction_data.loc[
        satisfaction_data["Risk Level"] == "High Risk",
        "JobSatisfaction"
    ].mean()

    low_satisfaction = satisfaction_data.loc[
        satisfaction_data["Risk Level"] == "Low Risk",
        "JobSatisfaction"
    ].mean()

    if (
        pd.notna(high_satisfaction)
        and pd.notna(low_satisfaction)
        and high_satisfaction < low_satisfaction
    ):

        st.markdown("**Employee satisfaction**")

        st.write(
            "The high-risk group has a lower average job "
            "satisfaction score than the low-risk group. "
            "HR could consider feedback sessions and "
            "employee engagement initiatives."
        )

st.caption(
    "Important: These are machine-learning predictions, not "
    "guaranteed employee outcomes. Risk scores should support "
    "human review, not determine employment decisions."
)

st.divider()

# --------------------------------------------------
# SECTION 5: HIGH-RISK EMPLOYEE DETAILS
# --------------------------------------------------

st.subheader("5. High-Risk Employee Details")

high_risk_df = df[
    df["Risk Level"] == "High Risk"
].sort_values(
    probability_column,
    ascending=False
)

if not high_risk_df.empty:

    st.write(
        f"{len(high_risk_df)} employees are classified as high risk."
    )

    st.dataframe(
        high_risk_df,
        use_container_width=True
    )

else:
    st.success("No employees are currently classified as high risk.")

# --------------------------------------------------
# SECTION 6: DOWNLOAD RESULTS
# --------------------------------------------------

st.divider()

st.subheader("Download Risk Analysis")

csv = df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Risk Analysis CSV",
    data=csv,
    file_name="employee_risk_analysis.csv",
    mime="text/csv"
)
