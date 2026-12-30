
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

# ---------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------

st.set_page_config(
    page_title="Workforce Analytics",
    page_icon="📈",
    layout="wide"
)

# ---------------------------------------
# LOAD CUSTOM CSS
# ---------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

css_file = BASE_DIR / "assets" / "style.css"

if css_file.exists():
    with open(css_file, encoding="utf-8") as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )

# ---------------------------------------
# LOAD DATASET
# ---------------------------------------

@st.cache_data
def load_data():

    df = pd.read_csv(BASE_DIR / "dataset\employee_data.csv")

    df = df.drop_duplicates().copy()

    df["department"] = df["department"].fillna("Unknown")
    df["salary"] = df["salary"].fillna("Unknown")

    df["Work_accident"] = df["Work_accident"].fillna(0)
    df["promotion_last_5years"] = (
        df["promotion_last_5years"].fillna(0)
    )

    df["Employment Status"] = df["quit"].map({
        0: "Stayed",
        1: "Left"
    })

    df["Satisfaction Group"] = pd.cut(
        df["satisfaction_level"],
        bins=[0, 0.25, 0.50, 0.75, 1.0],
        labels=[
            "Very Low",
            "Low",
            "High",
            "Very High"
        ],
        include_lowest=True
    )

    df["Hours Group"] = pd.cut(
        df["average_montly_hours"],
        bins=[0, 150, 200, 250, 500],
        labels=[
            "Below 150",
            "150-200",
            "201-250",
            "Above 250"
        ]
    )

    return df


df = load_data()

# ---------------------------------------
# PAGE HEADER
# ---------------------------------------

st.title("Workforce Analytics")

st.write(
    "Explore workforce patterns and identify employee "
    "turnover trends across departments, salary levels, "
    "satisfaction, workload, and tenure."
)

st.divider()

# ---------------------------------------
# FILTERS
# ---------------------------------------

st.sidebar.header("Analytics Filters")

departments = sorted(df["department"].unique())

selected_departments = st.sidebar.multiselect(
    "Select Departments",
    departments,
    default=departments
)

selected_salary = st.sidebar.multiselect(
    "Select Salary Levels",
    sorted(df["salary"].unique()),
    default=sorted(df["salary"].unique())
)

selected_status = st.sidebar.multiselect(
    "Employment Status",
    ["Stayed", "Left"],
    default=["Stayed", "Left"]
)

filtered_df = df[
    df["department"].isin(selected_departments)
    & df["salary"].isin(selected_salary)
    & df["Employment Status"].isin(selected_status)
].copy()

if filtered_df.empty:

    st.warning("No employee records match the selected filters.")
    st.stop()

# ---------------------------------------
# FILTERED SUMMARY
# ---------------------------------------

st.subheader("Filtered Workforce Summary")

total = len(filtered_df)

left = int(filtered_df["quit"].sum())

stayed = total - left

turnover = (left / total) * 100

col1, col2, col3, col4 = st.columns(4)

col1.metric("Employees", f"{total:,}")
col2.metric("Employees Left", f"{left:,}")
col3.metric("Employees Stayed", f"{stayed:,}")
col4.metric("Turnover Rate", f"{turnover:.2f}%")

st.divider()

# ---------------------------------------
# TURNOVER BY SALARY
# ---------------------------------------

st.subheader("Turnover by Salary Level")

salary_analysis = (
    filtered_df.groupby("salary", observed=False)["quit"]
    .mean()
    .mul(100)
    .reset_index(name="Turnover Rate")
)

fig1 = px.bar(
    salary_analysis,
    x="salary",
    y="Turnover Rate",
    color="salary",
    text_auto=".2f",
    labels={
        "salary": "Salary Level",
        "Turnover Rate": "Turnover Rate (%)"
    },
    title="Employee Turnover Across Salary Levels"
)

fig1.update_layout(
    height=400,
    showlegend=False
)

st.plotly_chart(fig1, use_container_width=True)

st.caption(
    "Turnover rate represents the percentage of employees "
    "within each salary group who left."
)

st.divider()

# ---------------------------------------
# SATISFACTION VS TURNOVER
# ---------------------------------------

st.subheader("Satisfaction Level vs Turnover")

satisfaction_analysis = (
    filtered_df.groupby(
        "Satisfaction Group",
        observed=False
    )["quit"]
    .mean()
    .mul(100)
    .reset_index(name="Turnover Rate")
)

fig2 = px.bar(
    satisfaction_analysis,
    x="Satisfaction Group",
    y="Turnover Rate",
    color="Turnover Rate",
    color_continuous_scale="RdYlGn_r",
    labels={
        "Satisfaction Group": "Satisfaction Level",
        "Turnover Rate": "Turnover Rate (%)"
    },
    title="Turnover Across Satisfaction Groups"
)

fig2.update_layout(height=400)

st.plotly_chart(fig2, use_container_width=True)

st.divider()

# ---------------------------------------
# NUMBER OF PROJECTS VS TURNOVER
# ---------------------------------------

st.subheader("Projects vs Employee Turnover")

project_analysis = (
    filtered_df.groupby("number_project")["quit"]
    .mean()
    .mul(100)
    .reset_index(name="Turnover Rate")
)

fig3 = px.bar(
    project_analysis,
    x="number_project",
    y="Turnover Rate",
    color="Turnover Rate",
    color_continuous_scale="Blues",
    text_auto=".2f",
    labels={
        "number_project": "Number of Projects",
        "Turnover Rate": "Turnover Rate (%)"
    },
    title="Turnover by Number of Assigned Projects"
)

fig3.update_layout(height=400)

st.plotly_chart(fig3, use_container_width=True)

st.divider()

# ---------------------------------------
# WORKING HOURS VS TURNOVER
# ---------------------------------------

st.subheader("Monthly Working Hours vs Turnover")

hours_analysis = (
    filtered_df.groupby("Hours Group", observed=False)["quit"]
    .mean()
    .mul(100)
    .reset_index(name="Turnover Rate")
)

fig4 = px.bar(
    hours_analysis,
    x="Hours Group",
    y="Turnover Rate",
    color="Turnover Rate",
    color_continuous_scale="Oranges",
    labels={
        "Hours Group": "Average Monthly Hours",
        "Turnover Rate": "Turnover Rate (%)"
    },
    title="Turnover Across Working Hour Groups"
)

fig4.update_layout(height=400)

st.plotly_chart(fig4, use_container_width=True)

st.divider()

# ---------------------------------------
# TENURE VS TURNOVER
# ---------------------------------------

st.subheader("Years at Company vs Turnover")

tenure_analysis = (
    filtered_df.groupby("time_spend_company")["quit"]
    .mean()
    .mul(100)
    .reset_index(name="Turnover Rate")
)

fig5 = px.line(
    tenure_analysis,
    x="time_spend_company",
    y="Turnover Rate",
    markers=True,
    labels={
        "time_spend_company": "Years at Company",
        "Turnover Rate": "Turnover Rate (%)"
    },
    title="Employee Turnover by Company Tenure"
)

fig5.update_layout(height=400)

st.plotly_chart(fig5, use_container_width=True)

st.divider()

# ---------------------------------------
# WORK ACCIDENT ANALYSIS
# ---------------------------------------

st.subheader("Work Accident vs Turnover")

accident_analysis = (
    filtered_df.groupby("Work_accident")["quit"]
    .mean()
    .mul(100)
    .reset_index(name="Turnover Rate")
)

accident_analysis["Work Accident"] = accident_analysis[
    "Work_accident"
].map({
    0: "No Accident",
    1: "Accident"
})

fig6 = px.bar(
    accident_analysis,
    x="Work Accident",
    y="Turnover Rate",
    color="Work Accident",
    text_auto=".2f",
    title="Turnover Based on Work Accident History"
)

fig6.update_layout(
    height=400,
    showlegend=False
)

st.plotly_chart(fig6, use_container_width=True)

st.divider()

# ---------------------------------------
# PROMOTION ANALYSIS
# ---------------------------------------

st.subheader("Promotion vs Turnover")

promotion_analysis = (
    filtered_df.groupby("promotion_last_5years")["quit"]
    .mean()
    .mul(100)
    .reset_index(name="Turnover Rate")
)

promotion_analysis["Promotion Status"] = promotion_analysis[
    "promotion_last_5years"
].map({
    0: "No Promotion",
    1: "Promoted"
})

fig7 = px.bar(
    promotion_analysis,
    x="Promotion Status",
    y="Turnover Rate",
    color="Promotion Status",
    text_auto=".2f",
    title="Turnover Based on Promotion History"
)

fig7.update_layout(
    height=400,
    showlegend=False
)

st.plotly_chart(fig7, use_container_width=True)

st.divider()

# ---------------------------------------
# DATA EXPORT
# ---------------------------------------

st.subheader("Download Filtered Workforce Data")

csv_data = filtered_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Filtered Dataset",
    data=csv_data,
    file_name="filtered_employee_analytics.csv",
    mime="text/csv"
)

st.caption(
    "All results are descriptive analyses of historical data. "
    "Observed associations do not establish causation."
)
