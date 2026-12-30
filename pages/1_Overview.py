
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

# --------------------------------
# Page configuration
# --------------------------------

st.set_page_config(
    page_title="Overview | Employee Retention",
    page_icon="📊",
    layout="wide"
)

# --------------------------------
# Load CSS
# --------------------------------

css_file = Path("assets/style.css")

if css_file.exists():
    with open(css_file) as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )

# --------------------------------
# Load dataset
# --------------------------------

@st.cache_data
def load_data():
    df = pd.read_csv("dataset/employee_data.csv")
    df = df.drop_duplicates().copy()

    df["department"] = df["department"].fillna("Unknown")
    df["salary"] = df["salary"].fillna("Unknown")

    return df

df = load_data()

# --------------------------------
# Header
# --------------------------------

st.title("Workforce Overview")

st.write(
    "Monitor workforce statistics, employee retention, "
    "and turnover patterns using historical employee data."
)

st.divider()

# --------------------------------
# KPI calculations
# --------------------------------

total_employees = len(df)

employees_left = int(df["quit"].sum())

employees_stayed = total_employees - employees_left

turnover_rate = (employees_left / total_employees) * 100

retention_rate = (employees_stayed / total_employees) * 100

# --------------------------------
# KPI cards
# --------------------------------

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Employees",
    f"{total_employees:,}"
)

col2.metric(
    "Employees Left",
    f"{employees_left:,}"
)

col3.metric(
    "Retention Rate",
    f"{retention_rate:.2f}%"
)

col4.metric(
    "Turnover Rate",
    f"{turnover_rate:.2f}%"
)

st.divider()

# --------------------------------
# Employee distribution chart
# --------------------------------

st.subheader("Employee Distribution")

distribution = pd.DataFrame({
    "Employment Status": ["Stayed", "Left"],
    "Employees": [employees_stayed, employees_left]
})

fig1 = px.pie(
    distribution,
    names="Employment Status",
    values="Employees",
    hole=0.55,
    color="Employment Status",
    color_discrete_map={
        "Stayed": "#2563EB",
        "Left": "#F97316"
    }
)

fig1.update_layout(
    height=400,
    legend_title_text="Status"
)

st.plotly_chart(fig1, use_container_width=True)

# --------------------------------
# Department turnover chart
# --------------------------------

st.subheader("Turnover by Department")

department_data = (
    df.groupby("department")["quit"]
    .mean()
    .mul(100)
    .reset_index(name="Turnover Rate")
    .sort_values("Turnover Rate", ascending=False)
)

fig2 = px.bar(
    department_data,
    x="department",
    y="Turnover Rate",
    color="Turnover Rate",
    color_continuous_scale="Blues",
    labels={
        "department": "Department",
        "Turnover Rate": "Turnover Rate (%)"
    }
)

fig2.update_layout(
    height=450,
    xaxis_title="Department",
    yaxis_title="Turnover Rate (%)"
)

st.plotly_chart(fig2, use_container_width=True)

# --------------------------------
# Dataset preview
# --------------------------------

with st.expander("View Historical Dataset"):
    st.dataframe(
        df.head(100),
        use_container_width=True
    )

st.caption(
    "Analytics are calculated from the original historical dataset "
    "after removing exact duplicate records and handling missing "
    "department and salary values for display."
)
