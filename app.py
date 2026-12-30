
import streamlit as st
from pathlib import Path

# --------------------------------
# Page configuration
# --------------------------------

st.set_page_config(
    page_title="Employee Retention Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------
# Load custom CSS
# --------------------------------

css_file = Path("assets/style.css")

if css_file.exists():
    with open(css_file) as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )

# --------------------------------
# Sidebar
# --------------------------------

with st.sidebar:

    st.title("ER Intelligence")

    st.caption("EMPLOYEE ANALYTICS PLATFORM")

    st.divider()

    st.markdown("### Navigation")

    st.markdown("""
    Use the pages in this sidebar to explore:

    - Overview
    - Workforce Analytics
    - Turnover Prediction
    - Model Evaluation
    - Model Insights
    - Bulk Prediction
    - Employee Risk Analysis
    """)

    st.divider()

    st.caption("Machine Learning Project")
    st.caption("Version 1.0")

# --------------------------------
# Main landing page
# --------------------------------

st.title("Employee Retention Intelligence")

st.write(
    "A machine learning-powered platform "
    "for understanding workforce trends "
    "and predicting employee turnover."
)

st.divider()

st.subheader("Welcome to your analytics platform")

st.write(
    "Explore employee workforce patterns, "
    "analyze retention trends, and generate "
    "machine learning predictions."
)

col1, col2, col3 = st.columns(3)

with col1:
    st.info("**Workforce Analytics**\n\nExplore employee data and trends.")

with col2:
    st.info("**Turnover Prediction**\n\nEstimate employee turnover probability.")

with col3:
    st.info("**Model Insights**\n\nUnderstand model performance and features.")

st.divider()

st.subheader("Getting Started")

st.write(
    "Select a page from the sidebar to begin exploring "
    "the Employee Retention Intelligence platform."
)