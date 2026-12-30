
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from datetime import datetime

# -----------------------------------------
# PAGE CONFIGURATION
# -----------------------------------------

st.set_page_config(
    page_title="Turnover Prediction | ER Intelligence",
    page_icon="🎯",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parents[1]

# -----------------------------------------
# CUSTOM CSS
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
        BASE_DIR / "models/employee_turnover_model.pkl"
    )

model = load_model()

# -----------------------------------------
# HEADER
# -----------------------------------------

st.title("Employee Turnover Prediction")

st.write(
    "Evaluate employee profiles using a trained Machine Learning "
    "model to estimate the likelihood of employee turnover."
)

st.divider()

# -----------------------------------------
# EMPLOYEE PROFILE FORM
# -----------------------------------------

st.subheader("Employee Profile")

st.write(
    "Enter the employee's historical workplace information "
    "to generate a model prediction."
)

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### Employee Experience")

        satisfaction = st.slider(
            "Satisfaction Level",
            min_value=0.0,
            max_value=1.0,
            value=0.50,
            step=0.01,
            help="Employee satisfaction score in the dataset."
        )

        evaluation = st.slider(
            "Last Evaluation",
            min_value=0.0,
            max_value=1.0,
            value=0.70,
            step=0.01
        )

        projects = st.number_input(
            "Number of Projects",
            min_value=1,
            max_value=10,
            value=3
        )

        hours = st.number_input(
            "Average Monthly Hours",
            min_value=50,
            max_value=400,
            value=200
        )

        tenure = st.number_input(
            "Years at Company",
            min_value=1,
            max_value=20,
            value=3
        )

    with col2:

        st.markdown("### Workplace Information")

        accident = st.selectbox(
            "Work Accident",
            ["No", "Yes"]
        )

        promotion = st.selectbox(
            "Promotion in Last 5 Years",
            ["No", "Yes"]
        )

        department = st.selectbox(
            "Department",
            [
                "sales",
                "accounting",
                "hr",
                "technical",
                "support",
                "management",
                "IT",
                "product_mng",
                "marketing",
                "RandD"
            ]
        )

        salary = st.selectbox(
            "Salary Level",
            ["low", "medium", "high"]
        )

    submitted = st.form_submit_button(
        "Generate Turnover Prediction",
        use_container_width=True
    )

# -----------------------------------------
# PREDICTION
# -----------------------------------------

if submitted:

    employee_data = pd.DataFrame([{
        "satisfaction_level": satisfaction,
        "last_evaluation": evaluation,
        "number_project": projects,
        "average_montly_hours": hours,
        "time_spend_company": tenure,
        "Work_accident": 1 if accident == "Yes" else 0,
        "promotion_last_5years": 1 if promotion == "Yes" else 0,
        "department": department,
        "salary": salary
    }])

    prediction = int(model.predict(employee_data)[0])

    probabilities = model.predict_proba(employee_data)[0]

    turnover_probability = float(probabilities[1]) * 100

    stay_probability = float(probabilities[0]) * 100

    # -----------------------------------------
    # RISK BAND
    # -----------------------------------------

    if turnover_probability < 30:
        risk_level = "Low"
        risk_color = "#15803D"

    elif turnover_probability < 60:
        risk_level = "Moderate"
        risk_color = "#B45309"

    else:
        risk_level = "High"
        risk_color = "#B91C1C"

    # -----------------------------------------
    # RESULTS
    # -----------------------------------------

    st.divider()

    st.subheader("Prediction Results")

    result_col1, result_col2, result_col3 = st.columns(3)

    with result_col1:

        st.metric(
            "Turnover Probability",
            f"{turnover_probability:.2f}%"
        )

    with result_col2:

        st.metric(
            "Retention Probability",
            f"{stay_probability:.2f}%"
        )

    with result_col3:

        st.metric(
            "Model Risk Band",
            risk_level
        )

    st.markdown(
        f"""
        <div style="
            background-color: {risk_color};
            padding: 20px;
            border-radius: 12px;
            color: white;
            text-align: center;
            margin-top: 20px;
        ">
            <h2 style="color:white;">
                {"Predicted Turnover" if prediction == 1 else "Predicted Retention"}
            </h2>
            <h3 style="color:white;">
                {"Employee predicted to leave" if prediction == 1 else "Employee predicted to stay"}
            </h3>
            <p style="color:white;">
                Model-defined risk band: {risk_level}
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.write("")

    st.subheader("Probability Visualization")

    st.progress(
        min(max(float(probabilities[1]), 0.0), 1.0)
    )

    st.caption(
        f"Estimated turnover probability: {turnover_probability:.2f}%"
    )

    # -----------------------------------------
    # PROFILE SUMMARY
    # -----------------------------------------

    st.divider()

    st.subheader("Employee Profile Summary")

    profile_col1, profile_col2 = st.columns(2)

    with profile_col1:

        st.write(f"**Department:** {department}")
        st.write(f"**Salary:** {salary}")
        st.write(f"**Years at Company:** {tenure}")
        st.write(f"**Number of Projects:** {projects}")
        st.write(f"**Average Monthly Hours:** {hours}")

    with profile_col2:

        st.write(f"**Satisfaction Level:** {satisfaction}")
        st.write(f"**Last Evaluation:** {evaluation}")
        st.write(f"**Work Accident:** {accident}")
        st.write(f"**Promotion History:** {promotion}")

    # -----------------------------------------
    # PROFILE INDICATORS
    # -----------------------------------------

    st.divider()

    st.subheader("Profile Indicators")

    indicators = []

    if satisfaction < 0.40:
        indicators.append(
            "The entered satisfaction score is relatively low."
        )

    if projects >= 5:
        indicators.append(
            "The employee is assigned a relatively high number of projects."
        )

    if hours >= 250:
        indicators.append(
            "The entered monthly working hours are relatively high."
        )

    if tenure >= 5:
        indicators.append(
            "The employee has a longer company tenure in this dataset."
        )

    if promotion == "No":
        indicators.append(
            "No promotion in the last five years is recorded in the profile."
        )

    if indicators:

        for item in indicators:
            st.info(item)

    else:

        st.success(
            "No selected profile indicators matched the simple "
            "observation rules used by this page."
        )

    st.caption(
        "These observations are descriptive rules, not explanations "
        "of the model's prediction or proof of why an employee may leave."
    )

    # -----------------------------------------
    # DOWNLOAD PREDICTION REPORT
    # -----------------------------------------

    report = employee_data.copy()

    report["Predicted_Status"] = (
        "Left" if prediction == 1 else "Stayed"
    )

    report["Turnover_Probability_Percent"] = (
        round(turnover_probability, 2)
    )

    report["Retention_Probability_Percent"] = (
        round(stay_probability, 2)
    )

    report["Risk_Band"] = risk_level

    report["Prediction_Date"] = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    report_csv = report.to_csv(index=False).encode("utf-8")

    st.divider()

    st.subheader("Export Prediction")

    st.download_button(
        label="Download Prediction Report",
        data=report_csv,
        file_name="employee_turnover_prediction.csv",
        mime="text/csv"
    )

# -----------------------------------------
# FOOTER
# -----------------------------------------

st.divider()

st.caption(
    "Machine Learning-based workforce analytics prototype. "
    "Predictions are estimates from historical data and should not "
    "be used alone to make employment decisions. Risk bands are "
    "illustrative thresholds and have not been validated as HR standards."
)