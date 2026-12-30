
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Bulk Prediction",
    page_icon="📁",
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

st.title("📁 Bulk Employee Turnover Prediction")
st.write(
    "Upload a CSV file containing employee details to predict "
    "turnover for multiple employees at once."
)

# Load the trained model
MODEL_PATH = Path(__file__).resolve().parents[1] / "models/employee_turnover_model.pkl"

try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()

# Get the feature names expected by the trained model
if not hasattr(model, "feature_names_in_"):
    st.error(
        "The model does not contain feature names. "
        "We need to check your training code to identify the correct input columns."
    )
    st.stop()

required_columns = list(model.feature_names_in_)


# Download Sample CSV Template
st.subheader("📥 Download Sample CSV Template")

st.write(
    "Download the sample CSV file, enter employee details, "
    "and upload it to predict employee turnover."
)

# Create an empty CSV with the required feature columns
sample_template = pd.DataFrame(columns=required_columns)

# Convert DataFrame into CSV format
sample_csv = sample_template.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Sample CSV",
    data=sample_csv,
    file_name="employee_data_template.csv",
    mime="text/csv"
)

st.info(
    "Fill in all required employee details in the downloaded file. "
    "Do not include the Attrition column."
)

st.divider()


st.subheader("Upload Employee Data")

uploaded_file = st.file_uploader(
    "Choose a CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        data = pd.read_csv(uploaded_file)

        st.write("### Uploaded Data")
        st.dataframe(data.head())

        # Check required columns
        missing_columns = [
            col for col in required_columns if col not in data.columns
        ]

        if missing_columns:
            st.error(
                f"Missing required columns: {', '.join(missing_columns)}"
            )
            st.stop()

        # Select only the columns required by the model
        input_data = data[required_columns].copy()

        # Check for missing values
        if input_data.isnull().any().any():
            st.error(
                "Your CSV contains missing values in the required columns. "
                "Please correct them and upload the file again."
            )
            st.stop()

        # Check model probability support
        if not hasattr(model, "predict_proba"):
            st.error("The loaded model does not support probability predictions.")
            st.stop()

        # Make predictions
        predictions = model.predict(input_data)
        probabilities = model.predict_proba(input_data)

        # Identify the positive class (employee leaving)
        classes = list(model.classes_)

        positive_class = None
        for possible_value in ["Yes", 1, True, "1"]:
            if possible_value in classes:
                positive_class = possible_value
                break

        if positive_class is None:
            st.error(
                f"Could not identify the attrition class. Model classes: {classes}. "
                "Please check the target labels in your training code."
            )
            st.stop()

        positive_index = classes.index(positive_class)
        turnover_probability = probabilities[:, positive_index] * 100

        # Create results
        results = data.copy()
        results["Predicted Attrition"] = predictions
        results["Turnover Probability (%)"] = turnover_probability.round(2)

        # Assign risk levels (example thresholds)
        def assign_risk(probability):
            if probability >= 70:
                return "High"
            elif probability >= 40:
                return "Medium"
            else:
                return "Low"

        results["Risk Level"] = [
            assign_risk(probability)
            for probability in turnover_probability
        ]

        # Summary
        st.divider()
        st.subheader("Prediction Summary")

        total_employees = len(results)
        high_risk = (results["Risk Level"] == "High").sum()
        medium_risk = (results["Risk Level"] == "Medium").sum()
        low_risk = (results["Risk Level"] == "Low").sum()

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Employees", total_employees)
        col2.metric("High Risk", high_risk)
        col3.metric("Medium Risk", medium_risk)
        col4.metric("Low Risk", low_risk)

        # Display predictions
        

        # Save predictions so other pages can access them
        
        st.subheader("Employee Prediction Results")
        st.dataframe(results, use_container_width=True)

        st.session_state["bulk_predictions"] = results.copy()

        # High-risk employees
        st.subheader("High-Risk Employees")

        high_risk_data = results[
            results["Risk Level"] == "High"
        ]

        if not high_risk_data.empty:
            st.dataframe(high_risk_data, use_container_width=True)
        else:
            st.info("No high-risk employees found.")

        # Download results
        csv = results.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="⬇️ Download Prediction Results",
            data=csv,
            file_name="employee_turnover_predictions.csv",
            mime="text/csv"
        )

    except Exception as e:
        st.error(f"An error occurred: {e}")
