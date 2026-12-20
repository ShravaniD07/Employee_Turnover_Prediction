# Employee Turnover Prediction

A Machine Learning-Based HR Analytics Application

## 1. Project Overview

Employee turnover is a major challenge for organizations because losing employees can affect productivity, increase recruitment costs, and create additional pressure on existing teams.

**Employee Turnover Prediction** is a machine learning-based HR analytics application designed to predict the likelihood of employee attrition using employee-related information.

The project uses machine learning algorithms to identify potential employee turnover patterns and provides an interactive dashboard built with Streamlit. It allows users to explore workforce data, understand important factors associated with attrition, evaluate machine learning models, and generate predictions for individual employees or uploaded employee datasets.

The application also includes an Employee Risk Analysis dashboard that groups employees into different predicted risk categories to support HR teams in identifying areas that may require further attention.

**Note:** The application provides predictive insights based on the trained machine learning model. Predictions are not guaranteed outcomes and should not be treated as definitive decisions about employees.

---

## 2. Problem Statement

Employee attrition can create several challenges for organizations, including:

- Increased recruitment and training costs.
- Loss of experienced and skilled employees.
- Reduced team productivity.
- Disruption of ongoing projects.
- Difficulty maintaining workforce stability.

Traditional approaches often identify employee turnover patterns only after employees have left the organization.

This project explores how machine learning can be used to analyse historical employee information and predict potential attrition risk.

The objective is to develop an interactive application that helps users understand employee turnover patterns and explore potential retention strategies using data-driven insights.

---

## 3. Project Objectives

The main objectives of this project are:

- Analyse employee information to understand workforce and attrition patterns.
- Identify factors associated with employee turnover.
- Build and compare machine learning classification models.
- Evaluate model performance using appropriate evaluation metrics.
- Predict the likelihood of attrition for individual employees.
- Support bulk predictions through CSV file uploads.
- Categorize predicted employee risk into Low, Medium, and High levels.
- Provide interactive visualizations and HR-oriented insights.
- Present the results through a user-friendly Streamlit application.

---

## 4. Dataset Description

The project uses a structured employee dataset containing information about employees and their workplace-related characteristics.

The dataset is used for exploratory data analysis, model training, model evaluation, and workforce analytics.

### Dataset Information

| Attribute | Description |
|---|---|
| Dataset Type | Structured employee dataset |
| Data Format | CSV |
| Problem Type | Binary Classification |
| Target Variable | Attrition |
| Target Classes | Yes / No |
| Approximate Records | 11,000+ (verify the exact count in your dataset) |

### Types of Information

The dataset contains employee-related attributes that can be used to analyse turnover patterns, such as:

- Employee demographics.
- Department and job role.
- Monthly income and salary-related information.
- Job satisfaction.
- Work experience and years at the company.
- Overtime information.
- Work-life balance and other workplace-related attributes.

The exact input features depend on the dataset used to train the model.

### Target Variable

The target variable is **Attrition**, which indicates whether an employee has left the organization.

- **Yes:** Employee attrition occurred.
- **No:** Employee attrition did not occur.

The target variable is used during model training and evaluation. It is not required when generating predictions for new employee records.

---

## 5. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning model development and evaluation |
| Streamlit | Interactive web application |
| Matplotlib / Seaborn | Data visualization, if used in the analysis notebook |
| Joblib | Saving and loading the trained model |
| Jupyter Notebook | Data exploration and model development |
| Git and GitHub | Version control and project hosting |

---

## 6. Machine Learning Approach

This project follows a supervised machine learning approach.

Since the target variable contains two possible outcomes (Yes or No), the problem is treated as a binary classification task.

### Machine Learning Workflow

1. Load the employee dataset.
2. Explore and understand the dataset.
3. Perform data cleaning and preprocessing.
4. Separate input features and the target variable.
5. Split the data into training and testing sets.
6. Train classification models.
7. Compare model performance.
8. Select the preferred model.
9. Evaluate the selected model.
10. Save the trained model for application use.
11. Integrate the model into the Streamlit application.

### Models Implemented

The following machine learning algorithms are used:

**1. Decision Tree Classifier**

A Decision Tree is a supervised learning algorithm that makes predictions using a sequence of decision rules.

It divides the data into smaller groups based on feature values and produces a final classification.

**2. Random Forest Classifier**

Random Forest is an ensemble learning algorithm that combines predictions from multiple decision trees.

It generally provides more stable predictions than an individual decision tree by combining the results of multiple trees.

### Model Selection

Both models are evaluated using classification metrics such as:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

Random Forest is selected as the preferred model based on the overall evaluation results.

The final model is saved and loaded into the Streamlit application for making predictions.

---

## 7. Model Evaluation

Model performance is evaluated using multiple classification metrics.

| Metric | Meaning |
|---|---|
| Accuracy | Measures the proportion of correctly classified records. |
| Precision | Measures how many predicted positive cases are actually positive. |
| Recall | Measures how many actual positive cases are correctly identified. |
| F1-score | Represents the balance between precision and recall. |
| ROC-AUC | Measures the model's ability to distinguish between the two classes. |

### Reported Random Forest Results

The following are the results recorded during model evaluation:

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 98.57% |
| Precision | 99.19% |
| Recall | 92.46% |
| F1-score | 95.71% |
| ROC-AUC | 0.987 |

### Cross-Validation

The model was also evaluated using 5-fold cross-validation.

- Mean F1-score: 0.9428
- Standard deviation: 0.0098

Cross-validation helps assess how consistently the model performs across different subsets of the training data.

*Note: These are recorded project results. The final README should reflect the actual evaluation output from the current version of the training notebook.*

---

## 8. Application Features

The project includes an interactive Streamlit application with the following pages.

### 1. Overview

Provides a summary of the employee dataset and key workforce statistics.

Features include:

- Total number of employees.
- Overall attrition statistics.
- Key workforce indicators.
- Summary of employee data.

### 2. Workforce Analytics

Provides visualizations to explore employee characteristics and workforce patterns.

Features include:

- Department-wise employee distribution.
- Attrition patterns across employee groups.
- Analysis of employee demographics.
- Salary and job-role-related analysis.
- Exploration of workplace-related characteristics.

### 3. Turnover Prediction

Allows users to enter employee information and generate an individual attrition prediction.

Features include:

- Employee information input.
- Machine learning-based prediction.
- Predicted attrition probability.
- Prediction result display.

### 4. Model Evaluation

Displays the performance of the implemented machine learning models.

Features include:

- Model performance comparison.
- Accuracy, precision, recall and F1-score.
- ROC-AUC evaluation.
- Confusion matrix.
- Other evaluation visualizations, where implemented.

### 5. Model Insights

Helps users understand the factors associated with the model's predictions.

Features include:

- Feature importance visualization.
- Identification of influential input features.
- Interpretation of important employee-related attributes.

### 6. Bulk Prediction

Allows users to upload a CSV file containing multiple employee records and generate predictions for all valid records.

Features include:

- CSV file upload.
- Employee data validation.
- Bulk attrition predictions.
- Predicted turnover probabilities.
- Downloadable prediction results.

The uploaded file must contain the same required input features used during model training, with compatible values and data formats. The target variable (Attrition) is not required.

### 7. Employee Risk Analysis

Provides an analysis of predicted employee attrition risk using the latest bulk prediction results.

Features include:

- Total number of employees analysed.
- Low, Medium, and High predicted-risk categories.
- Risk distribution visualizations.
- Department-wise risk analysis, when department information is available.
- Factors associated with higher predicted risk, when relevant columns are available.
- HR-oriented retention suggestions.
- High-risk employee details.
- Downloadable risk analysis results.

The risk categories are based on probability thresholds configured in the application. They are intended to support further review and are not guaranteed employee outcomes.

---

## 9. Project Structure

The project is organized into separate files and folders to keep the application, machine learning model, and analysis components manageable.

```text
Employee_Turnover_Prediction/
│
├── app.py
│
├── pages/
│   ├── 1_Overview.py
│   ├── 2_Workforce_Analytics.py
│   ├── 3_Turnover_Prediction.py
│   ├── 4_Model_Evaluation.py
│   ├── 5_Model_Insights.py
│   ├── 6_Bulk_Prediction.py
│   └── 7_Employee_Risk_Analysis.py
│
├── models/
│   └── employee_turnover_model.pkl
│
├── notebooks/
│   └── employee_turnover_analysis.ipynb
│
├── dataset/
│   └── employee_dataset.csv
│
├── requirements.txt
├── README.md
└── .gitignore
```

*The structure above is a suggested example. Update it to match the actual folders and filenames in your repository.*

---

## 10. Installation and Setup

Follow these steps to run the application locally.

### Prerequisites

Make sure the following are installed:

- Python 3.9 or later (use the version compatible with your dependencies).
- Git.
- A code editor such as Visual Studio Code.

### Step 1: Clone the Repository

```bash
git clone https://github.com/ShravaniD07/Employee_Turnover_Prediction.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Employee_Turnover_Prediction
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Virtual Environment

For Windows:

```bash
venv\Scripts\activate
```

For macOS or Linux:

```bash
source venv/bin/activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your browser, usually at:

```text
http://localhost:8501
```

---

## 11. How to Use the Application

1. Open the Streamlit application.
2. Visit the Overview page to explore the employee dataset.
3. Use Workforce Analytics to understand workforce patterns.
4. Open Turnover Prediction and enter employee details to generate an individual prediction.
5. Visit Model Evaluation to understand the performance of the trained models.
6. Explore Model Insights to understand important model features.
7. Open Bulk Prediction and upload a CSV file containing employee records.
8. Generate predictions for the uploaded employees.
9. Visit Employee Risk Analysis to explore predicted risk categories and department-level patterns.
10. Download the prediction or risk analysis results when required.

---

## 12. Limitations

Although the application provides useful predictive insights, it has some limitations:

- Predictions depend on the quality and characteristics of the training dataset.
- Model performance may differ when applied to employee data from other organizations.
- The model identifies statistical patterns and cannot establish the actual reasons why an employee may leave.
- Risk categories depend on the probability thresholds configured in the application.
- Predictions should not be treated as guaranteed outcomes.
- The application is a prototype and is not connected to a live organizational HR database.
- Employee data should be handled carefully to protect privacy and confidentiality.

The application should be used as a decision-support tool rather than as a replacement for human judgment.

---

## 13. Future Scope

Possible future improvements include:

- Integrating the application with a database for managing employee records.
- Adding user authentication and role-based access.
- Improving prediction performance through additional model experimentation.
- Adding explainable AI techniques such as SHAP for individual prediction explanations.
- Developing more advanced employee retention analytics.
- Supporting automated model monitoring and retraining.
- Deploying the application on a cloud platform.
- Adding secure data management and privacy controls.

---

## 14. Conclusion

Employee Turnover Prediction demonstrates how machine learning can be applied to HR analytics to understand employee attrition patterns and generate potential turnover predictions.

By combining data analysis, classification algorithms, model evaluation, and interactive visualizations, the project provides a platform for exploring workforce trends and identifying employee groups that may require further attention.

The Streamlit application brings together historical workforce analysis and predictive capabilities through individual and bulk predictions.

Overall, this project demonstrates the practical application of Python, machine learning, data analysis, and interactive dashboard development in an HR analytics use case.

---

## 15. Author

**Shravani Deshmukh**

B.Tech – Information Technology

MKSSS's Cummins College of Engineering for Women, Pune

GitHub: [ShravaniD07](https://github.com/ShravaniD07)

**Project Repository:** [Employee Turnover Prediction](https://github.com/ShravaniD07/Employee_Turnover_Prediction)
