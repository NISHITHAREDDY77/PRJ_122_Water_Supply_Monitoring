# Comprehensive Inspection and Analysis of Water Supply Distribution Lines

## Project Overview

The **Comprehensive Inspection and Analysis of Water Supply Distribution Lines** project is an AI- and data-driven monitoring framework designed to support the inspection and analysis of water distribution networks.

The system analyzes water quality, hydraulic network behavior, possible leakage and blockage indicators, and pipe conditions using multiple datasets and machine learning techniques. The results are presented through an interactive Streamlit dashboard.

The framework is intended to support preliminary inspection and decision-making. Its analytical indicators do not independently confirm actual field leakage, blockage, or pipe failure.

## Project Objectives

- Analyze water quality and identify potability risks.
- Examine hydraulic conditions at water distribution network junctions.
- Identify unusual patterns that may indicate leakage or blockage disturbances.
- Assess the condition of water distribution pipes.
- Present analytical results through an interactive dashboard.
- Support data-driven inspection and maintenance planning.

## Technologies Used

- **Programming Language:** Python
- **Dashboard:** Streamlit
- **Machine Learning:** Scikit-learn
- **Data Analysis:** Pandas, NumPy
- **Data Visualization:** Matplotlib
- **Model:** Random Forest Classifier
- **Development Environment:** Visual Studio Code

## Project Modules

### 1. Water Quality Analysis
Analyzes water-quality parameters and estimates potability risk using a Random Forest classification model.

### 2. Hydraulic Network Analysis
Examines junction heads, demands, pump flows, pump speeds, and tank conditions to identify unusual hydraulic behavior.

### 3. Leakage and Blockage Disturbance Analysis
Analyzes reference disturbance parameters and identifies patterns that may be associated with leakage or blockage conditions. These are preliminary indicators, not confirmed fault detections.

### 4. Pipe Condition Assessment
Uses pipe-related information such as age, diameter, material, and condition data to support pipe-condition assessment.

## Datasets

The project uses the following datasets:

- **Water Quality Dataset:** Water quality parameters and potability labels.
- **C-Town Water Distribution Network Dataset:** Hydraulic readings, including junction heads, demands, pump flows, pump speeds, and tank information.
- **Pipe Condition Dataset:** Pipe characteristics and condition ratings.
- **Fault Disturbance Reference Data:** Leakage and blockage-related reference parameters.

## Machine Learning Approach

The project uses the Random Forest algorithm for classification-based analysis.

For water quality analysis:
- Total dataset records: 10,000
- Training records: 8,000
- Testing records: 2,000
- Model accuracy: 84.70%

The model performance is evaluated using accuracy, precision, recall, and F1-score.

## Project Structure

```text
PRJ_122_Water_Supply_Monitoring/
│
├── PRJ122_Water_Monitoring/
│   ├── app/
│   ├── data/
│   ├── models/
│   ├── outputs/
│   ├── hydraulic_junction_results.png
│   └── water_quality_results.png
│
├── IEEE Research Paper
└── Water Supply Distribution Report
└── Final Project Presentation (PPT)

```

## Installation and Execution

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Open the project folder

```bash
cd PRJ_122_Water_Supply_Monitoring
```

### 3. Install the required libraries

Install the Python packages used by the project, including Streamlit, Pandas, NumPy, Scikit-learn, and Matplotlib.

```bash
pip install streamlit pandas numpy scikit-learn matplotlib
```

### 4. Run the dashboard

```bash
streamlit run PRJ122_Water_Monitoring/app/dashboard.py
```

The dashboard should open in your web browser.

**Note:** The trained pipe-condition model file `pipe_condition_rf.joblib` is not included in this repository because it exceeds GitHub's individual file-size limit. The corresponding model must be generated through the project's model-training workflow before using that component.

## Project Documentation

The repository also contains:
- IEEE research paper
- Final project report
- Source code
- Datasets
- Analysis outputs and visualizations

## Limitations and Future Scope

- Integrate real-time sensor data for continuous monitoring.
- Improve leakage and blockage identification using live hydraulic readings.
- Explore leakage localization and pipe-failure prediction.
- Develop synchronized monitoring across all distribution network components.
- Validate analytical indicators using actual field inspection data.

## Conclusion

This project demonstrates how machine learning and data analysis can support the inspection and monitoring of water distribution systems. By combining water quality analysis, hydraulic network analysis, disturbance indicators, and pipe condition assessment in an interactive dashboard, the framework provides a unified approach to preliminary water distribution network assessment.

---

**Project:** Comprehensive Inspection and Analysis of Water Supply Distribution Lines  
**Domain:** Artificial Intelligence, Machine Learning, and Water Distribution Network Monitoring
