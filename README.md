<div align="center">

# 🚦 Traffic Accident Severity & Emergency Triage DSS

### A two-stage machine-learning decision-support system for critical crash assessment and emergency response prioritisation

<br>

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Experiments-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org/)

<br>

**⚠️ Risk Assessment** &nbsp; • &nbsp; **🚑 Triage Prioritisation** &nbsp; • &nbsp; **🧠 Imbalanced Classification** &nbsp; • &nbsp; **🕒 Time-Aware Evaluation**

</div>

---

## 🛣️ Project Overview

Traffic accidents are highly imbalanced events: most recorded crashes do not result in fatal or incapacitating injuries, while the small number of critical cases matter most operationally.

This project develops an end-to-end machine-learning decision-support system that estimates the probability of a **critical crash outcome** and supports **emergency dispatch prioritisation** through an interactive Streamlit dashboard.

The system combines:

- Automated preprocessing for numerical and categorical crash data
- Chronological train-test separation to evaluate performance on newer incidents
- Class-weighted machine-learning models for rare-event detection
- Validation-driven threshold analysis using the F2-score
- ROC-AUC, PR-AUC, recall, precision and confusion-matrix evaluation
- Saved Scikit-learn pipelines for reproducible inference
- A two-workflow Streamlit application for risk assessment and triage

> [!IMPORTANT]
> Only **3.30%** of the records are labelled critical. Accuracy alone would therefore be misleading. The project focuses on **PR-AUC, critical-case recall, F2-score and false-negative reduction**.

---

## 📊 Project Snapshot

| Category | Details |
|---|---|
| **Dataset size** | 209,306 traffic accident records |
| **Raw variables** | 24 columns |
| **Date range used** | March 2013 to January 2025 |
| **Critical cases** | 6,915 records |
| **Critical rate** | 3.30% |
| **Critical definition** | Fatal or incapacitating injury |
| **Prediction engines** | Initial severity assessment and emergency triage |
| **Models benchmarked** | Logistic Regression, Random Forest, HistGradientBoosting and Gradient Boosting |
| **Deployment** | Interactive Streamlit dashboard |
| **Model packaging** | Scikit-learn pipelines saved with Joblib |

---

## 🖥️ Application Preview

<div align="center">
  <img src="assets/triage-dashboard.png" alt="Traffic Accident Emergency Triage Dashboard" width="100%">
  <p><em>Emergency triage interface with crash-condition inputs, probability scoring and threshold-based response guidance.</em></p>
</div>

---

## 🚨 Two-Stage Decision Workflow

<table>
<tr>
<td width="50%" valign="top">

### ⚠️ Initial Severity Risk Assessment

Estimates the probability that a reported crash is associated with a fatal or incapacitating injury using crash-scene, roadway, environmental and temporal factors.

**Inputs include:**

- Traffic control device
- Weather and lighting
- Road surface and defects
- Crash and trafficway type
- Alignment and intersection status
- Primary contributory cause
- Number of involved units
- Hour, day and month

**Active decision threshold:** `0.55`

</td>
<td width="50%" valign="top">

### 🚑 Emergency Triage Prioritisation

Supports dispatch prioritisation after a crash is reported. It uses the assessment features plus the recorded damage level and excludes direct injury-count and injury-severity variables.

**Outputs:**

- Probability of a critical outcome
- `PRIORITY RESPONSE` for high-risk cases
- `Standard response` for lower-risk cases
- Clear threshold-based decision feedback

**Active decision threshold:** `0.50`

</td>
</tr>
</table>

---

## 🧠 System Architecture

```mermaid
flowchart LR
    A[Traffic Accident Records] --> B[Cleaning and Date Ordering]
    B --> C[Critical Target Creation]
    C --> D[Chronological 80/20 Split]
    D --> E[Median and Mode Imputation]
    E --> F[One-Hot Encoding]
    F --> G[Model Benchmarking]
    G --> H[Threshold Evaluation]
    H --> I1[Severity Assessment Pipeline]
    H --> I2[Triage Pipeline + Damage]
    I1 --> J[Joblib Model]
    I2 --> K[Joblib Model]
    J --> L[Streamlit DSS]
    K --> L
    L --> M[Risk Probability and Response Guidance]
```

---

## 🧪 Target Definition

The original injury field contains multiple severity categories. A binary target was created as follows:

```python
critical = 1  # FATAL or INCAPACITATING INJURY
critical = 0  # All other recorded injury outcomes
```

| Target class | Records | Share |
|---|---:|---:|
| Non-critical | 202,391 | 96.70% |
| Critical | 6,915 | 3.30% |

This imbalance is handled through class-weighted learning and recall-oriented threshold evaluation rather than relying on raw accuracy.

---

## 🔬 Machine-Learning Workflow

1. **Data preparation**  
   Parse crash dates, remove invalid dates and arrange records chronologically.

2. **Feature selection**  
   Retain roadway, environmental, crash-context and temporal variables while excluding direct target fields from model inputs.

3. **Time-aware evaluation**  
   Use the earliest 80% of records for model development and the newest 20% as the test set.

4. **Validation split**  
   Create a stratified validation subset from the training period for model comparison and threshold selection.

5. **Preprocessing pipeline**  
   Apply median imputation to numerical variables, most-frequent imputation to categorical variables and one-hot encoding with unknown-category handling.

6. **Imbalanced classification**  
   Use balanced class weights and evaluate probability predictions with metrics suited to rare events.

7. **Threshold optimisation**  
   Compare candidate thresholds using the F2-score, which places greater weight on critical-case recall.

8. **Deployment**  
   Save complete preprocessing-and-model pipelines with Joblib and serve predictions through Streamlit.

---

## 📈 Benchmark Results

The models were evaluated on a chronologically newer test set containing **41,862 records**.

| Model | Test PR-AUC | Test ROC-AUC | Critical Recall | Critical Precision | Selected Threshold |
|---|---:|---:|---:|---:|---:|
| **HistGradientBoosting** | **0.1391** | 0.8510 | 0.880 | 0.076 | 0.05 |
| **Gradient Boosting** | 0.1389 | **0.8532** | **0.881** | 0.077 | 0.05 |
| Logistic Regression | 0.1338 | 0.8513 | 0.659 | **0.100** | 0.65 |
| Random Forest, stricter leaves | 0.1267 | 0.8489 | 0.698 | 0.092 | 0.55 |
| Random Forest, balanced | 0.1219 | 0.8450 | 0.708 | 0.088 | 0.50 |

> [!NOTE]
> The recall-oriented models identify a large share of critical cases, but this comes with a high false-positive rate. That trade-off is visible in the low critical-class precision and should be considered when selecting an operational threshold.

---

## 🚑 Deployed Pipelines

| Pipeline | Core estimator | Additional input | Evaluation reference |
|---|---|---|---|
| Severity assessment | Random Forest, 300 trees | None | PR-AUC 0.1216 and critical recall 0.71 at threshold 0.50 |
| Emergency triage | Random Forest, 300 trees | Damage level | PR-AUC 0.1300 and critical recall 0.62 at threshold 0.50 |

Both models are stored as full Scikit-learn pipelines, keeping preprocessing and inference behaviour consistent between training and deployment.

---

## 🧩 Input Features

| Feature group | Variables |
|---|---|
| **Environment** | Weather condition, lighting condition, roadway surface condition and road defect |
| **Road context** | Traffic control device, trafficway type, alignment and intersection relationship |
| **Crash context** | First crash type, crash type and primary contributory cause |
| **Temporal** | Crash hour, day of week and month |
| **Numerical** | Number of involved units |
| **Triage only** | Damage level |

---

## 🧪 Example High-Risk Scenario

The following input produces a high-risk result in both deployed pipelines:

| Input | Example value |
|---|---|
| Traffic control device | TRAFFIC SIGNAL |
| Weather condition | CLEAR |
| Lighting condition | DARKNESS, LIGHTED ROAD |
| Road surface | DRY |
| First crash type | PEDESTRIAN |
| Crash type | INJURY AND / OR TOW DUE TO CRASH |
| Contributory cause | NOT APPLICABLE |
| Intersection related | Y |
| Trafficway type | NOT DIVIDED |
| Alignment | STRAIGHT AND LEVEL |
| Road defect | NO DEFECTS |
| Number of units | 2 |
| Crash hour | 3 |
| Day of week | 7 |
| Month | 7 |
| Triage damage level | OVER $1,500 |

```text
Initial severity probability: 0.918 → HIGH RISK
Emergency triage probability: 0.924 → PRIORITY RESPONSE
```

---

## 📁 Repository Structure

```text
traffic-accident-severity-dss/
│
├── app.py
├── benchmark_model.py
├── train.ipynb
├── traffic_severity_prediction.ipynb
│
├── traffic_accidents.csv
├── prevention_model.joblib
├── triage_model.joblib
├── model_meta.json
│
├── requirements.txt
├── README.md
│
├── assets/
│   └── triage-dashboard.png
│
└── ml_results/                     # Generated by benchmark_model.py
    ├── leaderboard.csv
    ├── report_<model>.txt
    ├── roc_<model>.png
    └── pr_<model>.png
```

> Rename downloaded or duplicated files to remove suffixes such as `(1)` before running the application.

---

## 📥 Dataset

This project uses a curated snapshot derived from the **City of Chicago Traffic Crashes – Crashes** open dataset.

🔗 **Official dataset:**  
https://data.cityofchicago.org/Transportation/Traffic-Crashes-Crashes/85ca-t3if/about_data

The application expects the prepared file to be named:

```text
traffic_accidents.csv
```

Because the public source is updated over time, a newly downloaded version may contain more rows, additional columns or a later date range than the snapshot used in this project.

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/vasanth-boyez/traffic-accident-severity-dss.git
cd traffic-accident-severity-dss
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

**Windows**

```bash
.venv\Scripts\activate
```

**macOS/Linux**

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

The runtime environment requires:

```text
streamlit
pandas
numpy
scikit-learn
joblib
matplotlib
jupyter
```

---

## ▶️ Run the Dashboard

Confirm that the following files are available in the project root:

```text
traffic_accidents.csv
prevention_model.joblib
triage_model.joblib
model_meta.json
```

Start the application:

```bash
streamlit run app.py
```

Streamlit will open the dashboard in your browser.

---

## 🏁 Run the Benchmark

To train and compare the benchmark models:

```bash
python benchmark_model.py
```

Generated reports, model files, ROC curves, precision-recall curves and the leaderboard are saved inside:

```text
ml_results/
```

---

## 📦 Large Model Files

The saved Joblib pipelines are large because they contain preprocessing components and 300-tree Random Forest models.

For a public GitHub repository, use one of these approaches:

- Track the `.joblib` artifacts with Git LFS
- Publish them through a release or external model-storage link
- Provide reproducible training instructions and regenerate them locally

Do not commit the raw dataset without confirming its source terms and repository-size impact.

---

## 🛡️ Responsible Use

> [!CAUTION]
> This project is a research and portfolio prototype. It is not an autonomous emergency-response system and must not be used as the sole basis for real-world dispatch, medical or public-safety decisions.

Predictions are influenced by historical reporting patterns, severe class imbalance, input quality, threshold choice and the limitations of the available variables. Human review and domain validation remain essential.

---

## 🔮 Future Improvements

- Calibrate predicted probabilities
- Compare cost-sensitive boosting methods
- Add SHAP-based local and global explanations
- Perform threshold analysis based on operational response costs
- Evaluate geographic and temporal distribution shifts
- Add model and data-drift monitoring
- Improve the interface with downloadable prediction reports
- Deploy the dashboard through Streamlit Community Cloud or a containerised service
- Conduct fairness and subgroup performance analysis

---

## 👨‍💻 Author

<div align="center">

### Vasanth Boyez Gollapalli

Artificial Intelligence & Machine Learning

[![GitHub](https://img.shields.io/badge/GitHub-vasanth--boyez-181717?style=for-the-badge&logo=github)](https://github.com/vasanth-boyez)

<br>

**Built to explore how machine learning can support faster, more informed traffic-incident assessment.**

</div>
