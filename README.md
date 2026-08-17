# Clinical Patient Diagnostic Risk Assessor

A polished, modern **machine learning healthcare dashboard** built with Streamlit. The application analyzes patient health characteristics using trained classification models and returns an **educational risk assessment**.

> **This is an educational machine learning prototype -- NOT a medical diagnostic system.** It does not provide medical diagnosis and must not replace doctors, laboratory tests, or professional medical judgment.

---

## Project Overview

The Clinical Patient Diagnostic Risk Assessor trains five classical machine learning classifiers on a public diabetes prediction dataset, selects the best model using a **recall-weighted scoring scheme** suited to healthcare, and exposes the results through a professional web dashboard with patient assessment, model performance, dataset insights and analytics pages.

## Problem Statement

Diabetes is a widespread chronic condition whose early detection dramatically improves outcomes. Manually reviewing patient records to flag at-risk individuals is slow and inconsistent. A machine learning model trained on demographic, lifestyle and clinical measurements can assist in screening records and highlighting individuals who may warrant further clinical evaluation.

## Features

- **Dashboard** with dataset metrics, model summary and project workflow
- **Patient Assessment** form with real-time ML prediction and class probabilities
- **Model Performance** comparison table, bar chart, confusion matrix and ROC curve
- **Dataset Insights** with distribution charts and data quality summary
- **Analytics** with correlation heatmap, feature importance and risk analysis
- **About** page with complete project documentation
- **Auto-training** -- the model trains automatically on first run if not pre-trained

## Machine Learning Approach

| Step | Detail |
|---|---|
| Data cleaning | Remove duplicates, normalise dtypes |
| Preprocessing | `ColumnTransformer`: median imputation + StandardScaler (numerical), one-hot encoding (categorical), passthrough (binary) |
| Splitting | Stratified 80/20 train-test (`random_state=42`) |
| Training | Logistic Regression, Decision Tree, Random Forest, KNN, SVM (all with reproducible seeds) |
| Evaluation | Accuracy, macro Precision/Recall/F1, ROC-AUC, confusion matrix, ROC curves |
| Selection | Recall-weighted score: Recall 35%, Precision 25%, F1 20%, ROC-AUC 10%, Accuracy 10% |
| Best model | **Random Forest** -- Selection Score 0.8888, Accuracy 95.91% |

## Technologies Used

- **Python 3** -- core language
- **Pandas / NumPy** -- data handling and numerical computation
- **Scikit-learn** -- ML pipelines, preprocessing, classifiers and metrics
- **Matplotlib / Seaborn** -- visualisation
- **Streamlit** -- interactive web dashboard
- **Joblib** -- model serialisation

## Project Structure

```
CLINICAL-PATIENT-DIAGNOSTIC-RISK-ASSESSOR/
│
├── data/
│   └── diabetes_dataset.csv            # Dataset (100k rows, 9 columns)
│
├── models/
│   └── best_model.pkl                  # Fitted pipeline + metadata (auto-generated)
│
├── reports/
│   ├── figures/                        # EDA and model figures (PNG)
│   ├── model_results.csv               # Per-model metrics
│   ├── feature_importance.csv          # Random Forest importances
│   └── training_summary.json           # Selection summary
│
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py           # Loading, cleaning, preprocessor
│   ├── eda.py                          # Figure generation and plot style
│   ├── evaluate_model.py               # Metrics and recall-first selection
│   ├── train_model.py                  # End-to-end training script
│   └── predict.py                      # Model loading and prediction
│
├── .streamlit/
│   └── config.toml                     # Streamlit theme and server config
│
├── app.py                              # Streamlit application (entry point)
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/thanmayebhogi/CLINICAL-PATIENT-DIAGNOSTIC-RISK-ASSESSOR.git
cd CLINICAL-PATIENT-DIAGNOSTIC-RISK-ASSESSOR

# 2. Create a virtual environment (recommended)
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

## How to Run Locally

```bash
# Option A: Train the model first, then run
python src/train_model.py
streamlit run app.py

# Option B: Just run the app (model trains automatically on first run)
streamlit run app.py
```

The app opens at `http://localhost:8501`.

**Note:** If the model has not been trained yet, the application will automatically train all five classifiers on first load. This takes approximately 2-4 minutes depending on your hardware. A spinner will be displayed during training. Subsequent visits in the same session will use the cached model.

## How to Use the Application

1. **Dashboard** -- View the dataset summary, best model metrics and project workflow
2. **Patient Assessment** -- Fill in the patient form:
   - Patient Information: Age, Gender
   - Health Information: BMI, Smoking History, Hypertension, Heart Disease
   - Clinical Measurements: HbA1c Level (%), Blood Glucose Level (mg/dL)
   - Click **Assess Patient** to get the model prediction with confidence and class probabilities
3. **Model Performance** -- Compare all five trained models with metrics, confusion matrix and ROC curve
4. **Dataset Insights** -- Explore data distributions and quality statistics
5. **Analytics** -- View correlations, feature importance and risk relationships
6. **About** -- Read the full project documentation

## Deployment to Streamlit Community Cloud

### Step 1: Push to GitHub

```bash
git add .
git commit -m "Prepare project for Streamlit deployment"
git push origin main
```

### Step 2: Deploy on Streamlit Cloud

1. Go to [share.streamlit.io](https://share.streamlit.io)
2. Sign in with your GitHub account
3. Click **New app**
4. Fill in the deployment settings:
   - **Repository:** `thanmayebhogi/CLINICAL-PATIENT-DIAGNOSTIC-RISK-ASSESSOR`
   - **Branch:** `main`
   - **Main file path:** `app.py`
5. Click **Deploy**

The app will deploy and automatically train the model on first load. The dataset (`data/diabetes_dataset.csv`, ~3.8 MB) is included in the repository. The trained model (`models/best_model.pkl`) is generated automatically when the app first starts.

**Note:** The first visit may take a few extra minutes while the model trains. The model is cached for the lifetime of the Streamlit Cloud session.

## Important Notes

- **Not a medical device.** This is an educational prototype for academic purposes only.
- **Dataset:** Uses a public synthetic research dataset, not real patient records.
- **Model auto-training:** The trained model file (~123 MB) is excluded from the repository due to size constraints. It is automatically trained when the app first loads. The training uses the included dataset and produces identical results to manual training.
- **Class imbalance:** The dataset has ~8.5% positive (diabetes) cases. The selection score weights Recall at 35% to prioritise catching diabetic patients.
- **SVM caveat:** The SVM model is trained on a capped 30,000-row subset for computational feasibility. This is documented transparently in the UI.
