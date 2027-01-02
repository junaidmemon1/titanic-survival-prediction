# 🚢 Titanic Survival Prediction

An end-to-end machine learning project: exploratory data analysis, a Random Forest classifier and an interactive Streamlit dashboard built on the Titanic dataset.

![Python](https://img.shields.io/badge/Python-3-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Random%20Forest-orange)
![Streamlit](https://img.shields.io/badge/App-Streamlit-red)

**Live demo:** https://titanic-survival-ai-machinelearning.streamlit.app/

## Problem Statement
Predict whether a passenger survived, using demographic and ticket information (binary classification).

## Key Findings
- Females survived at 74.2%, males at 18.9%.
- Survival by class: 63.0% (1st), 47.3% (2nd), 24.2% (3rd).
- Families of 2 to 4 survived more often than solo travellers.

## Model Results
Stratified 80/20 split, 179 test records.

| Accuracy | Precision | Recall | F1-score |
|---|---|---|---|
| 77.1% | 75.9% | 59.4% | 66.7% |

The majority-class baseline is 61.5%. Recall is the main area for improvement.

## Pipeline
1. Median and mode imputation, fitted on training data only
2. One-hot encoding and standard scaling
3. Feature selection with `SelectFromModel` (6 of 11 encoded features)
4. Random Forest: 300 trees, max depth 6, min 3 samples per leaf

## Project Structure
```text
├── app.py            # Streamlit dashboard
├── model.py          # Preprocessing, training and evaluation
├── data/             # Titanic dataset
├── notebooks/        # Exploratory analysis
├── screenshots/      # Charts and app screenshots
└── requirements.txt
```

## Run Locally
```bash
git clone https://github.com/junaidmemon1/titanic-survival-prediction.git
cd titanic-survival-prediction
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # Windows PowerShell
pip install -r requirements.txt
streamlit run app.py
```

## Future Work
- Cross-validation and hyperparameter tuning
- Passenger title as an engineered feature

## Author
**Junaid Ahmed Memon** · Data Science, SZABIST University