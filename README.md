# 🚢 Titanic Survival Prediction

An end-to-end machine learning project that explores the factors behind passenger survival on the Titanic and builds a classifier to predict it.

![Python](https://img.shields.io/badge/Python-3-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![Status](https://img.shields.io/badge/Status-In%20Progress-yellow)

## Problem Statement
Given a passenger's demographic and ticket information, predict whether they survived. This is a binary classification problem.

## Dataset
891 passengers and 12 columns. The target is `Survived` (0 = No, 1 = Yes), with a survival rate of 38.38%.

| Feature | Description |
|---|---|
| Pclass | Ticket class (1, 2, 3) |
| Sex, Age | Passenger demographics |
| SibSp, Parch | Family members aboard |
| Fare | Ticket fare |
| Embarked | Port: C (Cherbourg), Q (Queenstown), S (Southampton) |
| Cabin, Ticket, Name | Text attributes |

## Roadmap
- [x] Project setup
- [x] Data exploration
- [ ] Data cleaning
- [ ] Exploratory data analysis
- [ ] Preprocessing and feature selection
- [ ] Random Forest model
- [ ] Model evaluation
- [ ] Streamlit app and deployment

## Tech Stack
Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Streamlit

## Project Structure
```text
├── data/            # Raw dataset
├── notebooks/       # Analysis notebook
├── requirements.txt
└── README.md
```

## Getting Started
```bash
git clone https://github.com/YOUR-USERNAME/titanic-survival-prediction.git
cd titanic-survival-prediction
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # Windows PowerShell
pip install -r requirements.txt ipykernel
```
Then open `notebooks/titanic_analysis.ipynb` in VS Code.

## Author
**Junaid Ahmed Memon** · Data Science, SZABIST University