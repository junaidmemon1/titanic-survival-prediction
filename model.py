"""Preprocessing, feature selection, Random Forest training and evaluation."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["Age", "Fare", "SibSp", "Parch", "FamilySize", "Pclass", "HasCabin"]
CATEGORICAL = ["Sex", "Embarked"]


def load_data(path="data/titanic.csv"):
    df = pd.read_csv(path)
    df = df[~df.drop(columns="PassengerId").duplicated()].copy()
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["HasCabin"] = df["Cabin"].notna().astype(int)
    return df


def train_model(df):
    X, y = df[NUMERIC + CATEGORICAL], df["Survived"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    preprocessor = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), NUMERIC),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("encode", OneHotEncoder(drop="if_binary", handle_unknown="ignore"))]), CATEGORICAL),
    ])
    pipeline = Pipeline([
        ("preprocess", preprocessor),
        ("select", SelectFromModel(RandomForestClassifier(n_estimators=300, random_state=42),
                                   threshold="median")),
        ("model", RandomForestClassifier(n_estimators=300, max_depth=6,
                                         min_samples_leaf=3, random_state=42)),
    ])
    pipeline.fit(X_train, y_train)
    pred = pipeline.predict(X_test)
    metrics = {"Accuracy": accuracy_score(y_test, pred), "Precision": precision_score(y_test, pred),
               "Recall": recall_score(y_test, pred), "F1-score": f1_score(y_test, pred)}

    names = pipeline["preprocess"].get_feature_names_out()
    names = [n.split("__")[1] for n in names]
    selector = pipeline["select"]
    importance = pd.DataFrame({"Feature": names, "Importance": selector.estimator_.feature_importances_,
                               "Selected": selector.get_support()}).sort_values("Importance", ascending=False)
    test = pd.DataFrame({"actual": y_test, "probability": pipeline.predict_proba(X_test)[:, 1]})
    return pipeline, metrics, confusion_matrix(y_test, pred), importance, test


if __name__ == "__main__":
    _, metrics, cm, importance, _ = train_model(load_data())
    print({k: round(v, 4) for k, v in metrics.items()})
    print(cm)
    print(importance.to_string(index=False))
