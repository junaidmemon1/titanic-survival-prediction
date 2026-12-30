"""Interactive Streamlit dashboard for Titanic survival prediction."""
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from model import load_data, train_model

st.set_page_config(page_title="Titanic Survival Prediction", page_icon="🚢", layout="wide")


@st.cache_data
def get_data():
    return load_data()


@st.cache_resource
def get_model():
    return train_model(get_data())


df = get_data()
model, metrics, cm, importance = get_model()

st.title("🚢 Titanic Survival Prediction")
overview, eda, performance, predict = st.tabs(["Dataset", "EDA", "Model Performance", "Predict"])

with overview:
    a, b, c = st.columns(3)
    a.metric("Passengers", len(df))
    b.metric("Original columns", 12)
    c.metric("Survival rate", f"{df['Survived'].mean():.1%}")
    st.dataframe(df.head(10))
    st.subheader("Statistical summary")
    st.dataframe(df.describe())
    st.subheader("Missing values")
    st.dataframe(df.isnull().sum().rename("Missing"))


def show(plot, title):
    fig, ax = plt.subplots(figsize=(6, 4))
    plot(ax)
    ax.set_title(title)
    st.pyplot(fig)
    plt.close(fig)


with eda:
    left, right = st.columns(2)
    with left:
        show(lambda ax: sns.histplot(df["Age"].dropna(), bins=30, kde=True, ax=ax), "Age Distribution")
        show(lambda ax: sns.barplot(data=df, x="Sex", y="Survived", errorbar=None, ax=ax), "Survival by Gender")
        show(lambda ax: sns.barplot(data=df, x="FamilySize", y="Survived", errorbar=None, ax=ax), "Survival by Family Size")
    with right:
        show(lambda ax: sns.histplot(df["Fare"], bins=40, kde=True, ax=ax), "Fare Distribution")
        show(lambda ax: sns.barplot(data=df, x="Pclass", y="Survived", errorbar=None, ax=ax), "Survival by Class")
        show(lambda ax: sns.heatmap(df.select_dtypes("number").drop(columns="PassengerId").corr(),
                                    annot=True, fmt=".2f", cmap="coolwarm", annot_kws={"size": 6}, ax=ax), "Correlation")

with performance:
    for column, (name, value) in zip(st.columns(4), metrics.items()):
        column.metric(name, f"{value:.1%}")
    left, right = st.columns(2)
    with left:
        show(lambda ax: sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                                    xticklabels=["Died", "Survived"], yticklabels=["Died", "Survived"])
             .set(xlabel="Predicted", ylabel="Actual"), "Confusion Matrix")
    with right:
        show(lambda ax: sns.barplot(data=importance, x="Importance", y="Feature", ax=ax), "Feature Importance")

with predict:
    with st.form("passenger"):
        pclass = st.selectbox("Passenger class", [1, 2, 3], index=2)
        sex = st.radio("Gender", ["male", "female"], horizontal=True)
        age = st.slider("Age", 1, 80, 30)
        sibsp = st.number_input("Siblings / spouses aboard", 0, 8, 0)
        parch = st.number_input("Parents / children aboard", 0, 6, 0)
        fare = st.number_input("Fare", 0.0, 520.0, 15.0)
        embarked = st.selectbox("Port of embarkation", ["S", "C", "Q"])
        cabin = st.checkbox("Cabin number recorded")
        submitted = st.form_submit_button("Predict")
    if submitted:
        row = pd.DataFrame([{"Age": age, "Fare": fare, "SibSp": sibsp, "Parch": parch,
                             "FamilySize": sibsp + parch + 1, "Pclass": pclass,
                             "HasCabin": int(cabin), "Sex": sex, "Embarked": embarked}])
        probability = model.predict_proba(row)[0, 1]
        show_result = st.success if probability >= 0.5 else st.error
        show_result(f"{'Survived' if probability >= 0.5 else 'Did not survive'} "
                    f"(estimated survival probability {probability:.1%})")
