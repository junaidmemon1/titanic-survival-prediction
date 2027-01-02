"""Interactive Streamlit dashboard for Titanic survival prediction."""
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import streamlit as st
from sklearn.metrics import roc_auc_score, roc_curve

from model import load_data, train_model

BLUE, ORANGE, BG = "#38BDF8", "#FB923C", "#0B1220"
OUTCOMES = {"Did not survive": ORANGE, "Survived": BLUE}
PORTS = {"S": "Southampton", "C": "Cherbourg", "Q": "Queenstown"}

st.set_page_config(page_title="Titanic Survival Intelligence", page_icon="🚢", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 4rem; max-width: 1250px;}
.hero {padding: 1.6rem 2rem; border-radius: 16px; margin-bottom: 1.2rem;
       background: linear-gradient(120deg, #0C4A6E, #1E1B4B); border: 1px solid #1E3A5F;}
.hero h1 {margin: 0; padding: 0; font-size: 2rem; color: #FFFFFF;}
.hero p {margin: .4rem 0 0; color: #BAE6FD;}
[data-testid="stMetric"] {background: #131D31; border: 1px solid #22304D; border-radius: 14px; padding: 1rem 1.2rem;}
</style>
<div class="hero"><h1>🚢 Titanic Survival Intelligence</h1>
<p>Exploratory analytics and Random Forest survival prediction</p></div>
""", unsafe_allow_html=True)


@st.cache_data
def get_data():
    return load_data()


@st.cache_resource
def get_model():
    return train_model(get_data())


def style(fig, title, height=360):
    fig.update_layout(title=title, height=height, template="plotly_dark", paper_bgcolor=BG,
                      plot_bgcolor=BG, margin=dict(l=10, r=10, t=55, b=10), legend_title_text="")
    return fig


def chart(fig, title, height=360):
    st.plotly_chart(style(fig, title, height), theme=None)


def rate_chart(data, column, title):
    summary = data.groupby(column)["Survived"].agg(["mean", "count"]).reset_index()
    summary[column] = summary[column].astype(str)
    fig = px.bar(summary, x=column, y="mean", text_auto=".0%", hover_data={"count": True},
                 color_discrete_sequence=[BLUE], labels={"mean": "Survival rate", "count": "Passengers"})
    fig.update_yaxes(tickformat=".0%")
    chart(fig, title)


df = get_data()
model, metrics, cm, importance, test = get_model()

with st.sidebar:
    st.header("Filters")
    st.caption("Apply to the Overview and EDA tabs. The model is not affected.")
    genders = st.multiselect("Gender", ["female", "male"], default=["female", "male"])
    classes = st.multiselect("Passenger class", [1, 2, 3], default=[1, 2, 3])
    ages = st.slider("Age range", 0, 80, (0, 80))
    unknown_age = st.checkbox("Include unknown ages", value=True)

in_age = df["Age"].between(*ages) | (df["Age"].isna() & unknown_age)
view = df[df["Sex"].isin(genders) & df["Pclass"].isin(classes) & in_age].copy()
view["Outcome"] = view["Survived"].map({0: "Did not survive", 1: "Survived"})

overview, eda, performance, predict = st.tabs(["📊 Overview", "🔎 EDA", "🎯 Model Performance", "🧭 Predict"])

with overview:
    if view.empty:
        st.warning("No passengers match these filters.")
    else:
        cols = st.columns(4)
        cols[0].metric("Passengers", f"{len(view):,}")
        cols[1].metric("Survival rate", f"{view['Survived'].mean():.1%}")
        cols[2].metric("Median age", f"{view['Age'].median():.0f}" if view["Age"].notna().any() else "n/a")
        cols[3].metric("Median fare", f"{view['Fare'].median():.2f}")
        left, right = st.columns([1, 2])
        with left:
            chart(px.pie(view, names="Outcome", color="Outcome", color_discrete_map=OUTCOMES, hole=.65), "Outcome split")
        with right:
            chart(px.sunburst(view, path=["Sex", "Pclass", "Outcome"], color="Survived",
                              color_continuous_scale=[ORANGE, BLUE], range_color=[0, 1]), "Gender → class → outcome")
        st.subheader("Data explorer")
        st.dataframe(view.drop(columns="Outcome"), hide_index=True, height=300)
        st.download_button("Download filtered data", view.to_csv(index=False), "titanic_filtered.csv", "text/csv")
    with st.expander("Dataset statistics, data types and missing values"):
        st.write(f"Full dataset: {len(df)} rows, 12 original columns")
        st.dataframe(df.describe().T)
        st.dataframe(pd.DataFrame({"Type": df.dtypes.astype(str), "Missing": df.isna().sum()}))

with eda:
    if view.empty:
        st.warning("No passengers match these filters.")
    else:
        left, right = st.columns(2)
        with left:
            chart(px.histogram(view, x="Age", color="Outcome", nbins=30, color_discrete_map=OUTCOMES), "Age distribution")
            rate_chart(view, "Sex", "Survival rate by gender")
            rate_chart(view, "FamilySize", "Survival rate by family size")
        with right:
            chart(px.histogram(view, x="Fare", color="Outcome", nbins=40, color_discrete_map=OUTCOMES), "Fare distribution")
            rate_chart(view, "Pclass", "Survival rate by class")
            rate_chart(view.assign(Port=view["Embarked"].map(PORTS)).dropna(subset=["Port"]), "Port", "Survival rate by port")
        st.subheader("Correlation heatmap")
        plt.style.use("dark_background")
        fig, ax = plt.subplots(figsize=(9, 4.5), facecolor=BG)
        corr = view.select_dtypes("number").drop(columns="PassengerId").corr()
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, annot_kws={"size": 8}, ax=ax)
        st.pyplot(fig)
        plt.close(fig)

with performance:
    for column, (name, value) in zip(st.columns(4), metrics.items()):
        column.metric(name, f"{value:.1%}")
    left, right = st.columns(2)
    labels = ["Did not survive", "Survived"]
    with left:
        fig = px.imshow(cm, x=labels, y=labels, text_auto=True, color_continuous_scale="Blues",
                        labels=dict(x="Predicted", y="Actual"))
        fig.update_coloraxes(showscale=False)
        chart(fig, "Confusion matrix")
    with right:
        fpr, tpr, _ = roc_curve(test["actual"], test["probability"])
        fig = go.Figure([go.Scatter(x=fpr, y=tpr, name="Random Forest", line=dict(color=BLUE, width=3)),
                         go.Scatter(x=[0, 1], y=[0, 1], name="Random guess", line=dict(dash="dash", color="gray"))])
        fig.update_layout(xaxis_title="False positive rate", yaxis_title="True positive rate")
        chart(fig, f"ROC curve (AUC {roc_auc_score(test['actual'], test['probability']):.3f})")
    ranked = importance.assign(Status=importance["Selected"].map({True: "Selected", False: "Dropped"}))
    fig = px.bar(ranked, x="Importance", y="Feature", color="Status", orientation="h",
                 color_discrete_map={"Selected": BLUE, "Dropped": "#475569"})
    fig.update_yaxes(categoryorder="total ascending")
    chart(fig, "Feature importance and selection", 420)
    st.info(f"Evaluated on {len(test)} unseen passengers. Always predicting 'did not survive' "
            f"would score {1 - test['actual'].mean():.1%} accuracy.")

with predict:
    form_column, result_column = st.columns([1, 1], gap="large")
    with form_column, st.form("passenger"):
        st.subheader("Passenger profile")
        a, b = st.columns(2)
        pclass = a.selectbox("Passenger class", [1, 2, 3], index=2)
        sex = b.selectbox("Gender", ["male", "female"])
        age = st.slider("Age", 1, 80, 30)
        sibsp = a.number_input("Siblings / spouses aboard", 0, 8, 0)
        parch = b.number_input("Parents / children aboard", 0, 6, 0)
        fare = a.number_input("Fare", 0.0, 520.0, 15.0)
        embarked = b.selectbox("Port of embarkation", list(PORTS), format_func=PORTS.get)
        cabin = st.checkbox("Cabin number recorded")
        submitted = st.form_submit_button("Predict survival", type="primary")
    with result_column:
        if not submitted:
            st.info("Fill in the passenger profile and press **Predict survival**.")
        else:
            row = pd.DataFrame([{"Age": age, "Fare": fare, "SibSp": sibsp, "Parch": parch,
                                 "FamilySize": sibsp + parch + 1, "Pclass": pclass,
                                 "HasCabin": int(cabin), "Sex": sex, "Embarked": embarked}])
            probability = model.predict_proba(row)[0, 1]
            gauge = go.Figure(go.Indicator(
                mode="gauge+number", value=probability * 100, number={"suffix": "%", "valueformat": ".1f"},
                gauge={"axis": {"range": [0, 100]}, "bar": {"color": BLUE if probability >= .5 else ORANGE},
                       "threshold": {"value": 50, "line": {"color": "white", "width": 3}}}))
            style(gauge, "Estimated survival probability", 300)
            gauge.update_layout(margin=dict(l=40, r=40))
            st.plotly_chart(gauge, theme=None)
            show = st.success if probability >= .5 else st.error
            show(f"Prediction: **{'Survived' if probability >= .5 else 'Did not survive'}**")
            similar = df[(df["Sex"] == sex) & (df["Pclass"] == pclass)]
            st.metric(f"Historical survival rate: {sex}, class {pclass}", f"{similar['Survived'].mean():.1%}",
                      help=f"Based on {len(similar)} passengers in the dataset")

st.caption("Data: Titanic dataset (891 passengers) · Built with Python, Scikit-learn and Streamlit")
