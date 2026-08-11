import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
import streamlit as st

from evaluate import dedup_aware_split, evaluate_model
from text_classifier import (
    train_naive_bayes, train_logistic_regression, train_linear_svm, train_mlp,
    top_features_per_class,
)

st.set_page_config(page_title="Support Ticket Classifier", layout="wide")

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "tickets.csv"


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH).fillna({"is_near_duplicate_of": ""})


@st.cache_resource
def fit_models(n_rows: int):
    df = load_data()
    train, test = dedup_aware_split(df)
    models = {
        "Naive Bayes": train_naive_bayes(train["text"], train["category"]),
        "Logistic Regression": train_logistic_regression(train["text"], train["category"]),
        "Linear SVM": train_linear_svm(train["text"], train["category"]),
        "MLP (small neural net)": train_mlp(train["text"], train["category"]),
    }
    results = {
        name: evaluate_model(m.model, m.vectorizer, test["text"], test["category"])
        for name, m in models.items()
    }
    return models, results, train, test


try:
    df = load_data()
except FileNotFoundError:
    st.warning("Run `python data/generate_tickets.py` first to generate the dataset.")
    st.stop()

with st.spinner("Training all 4 models (a few seconds)..."):
    models, results, train, test = fit_models(len(df))

st.title("Support Ticket Classifier")
st.caption(
    "5 categories, 4 models compared on the same synthetic ticket data — "
    "classical NLP (TF-IDF + scikit-learn), not a pretrained transformer. "
    "See the README for why."
)

tab1, tab2, tab3 = st.tabs(["✍️ Classify a ticket", "📊 Model comparison", "🔍 What drives each prediction"])

# ------------------------------------------------------------------ tab 1
with tab1:
    st.header("Try it yourself")
    default_text = "The app keeps crashing every time I try to upload a file."
    ticket_text = st.text_area("Paste or write a support ticket:", value=default_text, height=100)

    model_choice = st.selectbox("Model", options=list(models.keys()), index=2)  # default: Linear SVM

    if st.button("Classify", type="primary"):
        trained = models[model_choice]
        X = trained.vectorizer.transform([ticket_text])
        prediction = trained.model.predict(X)[0]

        st.success(f"Predicted category: **{prediction}**")

        if hasattr(trained.model, "predict_proba"):
            probs = trained.model.predict_proba(X)[0]
            prob_df = pd.DataFrame({
                "category": trained.model.classes_, "probability": probs
            }).sort_values("probability", ascending=False)
            st.bar_chart(prob_df.set_index("category"))
        elif hasattr(trained.model, "decision_function"):
            scores = trained.model.decision_function(X)[0]
            score_df = pd.DataFrame({
                "category": trained.model.classes_, "decision_score": scores
            }).sort_values("decision_score", ascending=False)
            st.bar_chart(score_df.set_index("category"))
            st.caption("Linear SVM doesn't produce calibrated probabilities by default — shown as raw decision scores instead.")

# ------------------------------------------------------------------ tab 2
with tab2:
    st.header("How do the 4 models compare?")
    comparison_df = pd.DataFrame({
        name: {"Accuracy": res["accuracy"], "Macro F1": res["macro_f1"]}
        for name, res in results.items()
    }).T
    st.dataframe(comparison_df.round(4))
    st.bar_chart(comparison_df)

    st.info(
        "Linear SVM wins on accuracy and is cheap to train. The neural net "
        "(MLP) is the slowest to train by a wide margin, for no accuracy "
        "improvement over the simpler linear models — a real finding, not "
        "a tuning failure. See the README for the full explanation."
    )

    best_name = max(results, key=lambda k: results[k]["macro_f1"])
    st.subheader(f"Per-class report: {best_name}")
    st.code(results[best_name]["classification_report"])

# ------------------------------------------------------------------ tab 3
with tab3:
    st.header("Which words drive each category's predictions?")
    st.write(
        "For linear models (Logistic Regression, Linear SVM), the learned "
        "coefficients directly show which words push a prediction toward "
        "each category — a real interpretability advantage over the neural "
        "net, which doesn't expose this the same way."
    )
    interpretable_model = st.selectbox(
        "Model", options=["Logistic Regression", "Linear SVM"], key="interp_model"
    )
    top_features = top_features_per_class(models[interpretable_model], n=8)
    cols = st.columns(len(top_features))
    for col, (category, features) in zip(cols, top_features.items()):
        with col:
            st.markdown(f"**{category}**")
            for word, weight in features:
                st.write(f"{word} ({weight:+.2f})")
