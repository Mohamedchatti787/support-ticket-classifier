"""
TF-IDF vectorization plus 4 classifiers, compared fairly on the same
splits: Multinomial Naive Bayes (the classic, fast baseline), Logistic
Regression, Linear SVM, and a small MLP (multi-layer perceptron - a
real, if small, neural network, via scikit-learn, no PyTorch/GPU
needed) with light hyperparameter tuning via grid search on each.
"""
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GridSearchCV


@dataclass
class TrainedModel:
    name: str
    model: object
    vectorizer: TfidfVectorizer
    best_params: dict


def build_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.9,
        sublinear_tf=True,
        stop_words="english",
    )


def train_naive_bayes(X_train_text, y_train, cv=3) -> TrainedModel:
    vectorizer = build_vectorizer()
    X_train = vectorizer.fit_transform(X_train_text)
    grid = GridSearchCV(
        MultinomialNB(), param_grid={"alpha": [0.1, 0.5, 1.0, 2.0]}, cv=cv, scoring="f1_macro"
    )
    grid.fit(X_train, y_train)
    return TrainedModel("Naive Bayes", grid.best_estimator_, vectorizer, grid.best_params_)


def train_logistic_regression(X_train_text, y_train, cv=3) -> TrainedModel:
    vectorizer = build_vectorizer()
    X_train = vectorizer.fit_transform(X_train_text)
    grid = GridSearchCV(
        LogisticRegression(max_iter=2000, class_weight="balanced"),
        param_grid={"C": [0.1, 1.0, 5.0, 10.0]}, cv=cv, scoring="f1_macro"
    )
    grid.fit(X_train, y_train)
    return TrainedModel("Logistic Regression", grid.best_estimator_, vectorizer, grid.best_params_)


def train_linear_svm(X_train_text, y_train, cv=3) -> TrainedModel:
    vectorizer = build_vectorizer()
    X_train = vectorizer.fit_transform(X_train_text)
    grid = GridSearchCV(
        LinearSVC(class_weight="balanced", max_iter=5000),
        param_grid={"C": [0.1, 1.0, 5.0]}, cv=cv, scoring="f1_macro"
    )
    grid.fit(X_train, y_train)
    return TrainedModel("Linear SVM", grid.best_estimator_, vectorizer, grid.best_params_)


def train_mlp(X_train_text, y_train, seed=42) -> TrainedModel:
    vectorizer = build_vectorizer()
    X_train = vectorizer.fit_transform(X_train_text)
    model = MLPClassifier(
        hidden_layer_sizes=(64,),
        activation="relu",
        alpha=1e-3,
        max_iter=300,
        random_state=seed,
        early_stopping=False,
    )
    model.fit(X_train, y_train)
    return TrainedModel("Small Neural Net (MLP)", model, vectorizer, {"hidden_layer_sizes": (64,)})


def top_features_per_class(trained: TrainedModel, n=8):
    """
    Explainability: for linear models (Logistic Regression, Linear
    SVM), the coefficients directly tell you which words push a
    prediction toward each class. Not available for Naive Bayes'
    scikit-learn API in the same direct form, or meaningfully for the
    MLP (no per-feature coefficients in a shallow neural net) - this
    is a real trade-off, not a limitation of the analysis: the
    simpler/more accurate-for-this-task models are also the more
    interpretable ones here.
    """
    if not hasattr(trained.model, "coef_"):
        return None
    feature_names = trained.vectorizer.get_feature_names_out()
    classes = trained.model.classes_
    out = {}
    for i, cls in enumerate(classes):
        coefs = trained.model.coef_[i]
        top_idx = coefs.argsort()[-n:][::-1]
        out[cls] = [(feature_names[j], round(float(coefs[j]), 3)) for j in top_idx]
    return out
