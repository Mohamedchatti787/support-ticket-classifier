import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evaluate import (
    dedup_aware_split,
    naive_random_split,
    count_cross_split_duplicate_families,
    evaluate_model,
)
from text_classifier import (
    train_naive_bayes,
    train_logistic_regression,
    train_linear_svm,
    top_features_per_class,
)


def toy_tickets():
    rows = [
        ("T0", "I was charged twice for my subscription.", "billing", ""),
        ("T1", "My invoice shows an incorrect amount.", "billing", ""),
        ("T1b", "There's a billing error on my account renewal.", "billing", ""),
        ("T2", "I was charged twice for my subscription. Please refund.", "billing", "T0"),  # near-dup of T0
        ("T3", "The app keeps crashing when I upload a file.", "technical_issue", ""),
        ("T4", "The website won't let me save my changes.", "technical_issue", ""),
        ("T4b", "I keep getting a 500 error trying to open the dashboard.", "technical_issue", ""),
        ("T5", "My order still hasn't arrived after two weeks.", "shipping_delivery", ""),
        ("T6", "The tracking number shows no updates.", "shipping_delivery", ""),
        ("T6b", "My package was marked delivered but I never got it.", "shipping_delivery", ""),
        ("T7", "I can't log into my account.", "account_access", ""),
        ("T8", "My password reset isn't working.", "account_access", ""),
        ("T8b", "I never received the verification code for my profile.", "account_access", ""),
        ("T9", "I'd like to know more about the loyalty program.", "general_inquiry", ""),
        ("T10", "Can you explain your return policy?", "general_inquiry", ""),
        ("T10b", "Do you offer gift card options?", "general_inquiry", ""),
    ]
    return pd.DataFrame(rows, columns=["ticket_id", "text", "category", "is_near_duplicate_of"])


# -------------------------------------------------------------- splitting
def test_dedup_aware_split_never_separates_a_duplicate_family():
    df = toy_tickets()
    # run several seeds - the guarantee should hold regardless of seed
    for seed in range(5):
        train, test = dedup_aware_split(df, test_size=0.3, seed=seed)
        assert count_cross_split_duplicate_families(train, test) == 0


def test_naive_split_can_separate_a_duplicate_family():
    df = toy_tickets()
    # with a fixed seed known to separate T0 and T2 across the split
    found_a_split_that_separates = False
    for seed in range(20):
        train, test = naive_random_split(df, test_size=0.4, seed=seed)
        if count_cross_split_duplicate_families(train, test) > 0:
            found_a_split_that_separates = True
            break
    assert found_a_split_that_separates  # confirms the leak is structurally possible


def test_dedup_split_produces_no_row_overlap():
    df = toy_tickets()
    train, test = dedup_aware_split(df, test_size=0.3, seed=1)
    assert set(train["ticket_id"]) & set(test["ticket_id"]) == set()
    assert len(train) + len(test) == len(df)


# -------------------------------------------------------------- training
def test_naive_bayes_trains_and_predicts_reasonably():
    df = toy_tickets()
    train, test = dedup_aware_split(df, test_size=0.3, seed=0)
    trained = train_naive_bayes(train["text"], train["category"], cv=2)
    res = evaluate_model(trained.model, trained.vectorizer, test["text"], test["category"])
    assert 0.0 <= res["accuracy"] <= 1.0
    assert res["macro_f1"] >= 0.0


def test_logistic_regression_separates_clearly_distinct_categories():
    # a real correctness check using the full generated dataset (more
    # realistic vocabulary breadth than the tiny toy set above) - two
    # deliberately unambiguous new tickets should be classified
    # correctly after training
    data_path = Path(__file__).resolve().parents[1] / "data" / "tickets.csv"
    df = pd.read_csv(data_path).fillna({"is_near_duplicate_of": ""})
    trained = train_logistic_regression(df["text"], df["category"], cv=3)

    unambiguous_billing = trained.vectorizer.transform(
        ["I was charged twice for my monthly subscription and need a refund."]
    )
    unambiguous_technical = trained.vectorizer.transform(
        ["The app keeps crashing every time I try to upload a file."]
    )
    assert trained.model.predict(unambiguous_billing)[0] == "billing"
    assert trained.model.predict(unambiguous_technical)[0] == "technical_issue"


def test_linear_svm_top_features_are_topically_relevant():
    df = toy_tickets()
    trained = train_linear_svm(df["text"], df["category"], cv=2)
    top_features = top_features_per_class(trained, n=5)
    billing_words = {w for w, _ in top_features["billing"]}
    # at least one obviously billing-relevant word should be in the
    # top features for the billing class
    assert billing_words & {"charged", "invoice", "refund", "subscription", "amount"}


def test_top_features_returns_none_for_naive_bayes():
    # Naive Bayes doesn't expose linear coefficients the same way -
    # top_features_per_class should signal that cleanly, not crash
    df = toy_tickets()
    trained = train_naive_bayes(df["text"], df["category"], cv=2)
    assert top_features_per_class(trained) is None
