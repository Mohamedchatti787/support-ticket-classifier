"""
Evaluation helpers, including the near-duplicate-aware train/test
split that fixes a real evaluation leakage issue - see
naive_random_split() docstring below.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, confusion_matrix,
)


def naive_random_split(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    """
    THE BUGGY VERSION - kept deliberately, not deleted, as evidence.
    A plain random split ignores that some tickets are near-duplicates
    of each other (a customer resubmitting, or a templated
    auto-generated ticket - see data/generate_tickets.py). A random
    split can put the ORIGINAL ticket in train and its near-duplicate
    in test (or vice versa) - the model doesn't need to generalize at
    all to "correctly classify" that test example, it just needs to
    have nearly memorized the near-identical training example. This
    inflates the apparent accuracy without the model actually learning
    anything more general.
    """
    train, test = train_test_split(
        df, test_size=test_size, random_state=seed, stratify=df["category"]
    )
    return train, test


def dedup_aware_split(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    """
    THE FIX. Groups each ticket with its near-duplicate family (an
    original ticket and everything that's a near-duplicate of it, via
    the is_near_duplicate_of column) and splits at the FAMILY level,
    not the individual-ticket level - so an entire family goes
    entirely into train or entirely into test, never split across
    both. This guarantees the model is never evaluated on text that's
    near-identical to something it trained on.
    """
    df = df.copy()
    # resolve each ticket to its "family root" - either itself (if it's
    # an original) or the ticket it's a near-duplicate of
    df["family_id"] = df.apply(
        lambda r: r["is_near_duplicate_of"] if r["is_near_duplicate_of"] else r["ticket_id"],
        axis=1,
    )

    families = df["family_id"].unique()
    rng = np.random.default_rng(seed)
    families = np.array(families, dtype=object)
    rng.shuffle(families)
    n_test_families = int(len(families) * test_size)
    test_family_ids = set(families[:n_test_families])

    test = df[df["family_id"].isin(test_family_ids)]
    train = df[~df["family_id"].isin(test_family_ids)]
    return train.drop(columns=["family_id"]), test.drop(columns=["family_id"])


def count_cross_split_duplicate_families(train: pd.DataFrame, test: pd.DataFrame) -> int:
    """
    Diagnostic: how many near-duplicate families got split across both
    train and test? Should be 0 after dedup_aware_split, and non-zero
    (the bug) after naive_random_split.
    """
    def family_ids(df):
        return set(
            df.apply(
                lambda r: r["is_near_duplicate_of"] if r["is_near_duplicate_of"] else r["ticket_id"],
                axis=1,
            )
        )
    return len(family_ids(train) & family_ids(test))


def evaluate_model(model, vectorizer, X_test_text, y_test) -> dict:
    X_test = vectorizer.transform(X_test_text)
    preds = model.predict(X_test)
    return {
        "accuracy": accuracy_score(y_test, preds),
        "macro_f1": f1_score(y_test, preds, average="macro"),
        "weighted_f1": f1_score(y_test, preds, average="weighted"),
        "classification_report": classification_report(y_test, preds, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, preds, labels=sorted(y_test.unique())),
        "labels": sorted(y_test.unique()),
        "predictions": preds,
    }
