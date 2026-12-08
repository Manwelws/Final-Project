import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from final_project.explainability import (
    explain_customer_instance,
    CustomerExplanation,
)


def test_explain_customer_instance_signed_parent_grouping():
    # Setup dataset with dummy encoded features
    feature_cols = [
        "Tenure Months",
        "Monthly Charges",
        "Contract_Month-to-month",
        "Contract_One year",
        "Contract_Two year",
        "Internet Service_DSL",
        "Internet Service_Fiber optic",
        "Internet Service_No",
    ]
    np.random.seed(42)
    X = np.random.randn(50, len(feature_cols))
    y = np.random.choice([0, 1], size=50)

    clf = RandomForestClassifier(n_estimators=10, random_state=42)
    clf.fit(X, y)

    customer_df = pd.DataFrame([X[0]], columns=feature_cols)

    explanation = explain_customer_instance(clf, customer_df)

    assert isinstance(explanation, CustomerExplanation)
    assert 0.0 <= explanation.churn_probability <= 1.0
    assert isinstance(explanation.base_value, float)
    assert isinstance(explanation.risk_drivers, list)
    assert isinstance(explanation.protective_factors, list)

    # Check that risk drivers are positive and protective factors are negative
    for parent, val in explanation.risk_drivers:
        assert val > 0, f"Risk driver {parent} should have positive SHAP impact"
    for parent, val in explanation.protective_factors:
        assert val < 0, f"Protective factor {parent} should have negative SHAP impact"

    # Verify all feature names appear in raw_shap_values
    assert set(explanation.raw_shap_values.keys()) == set(feature_cols)


def test_explain_customer_instance_series_input():
    feature_cols = ["f1", "f2"]
    X = np.array([[1.0, 2.0], [2.0, 1.0], [3.0, 0.5]])
    y = np.array([0, 1, 0])
    clf = RandomForestClassifier(n_estimators=5, random_state=42)
    clf.fit(X, y)

    series = pd.Series([1.5, 2.5], index=feature_cols)
    explanation = explain_customer_instance(clf, series)

    assert isinstance(explanation, CustomerExplanation)
    assert len(explanation.raw_shap_values) == 2
    assert explanation.attribution_method == "exact"


def test_explain_customer_instance_non_tree_fallback():
    from sklearn.neural_network import MLPClassifier

    feature_cols = ["f1", "f2", "f3"]
    X = np.random.randn(30, 3)
    y = np.random.choice([0, 1], size=30)
    mlp = MLPClassifier(hidden_layer_sizes=(4,), max_iter=20, random_state=42)
    mlp.fit(X, y)

    customer_df = pd.DataFrame([X[0]], columns=feature_cols)
    explanation = explain_customer_instance(mlp, customer_df)

    assert isinstance(explanation, CustomerExplanation)
    assert explanation.attribution_method == "approximate"
    assert len(explanation.raw_shap_values) == 3


def _small_churn_model() -> tuple[RandomForestClassifier, list[str], pd.DataFrame]:
    feature_cols = [
        "Tenure Months",
        "Monthly Charges",
        "Contract_Month-to-month",
        "Contract_One year",
        "Contract_Two year",
        "Internet Service_DSL",
        "Online Security_No",
    ]
    rng = np.random.default_rng(7)
    X = rng.normal(size=(60, len(feature_cols)))
    y = rng.integers(0, 2, size=60)
    clf = RandomForestClassifier(n_estimators=10, random_state=42)
    clf.fit(X, y)
    return clf, feature_cols, pd.DataFrame([X[0]], columns=feature_cols)


def test_explain_customer_instance_top_k_and_plain_language_drivers():
    clf, feature_cols, customer_df = _small_churn_model()

    explanation = explain_customer_instance(clf, customer_df, top_k=2)

    assert len(explanation.risk_drivers) <= 2
    assert len(explanation.protective_factors) <= 2
    # Raw per-feature values remain complete even when the summary is capped.
    assert set(explanation.raw_shap_values) == set(feature_cols)
    assert explanation.plain_language_drivers
    assert all("churn risk" in sentence for sentence in explanation.plain_language_drivers)


@pytest.mark.parametrize("top_k", [0, -1, 1.5, True])
def test_explain_customer_instance_rejects_invalid_top_k(top_k):
    clf, _, customer_df = _small_churn_model()

    with pytest.raises(ValueError, match="top_k"):
        explain_customer_instance(clf, customer_df, top_k=top_k)


def test_explain_customer_instance_validates_feature_alignment():
    clf, _, customer_df = _small_churn_model()

    with pytest.raises(ValueError, match="missing features"):
        explain_customer_instance(
            clf,
            customer_df,
            feature_names=["Tenure Months", "Unknown Feature"],
        )

    with pytest.raises(ValueError, match="does not match numpy input width"):
        explain_customer_instance(
            clf,
            customer_df.to_numpy(),
            feature_names=["Tenure Months"],
        )

    with pytest.raises(ValueError, match="model expects"):
        explain_customer_instance(
            clf,
            pd.DataFrame([customer_df.iloc[0].to_numpy().tolist() + [0.0]]),
        )

