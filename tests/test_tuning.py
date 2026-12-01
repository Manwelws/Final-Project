import pandas as pd
from sklearn.datasets import make_classification
import mlflow

from final_project.tuning import _normalize_tracking_uri, run_tuning_study, TuningResult


def test_run_tuning_study_fast_with_mlflow_logging(tmp_path):
    X_mat, y_vec = make_classification(
        n_samples=80,
        n_features=6,
        n_informative=3,
        weights=[0.75, 0.25],
        random_state=42,
    )
    feature_cols = [f"f_{i}" for i in range(6)]
    X = pd.DataFrame(X_mat, columns=feature_cols)
    y = pd.Series(y_vec, name="target")

    tracking_uri = (tmp_path / "mlruns").as_uri()
    exp_name = "test_optuna_mlflow_experiment"

    result = run_tuning_study(
        X_train=X,
        y_train=y,
        n_trials=3,
        cv_folds=2,
        experiment_name=exp_name,
        tracking_uri=tracking_uri,
        random_state=42,
    )

    assert isinstance(result, TuningResult)
    assert result.best_algorithm in ["random_forest", "lightgbm", "xgboost"]
    assert isinstance(result.best_params, dict)
    assert 0.5 <= result.best_roc_auc <= 1.0
    assert hasattr(result.best_model, "predict_proba")

    # Verify model is fitted and can predict on X
    preds = result.best_model.predict_proba(X)
    assert preds.shape == (80, 2)
    assert len(result.cv_fold_scores) == 2
    assert result.cv_auc_std >= 0.0

    # Verify MLflow recorded the runs
    client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)
    experiment = client.get_experiment_by_name(exp_name)
    assert experiment is not None
    runs = client.search_runs(experiment_ids=[experiment.experiment_id])
    assert len(runs) >= 3
    for run in runs:
        assert "algorithm" in run.data.params
        assert "cv_roc_auc" in run.data.metrics


def test_run_tuning_study_knn(tmp_path):
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import Pipeline

    X_mat, y_vec = make_classification(
        n_samples=80,
        n_features=6,
        n_informative=3,
        weights=[0.75, 0.25],
        random_state=42,
    )
    feature_cols = [f"f_{i}" for i in range(6)]
    X = pd.DataFrame(X_mat, columns=feature_cols)
    y = pd.Series(y_vec, name="target")

    tracking_uri = f"file://{tmp_path / 'mlruns'}"
    result = run_tuning_study(
        X_train=X,
        y_train=y,
        n_trials=2,
        cv_folds=2,
        experiment_name="test_optuna_knn_experiment",
        tracking_uri=tracking_uri,
        random_state=42,
        algorithms=["knn"],
    )

    assert isinstance(result, TuningResult)
    assert result.best_algorithm == "knn"
    assert result.best_params.get("balanced", False) is False
    assert "n_neighbors" in result.best_params
    assert "weights" in result.best_params
    assert "p" in result.best_params
    assert isinstance(result.best_model, Pipeline)
    assert isinstance(result.best_model.named_steps["classifier"], KNeighborsClassifier)
    preds = result.best_model.predict_proba(X)
    assert preds.shape == (80, 2)


def test_normalize_tracking_uri_windows_drive():
    raw_win = r"file://C:\Users\dev\Temp\mlruns"
    assert _normalize_tracking_uri(raw_win) == "file:///C:/Users/dev/Temp/mlruns"
    assert _normalize_tracking_uri("sqlite:///mlflow.db") == "sqlite:///mlflow.db"
    assert _normalize_tracking_uri("file:///tmp/mlruns") == "file:///tmp/mlruns"
