"""Retraining simulation engine modeling streaming data, drift, and retraining."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import json
import logging
import shutil
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from final_project.drift import (
    compute_dataset_psi,
    compute_exponential_sample_weights,
)
from final_project.domain.policies import DriftPolicy, RetrainingPolicy
from final_project.data import load_features_and_target

logger = logging.getLogger(__name__)


@dataclass
class SimulationConfig:
    """Configuration parameters for weekly retraining simulation."""

    n_weeks: int = 8
    drift_start_week: int = 5
    label_delay_weeks: int = 2
    price_increase_mult: float = 1.25
    tenure_factor: float = 0.70
    concept_flip_prob: float = 0.30
    returning_frac: float = 0.20
    auc_drop_threshold: float = 0.05
    min_labels_for_retrain: int = 200
    baseline_frac: float = 0.30
    reference_frac: float = 0.15
    recent_window_weeks: int = 1
    sample_decay_rate: float = 0.85
    random_state: int = 42


@dataclass(frozen=True)
class SimulationRunResults:
    """Summary and artifacts resulting from a simulation execution."""

    drift_metrics: pd.DataFrame
    retrained_weeks: list[int]
    final_never_retrain_auc: float | None
    final_retrain_auc_recent: float | None
    artifacts_saved: bool
    final_never_retrain_auc_live: float | None = None
    psi_matrix: pd.DataFrame | None = None


class DualDriftMonitor:
    """Dual-trigger monitor tracking unsupervised PSI and supervised performance decay."""

    def __init__(
        self,
        auc_drop_threshold: float = 0.05,
        drift_policy: DriftPolicy | None = None,
        retraining_policy: RetrainingPolicy | None = None,
    ):
        self.auc_drop_threshold = auc_drop_threshold
        self.drift_policy = drift_policy or DriftPolicy()
        self.retraining_policy = retraining_policy or RetrainingPolicy(
            auc_drop_threshold=auc_drop_threshold
        )
        self.best_recent_auc: float | None = None

    def evaluate_unsupervised_drift(
        self,
        reference_features: pd.DataFrame,
        current_features: pd.DataFrame,
    ) -> dict[str, Any]:
        """Compute PSI across features and classify drift status."""
        psi_results = compute_dataset_psi(reference_features, current_features)
        psi_mean = float(psi_results["mean_psi"])
        psi_max = float(psi_results["max_psi"])
        psi_status = self.drift_policy.classify_psi(psi_max)
        return {
            "psi_mean": psi_mean,
            "psi_max": psi_max,
            "psi_status": psi_status,
            "feature_psi": psi_results["feature_psi"],
        }

    def check_decay(
        self,
        recent_auc: float,
        model_retrain_exists: bool,
        n_labeled: int | None = None,
    ) -> tuple[bool, str]:
        """Evaluate if model performance has degraded beyond tolerance."""
        return self.retraining_policy.should_retrain(
            recent_auc=recent_auc,
            best_recent_auc=self.best_recent_auc,
            model_exists=model_retrain_exists,
            n_labeled=n_labeled,
        )

    def update_best_auc(self, new_auc: float) -> None:
        """Update historical peak performance benchmark."""
        self.best_recent_auc = new_auc


class StreamingBatchEngine:
    """Generates weekly streaming batches and injects covariate and concept drift."""

    def __init__(self, config: SimulationConfig):
        self.config = config
        self.rng = np.random.RandomState(config.random_state)

    def prepare_population_and_reference(
        self,
        features: pd.DataFrame,
        target: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Combine features and target, assign synthetic customer IDs, and extract reference holdout."""
        data = pd.concat([features, target], axis=1).reset_index(drop=True)
        data["customer_id"] = data.index.astype(str)
        data = data.sample(frac=1, random_state=self.config.random_state).reset_index(drop=True)

        n_ref = int(len(data) * self.config.reference_frac)
        reference = data.iloc[:n_ref].copy()
        population = data.iloc[n_ref:].copy()
        return reference, population

    def _safe_split(
        self,
        df: pd.DataFrame,
        target_col: str,
        test_size: float,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Split df with stratification when feasible, falling back to unstratified shuffle-split."""
        labels = df[target_col]
        n_classes = labels.nunique()
        n_total = len(labels)
        n_test = int(round(n_total * test_size))
        n_train = n_total - n_test
        can_stratify = (
            n_classes >= 2
            and int(labels.value_counts().min()) >= 2
            and n_test >= n_classes
            and n_train >= n_classes
        )
        strat = labels if can_stratify else None
        try:
            return train_test_split(
                df,
                test_size=test_size,
                random_state=self.config.random_state,
                stratify=strat,
            )
        except ValueError:
            return train_test_split(
                df,
                test_size=test_size,
                random_state=self.config.random_state,
                stratify=None,
            )

    def prepare_disjoint_splits(
        self,
        features: pd.DataFrame,
        target: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Partition dataset into disjoint (baseline, reference, population) via stratified split.

        DECISION: Use a 3-way disjoint 30% baseline / 15% static reference / 55% streaming
        population split so Week-0 model fitting, PSI reference, and streaming batches share
        0% customer_id overlap. Falls back to unstratified shuffle-split when class counts
        are too small for stratification.
        ALTERNATIVES CONSIDERED:
        - Reusing the pre-trained production artifact directly (fitted on 80% of the same dataset).
        - Fitting Week-0 on the first N streaming weeks after labels arrive.
        WHY NOT PICKED:
        - Reusing an artifact fitted on overlapping rows inflates pre-drift AUC via in-sample
          memorization and triggers false retrains on unseen drifted batches.
        - Fitting on early streaming weeks delays monitoring and couples Week-0 quality to label lag.
        """
        data = pd.concat(
            [features.reset_index(drop=True), target.reset_index(drop=True)], axis=1
        )
        data["customer_id"] = data.index.astype(str)

        y_col = "Churn Value"
        remaining, baseline = self._safe_split(data, y_col, self.config.baseline_frac)
        ref_rel_frac = self.config.reference_frac / (1.0 - self.config.baseline_frac)
        population, reference = self._safe_split(remaining, y_col, ref_rel_frac)

        return (
            baseline.reset_index(drop=True).copy(),
            reference.reset_index(drop=True).copy(),
            population.reset_index(drop=True).copy(),
        )

    def build_weekly_batches(self, population: pd.DataFrame) -> list[pd.DataFrame]:
        """Partition population into weekly streams with hybrid returning customer overlap."""
        split_indices = np.array_split(np.arange(len(population)), self.config.n_weeks)
        new_batches = [population.iloc[idx].reset_index(drop=True) for idx in split_indices]

        weekly_batches: list[pd.DataFrame] = []
        for i in range(self.config.n_weeks):
            new_batch = new_batches[i].copy()

            if i == 0:
                weekly_batch = new_batch.copy()
            else:
                prev_batch = weekly_batches[i - 1]
                n_returning = int(len(new_batch) * self.config.returning_frac)

                if n_returning > 0 and len(prev_batch) > 0:
                    returning = prev_batch.sample(
                        n=n_returning, random_state=self.config.random_state + i
                    ).copy()
                    returning["Tenure Months"] = (returning["Tenure Months"] + 1).clip(upper=72)
                    returning["Monthly Charges"] = returning["Monthly Charges"] * 1.02
                    weekly_batch = pd.concat([new_batch, returning], ignore_index=True)
                else:
                    weekly_batch = new_batch.copy()

            weekly_batch["feature_available_week"] = i + 1
            weekly_batch["label_release_week"] = i + 1 + self.config.label_delay_weeks
            weekly_batches.append(weekly_batch)

        return weekly_batches

    def inject_drift(self, weekly_batches: list[pd.DataFrame]) -> list[pd.DataFrame]:
        """Inject covariate drift and concept drift from drift_start_week onwards."""
        for i in range(self.config.drift_start_week - 1, self.config.n_weeks):
            batch = weekly_batches[i]

            # Covariate drift
            batch["Monthly Charges"] = batch["Monthly Charges"] * self.config.price_increase_mult
            batch["Tenure Months"] = (batch["Tenure Months"] * self.config.tenure_factor).round().clip(lower=0)

            # Concept drift (flip 30% of high-charge retained to churned)
            median_charge = batch["Monthly Charges"].median()
            high_charge = batch["Monthly Charges"] > median_charge
            was_retained = batch["Churn Value"] == 0
            flip_mask = high_charge & was_retained & (self.rng.rand(len(batch)) < self.config.concept_flip_prob)
            batch.loc[flip_mask, "Churn Value"] = 1
            logger.info("Week %d: %d labels flipped due to concept drift", i + 1, int(flip_mask.sum()))

        return weekly_batches


def _safe_roc_auc_score(y_true: np.ndarray, y_pred_proba: np.ndarray) -> float | None:
    """Compute ROC-AUC safely, returning None if y_true contains fewer than 2 classes."""
    if len(np.unique(y_true)) < 2:
        return None
    try:
        return float(roc_auc_score(y_true, y_pred_proba))
    except (ValueError, TypeError):
        return None


def _safe_fit_with_sample_weights(
    model: Any,
    X: pd.DataFrame | np.ndarray,
    y: np.ndarray,
    sample_weights: np.ndarray | None = None,
) -> None:
    """Fit model with sample weights if supported, gracefully falling back for pipelines or unweighted estimators."""
    if sample_weights is None:
        model.fit(X, y)
        return

    # Check for Pipeline
    if hasattr(model, "named_steps"):
        step_names = list(model.named_steps.keys())
        clf_name = step_names[-1]
        try:
            model.fit(X, y, **{f"{clf_name}__sample_weight": sample_weights})
            return
        except (TypeError, ValueError):
            pass

    # Direct fit with sample_weight
    try:
        model.fit(X, y, sample_weight=sample_weights)
        return
    except (TypeError, ValueError):
        pass

    # Unweighted fallback
    model.fit(X, y)


class SimulationRunner:
    """Orchestrates end-to-end streaming retraining simulation."""

    def __init__(
        self,
        config: SimulationConfig | None = None,
        base_model: Any | None = None,
        data_dir: Path | str = "data/processed",
        models_dir: Path | str = "models",
        live_dir: Path | str = "data/live",
        reference_dir: Path | str = "data/reference",
        retraining_dir: Path | str = "models/retrained",
        drift_dir: Path | str = "data/drift",
        save_artifacts: bool = True,
        monitor: DualDriftMonitor | None = None,
        engine: StreamingBatchEngine | None = None,
        verbose: bool = True,
    ):
        self.config = config or SimulationConfig()
        self.base_model = base_model
        self.data_dir = Path(data_dir)
        self.models_dir = Path(models_dir)
        self.live_dir = Path(live_dir)
        self.reference_dir = Path(reference_dir)
        self.retraining_dir = Path(retraining_dir)
        self.drift_dir = Path(drift_dir)
        self.save_artifacts = save_artifacts
        self.verbose = verbose

        retrain_policy = RetrainingPolicy(
            auc_drop_threshold=self.config.auc_drop_threshold,
            min_labels_for_retrain=self.config.min_labels_for_retrain,
            recent_window_weeks=self.config.recent_window_weeks,
            sample_decay_rate=self.config.sample_decay_rate,
        )
        self.monitor = monitor or DualDriftMonitor(
            auc_drop_threshold=self.config.auc_drop_threshold,
            retraining_policy=retrain_policy,
        )
        self.engine = engine or StreamingBatchEngine(self.config)

    def _log(self, message: str) -> None:
        """Internal logging respecting verbose flag."""
        if self.verbose:
            logger.info(message)

    def _resolve_base_model(self) -> Any:
        if self.base_model is not None:
            return self.base_model
        for name in ["model.joblib", "best_model.joblib"]:
            p = self.models_dir / name
            if p.exists():
                self._log(f"Loading production model artifact from {p}")
                return joblib.load(p)
        raise FileNotFoundError(
            f"Production model artifact not found in {self.models_dir}. Run 'churn train' first."
        )

    def _setup_directories(self) -> tuple[Path, Path, Path, Path]:
        live_feat_dir = self.live_dir / "features"
        live_label_dir = self.live_dir / "labels"
        live_pend_dir = self.live_dir / "pending"
        live_prediction_dir = self.live_dir / "predictions"
        if self.save_artifacts:
            for d in [
                live_feat_dir,
                live_label_dir,
                live_pend_dir,
                live_prediction_dir,
                self.reference_dir,
                self.retraining_dir,
                self.drift_dir,
            ]:
                d.mkdir(parents=True, exist_ok=True)

            # Clean stale week_* retraining directories and live CSVs from prior runs
            for stale_dir in self.retraining_dir.glob("week_*"):
                if stale_dir.is_dir():
                    shutil.rmtree(stale_dir)
            for live_subdir in (live_feat_dir, live_label_dir, live_pend_dir, live_prediction_dir):
                for stale_csv in live_subdir.glob("week_*.csv"):
                    stale_csv.unlink()
        return live_feat_dir, live_label_dir, live_pend_dir, live_prediction_dir

    def _prepare_stream(self) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
        """Load features, partition disjoint baseline/reference/population, and inject weekly drift."""
        X, y_series = load_features_and_target(self.data_dir)
        y = pd.DataFrame({"Churn Value": y_series})

        baseline, reference, population = self.engine.prepare_disjoint_splits(X, y)

        if self.save_artifacts:
            reference.to_csv(self.reference_dir / "X_reference.csv", index=False)
            reference[["customer_id", "Churn Value"]].to_csv(
                self.reference_dir / "y_reference.csv", index=False
            )

        self._log(f"Baseline (Week-0) size: {len(baseline)}")
        self._log(f"Reference set size: {len(reference)}")
        self._log(f"Streaming population size: {len(population)}")

        weekly_batches = self.engine.build_weekly_batches(population)
        weekly_batches = self.engine.inject_drift(weekly_batches)

        master = pd.concat(weekly_batches, ignore_index=True)
        # A customer may legitimately return in later weeks. Give every weekly
        # observation its own immutable ID so delayed labels map to the exact
        # prediction made when that observation first arrived.
        master["simulation_row_id"] = np.arange(len(master), dtype=np.int64)
        self._log(f"Total weekly records (with returning duplicates): {len(master)}")
        self._log(f"Unique customers: {master['customer_id'].nunique()}")

        meta_cols = [
            "customer_id", "Churn Value", "feature_available_week",
            "label_release_week", "simulation_row_id",
        ]
        feature_cols = [c for c in master.columns if c not in meta_cols]
        return baseline, reference, master, feature_cols

    def _fit_week0_baseline(
        self,
        base_production_model: Any,
        baseline: pd.DataFrame,
        feature_cols: list[str],
    ) -> Any:
        """Clone and fit the production estimator on the disjoint Week-0 baseline partition."""
        model = clone(base_production_model)
        if len(baseline) > 0:
            X_base = baseline[feature_cols]
            y_base = baseline["Churn Value"].values
            model.fit(X_base, y_base)
            self._log(f"Week-0 baseline fitted on {len(baseline)} disjoint samples")
        else:
            self._log("WARNING: Empty baseline split; returning unfitted clone")
        return model

    def run(self) -> SimulationRunResults:
        """Run the multi-week streaming simulation with strict prequential scoring."""
        base_production_model = self._resolve_base_model()
        live_feat_dir, live_label_dir, live_pend_dir, live_prediction_dir = self._setup_directories()
        baseline, reference, master, feature_cols = self._prepare_stream()

        X_ref = reference[feature_cols].copy()
        y_ref = reference["Churn Value"].values

        # DECISION: Fit independent clean clones for never-retrain and adaptive-retrain on the
        # disjoint 30% Week-0 baseline so both start identically with 0% overlap against streaming
        # batches and the 15% static PSI reference.
        # ALTERNATIVES CONSIDERED:
        # - Sharing the already-fitted production model artifact as the Week-0 baseline.
        # - Evaluating the retrained model on the same batch immediately after retraining on it.
        # WHY NOT PICKED:
        # - The production artifact was trained on overlapping customers, causing in-sample leakage
        #   and an apples-to-oranges comparison against adaptive retrains.
        # - Post-retrain scoring on just-seen rows leaks training labels; strict prequential
        #   (test-then-train) scoring below keeps Live AUC honest.
        model_never = self._fit_week0_baseline(base_production_model, baseline, feature_cols)
        model_retrain = self._fit_week0_baseline(base_production_model, baseline, feature_cols)

        auc_never_ref: float | None = None
        auc_never_live: float | None = None
        auc_ret_recent: float | None = None

        drift_metrics: list[dict[str, Any]] = []
        retrained_weeks: list[int] = []
        weekly_psi: dict[str, dict[str, float]] = {}
        # Predictions are captured at feature-arrival time and held until the
        # corresponding labels are released. This prevents a later model version
        # from retrospectively scoring an older batch.
        prediction_history: dict[int, tuple[float, float]] = {}
        prequential_history: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

        # Run the feature stream for n_weeks, then keep the clock running for
        # label_delay_weeks so the final feature batches can receive their labels.
        total_timeline_weeks = self.config.n_weeks + self.config.label_delay_weeks
        for week in range(1, total_timeline_weeks + 1):
            self._log(f"\n{'='*60}\nSIMULATION WEEK {week}\n{'='*60}")

            # 1. Features arrive. Score immediately with the model versions that
            # are active at this point in simulated time.
            week_rows = master[master["feature_available_week"] == week].copy()
            week_features = week_rows[feature_cols + ["customer_id", "simulation_row_id"]]
            X_week = week_rows[feature_cols]
            if len(week_rows):
                pred_retrain_at_arrival = model_retrain.predict_proba(X_week)[:, 1]
                pred_never_at_arrival = model_never.predict_proba(X_week)[:, 1]
                for row_id, pred_ret, pred_nev in zip(
                    week_rows["simulation_row_id"],
                    pred_retrain_at_arrival,
                    pred_never_at_arrival,
                ):
                    prediction_history[int(row_id)] = (float(pred_ret), float(pred_nev))
            else:
                pred_retrain_at_arrival = np.array([], dtype=float)
                pred_never_at_arrival = np.array([], dtype=float)

            if self.save_artifacts and len(week_rows):
                week_features.to_csv(live_feat_dir / f"week_{week}_features.csv", index=False)
                pending_output = week_features.copy()
                pending_output["prediction_retrain_model"] = pred_retrain_at_arrival
                pending_output["prediction_never_retrain_model"] = pred_never_at_arrival
                pending_output.to_csv(live_pend_dir / f"week_{week}_pending.csv", index=False)
                prediction_output = pending_output[[
                    "customer_id", "simulation_row_id",
                    "prediction_retrain_model", "prediction_never_retrain_model",
                ]]
                prediction_output.to_csv(
                    live_prediction_dir / f"week_{week}_predictions.csv", index=False
                )

            # 2. Unsupervised PSI monitoring runs only while new feature batches
            # arrive. The final timeline weeks are label-drain weeks, not new data.
            if len(week_rows):
                psi_info = self.monitor.evaluate_unsupervised_drift(
                    reference[feature_cols], week_features[feature_cols]
                )
                psi_mean = psi_info["psi_mean"]
                psi_max = psi_info["psi_max"]
                psi_status = psi_info["psi_status"]
                weekly_psi[f"Week {week}"] = psi_info["feature_psi"]
                self._log(f"  Unsupervised Drift Monitor (PSI): mean={psi_mean:.4f}, max={psi_max:.4f} [{psi_status}]")
            else:
                psi_mean = 0.0
                psi_max = 0.0
                psi_status = "No new feature batch (label drain)"
                self._log("  No new features; processing delayed labels only.")

            # 3. Release only labels whose configured delay has elapsed. Join
            # those labels to the predictions saved at feature-arrival time.
            released_batch = master[master["label_release_week"] == week].copy()
            if len(released_batch):
                release_week = int(released_batch["feature_available_week"].iloc[0])
                released_batch["prediction_retrain_model"] = released_batch["simulation_row_id"].map(
                    lambda row_id: prediction_history[int(row_id)][0]
                )
                released_batch["prediction_never_retrain_model"] = released_batch["simulation_row_id"].map(
                    lambda row_id: prediction_history[int(row_id)][1]
                )
                if self.save_artifacts:
                    released_batch[[
                        "customer_id", "simulation_row_id", "Churn Value",
                        "prediction_retrain_model", "prediction_never_retrain_model",
                    ]].to_csv(live_label_dir / f"week_{release_week}_labels.csv", index=False)
                    pending_file = live_pend_dir / f"week_{release_week}_pending.csv"
                    if pending_file.exists():
                        pending_file.unlink()
                self._log(f"  Labels released for feature week {release_week}")

            # 4. Build the supervised history only from labels now available.
            labeled_data = master[master["label_release_week"] <= week].copy()
            n_labeled = len(labeled_data)
            self._log(f"  Labeled samples available: {n_labeled} (newly released: {len(released_batch)})")

            if len(released_batch) == 0 or n_labeled < self.config.min_labels_for_retrain:
                self._log("  Not enough labeled data to train/evaluate yet.")
                drift_metrics.append({
                    "week": week,
                    "n_labeled": n_labeled,
                    "psi_mean": round(psi_mean, 4),
                    "psi_max": round(psi_max, 4),
                    "psi_status": psi_status,
                    "never_retrain_auc_reference": None,
                    "never_retrain_auc_live": None,
                    "retrain_model_auc_recent": None,
                    "best_retrain_auc": None,
                    "retrained": False,
                    "trigger_reason": "awaiting label release",
                })
                continue

            # 5. Evaluate predictions made at feature-arrival time. The key is
            # the label-release week, so rolling windows follow when truth became
            # observable, not when a later model happened to be active.
            y_rel = released_batch["Churn Value"].values
            y_pred_ret_rel = released_batch["prediction_retrain_model"].to_numpy(dtype=float)
            y_pred_nev_rel = released_batch["prediction_never_retrain_model"].to_numpy(dtype=float)
            prequential_history[week] = (y_rel, y_pred_ret_rel, y_pred_nev_rel)

            win_weeks = [
                rw
                for rw in range(max(1, week - self.config.recent_window_weeks + 1), week + 1)
                if rw in prequential_history
            ]
            y_win = np.concatenate([prequential_history[rw][0] for rw in win_weeks])
            pred_ret_win = np.concatenate([prequential_history[rw][1] for rw in win_weeks])
            pred_nev_win = np.concatenate([prequential_history[rw][2] for rw in win_weeks])

            auc_ret_recent = _safe_roc_auc_score(y_win, pred_ret_win)
            auc_never_live = _safe_roc_auc_score(y_win, pred_nev_win)

            # 6. Never-retrain baseline evaluation on static reference
            y_never_ref_pred = model_never.predict_proba(X_ref)[:, 1]
            auc_never_ref = _safe_roc_auc_score(y_ref, y_never_ref_pred)
            if auc_never_ref is not None:
                self._log(f"  Never-retrain AUC on static reference: {auc_never_ref:.4f}")
            if auc_never_live is not None:
                self._log(f"  Never-retrain AUC on live batch: {auc_never_live:.4f}")
            if auc_ret_recent is not None:
                self._log(f"  Adaptive model prequential live AUC: {auc_ret_recent:.4f}")

            # 7. Supervised performance decay check
            should_retrain = False
            trigger_reason = ""

            if auc_ret_recent is not None:
                if self.monitor.best_recent_auc is None:
                    self.monitor.update_best_auc(auc_ret_recent)
                    self._log(f"  Initialized best recent AUC benchmark: {auc_ret_recent:.4f}")
                else:
                    decay_triggered, reason = self.monitor.check_decay(
                        recent_auc=auc_ret_recent,
                        model_retrain_exists=True,
                        n_labeled=n_labeled,
                    )
                    if decay_triggered:
                        should_retrain = True
                        trigger_reason = reason
                    else:
                        self.monitor.update_best_auc(max(self.monitor.best_recent_auc, auc_ret_recent))
                        self._log(f"  No retraining triggered (best recent AUC: {self.monitor.best_recent_auc:.4f})")

            # 8. Retraining with Exponential Sample Decay
            if should_retrain and n_labeled >= self.config.min_labels_for_retrain:
                self._log(f"  RETRAINING triggered: {trigger_reason}")

                X_avail = labeled_data[feature_cols]
                y_avail = labeled_data["Churn Value"].values
                sample_weights = compute_exponential_sample_weights(
                    current_week=week,
                    available_weeks=labeled_data["feature_available_week"],
                    decay_rate=self.config.sample_decay_rate,
                )

                model_retrain = clone(base_production_model)
                _safe_fit_with_sample_weights(model_retrain, X_avail, y_avail, sample_weights)

                y_ret_pred_ref = model_retrain.predict_proba(X_ref)[:, 1]
                auc_ret_ref = _safe_roc_auc_score(y_ref, y_ret_pred_ref)

                retrained_weeks.append(week)
                if auc_ret_ref is not None:
                    self._log(f"  Retrained model AUC on static reference: {auc_ret_ref:.4f}")

                if self.save_artifacts:
                    retrain_dir = self.retraining_dir / f"week_{week}"
                    retrain_dir.mkdir(parents=True, exist_ok=True)
                    metrics = {
                        "week": week,
                        "trigger": trigger_reason,
                        "n_labeled": n_labeled,
                        "psi_mean": round(psi_mean, 4),
                        "psi_max": round(psi_max, 4),
                        "psi_status": psi_status,
                        "sample_decay_rate": self.config.sample_decay_rate,
                        "auc_on_recent_live": round(auc_ret_recent, 4) if auc_ret_recent is not None else None,
                        "auc_on_static_reference": round(auc_ret_ref, 4) if auc_ret_ref is not None else None,
                        "never_retrain_auc_reference": round(auc_never_ref, 4) if auc_never_ref is not None else None,
                        "never_retrain_auc_live": round(auc_never_live, 4) if auc_never_live is not None else None,
                    }
                    with open(retrain_dir / "metrics.json", "w", encoding="utf-8") as f:
                        json.dump(metrics, f, indent=2)
                    joblib.dump(model_retrain, retrain_dir / "model.joblib")

            drift_metrics.append({
                "week": week,
                "n_labeled": n_labeled,
                "psi_mean": round(psi_mean, 4),
                "psi_max": round(psi_max, 4),
                "psi_status": psi_status,
                "never_retrain_auc_reference": round(auc_never_ref, 4) if auc_never_ref is not None else None,
                "never_retrain_auc_live": round(auc_never_live, 4) if auc_never_live is not None else None,
                "retrain_model_auc_recent": (
                    round(auc_ret_recent, 4)
                    if auc_ret_recent is not None
                    else None
                ),
                "best_retrain_auc": (
                    round(self.monitor.best_recent_auc, 4)
                    if self.monitor.best_recent_auc is not None
                    else None
                ),
                "retrained": week in retrained_weeks,
                "trigger_reason": trigger_reason if should_retrain else "monitoring",
            })

        drift_metrics_df = pd.DataFrame(drift_metrics)
        psi_matrix = pd.DataFrame(weekly_psi) if weekly_psi else pd.DataFrame()
        if self.save_artifacts:
            drift_metrics_df.to_csv(self.drift_dir / "drift_metrics.csv", index=False)

        self._log(f"\n{'='*60}\nSIMULATION COMPLETE\n{'='*60}")
        self._log(f"Retraining triggered at weeks: {retrained_weeks}")
        if self.save_artifacts:
            self._log(f"Metrics saved to {self.drift_dir / 'drift_metrics.csv'}")
            self._log(f"Retraining artifacts in {self.retraining_dir}")

        if not drift_metrics_df.empty:
            self._log("\nDrift Metrics Summary:")
            self._log(drift_metrics_df.to_string(index=False))

        return SimulationRunResults(
            drift_metrics=drift_metrics_df,
            retrained_weeks=retrained_weeks,
            final_never_retrain_auc=auc_never_ref,
            final_retrain_auc_recent=auc_ret_recent,
            artifacts_saved=self.save_artifacts,
            final_never_retrain_auc_live=auc_never_live,
            psi_matrix=psi_matrix,
        )


def run_simulation(
    config: SimulationConfig | None = None,
    base_model: Any | None = None,
    data_dir: Path | str = "data/processed",
    models_dir: Path | str = "models",
    save_artifacts: bool = True,
    verbose: bool = True,
) -> SimulationRunResults:
    """Convenience function running streaming retraining simulation with standard conventions."""
    runner = SimulationRunner(
        config=config,
        base_model=base_model,
        data_dir=data_dir,
        models_dir=models_dir,
        save_artifacts=save_artifacts,
        verbose=verbose,
    )
    return runner.run()
