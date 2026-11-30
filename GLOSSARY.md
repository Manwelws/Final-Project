# Churn Prediction System

A production-grade customer churn prediction and automated retraining system.

## Language

**Churn**:
A customer leaving the service. Binary outcome: churned (1) or retained (0).
_Avoid_: Attrition, turnover, cancellation

**Churner**:
A customer who has churned.
_Avoid_: Lost customer, defector

**Covariate Drift**:
A shift in the distribution of input features (e.g. Monthly Charges rising) without a change in the true relationship between features and the target. Measured via Population Stability Index (PSI).
_Avoid_: Feature drift, data drift (too vague)

**Concept Drift**:
A change in the true relationship between features and the target (e.g. high-charge customers who used to retain now churn).
_Avoid_: Model decay (describes the symptom, not the cause)

**Population Stability Index (PSI)**:
Statistical metric measuring shift in feature distributions between a reference baseline and incoming weekly batches. Values `< 0.10` indicate stability; `0.10 <= PSI < 0.25` moderate shift; `PSI >= 0.25` significant shift.
_Avoid_: KS drift score, shift index

**Label Lag**:
The delay between when features are observed and when the true churn outcome is known. In this system, 2 weeks.
_Avoid_: Label delay, feedback delay

**Dual Monitoring & Retraining Architecture**:
A two-tiered monitoring strategy to handle label lag:
1. **Unsupervised Drift Alert (Immediate)**: PSI computed on incoming Week $N$ unlabeled features for early warning.
2. **Supervised Retraining Trigger (Delayed)**: Evaluated on Week $N+2$ ground truth labels when rolling live AUC drops below historical best minus a threshold (0.05).
_Avoid_: Drift trigger without labels, single-tier monitoring

**Live AUC**:
The rolling out-of-sample ROC-AUC computed across the most recent 2 weeks of released ground-truth labels (weeks $N-2$ and $N-3$). Measures contemporary model discrimination on delayed incoming production batches.
_Avoid_: In-sample AUC, offline AUC, reference AUC

**Performance Decay Trigger**:
The supervised decision rule that initiates model retraining when recent rolling Live AUC drops strictly below the champion model's historical peak Live AUC minus the configured tolerance (`recent_auc < best_recent_auc - auc_drop_threshold`, i.e., a drop `> 0.05` at the default threshold).
_Avoid_: Static schedule retraining, retrain on unsupervised PSI alone

**Exponential Sample Decay**:
The retraining data weighting scheme that includes historical data but downweights older weeks by a discount factor (e.g. $0.85^{\text{weeks\_old}}$), ensuring post-drift data guides model updates without discarding sample volume.
_Avoid_: Expanding window (dilutes drift adaptation), sliding window (drastically reduces sample size)

**Cost-Optimal Cutoff (Decision Threshold)**:
The calibrated classification threshold $\tau$ stored in `models/metadata.json` (`optimal_threshold`), derived on the validation split under $C_{\text{FN}}=\$200$ and $C_{\text{FP}}=\$20$ to minimize expected financial loss on the holdout portfolio. Any customer with predicted churn probability $\ge \tau$ is triaged for retention intervention.
_Avoid_: Arbitrary 0.5 default, untuned threshold, symmetric F1 cutoff

**Reference Data**:
A static pre-drift holdout slice (`data/reference/X_reference.csv`, `y_reference.csv`, 15% of the cleaned population) strictly isolated from retraining. Used as the baseline distribution for weekly unsupervised PSI checks and as a static evaluation set to benchmark both the never-retrain baseline and retrained models across weeks.
_Avoid_: Baseline data, test set (ambiguous), training holdout

**Imbalance Strategy**:
The technique used to handle class imbalance in training data. Restricted to algorithmic class weighting (`class_weight='balanced'` for Random Forest, LightGBM, Logistic Regression, Bagged Logistic, and Voting/Stacking ensemble base estimators; `scale_pos_weight` for XGBoost) to preserve binary one-hot integrity and probability calibration. Unweighted-only models in `src/final_project/models.py` (`knn`, and `mlp` via sklearn `MLPClassifier` which lacks `class_weight`) do not apply class weighting.
_Avoid_: SMOTE (interpolates invalid fractional categories on one-hot features)

**Trial**:
A single Optuna hyperparameter evaluation: one set of hyperparameters, trained and scored via cross-validation.
_Avoid_: Run, iteration, experiment (overloaded with MLflow)

**Experiment**:
An MLflow experiment grouping related training runs (e.g. `churn_retraining_optimization`).
_Avoid_: Trial (that's an Optuna concept), study (that's also Optuna)
