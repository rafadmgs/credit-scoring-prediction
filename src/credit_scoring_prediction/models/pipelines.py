
# Import Pipeline to combine preprocessing steps and model training.
from sklearn.pipeline import Pipeline

# Import StandardScaler to standardize features before training the MLP.
from sklearn.preprocessing import StandardScaler

# Import StratifiedKFold to preserve the target class distribution in each fold.
from sklearn.model_selection import StratifiedKFold

# Import the MLP classifier used in the baseline experiments.
from sklearn.neural_network import MLPClassifier

# Import XGBoost for the baseline and balanced experiments.
from xgboost import XGBClassifier

# Import LightGBM for the baseline experiment.
from lightgbm import LGBMClassifier


# Define the shared five-fold stratified cross-validation strategy.
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Define the evaluation metrics shared by the model experiments.
scoring = {
    "roc_auc": "roc_auc",
    "recall": "recall",
    "precision": "precision",
    "f1": "f1"
}


# Create the baseline XGBoost pipeline with the original parameters.
xgb_baseline_pipeline = Pipeline([
    ("model", XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=1
    ))
])


# Create the balanced XGBoost pipeline using the target class distribution.
def build_xgb_balanced_pipeline(y):
    # Count the observations in each target class.
    class_counts = y.value_counts()

    # Calculate the ratio between the majority and minority classes.
    scale_pos_weight = class_counts[0] / class_counts[1]

    # Create the balanced XGBoost pipeline with the calculated class weight.
    return Pipeline([
        ("model", XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.1,
            scale_pos_weight=scale_pos_weight,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
            n_jobs=1
        ))
    ])


# Create the baseline LightGBM pipeline with the original parameters.
lightgbm_baseline_pipeline = Pipeline([
    ("model", LGBMClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=-1,
        num_leaves=31,
        objective="binary",
        random_state=42,
        n_jobs=1,
        verbosity=-1
    ))
])


# Create the baseline MLP pipeline with feature standardization.
mlp_baseline_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", MLPClassifier(
        hidden_layer_sizes=(100,),
        activation="relu",
        solver="adam",
        alpha=0.0001,
        learning_rate_init=0.001,
        max_iter=100,
        random_state=42
    ))
])


# Create the balanced MLP pipeline with feature standardization.
mlp_balanced_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", MLPClassifier(
        hidden_layer_sizes=(50,),
        alpha=0.01,
        learning_rate_init=0.001,
        max_iter=100,
        random_state=42
    ))
])


# Prepare a copy of the feature dataset with column names compatible with LightGBM.
def prepare_lightgbm_features(X):
    # Copy the original dataset to avoid changing the features used by other models.
    X_lgbm = X.copy()

    # Replace special characters that are not supported in LightGBM feature names.
    X_lgbm.columns = X_lgbm.columns.astype(str).str.replace(
        r'[\[\]{}":,]',
        '_',
        regex=True
    )

    # Check that the cleaned feature names remain unique.
    if not X_lgbm.columns.is_unique:
        raise ValueError("Duplicate feature names were created after cleaning.")

    # Return the LightGBM-compatible dataset.
    return X_lgbm
