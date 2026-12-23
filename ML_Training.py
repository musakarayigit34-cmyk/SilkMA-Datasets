
import warnings
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import RepeatedKFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from sklearn.ensemble import (RandomForestRegressor,AdaBoostRegressor,GradientBoostingRegressor)

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error
)

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------
# DATA LOADING AND PREPROCESSING
# ---------------------------------------------------------------

df = pd.read_excel("silkma_dataset/SilkMA_04_Protocol_Adjusted.xlsx")

# Remove rows with missing target values
df = df.dropna(subset=["DoM"]).reset_index(drop=True)

# Define input features
X = df[
    [
        "degumming_silk_amount",
        "degumming_time",
        "degumming_Na2CO3",
        "sf_concentration",
        "dissolution_temperature",
        "dissolution_time",
        "methacrylating_agent",
        "agent_amount",
        "reaction_temperature",
        "stirring_speed",
        "reaction_time",
        "dialysis_time",
        "MWCO_Lower",
        "MWCO_Upper"
    ]
]

# Define target variable
y = df["DoM"]

metric_names = ["R²", "MAE", "MSE", "RMSE", "MAPE (%)"]


# ---------------------------------------------------------------
# PERFORMANCE METRICS
# ---------------------------------------------------------------

def calculate_metrics(y_true, y_pred):

    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mape = mean_absolute_percentage_error(y_true, y_pred) * 100

    return [r2, mae, mse, rmse, mape]


# ---------------------------------------------------------------
# MODEL DEFINITIONS
# All models: Mean imputation + Scaling + Model
# Imputation is fitted using training data within each fold
# ---------------------------------------------------------------

def create_pipeline(estimator):

    return make_pipeline(
        SimpleImputer(strategy="mean"),
        StandardScaler(),
        estimator
    )


models = {

    "Random Forest": create_pipeline(
        RandomForestRegressor(
            n_estimators=50,
            random_state=10
        )
    ),

    "AdaBoost": create_pipeline(
        AdaBoostRegressor(
            n_estimators=50,
            random_state=10
        )
    ),

    "Gradient Boosting": create_pipeline(
        GradientBoostingRegressor(
            n_estimators=50,
            learning_rate=0.05,
            max_depth=3,
            random_state=10
        )
    ),

    "XGBoost": create_pipeline(
        XGBRegressor(
            n_estimators=50,
            learning_rate=0.05,
            max_depth=3,
            random_state=10,
            verbosity=0
        )
    ),

    "LightGBM": create_pipeline(
        LGBMRegressor(
            n_estimators=50,
            learning_rate=0.05,
            max_depth=3,
            min_child_samples=5,
            random_state=10,
            verbose=-1
        )
    )
}


# ---------------------------------------------------------------
# REPEATED K-FOLD CROSS-VALIDATION
# 5 folds x 5 repeats = 25 evaluations
# All models use the same cross-validation splits
# ---------------------------------------------------------------

cv = RepeatedKFold(
    n_splits=5,
    n_repeats=5,
    random_state=10
)

folds = list(cv.split(X))


# ---------------------------------------------------------------
# CALCULATE MEAN AND STANDARD DEVIATION
# ---------------------------------------------------------------

def format_mean_std(scores):

    return [
        f"{mean:.3f} ± {std:.3f}"
        for mean, std in zip(
            scores.mean(axis=0),
            scores.std(axis=0)
        )
    ]


# ---------------------------------------------------------------
# MODEL EVALUATION
# ---------------------------------------------------------------

results = {}

for model_name, model in models.items():

    train_scores = []
    test_scores = []

    for train_idx, test_idx in folds:

        fitted_model = clone(model).fit(
            X.iloc[train_idx],
            y.iloc[train_idx]
        )

        # Training performance
        train_scores.append(
            calculate_metrics(
                y.iloc[train_idx],
                fitted_model.predict(X.iloc[train_idx])
            )
        )

        # Testing performance
        test_scores.append(
            calculate_metrics(
                y.iloc[test_idx],
                fitted_model.predict(X.iloc[test_idx])
            )
        )

    train_scores = np.array(train_scores)
    test_scores = np.array(test_scores)

    results[model_name] = (
        train_scores,
        test_scores
    )

    summary = pd.DataFrame(
        {
            "Training": format_mean_std(train_scores),
            "Testing": format_mean_std(test_scores)
        },
        index=metric_names
    )

    print(
        f"\n---------- {model_name} "
        f"(Repeated K-Fold 5x5) ----------"
    )

    print(summary)


# ---------------------------------------------------------------
# COMPARISON OF ALL MODELS
# Models are ranked according to mean testing R²
# ---------------------------------------------------------------

ranking = sorted(
    results,
    key=lambda name: -results[name][1].mean(axis=0)[0]
)

# Testing performance comparison
test_table = pd.DataFrame(
    [
        format_mean_std(results[name][1])
        for name in ranking
    ],
    index=ranking,
    columns=metric_names
)

# Training performance comparison
train_table = pd.DataFrame(
    [
        format_mean_std(results[name][0])
        for name in ranking
    ],
    index=ranking,
    columns=metric_names
)

print("\n========== TRAINING PERFORMANCE (Mean ± Std) ==========")
print(train_table)

print("\n\n========== TEST PERFORMANCE (Mean ± Std) ==========")
print(test_table)
