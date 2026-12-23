import os
import warnings
import logging

# ---------------------------------------------------------------
# SUPPRESS LOGS AND WARNINGS
# These settings must come BEFORE importing tensorflow.
# ---------------------------------------------------------------

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"   # hides C++ INFO, WARNING and ERROR logs
warnings.filterwarnings("ignore")
logging.getLogger("absl").setLevel(logging.ERROR)

import random
import numpy as np
import pandas as pd
import tensorflow as tf

# Hides Python-side TensorFlow/Keras warnings
# (e.g. tf.reset_default_graph deprecation, tf.function retracing)
tf.get_logger().setLevel(logging.ERROR)

from sklearn.model_selection import RepeatedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error
)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ---------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------

DATA_PATH = "silkma_dataset/SilkMA_04_Protocol_Adjusted.xlsx"

EPOCHS = 300
LEARNING_RATE = 0.03
RANDOM_SEED = 10

# Early stopping
VAL_SIZE = 0.2      # fraction of each fold's training data used as validation
PATIENCE = 50       # stop if val_loss does not improve for this many epochs
MIN_DELTA = 0.0     # minimum decrease in val_loss to count as an improvement

FEATURE_COLUMNS = [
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

TARGET_COLUMN = "DoM"

METRIC_NAMES = ["R²", "MAE", "MSE", "RMSE", "MAPE (%)"]

# ---------------------------------------------------------------
# REPRODUCIBILITY
# ---------------------------------------------------------------

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
tf.keras.utils.set_random_seed(RANDOM_SEED)

# ---------------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------------

df = pd.read_excel(DATA_PATH)

df = df.dropna(subset=[TARGET_COLUMN]).reset_index(drop=True)

X = df[FEATURE_COLUMNS].copy()
y = df[TARGET_COLUMN].copy()

# Missing values in the features are NOT dropped here; they are filled with
# the column means inside each fold (see IMPUTATION below).
missing_counts = X.isna().sum()
missing_counts = missing_counts[missing_counts > 0]

print(f"Samples: {len(X)} | Features: {X.shape[1]}")
if missing_counts.empty:
    print("No missing values in the features.")
else:
    print("Missing values per feature (will be mean-imputed per fold):")
    print(missing_counts.to_string())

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
# ANN MODEL
# ---------------------------------------------------------------

def create_model(input_dim):

    model = Sequential([
        Input(shape=(input_dim,)),
        Dense(16, activation="tanh"),
        Dense(8, activation="tanh"),
        Dense(1)
    ])

    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss="mae",
        metrics=["mae"]
    )

    return model


# ---------------------------------------------------------------
# REPEATED K-FOLD CROSS-VALIDATION
# 5 folds x 5 repeats = 25 evaluations
#
# Data split inside every fold:
#   test        : 20 % of all data   (never used for training/stopping)
#   validation  : 16 % of all data   (20 % of the training part, early stopping)
#   training    : 64 % of all data   (weight updates)
# ---------------------------------------------------------------

cv = RepeatedKFold(
    n_splits=5,
    n_repeats=5,
    random_state=RANDOM_SEED
)

folds = list(cv.split(X))

train_scores = []
test_scores = []
best_epochs = []        # epoch with the lowest val_loss in each fold
stopped_epochs = []     # epoch at which training actually stopped

# ---------------------------------------------------------------
# MODEL EVALUATION
# ---------------------------------------------------------------

for fold_number, (train_idx, test_idx) in enumerate(folds, start=1):

    print(f"\n---------- Fold {fold_number}/25 ----------")

    # Reset random seeds for reproducibility
    fold_seed = RANDOM_SEED + fold_number

    random.seed(fold_seed)
    np.random.seed(fold_seed)
    tf.keras.utils.set_random_seed(fold_seed)

    # Split data using the current fold indices
    X_train = X.iloc[train_idx].copy()
    X_test = X.iloc[test_idx].copy()

    y_train = y.iloc[train_idx].copy()
    y_test = y.iloc[test_idx].copy()

    # Hold out a validation set from the training part (for early stopping)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train,
        y_train,
        test_size=VAL_SIZE,
        random_state=fold_seed
    )

    # -----------------------------------------------------------
    # IMPUTATION
    # Missing values are filled with the column means computed ONLY
    # on the actual training part (X_tr). The same means are then
    # applied to validation and test data (no information leakage).
    # keep_empty_features=True keeps a column that is entirely NaN
    # in X_tr (filled with 0) so the feature count never changes.
    # -----------------------------------------------------------

    imputer = SimpleImputer(strategy="mean", keep_empty_features=True)

    X_tr_imp = imputer.fit_transform(X_tr)
    X_val_imp = imputer.transform(X_val)
    X_train_imp = imputer.transform(X_train)     # tr + val, used for train metrics
    X_test_imp = imputer.transform(X_test)

    # -----------------------------------------------------------
    # STANDARDIZATION
    # Fit scaler only on the imputed training part (X_tr)
    # -----------------------------------------------------------

    scaler = StandardScaler()

    X_tr_scaled = scaler.fit_transform(X_tr_imp)
    X_val_scaled = scaler.transform(X_val_imp)
    X_train_scaled = scaler.transform(X_train_imp)
    X_test_scaled = scaler.transform(X_test_imp)

    # -----------------------------------------------------------
    # CREATE A NEW ANN FOR EACH FOLD
    # -----------------------------------------------------------

    model = create_model(input_dim=X_tr_scaled.shape[1])

    # -----------------------------------------------------------
    # TRAINING
    # Full-batch training with early stopping on val_loss.
    # restore_best_weights=True -> the model returns to the weights
    # of the best epoch once training stops.
    # -----------------------------------------------------------

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=PATIENCE,
        min_delta=MIN_DELTA,
        restore_best_weights=True,
        verbose=0
    )

    history = model.fit(
        X_tr_scaled,
        y_tr.to_numpy(),
        validation_data=(X_val_scaled, y_val.to_numpy()),
        epochs=EPOCHS,
        batch_size=len(X_tr_scaled),
        callbacks=[early_stop],
        verbose=0,
        shuffle=True
    )

    best_epoch = int(np.argmin(history.history["val_loss"])) + 1
    stopped_epoch = len(history.history["loss"])

    best_epochs.append(best_epoch)
    stopped_epochs.append(stopped_epoch)

    print(f"Best epoch: {best_epoch} | Stopped at: {stopped_epoch}/{EPOCHS}")

    # -----------------------------------------------------------
    # TRAINING PERFORMANCE
    # -----------------------------------------------------------

    # Direct model call (instead of model.predict) avoids tf.function
    # retracing warnings when a new model is created in every fold.
    y_train_pred = model(X_train_scaled, training=False).numpy().ravel()

    fold_train_metrics = calculate_metrics(
        y_train.to_numpy(),
        y_train_pred
    )

    train_scores.append(fold_train_metrics)

    # -----------------------------------------------------------
    # TEST PERFORMANCE
    # -----------------------------------------------------------

    y_test_pred = model(X_test_scaled, training=False).numpy().ravel()

    fold_test_metrics = calculate_metrics(
        y_test.to_numpy(),
        y_test_pred
    )

    test_scores.append(fold_test_metrics)

    print("Training metrics:")
    print(dict(zip(METRIC_NAMES, np.round(fold_train_metrics, 4))))

    print("Testing metrics:")
    print(dict(zip(METRIC_NAMES, np.round(fold_test_metrics, 4))))

    # Release model resources
    del model
    tf.keras.backend.clear_session()


# ---------------------------------------------------------------
# CALCULATE MEAN AND STANDARD DEVIATION
# ---------------------------------------------------------------

train_scores = np.array(train_scores)
test_scores = np.array(test_scores)
best_epochs = np.array(best_epochs)
stopped_epochs = np.array(stopped_epochs)


def format_mean_std(scores):

    return [
        f"{mean:.3f} ± {std:.3f}"
        for mean, std in zip(
            scores.mean(axis=0),
            scores.std(axis=0)
        )
    ]


# ---------------------------------------------------------------
# FINAL PERFORMANCE SUMMARY
# ---------------------------------------------------------------

summary = pd.DataFrame(
    {
        "Training": format_mean_std(train_scores),
        "Testing": format_mean_std(test_scores)
    },
    index=METRIC_NAMES
)

print("\n========== ANN PERFORMANCE (Repeated K-Fold 5x5) ==========")
print(summary)

print(
    f"\nBest epoch    : {best_epochs.mean():.1f} ± {best_epochs.std():.1f} "
    f"(min {best_epochs.min()}, max {best_epochs.max()})"
)
print(
    f"Stopped epoch : {stopped_epochs.mean():.1f} ± {stopped_epochs.std():.1f} "
    f"(min {stopped_epochs.min()}, max {stopped_epochs.max()})"
)

# ---------------------------------------------------------------
# FOLD-BASED METRIC PLOT
# Top panel   : R² (left y-axis) and MAE (right y-axis) on the test folds
# Bottom panel: best epoch of each fold (bar chart)
# ---------------------------------------------------------------

SHOW_TRAIN = False          # set True to also draw training metrics as dashed lines
N_SPLITS = 5                # RepeatedKFold n_splits
SAVE_NAME = "fold_metrics"

COLOR_R2 = "#1f4e9c"        # blue   -> R²
COLOR_MAE = "#c4501b"       # orange -> MAE
COLOR_EPOCH = "#7a7a7a"     # grey   -> best epoch


def plot_fold_metrics(test_scores, best_epochs, train_scores=None,
                      show_train=False):

    n_folds = len(test_scores)
    folds = np.arange(1, n_folds + 1)

    # Column order: [R², MAE, MSE, RMSE, MAPE]
    test_r2, test_mae = test_scores[:, 0], test_scores[:, 1]

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.linewidth": 0.8,
    })

    fig, (ax_r2, ax_ep) = plt.subplots(
        2, 1,
        figsize=(7.5, 5.4),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1.3], "hspace": 0.10}
    )
    ax_mae = ax_r2.twinx()

    # Repeat boundaries: one every N_SPLITS folds (both panels)
    for b in range(N_SPLITS, n_folds, N_SPLITS):
        ax_r2.axvline(b + 0.5, color="0.8", lw=0.8, ls=":", zorder=0)
        ax_ep.axvline(b + 0.5, color="0.8", lw=0.8, ls=":", zorder=0)

    # --- Test ---
    ax_r2.plot(folds, test_r2, color=COLOR_R2, marker="o", ms=4.5, lw=1.4,
               zorder=3)
    ax_mae.plot(folds, test_mae, color=COLOR_MAE, marker="s", ms=4.5, lw=1.4,
                zorder=3)

    # --- Training (optional) ---
    if show_train and train_scores is not None:
        ax_r2.plot(folds, train_scores[:, 0], color=COLOR_R2, marker="o",
                   ms=3, lw=1.0, ls="--", alpha=0.5, zorder=2)
        ax_mae.plot(folds, train_scores[:, 1], color=COLOR_MAE, marker="s",
                    ms=3, lw=1.0, ls="--", alpha=0.5, zorder=2)

    # --- Best epoch (bottom panel) ---
    ax_ep.bar(folds, best_epochs, width=0.7, color=COLOR_EPOCH, zorder=3)
    ax_ep.axhline(EPOCHS, color="0.4", lw=0.8, ls="--", zorder=1)

    for f, e in zip(folds, best_epochs):
        ax_ep.text(f, e + EPOCHS * 0.03, str(int(e)), ha="center",
                   va="bottom", fontsize=6.5)

    ax_ep.set_ylim(0, EPOCHS * 1.30)
    ax_ep.set_yticks([0, EPOCHS // 2, EPOCHS])
    ax_ep.set_ylabel("Best epoch")
    ax_ep.set_xlabel("Fold")
    ax_ep.spines["top"].set_visible(False)
    ax_ep.spines["right"].set_visible(False)

    # --- Axes (top panel) ---
    ax_r2.set_ylabel("R²", color=COLOR_R2)
    ax_mae.set_ylabel("MAE", color=COLOR_MAE)

    ax_r2.tick_params(axis="y", colors=COLOR_R2)
    ax_mae.tick_params(axis="y", colors=COLOR_MAE)
    ax_r2.spines["left"].set_color(COLOR_R2)
    ax_mae.spines["right"].set_color(COLOR_MAE)
    ax_r2.spines["top"].set_visible(False)
    ax_mae.spines["top"].set_visible(False)

    ax_r2.set_xlim(0.5, n_folds + 0.5)
    ax_ep.set_xticks(folds)
    ax_ep.tick_params(axis="x", labelsize=8)
    ax_r2.tick_params(axis="x", labelbottom=False)

    # --- Legend ---
    handles = [
        Line2D([0], [0], color=COLOR_R2, marker="o", ms=4.5, lw=1.4,
               label="R² (Test)"),
        Line2D([0], [0], color=COLOR_MAE, marker="s", ms=4.5, lw=1.4,
               label="MAE (Test)"),
    ]
    if show_train and train_scores is not None:
        handles += [
            Line2D([0], [0], color=COLOR_R2, marker="o", ms=3, lw=1.0,
                   ls="--", alpha=0.5, label="R² (train)"),
            Line2D([0], [0], color=COLOR_MAE, marker="s", ms=3, lw=1.0,
                   ls="--", alpha=0.5, label="MAE (train)"),
        ]
    ax_r2.legend(handles=handles, loc="upper center",
                 bbox_to_anchor=(0.5, 1.16), ncol=len(handles),
                 frameon=False, fontsize=9)

    # Save as PNG only (no figure window is displayed)
    fig.savefig(f"{SAVE_NAME}.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


plot_fold_metrics(test_scores, best_epochs, train_scores, show_train=SHOW_TRAIN)
print(f"Figure saved: {SAVE_NAME}.png")