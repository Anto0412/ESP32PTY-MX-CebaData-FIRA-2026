from pathlib import Path
import json
import math
import time

import numpy as np
import pandas as pd

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
)
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    max_error,
)

from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from xgboost import XGBRegressor


# ============================================================
# PATHS
# ============================================================

THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = THIS_FILE.parents[4]

MASTER_CSV = (
    PROJECT_ROOT
    / "Limpieza"
    / "data"
    / "processed"
    / "master_features_agrocebada_2025.csv"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "IA-Engine"
    / "Modelado"
    / "reports"
    / "evaluation_v2"
)

COMPETITION_SPLITS = (
    REPORT_DIR
    / "competition_like_splits.csv"
)

SPATIAL_SPLITS = (
    REPORT_DIR
    / "spatial_group_splits.csv"
)

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# CONSTANTS
# ============================================================

ID_COL = "ID_POLIGONO"
SPLIT_COL = "CONJUNTO"
TARGET_COL = "RENDIMIENTO_T_HA"
MUNICIPIO_COL = "Municipio"

TRAIN_LABEL = "ENTRENAMIENTO"
PRED_LABEL = "PREDICCION"

META_COLS = [
    ID_COL,
    SPLIT_COL,
    TARGET_COL,
    "Cultivo",
    "Estado",
    MUNICIPIO_COL,
]

SEED = 42


# ============================================================
# METRICS
# ============================================================

def metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    rmse = math.sqrt(
        mean_squared_error(
            y_true,
            y_pred,
        )
    )

    mae = mean_absolute_error(
        y_true,
        y_pred,
    )

    r2 = r2_score(
        y_true,
        y_pred,
    )

    mx = max_error(
        y_true,
        y_pred,
    )

    nonzero = np.abs(y_true) > 1e-12

    if nonzero.any():
        mape = float(
            np.mean(
                np.abs(
                    (
                        y_true[nonzero]
                        - y_pred[nonzero]
                    )
                    / y_true[nonzero]
                )
            )
            * 100
        )
    else:
        mape = float("nan")

    return {
        "rmse": float(rmse),
        "mae": float(mae),
        "r2": float(r2),
        "mape": float(mape),
        "max_error": float(mx),
    }


# ============================================================
# MODEL FACTORY
# ============================================================

def make_model(name):

    if name == "Dummy":
        return DummyRegressor(
            strategy="mean",
        )

    if name == "RandomForest":
        return RandomForestRegressor(
            n_estimators=500,
            max_features=0.8,
            min_samples_leaf=1,
            random_state=SEED,
            n_jobs=-1,
        )

    if name == "ExtraTrees":
        return ExtraTreesRegressor(
            n_estimators=500,
            max_features=0.8,
            min_samples_leaf=1,
            random_state=SEED,
            n_jobs=-1,
        )

    if name == "LightGBM":
        return LGBMRegressor(
            n_estimators=250,
            learning_rate=0.04,
            num_leaves=28,
            max_depth=5,
            min_child_samples=6,
            subsample=0.88,
            colsample_bytree=0.82,
            reg_alpha=0.05,
            reg_lambda=0.80,
            random_state=SEED,
            verbose=-1,
            n_jobs=-1,
        )

    if name == "CatBoost":
        return CatBoostRegressor(
            iterations=450,
            learning_rate=0.04,
            depth=5,
            l2_leaf_reg=3.5,
            random_seed=SEED,
            verbose=0,
            thread_count=-1,
            allow_writing_files=False,
        )

    if name == "XGBoost":
        return XGBRegressor(
            n_estimators=250,
            learning_rate=0.04,
            max_depth=4,
            subsample=0.88,
            colsample_bytree=0.82,
            reg_alpha=0.05,
            reg_lambda=0.80,
            random_state=SEED,
            verbosity=0,
            n_jobs=-1,
            objective="reg:squarederror",
        )

    raise ValueError(
        f"Modelo desconocido: {name}"
    )


MODEL_NAMES = [
    "Dummy",
    "RandomForest",
    "ExtraTrees",
    "LightGBM",
    "CatBoost",
    "XGBoost",
]


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(
    MASTER_CSV
)

train = (
    df.loc[
        df[SPLIT_COL] == TRAIN_LABEL
    ]
    .copy()
    .reset_index(drop=True)
)

hidden = (
    df.loc[
        df[SPLIT_COL] == PRED_LABEL
    ]
    .copy()
    .reset_index(drop=True)
)

assert len(train) == 138
assert len(hidden) == 59
assert hidden[TARGET_COL].isna().all()

feature_cols = [
    c
    for c in train.columns
    if c not in META_COLS
]

assert len(feature_cols) == 39

X = train[
    feature_cols
].astype(float)

y = train[
    TARGET_COL
].astype(float)

competition_splits = pd.read_csv(
    COMPETITION_SPLITS
)

spatial_splits = pd.read_csv(
    SPATIAL_SPLITS
)


# ============================================================
# EVALUATION ENGINE
# ============================================================

def evaluate_family(
    split_name,
    splits_df,
):

    all_predictions = []
    fold_metrics = []

    if split_name == "competition":

        split_keys = list(
            splits_df[
                ["repeat", "fold"]
            ]
            .drop_duplicates()
            .sort_values(
                ["repeat", "fold"]
            )
            .itertuples(
                index=False,
                name=None,
            )
        )

    else:

        split_keys = [
            (None, fold)
            for fold in sorted(
                splits_df[
                    "fold"
                ].unique()
            )
        ]

    for model_name in MODEL_NAMES:

        print(
            "\n"
            + "=" * 72
        )

        print(
            f"{split_name.upper()} | "
            f"{model_name}"
        )

        print(
            "=" * 72
        )

        model_start = time.time()

        model_predictions = []

        for repeat, fold in split_keys:

            if split_name == "competition":

                valid_rows = splits_df.loc[
                    (
                        splits_df[
                            "repeat"
                        ]
                        == repeat
                    )
                    & (
                        splits_df[
                            "fold"
                        ]
                        == fold
                    )
                ]

            else:

                valid_rows = splits_df.loc[
                    splits_df[
                        "fold"
                    ]
                    == fold
                ]

            valid_ids = set(
                valid_rows[
                    ID_COL
                ]
            )

            valid_mask = (
                train[
                    ID_COL
                ]
                .isin(valid_ids)
            )

            train_mask = (
                ~valid_mask
            )

            assert int(
                valid_mask.sum()
            ) == len(
                valid_ids
            )

            assert int(
                train_mask.sum()
                + valid_mask.sum()
            ) == 138

            assert set(
                train.loc[
                    train_mask,
                    ID_COL,
                ]
            ).isdisjoint(
                valid_ids
            )

            model = make_model(
                model_name
            )

            X_train = X.loc[
                train_mask
            ]

            y_train = y.loc[
                train_mask
            ]

            X_valid = X.loc[
                valid_mask
            ]

            y_valid = y.loc[
                valid_mask
            ]

            t0 = time.time()

            model.fit(
                X_train,
                y_train,
            )

            pred = model.predict(
                X_valid
            )

            elapsed = (
                time.time()
                - t0
            )

            fold_result = metrics(
                y_valid,
                pred,
            )

            fold_result.update(
                {
                    "family": split_name,
                    "model": model_name,
                    "repeat": (
                        repeat
                        if repeat is not None
                        else 1
                    ),
                    "fold": int(fold),
                    "train_size": int(
                        train_mask.sum()
                    ),
                    "valid_size": int(
                        valid_mask.sum()
                    ),
                    "fit_predict_seconds": float(
                        elapsed
                    ),
                }
            )

            fold_metrics.append(
                fold_result
            )

            fold_pred_df = pd.DataFrame(
                {
                    "family": split_name,
                    "model": model_name,
                    "repeat": (
                        repeat
                        if repeat is not None
                        else 1
                    ),
                    "fold": int(fold),
                    ID_COL: train.loc[
                        valid_mask,
                        ID_COL,
                    ].to_numpy(),
                    MUNICIPIO_COL: train.loc[
                        valid_mask,
                        MUNICIPIO_COL,
                    ].to_numpy(),
                    "y_true": y_valid.to_numpy(),
                    "y_pred": pred,
                }
            )

            fold_pred_df[
                "error"
            ] = (
                fold_pred_df[
                    "y_true"
                ]
                - fold_pred_df[
                    "y_pred"
                ]
            )

            fold_pred_df[
                "abs_error"
            ] = np.abs(
                fold_pred_df[
                    "error"
                ]
            )

            model_predictions.append(
                fold_pred_df
            )

            print(
                f"repeat="
                f"{repeat if repeat is not None else 1} "
                f"fold={fold} | "
                f"RMSE={fold_result['rmse']:.4f} | "
                f"MAE={fold_result['mae']:.4f}"
            )

        model_predictions = pd.concat(
            model_predictions,
            ignore_index=True,
        )

        all_predictions.append(
            model_predictions
        )

        model_elapsed = (
            time.time()
            - model_start
        )

        print(
            f"Completed {model_name} "
            f"in {model_elapsed:.1f}s"
        )

    all_predictions = pd.concat(
        all_predictions,
        ignore_index=True,
    )

    fold_metrics_df = pd.DataFrame(
        fold_metrics
    )

    summaries = []

    for model_name in MODEL_NAMES:

        preds = all_predictions.loc[
            all_predictions[
                "model"
            ]
            == model_name
        ].copy()

        folds = fold_metrics_df.loc[
            fold_metrics_df[
                "model"
            ]
            == model_name
        ].copy()

        pooled = metrics(
            preds[
                "y_true"
            ],
            preds[
                "y_pred"
            ],
        )

        if split_name == "competition":

            parcel_oof = (
                preds
                .groupby(
                    ID_COL,
                    as_index=False,
                )
                .agg(
                    y_true=(
                        "y_true",
                        "first",
                    ),
                    y_pred=(
                        "y_pred",
                        "mean",
                    ),
                )
            )

            parcel_metrics = metrics(
                parcel_oof[
                    "y_true"
                ],
                parcel_oof[
                    "y_pred"
                ],
            )

        else:

            parcel_metrics = pooled

        summaries.append(
            {
                "family": split_name,
                "model": model_name,

                "oof_rmse": (
                    parcel_metrics[
                        "rmse"
                    ]
                ),
                "oof_mae": (
                    parcel_metrics[
                        "mae"
                    ]
                ),
                "oof_r2": (
                    parcel_metrics[
                        "r2"
                    ]
                ),
                "oof_mape": (
                    parcel_metrics[
                        "mape"
                    ]
                ),
                "oof_max_error": (
                    parcel_metrics[
                        "max_error"
                    ]
                ),

                "pooled_rmse": (
                    pooled[
                        "rmse"
                    ]
                ),

                "fold_rmse_mean": float(
                    folds[
                        "rmse"
                    ].mean()
                ),
                "fold_rmse_std": float(
                    folds[
                        "rmse"
                    ].std(
                        ddof=1
                    )
                ),

                "fold_mae_mean": float(
                    folds[
                        "mae"
                    ].mean()
                ),
                "fold_mae_std": float(
                    folds[
                        "mae"
                    ].std(
                        ddof=1
                    )
                ),

                "n_folds": int(
                    len(folds)
                ),
            }
        )

    summary_df = pd.DataFrame(
        summaries
    ).sort_values(
        "oof_rmse"
    )

    return (
        all_predictions,
        fold_metrics_df,
        summary_df,
    )


# ============================================================
# RUN COMPETITION-LIKE
# ============================================================

(
    competition_predictions,
    competition_fold_metrics,
    competition_summary,
) = evaluate_family(
    "competition",
    competition_splits,
)


# ============================================================
# RUN SPATIAL
# ============================================================

(
    spatial_predictions,
    spatial_fold_metrics,
    spatial_summary,
) = evaluate_family(
    "spatial",
    spatial_splits,
)


# ============================================================
# SAVE
# ============================================================

competition_predictions.to_csv(
    REPORT_DIR
    / "base_oof_predictions_competition.csv",
    index=False,
)

competition_fold_metrics.to_csv(
    REPORT_DIR
    / "base_fold_metrics_competition.csv",
    index=False,
)

competition_summary.to_csv(
    REPORT_DIR
    / "base_model_comparison_competition.csv",
    index=False,
)

spatial_predictions.to_csv(
    REPORT_DIR
    / "base_oof_predictions_spatial.csv",
    index=False,
)

spatial_fold_metrics.to_csv(
    REPORT_DIR
    / "base_fold_metrics_spatial.csv",
    index=False,
)

spatial_summary.to_csv(
    REPORT_DIR
    / "base_model_comparison_spatial.csv",
    index=False,
)


# ============================================================
# CONSOLE SUMMARY
# ============================================================

print(
    "\n"
    + "=" * 90
)

print(
    "COMPETITION-LIKE SUMMARY"
)

print(
    "=" * 90
)

print(
    competition_summary[
        [
            "model",
            "oof_rmse",
            "oof_mae",
            "oof_r2",
            "oof_mape",
            "fold_rmse_mean",
            "fold_rmse_std",
        ]
    ]
    .to_string(
        index=False,
        float_format=lambda x: (
            f"{x:.4f}"
        ),
    )
)


print(
    "\n"
    + "=" * 90
)

print(
    "SPATIAL ROBUSTNESS SUMMARY"
)

print(
    "=" * 90
)

print(
    spatial_summary[
        [
            "model",
            "oof_rmse",
            "oof_mae",
            "oof_r2",
            "oof_mape",
            "fold_rmse_mean",
            "fold_rmse_std",
        ]
    ]
    .to_string(
        index=False,
        float_format=lambda x: (
            f"{x:.4f}"
        ),
    )
)


print(
    "\n[OK] Base model comparison completed."
)

print(
    f"Reports: {REPORT_DIR}"
)

