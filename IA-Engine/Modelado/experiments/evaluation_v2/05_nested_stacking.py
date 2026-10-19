from pathlib import Path
import json
import math

import numpy as np
import pandas as pd

from sklearn.linear_model import BayesianRidge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    max_error,
)
from sklearn.model_selection import (
    StratifiedKFold,
    GroupKFold,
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

MODELADO_DIR = (
    PROJECT_ROOT
    / "IA-Engine"
    / "Modelado"
)

REPORT_DIR = (
    MODELADO_DIR
    / "reports"
    / "evaluation_v2"
)

CACHE_DIR = (
    MODELADO_DIR
    / "experiments"
    / "evaluation_v2"
    / "cache"
    / "nested_stacking"
)

CACHE_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

COMP_SPLITS = (
    REPORT_DIR
    / "competition_like_splits.csv"
)

SPATIAL_SPLITS = (
    REPORT_DIR
    / "spatial_group_splits.csv"
)

BASE_COMP = (
    REPORT_DIR
    / "base_model_comparison_competition.csv"
)

BASE_SPATIAL = (
    REPORT_DIR
    / "base_model_comparison_spatial.csv"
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

BASE_NAMES = [
    "LightGBM",
    "CatBoost",
    "XGBoost",
]


# ============================================================
# METRICS
# ============================================================

def metrics(y_true, y_pred):

    y_true = np.asarray(
        y_true,
        dtype=float,
    )

    y_pred = np.asarray(
        y_pred,
        dtype=float,
    )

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

    mask = np.abs(y_true) > 1e-12

    mape = float(
        np.mean(
            np.abs(
                (
                    y_true[mask]
                    - y_pred[mask]
                )
                / y_true[mask]
            )
        )
        * 100
    )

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

def make_base(name):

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

    raise ValueError(name)


# ============================================================
# DATA
# ============================================================

df = pd.read_csv(
    MASTER_CSV
)

train = (
    df.loc[
        df[SPLIT_COL]
        == TRAIN_LABEL
    ]
    .copy()
    .reset_index(drop=True)
)

hidden = (
    df.loc[
        df[SPLIT_COL]
        == PRED_LABEL
    ]
    .copy()
    .reset_index(drop=True)
)

assert len(train) == 138
assert len(hidden) == 59
assert hidden[TARGET_COL].isna().all()

features = [
    c
    for c in train.columns
    if c not in META_COLS
]

assert len(features) == 39

X = train[
    features
].astype(float)

y = train[
    TARGET_COL
].astype(float)

groups = train[
    MUNICIPIO_COL
].astype(str)

competition_splits = pd.read_csv(
    COMP_SPLITS
)

spatial_splits = pd.read_csv(
    SPATIAL_SPLITS
)


# ============================================================
# NESTED STACK FIT
# ============================================================

def nested_predict(
    outer_train_idx,
    outer_valid_idx,
    family,
    repeat,
    fold,
):

    X_outer_train = (
        X.iloc[
            outer_train_idx
        ]
        .reset_index(drop=True)
    )

    y_outer_train = (
        y.iloc[
            outer_train_idx
        ]
        .reset_index(drop=True)
    )

    X_outer_valid = (
        X.iloc[
            outer_valid_idx
        ]
        .reset_index(drop=True)
    )

    groups_outer_train = (
        groups.iloc[
            outer_train_idx
        ]
        .reset_index(drop=True)
    )

    n_outer_train = len(
        X_outer_train
    )

    meta_oof = np.full(
        (
            n_outer_train,
            len(BASE_NAMES),
        ),
        np.nan,
        dtype=float,
    )


    # --------------------------------------------------------
    # Inner splits
    # --------------------------------------------------------

    if family == "competition":

        bins = pd.qcut(
            y_outer_train,
            q=5,
            labels=False,
            duplicates="drop",
        ).astype(int)

        min_bin = int(
            bins
            .value_counts()
            .min()
        )

        n_inner = min(
            5,
            min_bin,
        )

        if n_inner < 2:
            raise RuntimeError(
                "Not enough observations "
                "for inner stratified CV."
            )

        inner_cv = StratifiedKFold(
            n_splits=n_inner,
            shuffle=True,
            random_state=(
                SEED
                + int(repeat) * 100
                + int(fold)
            ),
        )

        inner_splits = list(
            inner_cv.split(
                X_outer_train,
                bins,
            )
        )

    else:

        unique_groups = int(
            groups_outer_train.nunique()
        )

        n_inner = min(
            5,
            unique_groups,
        )

        if n_inner < 2:
            raise RuntimeError(
                "Not enough municipalities "
                "for inner GroupKFold."
            )

        inner_cv = GroupKFold(
            n_splits=n_inner
        )

        inner_splits = list(
            inner_cv.split(
                X_outer_train,
                y_outer_train,
                groups=groups_outer_train,
            )
        )


    # --------------------------------------------------------
    # True inner OOF predictions for meta-model
    # --------------------------------------------------------

    for model_position, model_name in enumerate(
        BASE_NAMES
    ):

        for inner_train_idx, inner_valid_idx in inner_splits:

            model = make_base(
                model_name
            )

            model.fit(
                X_outer_train.iloc[
                    inner_train_idx
                ],
                y_outer_train.iloc[
                    inner_train_idx
                ],
            )

            meta_oof[
                inner_valid_idx,
                model_position,
            ] = model.predict(
                X_outer_train.iloc[
                    inner_valid_idx
                ]
            )


    if not np.isfinite(
        meta_oof
    ).all():

        raise RuntimeError(
            "Incomplete inner OOF matrix."
        )


    # --------------------------------------------------------
    # Meta model sees ONLY inner OOF predictions
    # --------------------------------------------------------

    meta_model = BayesianRidge()

    meta_model.fit(
        meta_oof,
        y_outer_train,
    )


    # --------------------------------------------------------
    # Refit base models on complete outer training set
    # --------------------------------------------------------

    outer_base_predictions = []

    for model_name in BASE_NAMES:

        model = make_base(
            model_name
        )

        model.fit(
            X_outer_train,
            y_outer_train,
        )

        outer_base_predictions.append(
            model.predict(
                X_outer_valid
            )
        )


    outer_meta_X = np.column_stack(
        outer_base_predictions
    )

    final_pred = meta_model.predict(
        outer_meta_X
    )

    return (
        final_pred,
        meta_model.coef_,
        float(meta_model.intercept_),
        int(n_inner),
    )


# ============================================================
# CACHE
# ============================================================

def cache_path(
    family,
    repeat,
    fold,
):

    return (
        CACHE_DIR
        / (
            f"{family}__"
            f"r{repeat}__"
            f"f{fold}.json"
        )
    )


def save_json(path, payload):

    with path.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            payload,
            f,
            indent=2,
            ensure_ascii=False,
        )


# ============================================================
# FAMILY EVALUATION
# ============================================================

def evaluate_family(family):

    prediction_rows = []
    fold_rows = []

    if family == "competition":

        split_keys = list(
            competition_splits[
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
            (1, int(fold))
            for fold in sorted(
                spatial_splits[
                    "fold"
                ].unique()
            )
        ]


    for repeat, fold in split_keys:

        cache = cache_path(
            family,
            repeat,
            fold,
        )

        if cache.exists():

            with cache.open(
                "r",
                encoding="utf-8",
            ) as f:

                payload = json.load(
                    f
                )

            print(
                f"{family} "
                f"R{repeat} F{fold} "
                f"| CACHE"
            )

        else:

            if family == "competition":

                fold_definition = (
                    competition_splits.loc[
                        (
                            competition_splits[
                                "repeat"
                            ]
                            == repeat
                        )
                        & (
                            competition_splits[
                                "fold"
                            ]
                            == fold
                        )
                    ]
                )

            else:

                fold_definition = (
                    spatial_splits.loc[
                        spatial_splits[
                            "fold"
                        ]
                        == fold
                    ]
                )

            valid_ids = set(
                fold_definition[
                    ID_COL
                ]
            )

            valid_mask = (
                train[
                    ID_COL
                ]
                .isin(valid_ids)
                .to_numpy()
            )

            train_mask = (
                ~valid_mask
            )

            outer_train_idx = np.flatnonzero(
                train_mask
            )

            outer_valid_idx = np.flatnonzero(
                valid_mask
            )

            assert set(
                train.iloc[
                    outer_train_idx
                ][ID_COL]
            ).isdisjoint(
                set(
                    train.iloc[
                        outer_valid_idx
                    ][ID_COL]
                )
            )

            (
                pred,
                coefs,
                intercept,
                n_inner,
            ) = nested_predict(
                outer_train_idx,
                outer_valid_idx,
                family,
                repeat,
                fold,
            )

            y_true = (
                y.iloc[
                    outer_valid_idx
                ]
                .to_numpy()
            )

            fold_metrics = metrics(
                y_true,
                pred,
            )

            payload = {
                "family": family,
                "repeat": int(repeat),
                "fold": int(fold),
                "inner_folds": int(
                    n_inner
                ),
                "meta_weights": {
                    BASE_NAMES[i]: float(
                        coefs[i]
                    )
                    for i in range(
                        len(BASE_NAMES)
                    )
                },
                "meta_intercept": float(
                    intercept
                ),
                "metrics": fold_metrics,
                "predictions": [
                    {
                        ID_COL: str(
                            train.iloc[
                                idx
                            ][ID_COL]
                        ),
                        MUNICIPIO_COL: str(
                            train.iloc[
                                idx
                            ][MUNICIPIO_COL]
                        ),
                        "y_true": float(
                            y.iloc[
                                idx
                            ]
                        ),
                        "y_pred": float(
                            pred[pos]
                        ),
                    }
                    for pos, idx in enumerate(
                        outer_valid_idx
                    )
                ],
            }

            save_json(
                cache,
                payload,
            )

            print(
                f"{family} "
                f"R{repeat} F{fold} "
                f"| RMSE="
                f"{fold_metrics['rmse']:.4f}"
            )


        fold_metric = (
            payload[
                "metrics"
            ]
        )

        fold_rows.append(
            {
                "family": family,
                "repeat": int(
                    payload["repeat"]
                ),
                "fold": int(
                    payload["fold"]
                ),
                "inner_folds": int(
                    payload[
                        "inner_folds"
                    ]
                ),
                "rmse": float(
                    fold_metric[
                        "rmse"
                    ]
                ),
                "mae": float(
                    fold_metric[
                        "mae"
                    ]
                ),
                "r2": float(
                    fold_metric[
                        "r2"
                    ]
                ),
                "mape": float(
                    fold_metric[
                        "mape"
                    ]
                ),
                "weight_lgb": float(
                    payload[
                        "meta_weights"
                    ][
                        "LightGBM"
                    ]
                ),
                "weight_cat": float(
                    payload[
                        "meta_weights"
                    ][
                        "CatBoost"
                    ]
                ),
                "weight_xgb": float(
                    payload[
                        "meta_weights"
                    ][
                        "XGBoost"
                    ]
                ),
            }
        )

        for row in payload[
            "predictions"
        ]:

            prediction_rows.append(
                {
                    "family": family,
                    "repeat": int(
                        payload[
                            "repeat"
                        ]
                    ),
                    "fold": int(
                        payload[
                            "fold"
                        ]
                    ),
                    **row,
                }
            )


    predictions = pd.DataFrame(
        prediction_rows
    )

    folds = pd.DataFrame(
        fold_rows
    )

    pooled = metrics(
        predictions[
            "y_true"
        ],
        predictions[
            "y_pred"
        ],
    )

    if family == "competition":

        parcel_avg = (
            predictions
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

        averaged = metrics(
            parcel_avg[
                "y_true"
            ],
            parcel_avg[
                "y_pred"
            ],
        )

        assert len(
            predictions
        ) == 414

        assert len(
            parcel_avg
        ) == 138

    else:

        averaged = pooled

        assert len(
            predictions
        ) == 138


    summary = {
        "family": family,

        "pooled_rmse": (
            pooled["rmse"]
        ),
        "pooled_mae": (
            pooled["mae"]
        ),
        "pooled_r2": (
            pooled["r2"]
        ),
        "pooled_mape": (
            pooled["mape"]
        ),

        "parcel_avg_rmse": (
            averaged["rmse"]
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

        "mean_weight_lgb": float(
            folds[
                "weight_lgb"
            ].mean()
        ),

        "mean_weight_cat": float(
            folds[
                "weight_cat"
            ].mean()
        ),

        "mean_weight_xgb": float(
            folds[
                "weight_xgb"
            ].mean()
        ),
    }

    return (
        predictions,
        folds,
        summary,
    )


# ============================================================
# EXECUTE
# ============================================================

(
    comp_predictions,
    comp_folds,
    comp_summary,
) = evaluate_family(
    "competition"
)

(
    spatial_predictions,
    spatial_folds,
    spatial_summary,
) = evaluate_family(
    "spatial"
)


# ============================================================
# SAVE
# ============================================================

comp_predictions.to_csv(
    REPORT_DIR
    / "nested_stacking_oof_competition.csv",
    index=False,
)

comp_folds.to_csv(
    REPORT_DIR
    / "nested_stacking_folds_competition.csv",
    index=False,
)

spatial_predictions.to_csv(
    REPORT_DIR
    / "nested_stacking_oof_spatial.csv",
    index=False,
)

spatial_folds.to_csv(
    REPORT_DIR
    / "nested_stacking_folds_spatial.csv",
    index=False,
)

summary_df = pd.DataFrame(
    [
        comp_summary,
        spatial_summary,
    ]
)

summary_df.to_csv(
    REPORT_DIR
    / "nested_stacking_summary.csv",
    index=False,
)


# ============================================================
# BASELINE COMPARISON
# ============================================================

base_comp = pd.read_csv(
    BASE_COMP
)

base_spatial = pd.read_csv(
    BASE_SPATIAL
)

rf_comp = float(
    base_comp.loc[
        base_comp[
            "model"
        ]
        == "RandomForest",
        "pooled_rmse",
    ].iloc[0]
)

rf_spatial = float(
    base_spatial.loc[
        base_spatial[
            "model"
        ]
        == "RandomForest",
        "oof_rmse",
    ].iloc[0]
)


print(
    "\n"
    + "=" * 84
)

print(
    "CORRECTED NESTED STACKING"
)

print(
    "=" * 84
)

print(
    f"Competition pooled RMSE: "
    f"{comp_summary['pooled_rmse']:.4f}"
)

print(
    f"Competition averaged RMSE: "
    f"{comp_summary['parcel_avg_rmse']:.4f}"
)

print(
    f"Competition MAE: "
    f"{comp_summary['pooled_mae']:.4f}"
)

print(
    f"Competition R2: "
    f"{comp_summary['pooled_r2']:.4f}"
)

print(
    f"Competition fold RMSE std: "
    f"{comp_summary['fold_rmse_std']:.4f}"
)

print(
    f"\nSpatial pooled RMSE: "
    f"{spatial_summary['pooled_rmse']:.4f}"
)

print(
    f"Spatial MAE: "
    f"{spatial_summary['pooled_mae']:.4f}"
)

print(
    f"Spatial R2: "
    f"{spatial_summary['pooled_r2']:.4f}"
)

print(
    "\nMean BayesianRidge weights "
    "(competition):"
)

print(
    f"LightGBM: "
    f"{comp_summary['mean_weight_lgb']:.4f}"
)

print(
    f"CatBoost: "
    f"{comp_summary['mean_weight_cat']:.4f}"
)

print(
    f"XGBoost: "
    f"{comp_summary['mean_weight_xgb']:.4f}"
)


print(
    "\nRANDOM FOREST ALL_FEATURES BASELINE"
)

print(
    f"Competition RMSE: "
    f"{rf_comp:.4f}"
)

print(
    f"Spatial RMSE: "
    f"{rf_spatial:.4f}"
)


delta_comp = (
    comp_summary[
        "pooled_rmse"
    ]
    - rf_comp
)

delta_spatial = (
    spatial_summary[
        "pooled_rmse"
    ]
    - rf_spatial
)


print(
    "\nSTACKING - RANDOM FOREST"
)

print(
    f"Competition delta: "
    f"{delta_comp:+.4f}"
)

print(
    f"Spatial delta: "
    f"{delta_spatial:+.4f}"
)

if delta_comp < 0:

    print(
        "\n[RESULT] Corrected stacking "
        "beats RandomForest on the "
        "primary competition metric."
    )

else:

    print(
        "\n[RESULT] Corrected stacking "
        "does NOT beat RandomForest on "
        "the primary competition metric."
    )


print(
    f"\nCache: {CACHE_DIR}"
)

print(
    "\n[OK] Nested stacking evaluation completed."
)
