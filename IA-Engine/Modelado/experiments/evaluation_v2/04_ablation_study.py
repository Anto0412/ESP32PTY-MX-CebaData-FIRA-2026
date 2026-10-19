from pathlib import Path
import json
import math
import time

import numpy as np
import pandas as pd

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

EXPERIMENT_DIR = (
    MODELADO_DIR
    / "experiments"
    / "evaluation_v2"
)

CACHE_DIR = (
    EXPERIMENT_DIR
    / "cache"
    / "ablation"
)

CACHE_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

COMPETITION_SPLITS = (
    REPORT_DIR
    / "competition_like_splits.csv"
)

SPATIAL_SPLITS = (
    REPORT_DIR
    / "spatial_group_splits.csv"
)

BASE_COMP_PRED = (
    REPORT_DIR
    / "base_oof_predictions_competition.csv"
)

BASE_COMP_FOLDS = (
    REPORT_DIR
    / "base_fold_metrics_competition.csv"
)

BASE_SPATIAL_PRED = (
    REPORT_DIR
    / "base_oof_predictions_spatial.csv"
)

BASE_SPATIAL_FOLDS = (
    REPORT_DIR
    / "base_fold_metrics_spatial.csv"
)

OUTPUT_CSV = (
    REPORT_DIR
    / "ablation_results.csv"
)

OUTPUT_JSON = (
    REPORT_DIR
    / "ablation_results.json"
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

MODEL_NAMES = [
    "RandomForest",
    "ExtraTrees",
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

    nonzero = (
        np.abs(y_true)
        > 1e-12
    )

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
        f"Unknown model: {name}"
    )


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

assert set(
    train[ID_COL]
).isdisjoint(
    set(hidden[ID_COL])
)

all_features = [
    c
    for c in train.columns
    if c not in META_COLS
]

assert len(all_features) == 39


NO_COORDS = [
    "lat_centroid",
    "lon_centroid",
]

AMBIGUOUS_PRESOW = [
    "CRC_presiembra",
    "NDTI_presiembra",
    "SAVI_presiembra",
    "MSAVI_presiembra",
]

AGRO_CORE_REMOVE = [
    "AREA_HA",
    *NO_COORDS,
    *AMBIGUOUS_PRESOW,
]


def without(columns, remove):

    remove = set(remove)

    return [
        c
        for c in columns
        if c not in remove
    ]


ABLATIONS = {
    "ALL_FEATURES": (
        all_features
    ),

    "NO_COORDS": without(
        all_features,
        NO_COORDS,
    ),

    "NO_AMBIGUOUS_PRESOW": without(
        all_features,
        AMBIGUOUS_PRESOW,
    ),

    "NO_COORDS_NO_AMBIGUOUS_PRESOW": without(
        all_features,
        NO_COORDS
        + AMBIGUOUS_PRESOW,
    ),

    "AGRO_CORE": without(
        all_features,
        AGRO_CORE_REMOVE,
    ),
}


competition_splits = pd.read_csv(
    COMPETITION_SPLITS
)

spatial_splits = pd.read_csv(
    SPATIAL_SPLITS
)


# ============================================================
# EVALUATION
# ============================================================

def evaluate_new(
    model_name,
    feature_cols,
    family,
):

    X = train[
        feature_cols
    ].astype(float)

    y = train[
        TARGET_COL
    ].astype(float)

    if family == "competition":

        splits_df = (
            competition_splits
        )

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

        splits_df = (
            spatial_splits
        )

        split_keys = [
            (1, int(fold))
            for fold in sorted(
                splits_df[
                    "fold"
                ].unique()
            )
        ]

    prediction_frames = []
    fold_rows = []

    for repeat, fold in split_keys:

        if family == "competition":

            valid_rows = (
                splits_df.loc[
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
            )

        else:

            valid_rows = (
                splits_df.loc[
                    splits_df[
                        "fold"
                    ]
                    == fold
                ]
            )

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

        t0 = time.time()

        model.fit(
            X.loc[
                train_mask
            ],
            y.loc[
                train_mask
            ],
        )

        y_pred = model.predict(
            X.loc[
                valid_mask
            ]
        )

        elapsed = (
            time.time()
            - t0
        )

        y_valid = y.loc[
            valid_mask
        ].to_numpy()

        fold_result = metrics(
            y_valid,
            y_pred,
        )

        fold_rows.append(
            {
                "repeat": int(
                    repeat
                ),
                "fold": int(
                    fold
                ),
                **fold_result,
                "seconds": float(
                    elapsed
                ),
            }
        )

        pred_frame = pd.DataFrame(
            {
                "repeat": int(
                    repeat
                ),
                "fold": int(
                    fold
                ),
                ID_COL: train.loc[
                    valid_mask,
                    ID_COL,
                ].to_numpy(),
                "y_true": y_valid,
                "y_pred": y_pred,
            }
        )

        prediction_frames.append(
            pred_frame
        )

    predictions = pd.concat(
        prediction_frames,
        ignore_index=True,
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

        assert predictions[
            ID_COL
        ].is_unique

    return {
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
        "pooled_max_error": (
            pooled["max_error"]
        ),

        "parcel_avg_rmse": (
            averaged["rmse"]
        ),
        "parcel_avg_mae": (
            averaged["mae"]
        ),
        "parcel_avg_r2": (
            averaged["r2"]
        ),
        "parcel_avg_mape": (
            averaged["mape"]
        ),

        "fold_rmse_mean": float(
            folds["rmse"].mean()
        ),

        "fold_rmse_std": float(
            folds["rmse"].std(
                ddof=1
            )
        ),

        "fold_mae_mean": float(
            folds["mae"].mean()
        ),

        "fold_mae_std": float(
            folds["mae"].std(
                ddof=1
            )
        ),

        "n_folds": int(
            len(folds)
        ),

        "total_seconds": float(
            folds["seconds"].sum()
        ),
    }


# ============================================================
# REUSE EXISTING ALL_FEATURES RESULTS
# ============================================================

base_comp_pred = pd.read_csv(
    BASE_COMP_PRED
)

base_comp_folds = pd.read_csv(
    BASE_COMP_FOLDS
)

base_spatial_pred = pd.read_csv(
    BASE_SPATIAL_PRED
)

base_spatial_folds = pd.read_csv(
    BASE_SPATIAL_FOLDS
)


def reuse_all_features(
    model_name,
    family,
):

    if family == "competition":

        predictions = (
            base_comp_pred.loc[
                base_comp_pred[
                    "model"
                ]
                == model_name
            ]
            .copy()
        )

        folds = (
            base_comp_folds.loc[
                base_comp_folds[
                    "model"
                ]
                == model_name
            ]
            .copy()
        )

    else:

        predictions = (
            base_spatial_pred.loc[
                base_spatial_pred[
                    "model"
                ]
                == model_name
            ]
            .copy()
        )

        folds = (
            base_spatial_folds.loc[
                base_spatial_folds[
                    "model"
                ]
                == model_name
            ]
            .copy()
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

    else:

        averaged = pooled

    return {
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
        "pooled_max_error": (
            pooled["max_error"]
        ),

        "parcel_avg_rmse": (
            averaged["rmse"]
        ),
        "parcel_avg_mae": (
            averaged["mae"]
        ),
        "parcel_avg_r2": (
            averaged["r2"]
        ),
        "parcel_avg_mape": (
            averaged["mape"]
        ),

        "fold_rmse_mean": float(
            folds["rmse"].mean()
        ),

        "fold_rmse_std": float(
            folds["rmse"].std(
                ddof=1
            )
        ),

        "fold_mae_mean": float(
            folds["mae"].mean()
        ),

        "fold_mae_std": float(
            folds["mae"].std(
                ddof=1
            )
        ),

        "n_folds": int(
            len(folds)
        ),

        "total_seconds": float(
            folds[
                "fit_predict_seconds"
            ].sum()
        ),
    }


# ============================================================
# CACHE
# ============================================================

def cache_path(
    ablation,
    model,
    family,
):

    safe = (
        f"{ablation}__"
        f"{model}__"
        f"{family}.json"
    )

    return (
        CACHE_DIR
        / safe
    )


def save_cache(
    path,
    payload,
):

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


def load_cache(path):

    with path.open(
        "r",
        encoding="utf-8",
    ) as f:

        return json.load(f)


# ============================================================
# EXECUTION
# ============================================================

rows = []

total_combinations = (
    len(ABLATIONS)
    * len(MODEL_NAMES)
)

counter = 0

for ablation_name, feature_cols in ABLATIONS.items():

    for model_name in MODEL_NAMES:

        counter += 1

        print(
            "\n"
            + "=" * 84
        )

        print(
            f"[{counter}/{total_combinations}] "
            f"{ablation_name} | "
            f"{model_name}"
        )

        print(
            f"Features: "
            f"{len(feature_cols)}"
        )

        print(
            "=" * 84
        )

        combined = {
            "ablation": (
                ablation_name
            ),
            "feature_count": int(
                len(feature_cols)
            ),
            "model": (
                model_name
            ),
        }

        for family in [
            "competition",
            "spatial",
        ]:

            cache = cache_path(
                ablation_name,
                model_name,
                family,
            )

            if cache.exists():

                payload = load_cache(
                    cache
                )

                result = (
                    payload[
                        "metrics"
                    ]
                )

                print(
                    f"  {family}: "
                    f"CACHE | "
                    f"RMSE="
                    f"{result['pooled_rmse']:.4f}"
                )

            else:

                if (
                    ablation_name
                    == "ALL_FEATURES"
                ):

                    result = (
                        reuse_all_features(
                            model_name,
                            family,
                        )
                    )

                    source = (
                        "reused_base"
                    )

                else:

                    result = (
                        evaluate_new(
                            model_name,
                            feature_cols,
                            family,
                        )
                    )

                    source = (
                        "trained"
                    )

                payload = {
                    "ablation": (
                        ablation_name
                    ),
                    "feature_count": int(
                        len(feature_cols)
                    ),
                    "features": (
                        feature_cols
                    ),
                    "model": (
                        model_name
                    ),
                    "family": (
                        family
                    ),
                    "source": (
                        source
                    ),
                    "metrics": (
                        result
                    ),
                }

                save_cache(
                    cache,
                    payload,
                )

                print(
                    f"  {family}: "
                    f"{source.upper()} | "
                    f"RMSE="
                    f"{result['pooled_rmse']:.4f}"
                )

            prefix = (
                "competition"
                if family
                == "competition"
                else "spatial"
            )

            for key, value in (
                result.items()
            ):

                combined[
                    f"{prefix}_{key}"
                ] = value

        rows.append(
            combined
        )


# ============================================================
# FINAL TABLE
# ============================================================

results = pd.DataFrame(
    rows
)

results = results.sort_values(
    [
        "competition_pooled_rmse",
        "spatial_pooled_rmse",
    ]
).reset_index(
    drop=True
)

results.to_csv(
    OUTPUT_CSV,
    index=False,
)

with OUTPUT_JSON.open(
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        results.to_dict(
            orient="records"
        ),
        f,
        indent=2,
        ensure_ascii=False,
    )


print(
    "\n"
    + "=" * 110
)

print(
    "AGROCEBADA - ABLATION RESULTS"
)

print(
    "=" * 110
)

display_cols = [
    "ablation",
    "feature_count",
    "model",
    "competition_pooled_rmse",
    "competition_pooled_mae",
    "competition_pooled_r2",
    "competition_fold_rmse_std",
    "spatial_pooled_rmse",
    "spatial_pooled_mae",
    "spatial_pooled_r2",
]

print(
    results[
        display_cols
    ]
    .to_string(
        index=False,
        float_format=lambda x: (
            f"{x:.4f}"
        ),
    )
)

print(
    "\nTOP 10 BY COMPETITION-LIKE RMSE"
)

print(
    results[
        display_cols
    ]
    .head(10)
    .to_string(
        index=False,
        float_format=lambda x: (
            f"{x:.4f}"
        ),
    )
)

best = results.iloc[0]

print(
    "\nCURRENT BEST:"
)

print(
    f"  Model:     "
    f"{best['model']}"
)

print(
    f"  Ablation:  "
    f"{best['ablation']}"
)

print(
    f"  Features:  "
    f"{int(best['feature_count'])}"
)

print(
    f"  Competition RMSE: "
    f"{best['competition_pooled_rmse']:.4f}"
)

print(
    f"  Spatial RMSE:     "
    f"{best['spatial_pooled_rmse']:.4f}"
)

print(
    f"\nCSV:  {OUTPUT_CSV}"
)

print(
    f"JSON: {OUTPUT_JSON}"
)

print(
    f"Cache: {CACHE_DIR}"
)

print(
    "\n[OK] Ablation study completed."
)
