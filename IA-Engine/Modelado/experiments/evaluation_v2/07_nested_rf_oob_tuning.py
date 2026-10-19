from pathlib import Path
from itertools import product
from collections import Counter
import json
import math

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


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
    / "rf_oob_tuning"
)

CACHE_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

SPLITS_CSV = (
    REPORT_DIR
    / "competition_like_splits.csv"
)

BASELINE_CSV = (
    REPORT_DIR
    / "base_model_comparison_competition.csv"
)

OUTPUT_PRED = (
    REPORT_DIR
    / "rf_tuned_oof_competition.csv"
)

OUTPUT_FOLDS = (
    REPORT_DIR
    / "rf_tuned_folds_competition.csv"
)

OUTPUT_SUMMARY = (
    REPORT_DIR
    / "rf_tuned_summary.json"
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

BASE_SEED = 42
N_TREES = 500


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

    return {
        "rmse": float(
            math.sqrt(
                mean_squared_error(
                    y_true,
                    y_pred,
                )
            )
        ),
        "mae": float(
            mean_absolute_error(
                y_true,
                y_pred,
            )
        ),
        "r2": float(
            r2_score(
                y_true,
                y_pred,
            )
        ),
    }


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

splits = pd.read_csv(
    SPLITS_CSV
)


# ============================================================
# PARAMETER GRID
# ============================================================

PARAM_GRID = []

for (
    max_features,
    min_samples_leaf,
    max_depth,
) in product(
    [
        0.50,
        0.70,
        0.80,
        1.00,
    ],
    [
        1,
        2,
        3,
    ],
    [
        None,
        8,
    ],
):

    PARAM_GRID.append(
        {
            "max_features": (
                max_features
            ),
            "min_samples_leaf": (
                min_samples_leaf
            ),
            "max_depth": (
                max_depth
            ),
        }
    )

assert len(PARAM_GRID) == 24


# ============================================================
# CACHE
# ============================================================

def cache_path(
    repeat,
    fold,
):

    return (
        CACHE_DIR
        / f"r{repeat}_f{fold}.json"
    )


def save_json(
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


# ============================================================
# OUTER CV
# ============================================================

prediction_rows = []
fold_rows = []

split_keys = list(
    splits[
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


for repeat, fold in split_keys:

    cache = cache_path(
        repeat,
        fold,
    )

    if cache.exists():

        with cache.open(
            "r",
            encoding="utf-8",
        ) as f:

            payload = json.load(f)

        print(
            f"R{repeat} F{fold} "
            f"| CACHE "
            f"| RMSE="
            f"{payload['outer_metrics']['rmse']:.4f}"
        )

    else:

        valid_rows = splits.loc[
            (
                splits["repeat"]
                == repeat
            )
            & (
                splits["fold"]
                == fold
            )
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
            .to_numpy()
        )

        train_mask = (
            ~valid_mask
        )

        outer_train_idx = (
            np.flatnonzero(
                train_mask
            )
        )

        outer_valid_idx = (
            np.flatnonzero(
                valid_mask
            )
        )

        X_train = X.iloc[
            outer_train_idx
        ]

        y_train = y.iloc[
            outer_train_idx
        ]

        X_valid = X.iloc[
            outer_valid_idx
        ]

        y_valid = y.iloc[
            outer_valid_idx
        ]

        seed = (
            BASE_SEED
            + int(repeat) * 100
            + int(fold)
        )

        best_rmse = float(
            "inf"
        )

        best_params = None
        best_model = None

        tuning_results = []

        for candidate_id, params in enumerate(
            PARAM_GRID,
            start=1,
        ):

            model = (
                RandomForestRegressor(
                    n_estimators=N_TREES,
                    bootstrap=True,
                    oob_score=True,
                    max_features=(
                        params[
                            "max_features"
                        ]
                    ),
                    min_samples_leaf=(
                        params[
                            "min_samples_leaf"
                        ]
                    ),
                    max_depth=(
                        params[
                            "max_depth"
                        ]
                    ),
                    random_state=seed,
                    n_jobs=-1,
                )
            )

            model.fit(
                X_train,
                y_train,
            )

            oob_pred = np.asarray(
                model.oob_prediction_,
                dtype=float,
            )

            if not np.isfinite(
                oob_pred
            ).all():

                raise RuntimeError(
                    "Non-finite OOB "
                    "predictions detected."
                )

            oob_result = metrics(
                y_train,
                oob_pred,
            )

            tuning_results.append(
                {
                    "candidate_id": int(
                        candidate_id
                    ),
                    "params": params,
                    "oob_rmse": float(
                        oob_result["rmse"]
                    ),
                    "oob_mae": float(
                        oob_result["mae"]
                    ),
                    "oob_r2": float(
                        oob_result["r2"]
                    ),
                }
            )

            if (
                oob_result["rmse"]
                < best_rmse
            ):

                best_rmse = float(
                    oob_result[
                        "rmse"
                    ]
                )

                best_params = dict(
                    params
                )

                best_model = model


        assert best_model is not None
        assert best_params is not None

        outer_pred = (
            best_model.predict(
                X_valid
            )
        )

        outer_result = metrics(
            y_valid,
            outer_pred,
        )

        payload = {
            "repeat": int(
                repeat
            ),
            "fold": int(
                fold
            ),
            "seed": int(
                seed
            ),
            "train_size": int(
                len(
                    outer_train_idx
                )
            ),
            "valid_size": int(
                len(
                    outer_valid_idx
                )
            ),
            "selected_params": (
                best_params
            ),
            "best_oob_rmse": float(
                best_rmse
            ),
            "outer_metrics": (
                outer_result
            ),
            "tuning_results": (
                tuning_results
            ),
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
                        outer_pred[pos]
                    ),
                }
                for pos, idx
                in enumerate(
                    outer_valid_idx
                )
            ],
        }

        save_json(
            cache,
            payload,
        )

        print(
            f"R{repeat} F{fold} "
            f"| OOB="
            f"{best_rmse:.4f} "
            f"| OUTER="
            f"{outer_result['rmse']:.4f} "
            f"| mf="
            f"{best_params['max_features']} "
            f"| leaf="
            f"{best_params['min_samples_leaf']} "
            f"| depth="
            f"{best_params['max_depth']}"
        )


    outer_metrics = (
        payload[
            "outer_metrics"
        ]
    )

    selected = (
        payload[
            "selected_params"
        ]
    )

    fold_rows.append(
        {
            "repeat": int(
                payload["repeat"]
            ),
            "fold": int(
                payload["fold"]
            ),
            "train_size": int(
                payload[
                    "train_size"
                ]
            ),
            "valid_size": int(
                payload[
                    "valid_size"
                ]
            ),
            "best_oob_rmse": float(
                payload[
                    "best_oob_rmse"
                ]
            ),
            "outer_rmse": float(
                outer_metrics[
                    "rmse"
                ]
            ),
            "outer_mae": float(
                outer_metrics[
                    "mae"
                ]
            ),
            "outer_r2": float(
                outer_metrics[
                    "r2"
                ]
            ),
            "max_features": (
                selected[
                    "max_features"
                ]
            ),
            "min_samples_leaf": int(
                selected[
                    "min_samples_leaf"
                ]
            ),
            "max_depth": (
                selected[
                    "max_depth"
                ]
            ),
        }
    )

    for row in payload[
        "predictions"
    ]:

        prediction_rows.append(
            {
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


# ============================================================
# AGGREGATE
# ============================================================

predictions = pd.DataFrame(
    prediction_rows
)

folds = pd.DataFrame(
    fold_rows
)

assert len(predictions) == 414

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

assert len(parcel_avg) == 138

pooled = metrics(
    predictions[
        "y_true"
    ],
    predictions[
        "y_pred"
    ],
)

averaged = metrics(
    parcel_avg[
        "y_true"
    ],
    parcel_avg[
        "y_pred"
    ],
)


# ============================================================
# BASELINE
# ============================================================

baseline = pd.read_csv(
    BASELINE_CSV
)

rf_baseline = float(
    baseline.loc[
        baseline[
            "model"
        ]
        == "RandomForest",
        "pooled_rmse",
    ].iloc[0]
)

delta = (
    pooled["rmse"]
    - rf_baseline
)


# ============================================================
# SELECTION FREQUENCIES
# ============================================================

selection_counter = Counter()

for row in fold_rows:

    key = (
        row[
            "max_features"
        ],
        row[
            "min_samples_leaf"
        ],
        row[
            "max_depth"
        ],
    )

    selection_counter[
        key
    ] += 1


# ============================================================
# SAVE
# ============================================================

predictions.to_csv(
    OUTPUT_PRED,
    index=False,
)

folds.to_csv(
    OUTPUT_FOLDS,
    index=False,
)

summary = {
    "method": (
        "Nested outer CV with "
        "RandomForest OOB hyperparameter "
        "selection inside each outer "
        "training fold."
    ),
    "features": int(
        len(features)
    ),
    "n_outer_folds": int(
        len(folds)
    ),
    "grid_candidates": int(
        len(PARAM_GRID)
    ),
    "trees_per_candidate": int(
        N_TREES
    ),
    "pooled_metrics": pooled,
    "parcel_averaged_metrics": (
        averaged
    ),
    "fold_rmse_mean": float(
        folds[
            "outer_rmse"
        ].mean()
    ),
    "fold_rmse_std": float(
        folds[
            "outer_rmse"
        ].std(
            ddof=1
        )
    ),
    "baseline_rf_rmse": float(
        rf_baseline
    ),
    "delta_vs_baseline": float(
        delta
    ),
}

save_json(
    OUTPUT_SUMMARY,
    summary,
)


# ============================================================
# CONSOLE
# ============================================================

print(
    "\n"
    + "=" * 88
)

print(
    "NESTED RANDOM FOREST OOB TUNING"
)

print(
    "=" * 88
)

print(
    f"Outer predictions:       "
    f"{len(predictions)}"
)

print(
    f"Grid candidates/fold:    "
    f"{len(PARAM_GRID)}"
)

print(
    f"Competition pooled RMSE: "
    f"{pooled['rmse']:.4f}"
)

print(
    f"Competition pooled MAE:  "
    f"{pooled['mae']:.4f}"
)

print(
    f"Competition pooled R2:   "
    f"{pooled['r2']:.4f}"
)

print(
    f"Parcel-averaged RMSE:    "
    f"{averaged['rmse']:.4f}"
)

print(
    f"Fold RMSE mean:          "
    f"{folds['outer_rmse'].mean():.4f}"
)

print(
    f"Fold RMSE std:           "
    f"{folds['outer_rmse'].std(ddof=1):.4f}"
)

print(
    f"\nUntuned RF baseline:     "
    f"{rf_baseline:.4f}"
)

print(
    f"Tuned - baseline delta:  "
    f"{delta:+.4f}"
)


print(
    "\nSELECTED PARAMETER FREQUENCIES"
)

for (
    max_features,
    leaf,
    depth,
), count in (
    selection_counter
    .most_common()
):

    print(
        f"{count:2d} folds | "
        f"max_features="
        f"{max_features} | "
        f"leaf={leaf} | "
        f"depth={depth}"
    )


if delta < 0:

    print(
        "\n[RESULT] Nested tuning "
        "improves the primary metric."
    )

else:

    print(
        "\n[RESULT] Nested tuning "
        "does NOT improve the "
        "primary metric."
    )


print(
    f"\nPredictions: {OUTPUT_PRED}"
)

print(
    f"Folds:       {OUTPUT_FOLDS}"
)

print(
    f"Summary:     {OUTPUT_SUMMARY}"
)

print(
    f"Cache:       {CACHE_DIR}"
)

print(
    "\n[OK] Nested RF tuning completed."
)
