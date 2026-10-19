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
from sklearn.model_selection import GroupKFold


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
    / "rf_spatial_tuning"
)

CACHE_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

SPATIAL_SPLITS = (
    REPORT_DIR
    / "spatial_group_splits.csv"
)

BASELINE_CSV = (
    REPORT_DIR
    / "base_model_comparison_spatial.csv"
)

OUTPUT_PRED = (
    REPORT_DIR
    / "rf_tuned_oof_spatial.csv"
)

OUTPUT_FOLDS = (
    REPORT_DIR
    / "rf_tuned_folds_spatial.csv"
)

OUTPUT_SUMMARY = (
    REPORT_DIR
    / "rf_tuned_spatial_summary.json"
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

groups = train[
    MUNICIPIO_COL
].astype(str)

spatial = pd.read_csv(
    SPATIAL_SPLITS
)


# ============================================================
# GRID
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
            "max_features": max_features,
            "min_samples_leaf": min_samples_leaf,
            "max_depth": max_depth,
        }
    )

assert len(PARAM_GRID) == 24


# ============================================================
# JSON
# ============================================================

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


def load_json(path):

    with path.open(
        "r",
        encoding="utf-8",
    ) as f:

        return json.load(f)


# ============================================================
# OUTER SPATIAL CV
# ============================================================

prediction_rows = []
fold_rows = []

fold_ids = sorted(
    spatial[
        "fold"
    ].unique()
)


for fold in fold_ids:

    outer_cache = (
        CACHE_DIR
        / f"outer_f{int(fold)}.json"
    )

    if outer_cache.exists():

        payload = load_json(
            outer_cache
        )

        print(
            f"Outer F{fold} "
            f"| CACHE "
            f"| RMSE="
            f"{payload['outer_metrics']['rmse']:.4f}"
        )

    else:

        valid_definition = (
            spatial.loc[
                spatial["fold"]
                == fold
            ]
        )

        valid_ids = set(
            valid_definition[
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

        g_outer_train = (
            groups.iloc[
                outer_train_idx
            ]
            .reset_index(drop=True)
        )

        X_outer_valid = (
            X.iloc[
                outer_valid_idx
            ]
        )

        y_outer_valid = (
            y.iloc[
                outer_valid_idx
            ]
        )

        outer_train_municipios = set(
            g_outer_train
        )

        outer_valid_municipios = set(
            groups.iloc[
                outer_valid_idx
            ]
        )

        assert (
            outer_train_municipios
            .isdisjoint(
                outer_valid_municipios
            )
        )

        n_groups = int(
            g_outer_train.nunique()
        )

        n_inner = min(
            5,
            n_groups,
        )

        assert n_inner >= 2

        inner_cv = GroupKFold(
            n_splits=n_inner
        )

        inner_splits = list(
            inner_cv.split(
                X_outer_train,
                y_outer_train,
                groups=g_outer_train,
            )
        )

        candidate_results = []

        print(
            "\n"
            + "=" * 80
        )

        print(
            f"OUTER FOLD {fold} | "
            f"Held out: "
            f"{sorted(outer_valid_municipios)}"
        )

        print(
            f"Outer train={len(outer_train_idx)} | "
            f"valid={len(outer_valid_idx)} | "
            f"inner groups={n_groups} | "
            f"inner folds={n_inner}"
        )

        print(
            "=" * 80
        )


        # ----------------------------------------------------
        # Inner grouped tuning
        # ----------------------------------------------------

        for candidate_id, params in enumerate(
            PARAM_GRID,
            start=1,
        ):

            candidate_cache = (
                CACHE_DIR
                / (
                    f"outer_f{int(fold)}"
                    f"__candidate_"
                    f"{candidate_id:02d}.json"
                )
            )

            if candidate_cache.exists():

                candidate_payload = (
                    load_json(
                        candidate_cache
                    )
                )

                candidate_results.append(
                    candidate_payload
                )

                continue

            inner_pred = np.full(
                len(
                    X_outer_train
                ),
                np.nan,
                dtype=float,
            )

            for (
                inner_fold,
                (
                    inner_train_idx,
                    inner_valid_idx,
                ),
            ) in enumerate(
                inner_splits,
                start=1,
            ):

                inner_train_groups = set(
                    g_outer_train.iloc[
                        inner_train_idx
                    ]
                )

                inner_valid_groups = set(
                    g_outer_train.iloc[
                        inner_valid_idx
                    ]
                )

                assert (
                    inner_train_groups
                    .isdisjoint(
                        inner_valid_groups
                    )
                )

                model = (
                    RandomForestRegressor(
                        n_estimators=N_TREES,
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
                        bootstrap=True,
                        random_state=SEED,
                        n_jobs=-1,
                    )
                )

                model.fit(
                    X_outer_train.iloc[
                        inner_train_idx
                    ],
                    y_outer_train.iloc[
                        inner_train_idx
                    ],
                )

                inner_pred[
                    inner_valid_idx
                ] = model.predict(
                    X_outer_train.iloc[
                        inner_valid_idx
                    ]
                )


            assert np.isfinite(
                inner_pred
            ).all()

            inner_result = metrics(
                y_outer_train,
                inner_pred,
            )

            candidate_payload = {
                "candidate_id": int(
                    candidate_id
                ),
                "params": params,
                "inner_folds": int(
                    n_inner
                ),
                "inner_metrics": (
                    inner_result
                ),
            }

            save_json(
                candidate_cache,
                candidate_payload,
            )

            candidate_results.append(
                candidate_payload
            )

            print(
                f"Candidate "
                f"{candidate_id:02d}/24 "
                f"| RMSE="
                f"{inner_result['rmse']:.4f}"
            )


        # ----------------------------------------------------
        # Select best using ONLY inner grouped CV
        # ----------------------------------------------------

        best = min(
            candidate_results,
            key=lambda item: (
                item[
                    "inner_metrics"
                ][
                    "rmse"
                ]
            ),
        )

        best_params = (
            best[
                "params"
            ]
        )


        # ----------------------------------------------------
        # Final outer model
        # ----------------------------------------------------

        final_model = (
            RandomForestRegressor(
                n_estimators=N_TREES,
                max_features=(
                    best_params[
                        "max_features"
                    ]
                ),
                min_samples_leaf=(
                    best_params[
                        "min_samples_leaf"
                    ]
                ),
                max_depth=(
                    best_params[
                        "max_depth"
                    ]
                ),
                bootstrap=True,
                random_state=SEED,
                n_jobs=-1,
            )
        )

        final_model.fit(
            X_outer_train,
            y_outer_train,
        )

        outer_pred = (
            final_model.predict(
                X_outer_valid
            )
        )

        outer_result = metrics(
            y_outer_valid,
            outer_pred,
        )


        payload = {
            "fold": int(
                fold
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

            "train_municipalities": sorted(
                outer_train_municipios
            ),

            "valid_municipalities": sorted(
                outer_valid_municipios
            ),

            "inner_group_count": int(
                n_groups
            ),

            "inner_folds": int(
                n_inner
            ),

            "selected_params": (
                best_params
            ),

            "best_inner_rmse": float(
                best[
                    "inner_metrics"
                ][
                    "rmse"
                ]
            ),

            "outer_metrics": (
                outer_result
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

                for pos, idx in enumerate(
                    outer_valid_idx
                )
            ],
        }

        save_json(
            outer_cache,
            payload,
        )

        print(
            f"\nSELECTED | "
            f"mf="
            f"{best_params['max_features']} "
            f"| leaf="
            f"{best_params['min_samples_leaf']} "
            f"| depth="
            f"{best_params['max_depth']} "
            f"| inner RMSE="
            f"{best['inner_metrics']['rmse']:.4f} "
            f"| OUTER RMSE="
            f"{outer_result['rmse']:.4f}"
        )


    # --------------------------------------------------------
    # Aggregate cached/new fold
    # --------------------------------------------------------

    selected = (
        payload[
            "selected_params"
        ]
    )

    outer_metrics = (
        payload[
            "outer_metrics"
        ]
    )

    fold_rows.append(
        {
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

            "valid_municipalities": (
                " | ".join(
                    payload[
                        "valid_municipalities"
                    ]
                )
            ),

            "inner_folds": int(
                payload[
                    "inner_folds"
                ]
            ),

            "best_inner_rmse": float(
                payload[
                    "best_inner_rmse"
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

assert len(predictions) == 138

assert predictions[
    ID_COL
].is_unique

pooled = metrics(
    predictions[
        "y_true"
    ],
    predictions[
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
        "oof_rmse",
    ].iloc[0]
)

delta = (
    pooled["rmse"]
    - rf_baseline
)


# ============================================================
# FREQUENCIES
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
        "Nested spatial GroupKFold. "
        "Hyperparameters selected using "
        "inner municipality-grouped CV."
    ),

    "features": int(
        len(features)
    ),

    "outer_folds": int(
        len(folds)
    ),

    "grid_candidates": int(
        len(PARAM_GRID)
    ),

    "pooled_metrics": pooled,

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

    "baseline_spatial_rmse": float(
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
    + "=" * 94
)

print(
    "NESTED RANDOM FOREST SPATIAL TUNING"
)

print(
    "=" * 94
)

print(
    folds[
        [
            "fold",
            "valid_size",
            "valid_municipalities",
            "best_inner_rmse",
            "outer_rmse",
            "max_features",
            "min_samples_leaf",
            "max_depth",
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
    "\nSUMMARY"
)

print(
    f"Spatial pooled RMSE:     "
    f"{pooled['rmse']:.4f}"
)

print(
    f"Spatial pooled MAE:      "
    f"{pooled['mae']:.4f}"
)

print(
    f"Spatial pooled R2:       "
    f"{pooled['r2']:.4f}"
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
    f"\nUntuned spatial RF:      "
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
    mf,
    leaf,
    depth,
), count in (
    selection_counter
    .most_common()
):

    print(
        f"{count} folds | "
        f"max_features={mf} | "
        f"leaf={leaf} | "
        f"depth={depth}"
    )


if delta < 0:

    print(
        "\n[RESULT] Spatially nested tuning "
        "improves territorial robustness."
    )

else:

    print(
        "\n[RESULT] Spatially nested tuning "
        "does NOT improve territorial "
        "robustness."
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
    "\n[OK] Nested spatial RF tuning completed."
)
