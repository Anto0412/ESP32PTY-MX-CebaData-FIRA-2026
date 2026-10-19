from pathlib import Path
from itertools import product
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
    / "final_rf_selection"
)

CACHE_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

RANKING_CSV = (
    REPORT_DIR
    / "final_rf_oob_ranking.csv"
)

CONFIG_JSON = (
    REPORT_DIR
    / "final_rf_config.json"
)


# ============================================================
# CONSTANTS
# ============================================================

ID_COL = "ID_POLIGONO"
SPLIT_COL = "CONJUNTO"
TARGET_COL = "RENDIMIENTO_T_HA"

TRAIN_LABEL = "ENTRENAMIENTO"
PRED_LABEL = "PREDICCION"

META_COLS = [
    ID_COL,
    SPLIT_COL,
    TARGET_COL,
    "Cultivo",
    "Estado",
    "Municipio",
]

SEED = 42
N_TREES = 500


# ============================================================
# METRICS
# ============================================================

def metrics(y_true, y_pred):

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

    return {
        "oob_rmse": float(rmse),
        "oob_mae": float(mae),
        "oob_r2": float(r2),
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

assert train[
    TARGET_COL
].notna().all()

assert hidden[
    TARGET_COL
].isna().all()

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
            "min_samples_leaf": (
                min_samples_leaf
            ),
            "max_depth": max_depth,
        }
    )

assert len(PARAM_GRID) == 24


# ============================================================
# CACHE HELPERS
# ============================================================

def cache_path(candidate_id):

    return (
        CACHE_DIR
        / f"candidate_{candidate_id:02d}.json"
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


def load_json(path):

    with path.open(
        "r",
        encoding="utf-8",
    ) as f:

        return json.load(f)


# ============================================================
# FULL-TRAINING OOB SELECTION
# ============================================================

results = []

print("=" * 84)
print("FINAL RANDOM FOREST CONFIGURATION SEARCH")
print("=" * 84)

print(
    f"Training parcels:       {len(train)}"
)

print(
    f"Hidden parcels used:    0"
)

print(
    f"Features:               {len(features)}"
)

print(
    f"Candidates:             {len(PARAM_GRID)}"
)

print()


for candidate_id, params in enumerate(
    PARAM_GRID,
    start=1,
):

    cache = cache_path(
        candidate_id
    )

    if cache.exists():

        payload = load_json(
            cache
        )

        source = "CACHE"

    else:

        model = RandomForestRegressor(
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
            random_state=SEED,
            n_jobs=-1,
        )

        model.fit(
            X,
            y,
        )

        oob_pred = np.asarray(
            model.oob_prediction_,
            dtype=float,
        )

        if not np.isfinite(
            oob_pred
        ).all():

            raise RuntimeError(
                "Non-finite OOB predictions."
            )

        result = metrics(
            y,
            oob_pred,
        )

        payload = {
            "candidate_id": int(
                candidate_id
            ),
            "params": params,
            **result,
        }

        save_json(
            cache,
            payload,
        )

        source = "TRAINED"

    results.append(
        payload
    )

    params_used = (
        payload["params"]
    )

    print(
        f"{candidate_id:02d}/24 "
        f"| {source:7s} "
        f"| RMSE="
        f"{payload['oob_rmse']:.4f} "
        f"| MAE="
        f"{payload['oob_mae']:.4f} "
        f"| mf="
        f"{params_used['max_features']} "
        f"| leaf="
        f"{params_used['min_samples_leaf']} "
        f"| depth="
        f"{params_used['max_depth']}"
    )


# ============================================================
# RANKING
# ============================================================

ranking = pd.DataFrame(
    [
        {
            "candidate_id": (
                row[
                    "candidate_id"
                ]
            ),
            "max_features": (
                row[
                    "params"
                ][
                    "max_features"
                ]
            ),
            "min_samples_leaf": (
                row[
                    "params"
                ][
                    "min_samples_leaf"
                ]
            ),
            "max_depth": (
                row[
                    "params"
                ][
                    "max_depth"
                ]
            ),
            "oob_rmse": (
                row[
                    "oob_rmse"
                ]
            ),
            "oob_mae": (
                row[
                    "oob_mae"
                ]
            ),
            "oob_r2": (
                row[
                    "oob_r2"
                ]
            ),
        }

        for row in results
    ]
)

ranking = (
    ranking
    .sort_values(
        [
            "oob_rmse",
            "oob_mae",
        ]
    )
    .reset_index(
        drop=True
    )
)

ranking[
    "rank"
] = (
    np.arange(
        1,
        len(ranking) + 1,
    )
)

ranking.to_csv(
    RANKING_CSV,
    index=False,
)


best = ranking.iloc[0]

best_config = {
    "model": (
        "RandomForestRegressor"
    ),
    "features": features,
    "feature_count": int(
        len(features)
    ),
    "training_rows": int(
        len(train)
    ),
    "hidden_rows_used": 0,
    "selection_method": (
        "Minimum OOB RMSE on all "
        "138 labeled training parcels. "
        "Generalization performance is "
        "reported separately using "
        "nested cross-validation."
    ),
    "hyperparameters": {
        "n_estimators": (
            N_TREES
        ),
        "bootstrap": True,
        "max_features": float(
            best[
                "max_features"
            ]
        ),
        "min_samples_leaf": int(
            best[
                "min_samples_leaf"
            ]
        ),
        "max_depth": (
            None
            if pd.isna(
                best[
                    "max_depth"
                ]
            )
            else int(
                best[
                    "max_depth"
                ]
            )
        ),
        "random_state": (
            SEED
        ),
        "n_jobs": -1,
    },
    "full_training_oob": {
        "rmse": float(
            best[
                "oob_rmse"
            ]
        ),
        "mae": float(
            best[
                "oob_mae"
            ]
        ),
        "r2": float(
            best[
                "oob_r2"
            ]
        ),
    },
}

save_json(
    CONFIG_JSON,
    best_config,
)


# ============================================================
# CONSOLE SUMMARY
# ============================================================

print(
    "\n"
    + "=" * 84
)

print(
    "TOP 10 FINAL RF CONFIGURATIONS"
)

print(
    "=" * 84
)

print(
    ranking[
        [
            "rank",
            "max_features",
            "min_samples_leaf",
            "max_depth",
            "oob_rmse",
            "oob_mae",
            "oob_r2",
        ]
    ]
    .head(10)
    .to_string(
        index=False,
        float_format=lambda x: (
            f"{x:.4f}"
        ),
    )
)


print(
    "\nSELECTED CONFIGURATION"
)

print(
    f"max_features:      "
    f"{best_config['hyperparameters']['max_features']}"
)

print(
    f"min_samples_leaf:  "
    f"{best_config['hyperparameters']['min_samples_leaf']}"
)

print(
    f"max_depth:         "
    f"{best_config['hyperparameters']['max_depth']}"
)

print(
    f"n_estimators:      "
    f"{best_config['hyperparameters']['n_estimators']}"
)

print(
    f"OOB RMSE:          "
    f"{best_config['full_training_oob']['rmse']:.4f}"
)

print(
    f"OOB MAE:           "
    f"{best_config['full_training_oob']['mae']:.4f}"
)

print(
    f"OOB R2:            "
    f"{best_config['full_training_oob']['r2']:.4f}"
)


print(
    f"\nRanking: {RANKING_CSV}"
)

print(
    f"Config:  {CONFIG_JSON}"
)

print(
    f"Cache:   {CACHE_DIR}"
)

print(
    "\n[OK] Final RF configuration selected."
)
