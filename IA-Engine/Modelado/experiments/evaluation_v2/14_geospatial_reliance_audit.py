from pathlib import Path
import json
import math

import numpy as np
import pandas as pd

from scipy.stats import (
    pearsonr,
    spearmanr,
)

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

CONFIG_JSON = (
    REPORT_DIR
    / "final_rf_config.json"
)

COMP_SPLITS = (
    REPORT_DIR
    / "competition_like_splits.csv"
)

SPATIAL_SPLITS = (
    REPORT_DIR
    / "spatial_group_splits.csv"
)

OUTPUT_RESULTS = (
    REPORT_DIR
    / "geospatial_reliance_results.csv"
)

OUTPUT_MUNICIPALITIES = (
    REPORT_DIR
    / "geospatial_municipality_summary.csv"
)

OUTPUT_JSON = (
    REPORT_DIR
    / "geospatial_reliance_audit.json"
)


# ============================================================
# CONSTANTS
# ============================================================

ID_COL = "ID_POLIGONO"
TARGET_COL = "RENDIMIENTO_T_HA"
SPLIT_COL = "CONJUNTO"
MUNICIPIO_COL = "Municipio"

TRAIN_LABEL = "ENTRENAMIENTO"
PRED_LABEL = "PREDICCION"


# ============================================================
# HELPERS
# ============================================================

def metrics(y_true, y_pred):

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
# LOAD CONFIG
# ============================================================

with CONFIG_JSON.open(
    "r",
    encoding="utf-8",
) as f:

    config = json.load(f)

all_features = list(
    config["features"]
)

params = dict(
    config["hyperparameters"]
)

assert len(all_features) == 39

coordinate_features = [
    "lat_centroid",
    "lon_centroid",
]

no_coord_features = [
    f
    for f in all_features
    if f not in coordinate_features
]

assert len(no_coord_features) == 37


FEATURE_SETS = {
    "FULL_39": all_features,
    "NO_COORDS_37": no_coord_features,
    "COORDS_ONLY": coordinate_features,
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

competition_splits = pd.read_csv(
    COMP_SPLITS
)

spatial_splits = pd.read_csv(
    SPATIAL_SPLITS
)

y = train[
    TARGET_COL
].astype(float)


# ============================================================
# CORRELATIONS
# ============================================================

correlations = {}

for feature in coordinate_features:

    values = train[
        feature
    ].astype(float)

    pearson = pearsonr(
        values,
        y,
    )

    spearman = spearmanr(
        values,
        y,
    )

    correlations[
        feature
    ] = {
        "pearson_r": float(
            pearson.statistic
        ),
        "pearson_p": float(
            pearson.pvalue
        ),
        "spearman_rho": float(
            spearman.statistic
        ),
        "spearman_p": float(
            spearman.pvalue
        ),
    }


# ============================================================
# GEOGRAPHIC RANGE
# ============================================================

range_report = {}

for feature in coordinate_features:

    train_values = train[
        feature
    ].astype(float)

    hidden_values = hidden[
        feature
    ].astype(float)

    range_report[
        feature
    ] = {
        "train_min": float(
            train_values.min()
        ),
        "train_max": float(
            train_values.max()
        ),
        "hidden_min": float(
            hidden_values.min()
        ),
        "hidden_max": float(
            hidden_values.max()
        ),
        "hidden_below_train_count": int(
            (
                hidden_values
                < train_values.min()
            ).sum()
        ),
        "hidden_above_train_count": int(
            (
                hidden_values
                > train_values.max()
            ).sum()
        ),
    }


# ============================================================
# MUNICIPALITY SUMMARY
# ============================================================

municipality_summary = (
    train
    .groupby(
        MUNICIPIO_COL,
        as_index=False,
    )
    .agg(
        n=(
            ID_COL,
            "count",
        ),
        yield_mean=(
            TARGET_COL,
            "mean",
        ),
        yield_std=(
            TARGET_COL,
            "std",
        ),
        lon_mean=(
            "lon_centroid",
            "mean",
        ),
        lon_min=(
            "lon_centroid",
            "min",
        ),
        lon_max=(
            "lon_centroid",
            "max",
        ),
        lat_mean=(
            "lat_centroid",
            "mean",
        ),
    )
    .sort_values(
        "yield_mean",
        ascending=False,
    )
)

municipality_summary.to_csv(
    OUTPUT_MUNICIPALITIES,
    index=False,
)


# ============================================================
# MODEL FACTORY
# ============================================================

def make_model():

    return RandomForestRegressor(
        n_estimators=int(
            params[
                "n_estimators"
            ]
        ),
        bootstrap=True,
        max_features=float(
            params[
                "max_features"
            ]
        ),
        min_samples_leaf=int(
            params[
                "min_samples_leaf"
            ]
        ),
        max_depth=(
            None
            if params[
                "max_depth"
            ] is None
            else int(
                params[
                    "max_depth"
                ]
            )
        ),
        random_state=int(
            params[
                "random_state"
            ]
        ),
        n_jobs=-1,
    )


# ============================================================
# EVALUATION
# ============================================================

def evaluate(
    feature_set_name,
    feature_cols,
    family,
):

    X = train[
        feature_cols
    ].astype(float)

    prediction_rows = []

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

        split_table = (
            competition_splits
        )

    else:

        split_keys = [
            (
                1,
                int(fold),
            )
            for fold in sorted(
                spatial_splits[
                    "fold"
                ].unique()
            )
        ]

        split_table = (
            spatial_splits
        )


    for repeat, fold in split_keys:

        if family == "competition":

            definition = (
                split_table.loc[
                    (
                        split_table[
                            "repeat"
                        ]
                        == repeat
                    )
                    & (
                        split_table[
                            "fold"
                        ]
                        == fold
                    )
                ]
            )

        else:

            definition = (
                split_table.loc[
                    split_table[
                        "fold"
                    ]
                    == fold
                ]
            )

        valid_ids = set(
            definition[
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

        model = make_model()

        model.fit(
            X.loc[
                train_mask
            ],
            y.loc[
                train_mask
            ],
        )

        pred = model.predict(
            X.loc[
                valid_mask
            ]
        )

        for idx, yt, yp in zip(
            train.loc[
                valid_mask,
                ID_COL,
            ].to_numpy(),
            y.loc[
                valid_mask
            ].to_numpy(),
            pred,
        ):

            prediction_rows.append(
                {
                    "repeat": int(
                        repeat
                    ),
                    "fold": int(
                        fold
                    ),
                    ID_COL: idx,
                    "y_true": float(
                        yt
                    ),
                    "y_pred": float(
                        yp
                    ),
                }
            )


    predictions = pd.DataFrame(
        prediction_rows
    )

    pooled = metrics(
        predictions[
            "y_true"
        ],
        predictions[
            "y_pred"
        ],
    )

    return {
        "feature_set": (
            feature_set_name
        ),
        "feature_count": int(
            len(feature_cols)
        ),
        "family": family,
        "prediction_count": int(
            len(predictions)
        ),
        **pooled,
    }


results = []

for feature_set_name, cols in (
    FEATURE_SETS.items()
):

    print(
        f"Evaluating "
        f"{feature_set_name} "
        f"({len(cols)} features)..."
    )

    results.append(
        evaluate(
            feature_set_name,
            cols,
            "competition",
        )
    )

    results.append(
        evaluate(
            feature_set_name,
            cols,
            "spatial",
        )
    )


results_df = pd.DataFrame(
    results
)

results_df.to_csv(
    OUTPUT_RESULTS,
    index=False,
)


# ============================================================
# DERIVED COMPARISONS
# ============================================================

def value(
    feature_set,
    family,
    metric,
):

    return float(
        results_df.loc[
            (
                results_df[
                    "feature_set"
                ]
                == feature_set
            )
            & (
                results_df[
                    "family"
                ]
                == family
            ),
            metric,
        ].iloc[0]
    )


full_comp = value(
    "FULL_39",
    "competition",
    "rmse",
)

no_coord_comp = value(
    "NO_COORDS_37",
    "competition",
    "rmse",
)

coords_comp = value(
    "COORDS_ONLY",
    "competition",
    "rmse",
)

full_spatial = value(
    "FULL_39",
    "spatial",
    "rmse",
)

no_coord_spatial = value(
    "NO_COORDS_37",
    "spatial",
    "rmse",
)

coords_spatial = value(
    "COORDS_ONLY",
    "spatial",
    "rmse",
)


audit = {
    "correlations": correlations,
    "coordinate_ranges": (
        range_report
    ),
    "models": (
        results_df.to_dict(
            orient="records"
        )
    ),
    "comparison": {
        "competition_full_rmse": (
            full_comp
        ),
        "competition_no_coords_rmse": (
            no_coord_comp
        ),
        "competition_coords_only_rmse": (
            coords_comp
        ),
        "competition_cost_remove_coords": float(
            no_coord_comp
            - full_comp
        ),
        "spatial_full_rmse": (
            full_spatial
        ),
        "spatial_no_coords_rmse": (
            no_coord_spatial
        ),
        "spatial_coords_only_rmse": (
            coords_spatial
        ),
        "spatial_cost_remove_coords": float(
            no_coord_spatial
            - full_spatial
        ),
    },
    "interpretation_guardrail": (
        "Coordinates are evaluated as "
        "predictive proxies only. This "
        "audit does not establish causal "
        "effects of latitude or longitude "
        "on barley yield."
    ),
}

with OUTPUT_JSON.open(
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        audit,
        f,
        indent=2,
        ensure_ascii=False,
    )


# ============================================================
# CONSOLE
# ============================================================

print(
    "\n"
    + "=" * 94
)

print(
    "AGROCEBADA GEOSPATIAL RELIANCE AUDIT"
)

print(
    "=" * 94
)


print(
    "\nCOORDINATE CORRELATIONS WITH YIELD"
)

for feature, values in (
    correlations.items()
):

    print(
        f"{feature}: "
        f"Pearson r="
        f"{values['pearson_r']:+.4f} "
        f"| Spearman rho="
        f"{values['spearman_rho']:+.4f}"
    )


print(
    "\nTRAIN VS HIDDEN GEOGRAPHIC RANGE"
)

for feature, values in (
    range_report.items()
):

    print(
        f"{feature}: "
        f"TRAIN "
        f"[{values['train_min']:.4f}, "
        f"{values['train_max']:.4f}] "
        f"| HIDDEN "
        f"[{values['hidden_min']:.4f}, "
        f"{values['hidden_max']:.4f}] "
        f"| below="
        f"{values['hidden_below_train_count']} "
        f"| above="
        f"{values['hidden_above_train_count']}"
    )


print(
    "\nMODEL COMPARISON"
)

print(
    results_df[
        [
            "feature_set",
            "feature_count",
            "family",
            "rmse",
            "mae",
            "r2",
        ]
    ]
    .sort_values(
        [
            "family",
            "rmse",
        ]
    )
    .to_string(
        index=False,
        float_format=lambda x: (
            f"{x:.4f}"
        ),
    )
)


print(
    "\nCOORDINATE REMOVAL COST"
)

print(
    f"Competition RMSE delta: "
    f"{no_coord_comp-full_comp:+.4f}"
)

print(
    f"Spatial RMSE delta:     "
    f"{no_coord_spatial-full_spatial:+.4f}"
)


print(
    "\nCOORDS-ONLY PERFORMANCE"
)

print(
    f"Competition RMSE: "
    f"{coords_comp:.4f}"
)

print(
    f"Spatial RMSE:     "
    f"{coords_spatial:.4f}"
)


print(
    "\nMUNICIPALITY SUMMARY"
)

print(
    municipality_summary[
        [
            MUNICIPIO_COL,
            "n",
            "yield_mean",
            "lon_mean",
            "lat_mean",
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
    f"\nResults:      "
    f"{OUTPUT_RESULTS}"
)

print(
    f"Municipality: "
    f"{OUTPUT_MUNICIPALITIES}"
)

print(
    f"Audit JSON:   "
    f"{OUTPUT_JSON}"
)

print(
    "\n[OK] Geospatial reliance audit completed."
)
