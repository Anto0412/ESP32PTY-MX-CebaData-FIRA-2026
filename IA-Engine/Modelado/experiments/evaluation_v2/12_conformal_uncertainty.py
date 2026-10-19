from pathlib import Path
import json
import math

import joblib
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

PRED_DIR = (
    MODELADO_DIR
    / "predictions"
    / "final_v2"
)

MODEL_PATH = (
    MODELADO_DIR
    / "models"
    / "final_v2"
    / "random_forest_agrocebada_v2.joblib"
)

CONFIG_JSON = (
    REPORT_DIR
    / "final_rf_config.json"
)

SPLITS_CSV = (
    REPORT_DIR
    / "competition_like_splits.csv"
)

MANIFEST_JSON = (
    REPORT_DIR
    / "final_model_manifest.json"
)

OOF_CSV = (
    REPORT_DIR
    / "final_rf_fixed_oof_for_uncertainty.csv"
)

REPORT_JSON = (
    REPORT_DIR
    / "conformal_uncertainty_report.json"
)

INTERVAL_CSV = (
    PRED_DIR
    / "predicciones_59_rf_v2_con_intervalos.csv"
)


# ============================================================
# CONSTANTS
# ============================================================

ID_COL = "ID_POLIGONO"
TARGET_COL = "RENDIMIENTO_T_HA"
SPLIT_COL = "CONJUNTO"

TRAIN_LABEL = "ENTRENAMIENTO"
PRED_LABEL = "PREDICCION"

ALPHA = 0.10
TARGET_COVERAGE = 0.90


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
# LOAD CONFIG + MODEL
# ============================================================

with CONFIG_JSON.open(
    "r",
    encoding="utf-8",
) as f:

    config = json.load(f)

bundle = joblib.load(
    MODEL_PATH
)

final_model = bundle[
    "model"
]

features = list(
    config[
        "features"
    ]
)

params = dict(
    config[
        "hyperparameters"
    ]
)

assert len(features) == 39


# ============================================================
# LOAD DATA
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

splits = pd.read_csv(
    SPLITS_CSV
)

assert len(train) == 138
assert len(hidden) == 59

assert train[
    TARGET_COL
].notna().all()

assert hidden[
    TARGET_COL
].isna().all()


X = train[
    features
].astype(float)

y = train[
    TARGET_COL
].astype(float)

X_hidden = hidden[
    features
].astype(float)


# ============================================================
# FIXED-CONFIG OOF PREDICTIONS
# ============================================================

rows = []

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

    valid_definition = (
        splits.loc[
            (
                splits["repeat"]
                == repeat
            )
            & (
                splits["fold"]
                == fold
            )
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

    model = RandomForestRegressor(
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

    y_true = y.loc[
        valid_mask
    ].to_numpy()

    ids = train.loc[
        valid_mask,
        ID_COL,
    ].to_numpy()

    for idx, yt, yp in zip(
        ids,
        y_true,
        pred,
    ):

        rows.append(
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
                "residual": float(
                    yt - yp
                ),
                "abs_residual": float(
                    abs(
                        yt - yp
                    )
                ),
            }
        )


oof = pd.DataFrame(
    rows
)

assert len(oof) == 414

assert (
    oof[
        ID_COL
    ]
    .value_counts()
    == 3
).all()

oof.to_csv(
    OOF_CSV,
    index=False,
)


# ============================================================
# FIXED CONFIG DIAGNOSTICS
# ============================================================

pooled_metrics = metrics(
    oof[
        "y_true"
    ],
    oof[
        "y_pred"
    ],
)

parcel_avg = (
    oof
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
    parcel_avg[
        "y_true"
    ],
    parcel_avg[
        "y_pred"
    ],
)


# ============================================================
# CONFORMAL CALIBRATION
# ============================================================
#
# Calibrate ONLY on repeat 1 so every parcel contributes one
# unique OOF residual to the conformal quantile.
# ============================================================

calib = (
    oof.loc[
        oof[
            "repeat"
        ]
        == 1
    ]
    .copy()
)

assert len(calib) == 138
assert calib[ID_COL].is_unique

residuals = np.sort(
    calib[
        "abs_residual"
    ].to_numpy(
        dtype=float
    )
)

n_cal = len(
    residuals
)

k = int(
    math.ceil(
        (
            n_cal + 1
        )
        * (
            1 - ALPHA
        )
    )
)

k = min(
    max(
        k,
        1,
    ),
    n_cal,
)

q90 = float(
    residuals[
        k - 1
    ]
)


# Calibration inclusion
calibration_coverage = float(
    np.mean(
        calib[
            "abs_residual"
        ].to_numpy()
        <= q90
    )
)


# ============================================================
# REPEAT 2/3 STABILITY DIAGNOSTIC
# ============================================================

diagnostic_rows = []

for repeat in [
    2,
    3,
]:

    test_repeat = (
        oof.loc[
            oof[
                "repeat"
            ]
            == repeat
        ]
        .copy()
    )

    coverage = float(
        np.mean(
            test_repeat[
                "abs_residual"
            ].to_numpy()
            <= q90
        )
    )

    diagnostic_rows.append(
        {
            "repeat": int(
                repeat
            ),
            "coverage": (
                coverage
            ),
            "count": int(
                len(
                    test_repeat
                )
            ),
        }
    )


diagnostic = pd.DataFrame(
    diagnostic_rows
)

combined_diagnostic = (
    oof.loc[
        oof[
            "repeat"
        ].isin(
            [
                2,
                3,
            ]
        )
    ]
)

combined_coverage = float(
    np.mean(
        combined_diagnostic[
            "abs_residual"
        ].to_numpy()
        <= q90
    )
)


# ============================================================
# FINAL HIDDEN INTERVALS
# ============================================================

hidden_pred = np.asarray(
    final_model.predict(
        X_hidden
    ),
    dtype=float,
)

assert len(hidden_pred) == 59

lower = (
    hidden_pred
    - q90
)

upper = (
    hidden_pred
    + q90
)

intervals = pd.DataFrame(
    {
        ID_COL: hidden[
            ID_COL
        ].to_numpy(),

        "RENDIMIENTO_T_HA_PRED": (
            hidden_pred
        ),

        "LIM_INF_90": (
            lower
        ),

        "LIM_SUP_90": (
            upper
        ),

        "ANCHO_INTERVALO_90": (
            upper
            - lower
        ),
    }
)


assert len(intervals) == 59

assert (
    intervals[
        "LIM_INF_90"
    ]
    <= intervals[
        "RENDIMIENTO_T_HA_PRED"
    ]
).all()

assert (
    intervals[
        "RENDIMIENTO_T_HA_PRED"
    ]
    <= intervals[
        "LIM_SUP_90"
    ]
).all()


intervals.to_csv(
    INTERVAL_CSV,
    index=False,
    float_format="%.4f",
)


# ============================================================
# REPORT
# ============================================================

report = {
    "method": (
        "Absolute-residual cross-validation "
        "conformal calibration using one "
        "unique OOF residual per training "
        "parcel from repeat 1."
    ),

    "nominal_coverage": (
        TARGET_COVERAGE
    ),

    "alpha": (
        ALPHA
    ),

    "calibration_rows": int(
        n_cal
    ),

    "finite_sample_rank": int(
        k
    ),

    "q90_absolute_error_t_ha": (
        q90
    ),

    "interval_width_t_ha": float(
        2 * q90
    ),

    "fixed_configuration_oof": {
        "pooled_15_fold_metrics": (
            pooled_metrics
        ),
        "parcel_averaged_metrics": (
            parcel_metrics
        ),
    },

    "calibration_inclusion": (
        calibration_coverage
    ),

    "stability_diagnostic": {
        "repeat_2_coverage": float(
            diagnostic.loc[
                diagnostic[
                    "repeat"
                ]
                == 2,
                "coverage",
            ].iloc[0]
        ),

        "repeat_3_coverage": float(
            diagnostic.loc[
                diagnostic[
                    "repeat"
                ]
                == 3,
                "coverage",
            ].iloc[0]
        ),

        "repeat_2_3_combined": (
            combined_coverage
        ),

        "warning": (
            "Repeats reuse the same "
            "138 parcels and therefore "
            "are not independent test "
            "sets. These coverages are "
            "stability diagnostics only."
        ),
    },

    "hidden_prediction_intervals": {
        "count": int(
            len(intervals)
        ),
        "file": str(
            INTERVAL_CSV
        ),
        "coverage_claim": (
            "No empirical coverage claim "
            "is made for the 59 hidden "
            "parcels because their true "
            "yields are unavailable."
        ),
    },
}


with REPORT_JSON.open(
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        report,
        f,
        indent=2,
        ensure_ascii=False,
    )


# ============================================================
# UPDATE MANIFEST
# ============================================================

with MANIFEST_JSON.open(
    "r",
    encoding="utf-8",
) as f:

    manifest = json.load(f)

manifest[
    "uncertainty"
] = {
    "status": (
        "calibrated_internal_90"
    ),

    "method": (
        "OOF absolute-residual "
        "conformal calibration"
    ),

    "nominal_coverage": (
        TARGET_COVERAGE
    ),

    "q90_t_ha": (
        q90
    ),

    "interval_width_t_ha": float(
        2 * q90
    ),

    "interval_csv": str(
        INTERVAL_CSV
    ),

    "warning": (
        "Internal uncertainty estimate; "
        "not verified against hidden "
        "targets."
    ),
}

with MANIFEST_JSON.open(
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        manifest,
        f,
        indent=2,
        ensure_ascii=False,
    )


# ============================================================
# CONSOLE
# ============================================================

print("=" * 88)
print("AGROCEBADA CONFORMAL UNCERTAINTY")
print("=" * 88)

print(
    f"OOF predictions:              "
    f"{len(oof)}"
)

print(
    f"Unique calibration parcels:   "
    f"{n_cal}"
)

print(
    f"Nominal coverage:             "
    f"{TARGET_COVERAGE:.0%}"
)

print(
    f"Finite-sample rank:           "
    f"{k}/{n_cal}"
)

print(
    f"q90 absolute error:           "
    f"{q90:.4f} t/ha"
)

print(
    f"Prediction interval width:    "
    f"{2*q90:.4f} t/ha"
)


print(
    "\nFIXED FINAL CONFIG OOF"
)

print(
    f"Pooled RMSE:                  "
    f"{pooled_metrics['rmse']:.4f}"
)

print(
    f"Pooled MAE:                   "
    f"{pooled_metrics['mae']:.4f}"
)

print(
    f"Pooled R2:                    "
    f"{pooled_metrics['r2']:.4f}"
)

print(
    f"Parcel-averaged RMSE:         "
    f"{parcel_metrics['rmse']:.4f}"
)


print(
    "\nCOVERAGE DIAGNOSTICS"
)

print(
    f"Calibration repeat 1:         "
    f"{calibration_coverage:.2%}"
)

for row in diagnostic_rows:

    print(
        f"Diagnostic repeat "
        f"{row['repeat']}:          "
        f"{row['coverage']:.2%}"
    )

print(
    f"Diagnostic repeats 2+3:       "
    f"{combined_coverage:.2%}"
)


print(
    "\nFIRST 10 FINAL INTERVALS"
)

print(
    intervals
    .head(10)
    .to_string(
        index=False,
        float_format=lambda x: (
            f"{x:.4f}"
        ),
    )
)


print(
    f"\nOOF file:      {OOF_CSV}"
)

print(
    f"Interval file: {INTERVAL_CSV}"
)

print(
    f"Report:        {REPORT_JSON}"
)

print(
    "\n[OK] Internal 90% uncertainty "
    "calibration completed."
)

print(
    "[NOTE] No 90% coverage claim is "
    "made for the hidden 59 parcels."
)
