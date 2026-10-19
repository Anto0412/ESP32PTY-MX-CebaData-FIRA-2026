from pathlib import Path
import hashlib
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

CONFIG_JSON = (
    REPORT_DIR
    / "final_rf_config.json"
)

MODEL_DIR = (
    MODELADO_DIR
    / "models"
    / "final_v2"
)

PRED_DIR = (
    MODELADO_DIR
    / "predictions"
    / "final_v2"
)

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

PRED_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

MODEL_PATH = (
    MODEL_DIR
    / "random_forest_agrocebada_v2.joblib"
)

SUBMISSION_CSV = (
    PRED_DIR
    / "predicciones_59_rf_v2_submission.csv"
)

INTERNAL_CSV = (
    PRED_DIR
    / "predicciones_59_rf_v2_internal.csv"
)

MANIFEST_JSON = (
    REPORT_DIR
    / "final_model_manifest.json"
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


# ============================================================
# HELPERS
# ============================================================

def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as f:

        while True:

            chunk = f.read(
                1024 * 1024
            )

            if not chunk:
                break

            digest.update(
                chunk
            )

    return digest.hexdigest()


def regression_metrics(
    y_true,
    y_pred,
):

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
# LOAD FINAL CONFIG
# ============================================================

if not CONFIG_JSON.exists():

    raise FileNotFoundError(
        f"Missing final config: "
        f"{CONFIG_JSON}"
    )

with CONFIG_JSON.open(
    "r",
    encoding="utf-8",
) as f:

    config = json.load(f)


assert (
    config["model"]
    == "RandomForestRegressor"
)

assert (
    config["feature_count"]
    == 39
)

assert (
    config["training_rows"]
    == 138
)

assert (
    config["hidden_rows_used"]
    == 0
)

features = list(
    config["features"]
)

params = dict(
    config["hyperparameters"]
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


assert len(train) == 138
assert len(hidden) == 59

assert train[
    TARGET_COL
].notna().all()

assert hidden[
    TARGET_COL
].isna().all()

assert train[
    ID_COL
].is_unique

assert hidden[
    ID_COL
].is_unique

assert set(
    train[ID_COL]
).isdisjoint(
    set(hidden[ID_COL])
)


missing_features = (
    set(features)
    - set(df.columns)
)

assert not missing_features, (
    f"Missing configured features: "
    f"{sorted(missing_features)}"
)


X_train = (
    train[
        features
    ]
    .astype(float)
)

y_train = (
    train[
        TARGET_COL
    ]
    .astype(float)
)

X_hidden = (
    hidden[
        features
    ]
    .astype(float)
)


assert (
    X_train.isna()
    .sum()
    .sum()
    == 0
)

assert (
    X_hidden.isna()
    .sum()
    .sum()
    == 0
)

assert np.isfinite(
    X_train.to_numpy()
).all()

assert np.isfinite(
    X_hidden.to_numpy()
).all()


# ============================================================
# FINAL MODEL
# ============================================================

model = RandomForestRegressor(
    n_estimators=int(
        params[
            "n_estimators"
        ]
    ),
    bootstrap=bool(
        params[
            "bootstrap"
        ]
    ),
    oob_score=True,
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
    n_jobs=int(
        params[
            "n_jobs"
        ]
    ),
)


print("=" * 84)
print("FINAL AGROCEBADA RANDOM FOREST")
print("=" * 84)

print(
    f"Training parcels:        "
    f"{len(train)}"
)

print(
    f"Hidden parcels:          "
    f"{len(hidden)}"
)

print(
    f"Features:                "
    f"{len(features)}"
)

print(
    f"Hidden targets used:     "
    f"0"
)

print(
    "\nHyperparameters:"
)

print(
    f"  n_estimators:       "
    f"{model.n_estimators}"
)

print(
    f"  max_features:       "
    f"{model.max_features}"
)

print(
    f"  min_samples_leaf:   "
    f"{model.min_samples_leaf}"
)

print(
    f"  max_depth:          "
    f"{model.max_depth}"
)

print(
    f"  random_state:       "
    f"{model.random_state}"
)


# ============================================================
# TRAIN
# ============================================================

model.fit(
    X_train,
    y_train,
)


# ============================================================
# VERIFY OOB AGAINST SELECTION RECORD
# ============================================================

oob_pred = np.asarray(
    model.oob_prediction_,
    dtype=float,
)

assert np.isfinite(
    oob_pred
).all()

oob_metrics = (
    regression_metrics(
        y_train,
        oob_pred,
    )
)

expected_oob = (
    config[
        "full_training_oob"
    ]
)

for metric in [
    "rmse",
    "mae",
    "r2",
]:

    difference = abs(
        oob_metrics[metric]
        - float(
            expected_oob[
                metric
            ]
        )
    )

    if difference > 1e-8:

        raise RuntimeError(
            f"OOB reproducibility "
            f"check failed for "
            f"{metric}: "
            f"{difference}"
        )


print(
    "\nOOB reproducibility check:"
)

print(
    f"  RMSE: "
    f"{oob_metrics['rmse']:.4f}"
)

print(
    f"  MAE:  "
    f"{oob_metrics['mae']:.4f}"
)

print(
    f"  R2:   "
    f"{oob_metrics['r2']:.4f}"
)

print(
    "  [OK] Matches selected "
    "configuration."
)


# ============================================================
# PREDICT 59 HIDDEN PARCELS
# ============================================================

hidden_pred = np.asarray(
    model.predict(
        X_hidden
    ),
    dtype=float,
)

assert len(
    hidden_pred
) == 59

assert np.isfinite(
    hidden_pred
).all()


# ============================================================
# INTERNAL PREDICTION FILE
# ============================================================

internal = pd.DataFrame(
    {
        ID_COL: (
            hidden[
                ID_COL
            ].to_numpy()
        ),

        "Estado": (
            hidden[
                "Estado"
            ].to_numpy()
        ),

        MUNICIPIO_COL: (
            hidden[
                MUNICIPIO_COL
            ].to_numpy()
        ),

        "RENDIMIENTO_T_HA_PRED_RAW": (
            hidden_pred
        ),

        "RENDIMIENTO_T_HA_PRED": (
            np.round(
                hidden_pred,
                4,
            )
        ),
    }
)

if "AREA_HA" in hidden.columns:

    internal.insert(
        3,
        "AREA_HA",
        hidden[
            "AREA_HA"
        ].to_numpy(),
    )


assert internal[
    ID_COL
].tolist() == hidden[
    ID_COL
].tolist()


internal.to_csv(
    INTERNAL_CSV,
    index=False,
    encoding="utf-8",
    float_format="%.8f",
)


# ============================================================
# SUBMISSION-READY POINT PREDICTIONS
# ============================================================

submission = pd.DataFrame(
    {
        ID_COL: (
            hidden[
                ID_COL
            ].to_numpy()
        ),

        "RENDIMIENTO_T_HA_PRED": (
            hidden_pred
        ),
    }
)


assert len(
    submission
) == 59

assert submission[
    ID_COL
].is_unique

assert submission[
    "RENDIMIENTO_T_HA_PRED"
].notna().all()


submission.to_csv(
    SUBMISSION_CSV,
    index=False,
    encoding="utf-8",
    float_format="%.4f",
)


# ============================================================
# SAVE MODEL BUNDLE
# ============================================================

bundle = {
    "model": model,

    "feature_names": (
        features
    ),

    "target_column": (
        TARGET_COL
    ),

    "id_column": (
        ID_COL
    ),

    "version": (
        "agrocebada_rf_v2"
    ),

    "training_rows": (
        len(train)
    ),

    "hidden_rows": (
        len(hidden)
    ),

    "hyperparameters": (
        params
    ),

    "notes": (
        "Final production candidate. "
        "The 59 hidden parcels were not "
        "used for model selection, "
        "hyperparameter tuning or "
        "validation."
    ),
}


joblib.dump(
    bundle,
    MODEL_PATH,
    compress=3,
)


# ============================================================
# HASHES
# ============================================================

dataset_sha256 = (
    sha256_file(
        MASTER_CSV
    )
)

model_sha256 = (
    sha256_file(
        MODEL_PATH
    )
)

submission_sha256 = (
    sha256_file(
        SUBMISSION_CSV
    )
)


# ============================================================
# MANIFEST
# ============================================================

manifest = {
    "version": (
        "agrocebada_rf_v2"
    ),

    "status": (
        "point_predictions_generated"
    ),

    "dataset": {
        "path": str(
            MASTER_CSV
        ),
        "sha256": (
            dataset_sha256
        ),
        "training_rows": int(
            len(train)
        ),
        "prediction_rows": int(
            len(hidden)
        ),
    },

    "model": {
        "type": (
            "RandomForestRegressor"
        ),
        "artifact": str(
            MODEL_PATH
        ),
        "sha256": (
            model_sha256
        ),
        "feature_count": int(
            len(features)
        ),
        "features": (
            features
        ),
        "hyperparameters": (
            params
        ),
    },

    "selection_oob_diagnostic": {
        **oob_metrics,

        "warning": (
            "This OOB result was used "
            "during hyperparameter "
            "selection and is not the "
            "primary generalization "
            "estimate."
        ),
    },

    "predictions": {
        "submission_csv": str(
            SUBMISSION_CSV
        ),
        "submission_sha256": (
            submission_sha256
        ),
        "internal_csv": str(
            INTERNAL_CSV
        ),
        "count": int(
            len(hidden_pred)
        ),
        "mean": float(
            np.mean(
                hidden_pred
            )
        ),
        "std": float(
            np.std(
                hidden_pred,
                ddof=1,
            )
        ),
        "min": float(
            np.min(
                hidden_pred
            )
        ),
        "max": float(
            np.max(
                hidden_pred
            )
        ),
    },

    "uncertainty": {
        "status": (
            "not_yet_calibrated"
        )
    },

    "explainability": {
        "status": (
            "not_yet_generated"
        )
    },

    "hidden_set_policy": {
        "used_for_model_selection": (
            False
        ),
        "used_for_hyperparameter_tuning": (
            False
        ),
        "used_for_validation": (
            False
        ),
        "used_only_for_final_inference": (
            True
        ),
    },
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
# FINAL REPORT
# ============================================================

print(
    "\n"
    + "=" * 84
)

print(
    "FINAL POINT PREDICTIONS"
)

print(
    "=" * 84
)

print(
    f"Prediction count:       "
    f"{len(hidden_pred)}"
)

print(
    f"Mean predicted yield:   "
    f"{np.mean(hidden_pred):.4f} t/ha"
)

print(
    f"Std predicted yield:    "
    f"{np.std(hidden_pred, ddof=1):.4f} t/ha"
)

print(
    f"Minimum prediction:     "
    f"{np.min(hidden_pred):.4f} t/ha"
)

print(
    f"Maximum prediction:     "
    f"{np.max(hidden_pred):.4f} t/ha"
)


print(
    "\nFIRST 10 PREDICTIONS"
)

print(
    submission
    .head(10)
    .to_string(
        index=False,
        formatters={
            "RENDIMIENTO_T_HA_PRED":
                lambda x: (
                    f"{x:.4f}"
                )
        },
    )
)


print(
    "\nARTIFACTS"
)

print(
    f"Model:       "
    f"{MODEL_PATH}"
)

print(
    f"Submission:  "
    f"{SUBMISSION_CSV}"
)

print(
    f"Internal:    "
    f"{INTERNAL_CSV}"
)

print(
    f"Manifest:    "
    f"{MANIFEST_JSON}"
)

print(
    f"\nModel SHA256: "
    f"{model_sha256}"
)

print(
    "\n[OK] Final RF trained and "
    "59 point predictions generated."
)

print(
    "[NOTE] No prediction intervals "
    "have been added yet."
)
