from pathlib import Path
import json

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------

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

REPORT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_JSON = REPORT_DIR / "dataset_validation.json"


# ---------------------------------------------------------------------
# Dataset constants
# ---------------------------------------------------------------------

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


# ---------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------

if not MASTER_CSV.exists():
    raise FileNotFoundError(
        f"No se encontro el dataset maestro: {MASTER_CSV}"
    )

df = pd.read_csv(MASTER_CSV)

train = df.loc[df[SPLIT_COL] == TRAIN_LABEL].copy()
pred = df.loc[df[SPLIT_COL] == PRED_LABEL].copy()

feature_cols = [
    c for c in df.columns
    if c not in META_COLS
]


# ---------------------------------------------------------------------
# Integrity checks
# ---------------------------------------------------------------------

assert len(df) == 197, (
    f"Se esperaban 197 parcelas y se encontraron {len(df)}"
)

assert len(train) == 138, (
    f"Se esperaban 138 parcelas de entrenamiento y se encontraron "
    f"{len(train)}"
)

assert len(pred) == 59, (
    f"Se esperaban 59 parcelas de prediccion y se encontraron "
    f"{len(pred)}"
)

assert train[TARGET_COL].notna().all(), (
    "Hay targets faltantes dentro de ENTRENAMIENTO"
)

assert pred[TARGET_COL].isna().all(), (
    "Se encontro target dentro de PREDICCION"
)

assert df[ID_COL].is_unique, (
    "Existen IDs de parcela duplicados"
)

train_ids = set(train[ID_COL])
pred_ids = set(pred[ID_COL])

assert train_ids.isdisjoint(pred_ids), (
    "Existen IDs compartidos entre TRAIN y PREDICCION"
)

assert len(feature_cols) == 39, (
    f"Se esperaban 39 features y se encontraron {len(feature_cols)}"
)

missing = df[feature_cols].isna().sum()

assert int(missing.sum()) == 0, (
    "Existen valores faltantes en las features"
)

numeric_features = df[feature_cols].apply(
    pd.to_numeric,
    errors="coerce",
)

assert numeric_features.notna().all().all(), (
    "Existe al menos una feature no numerica"
)

assert np.isfinite(
    numeric_features.to_numpy(dtype=float)
).all(), (
    "Existen valores infinitos en las features"
)


# ---------------------------------------------------------------------
# Ablation definitions
# ---------------------------------------------------------------------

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

required_ablation_features = set(
    NO_COORDS
    + AMBIGUOUS_PRESOW
    + ["AREA_HA"]
)

missing_required = (
    required_ablation_features
    - set(feature_cols)
)

assert not missing_required, (
    "Faltan columnas necesarias para las ablaciones: "
    f"{sorted(missing_required)}"
)


def without(columns, remove):
    remove = set(remove)
    return [
        c for c in columns
        if c not in remove
    ]


ABLATIONS = {
    "ALL_FEATURES": feature_cols,
    "NO_COORDS": without(
        feature_cols,
        NO_COORDS,
    ),
    "NO_AMBIGUOUS_PRESOW": without(
        feature_cols,
        AMBIGUOUS_PRESOW,
    ),
    "NO_COORDS_NO_AMBIGUOUS_PRESOW": without(
        feature_cols,
        NO_COORDS + AMBIGUOUS_PRESOW,
    ),
    "AGRO_CORE": without(
        feature_cols,
        AGRO_CORE_REMOVE,
    ),
}


# ---------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------

municipality_counts = (
    train[MUNICIPIO_COL]
    .value_counts()
    .to_dict()
)

report = {
    "dataset": {
        "path": str(MASTER_CSV),
        "total_rows": int(len(df)),
        "train_rows": int(len(train)),
        "prediction_rows": int(len(pred)),
        "total_columns": int(len(df.columns)),
        "feature_count": int(len(feature_cols)),
        "train_targets_present": int(
            train[TARGET_COL].notna().sum()
        ),
        "prediction_targets_present": int(
            pred[TARGET_COL].notna().sum()
        ),
        "duplicate_ids": int(
            df[ID_COL].duplicated().sum()
        ),
        "train_prediction_id_overlap": int(
            len(train_ids.intersection(pred_ids))
        ),
        "missing_feature_values": int(
            missing.sum()
        ),
    },
    "municipalities_train": {
        str(k): int(v)
        for k, v in municipality_counts.items()
    },
    "ablations": {
        name: {
            "feature_count": len(cols),
            "features": cols,
        }
        for name, cols in ABLATIONS.items()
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


# ---------------------------------------------------------------------
# Console summary
# ---------------------------------------------------------------------

print("=" * 72)
print("AGROCEBADA - DATASET VALIDATION V2")
print("=" * 72)

print(f"Dataset:             {MASTER_CSV}")
print(f"Total parcels:       {len(df)}")
print(f"Training parcels:    {len(train)}")
print(f"Prediction parcels:  {len(pred)}")
print(f"Features:            {len(feature_cols)}")
print(
    "Targets in PRED:     "
    f"{pred[TARGET_COL].notna().sum()}"
)
print(
    "Duplicated IDs:      "
    f"{df[ID_COL].duplicated().sum()}"
)
print(
    "TRAIN/PRED overlap:  "
    f"{len(train_ids.intersection(pred_ids))}"
)
print(
    "Missing features:    "
    f"{int(missing.sum())}"
)

print("\nABLATIONS")

for name, cols in ABLATIONS.items():
    print(
        f"{name:36} "
        f"{len(cols):2d} features"
    )

print("\nTRAIN MUNICIPALITIES")

for municipality, count in municipality_counts.items():
    print(
        f"{municipality:32} {count:3d}"
    )

print("\n[OK] All integrity checks passed.")
print(f"Report: {REPORT_JSON}")
