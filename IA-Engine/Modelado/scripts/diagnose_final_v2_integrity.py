from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path.cwd()

MODELADO = ROOT / "IA-Engine" / "Modelado"

MODEL_PATH = (
    MODELADO
    / "models"
    / "final_v2"
    / "random_forest_agrocebada_v2.joblib"
)

MASTER_PATH = (
    ROOT
    / "Limpieza"
    / "data"
    / "processed"
    / "master_features_agrocebada_2025.csv"
)

SUBMISSION_PATH = (
    MODELADO
    / "predictions"
    / "final_v2"
    / "predicciones_59_rf_v2_submission.csv"
)

INTERNAL_PATH = (
    MODELADO
    / "predictions"
    / "final_v2"
    / "predicciones_59_rf_v2_internal.csv"
)

EXPECTED_HASH = (
    "e50dcc9940bff728a70b212dbf8f85a20c8c2ea2ecf61837e76f21ee2328cd4d"
)


def sha256(path: Path) -> str:

    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


print("\n=== FINAL_V2 SEMANTIC INTEGRITY CHECK ===")


# ------------------------------------------------------------
# 1. HASH
# ------------------------------------------------------------

current_hash = sha256(
    MODEL_PATH
)

print("\n[1/6] SHA256")
print("  Expected:", EXPECTED_HASH)
print("  Current :", current_hash)
print(
    "  Match   :",
    current_hash == EXPECTED_HASH,
)


# ------------------------------------------------------------
# 2. LOAD BUNDLE
# ------------------------------------------------------------

print("\n[2/6] Bundle")

bundle = joblib.load(
    MODEL_PATH
)

print(
    "  Type:",
    type(bundle).__name__,
)

if not isinstance(
    bundle,
    dict,
):
    raise TypeError(
        "El final_v2 ya no es el bundle dict esperado."
    )


print(
    "  Keys:",
    sorted(
        bundle.keys()
    ),
)

for key in [
    "version",
    "training_rows",
    "hidden_rows",
    "target_column",
    "id_column",
    "hyperparameters",
]:

    print(
        f"  {key}:",
        bundle.get(key),
    )


features = list(
    bundle[
        "feature_names"
    ]
)

print(
    "  Feature count:",
    len(features),
)

assert len(features) == 39


# ------------------------------------------------------------
# 3. DATA
# ------------------------------------------------------------

print("\n[3/6] Dataset")

master = pd.read_csv(
    MASTER_PATH
)

hidden = master[
    master[
        "CONJUNTO"
    ]
    == "PREDICCION"
].copy()

assert len(hidden) == 59

assert hidden[
    features
].notna().all().all()


# ------------------------------------------------------------
# 4. RE-PREDICT HIDDEN
# ------------------------------------------------------------

print("\n[4/6] Re-predicción hidden")

model = bundle[
    "model"
]

pred_now = model.predict(
    hidden[
        features
    ]
)


current_pred = pd.DataFrame(
    {
        "ID_POLIGONO":
            hidden[
                "ID_POLIGONO"
            ].to_numpy(),

        "CURRENT_RAW":
            pred_now,
    }
)


submission = pd.read_csv(
    SUBMISSION_PATH
)


compare_submission = current_pred.merge(
    submission,
    on="ID_POLIGONO",
    how="inner",
    validate="one_to_one",
)


assert len(
    compare_submission
) == 59


compare_submission[
    "SUBMISSION_DIFF"
] = (
    compare_submission[
        "CURRENT_RAW"
    ]
    - compare_submission[
        "RENDIMIENTO_T_HA_PRED"
    ]
)


print(
    "  vs submission"
)

print(
    "    max abs diff:",
    float(
        compare_submission[
            "SUBMISSION_DIFF"
        ].abs().max()
    )
)

print(
    "    mean abs diff:",
    float(
        compare_submission[
            "SUBMISSION_DIFF"
        ].abs().mean()
    )
)


# ------------------------------------------------------------
# 5. COMPARE INTERNAL RAW PREDICTIONS
# ------------------------------------------------------------

print("\n[5/6] Comparación con snapshot interno")

if INTERNAL_PATH.exists():

    internal = pd.read_csv(
        INTERNAL_PATH
    )


    compare_internal = current_pred.merge(
        internal[
            [
                "ID_POLIGONO",
                "RENDIMIENTO_T_HA_PRED_RAW",
                "RENDIMIENTO_T_HA_PRED",
            ]
        ],
        on="ID_POLIGONO",
        how="inner",
        validate="one_to_one",
    )


    assert len(
        compare_internal
    ) == 59


    compare_internal[
        "RAW_DIFF"
    ] = (
        compare_internal[
            "CURRENT_RAW"
        ]
        - compare_internal[
            "RENDIMIENTO_T_HA_PRED_RAW"
        ]
    )


    max_raw_diff = float(
        compare_internal[
            "RAW_DIFF"
        ].abs().max()
    )


    mean_raw_diff = float(
        compare_internal[
            "RAW_DIFF"
        ].abs().mean()
    )


    exact_raw = bool(
        np.allclose(
            compare_internal[
                "CURRENT_RAW"
            ],
            compare_internal[
                "RENDIMIENTO_T_HA_PRED_RAW"
            ],
            rtol=0,
            atol=1e-8,
        )
    )


    print(
        "  max raw diff :",
        max_raw_diff,
    )

    print(
        "  mean raw diff:",
        mean_raw_diff,
    )

    print(
        "  numerically identical <=1e-8:",
        exact_raw,
    )

else:

    max_raw_diff = None
    mean_raw_diff = None
    exact_raw = None

    print(
        "  internal snapshot no encontrado."
    )


# ------------------------------------------------------------
# 6. TREE/BUNDLE SIGNATURE
# ------------------------------------------------------------

print("\n[6/6] Estructura RF")


rf = model

print(
    "  estimator type:",
    type(rf).__name__,
)

print(
    "  n_estimators:",
    getattr(
        rf,
        "n_estimators",
        None,
    ),
)

print(
    "  estimators loaded:",
    len(
        getattr(
            rf,
            "estimators_",
            [],
        )
    ),
)

print(
    "  n_features_in:",
    getattr(
        rf,
        "n_features_in_",
        None,
    ),
)


tree_nodes = [
    estimator.tree_.node_count
    for estimator
    in getattr(
        rf,
        "estimators_",
        [],
    )
]


print(
    "  total tree nodes:",
    int(
        np.sum(
            tree_nodes
        )
    )
    if tree_nodes
    else None,
)

print(
    "  first 10 node counts:",
    tree_nodes[:10],
)


if exact_raw is True:

    semantic_status = (
        "PREDICTIONS_IDENTICAL_TO_FROZEN_SNAPSHOT"
    )

elif exact_raw is False:

    semantic_status = (
        "PREDICTIONS_CHANGED"
    )

else:

    semantic_status = (
        "INSUFFICIENT_REFERENCE"
    )


print(
    "\n======================================================"
)

print(
    " HASH MATCH      :",
    current_hash == EXPECTED_HASH,
)

print(
    " SEMANTIC STATUS :",
    semantic_status,
)

print(
    "======================================================"
)


result = {
    "expected_sha256":
        EXPECTED_HASH,

    "current_sha256":
        current_hash,

    "hash_match":
        current_hash
        == EXPECTED_HASH,

    "semantic_status":
        semantic_status,

    "max_raw_prediction_difference":
        max_raw_diff,

    "mean_raw_prediction_difference":
        mean_raw_diff,

    "feature_count":
        len(features),

    "version":
        bundle.get(
            "version"
        ),

    "training_rows":
        bundle.get(
            "training_rows"
        ),

    "hidden_rows":
        bundle.get(
            "hidden_rows"
        ),
}


out = (
    MODELADO
    / "reports"
    / "final_v2_integrity_diagnostic.json"
)

out.write_text(
    json.dumps(
        result,
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

print(
    "\nDiagnostic saved:",
    out,
)

