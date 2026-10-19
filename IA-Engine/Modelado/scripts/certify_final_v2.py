from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path.cwd().resolve()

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

PRECISION = (
    MODELADO
    / "reports"
    / "precision_lab_v1"
)

OUT = (
    MODELADO
    / "reports"
    / "final_evidence_pack"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


EXPECTED_HASH = (
    "e50dcc9940bff728a70b212dbf8f85a20c8c2ea2ecf61837e76f21ee2328cd4d"
)

RAW_TOLERANCE = 1e-8
SUBMISSION_TOLERANCE = 5.1e-5


def sha256(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(path)

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


print()
print("=" * 62)
print(" AGROCEBADA — FINAL_V2 CERTIFICATION")
print("=" * 62)


# ============================================================
# 1. FILE INTEGRITY
# ============================================================

print("\n[1/6] Integridad criptográfica")

if not MODEL_PATH.exists():
    raise FileNotFoundError(MODEL_PATH)

hash_before = sha256(
    MODEL_PATH
)

print("  Path    :", MODEL_PATH.resolve())
print("  Expected:", EXPECTED_HASH)
print("  Current :", hash_before)

if hash_before != EXPECTED_HASH:
    raise RuntimeError(
        "SHA-256 incorrecto. STOP."
    )

print("  SHA-256 : PASS")


# ============================================================
# 2. BUNDLE
# ============================================================

print("\n[2/6] Estructura del champion")

bundle = joblib.load(
    MODEL_PATH
)

if not isinstance(bundle, dict):
    raise TypeError(
        "El artefacto no es el bundle esperado."
    )

required = {
    "model",
    "feature_names",
    "version",
    "training_rows",
    "hidden_rows",
    "target_column",
    "id_column",
    "hyperparameters",
}

missing = required - set(
    bundle.keys()
)

if missing:
    raise RuntimeError(
        f"Faltan claves del bundle: {missing}"
    )


features = list(
    bundle["feature_names"]
)

model = bundle["model"]


assert bundle["version"] == "agrocebada_rf_v2"
assert bundle["training_rows"] == 138
assert bundle["hidden_rows"] == 59
assert len(features) == 39

assert getattr(
    model,
    "n_estimators",
    None,
) == 500

assert len(
    model.estimators_
) == 500

assert getattr(
    model,
    "n_features_in_",
    None,
) == 39


print("  Version     :", bundle["version"])
print("  Train rows  :", bundle["training_rows"])
print("  Hidden rows :", bundle["hidden_rows"])
print("  Features    :", len(features))
print("  Trees       :", len(model.estimators_))
print("  Bundle      : PASS")


# ============================================================
# 3. REPRODUCE HIDDEN PREDICTIONS
# ============================================================

print("\n[3/6] Reproducción de predicciones")

master = pd.read_csv(
    MASTER_PATH
)

hidden = master[
    master["CONJUNTO"]
    == "PREDICCION"
].copy()

assert len(hidden) == 59
assert hidden["ID_POLIGONO"].nunique() == 59
assert hidden[features].notna().all().all()


pred_now = model.predict(
    hidden[features]
)


current = pd.DataFrame(
    {
        "ID_POLIGONO":
            hidden["ID_POLIGONO"].to_numpy(),

        "PRED_NOW":
            pred_now,
    }
)


internal = pd.read_csv(
    INTERNAL_PATH
)

raw_compare = current.merge(
    internal[
        [
            "ID_POLIGONO",
            "RENDIMIENTO_T_HA_PRED_RAW",
        ]
    ],
    on="ID_POLIGONO",
    validate="one_to_one",
)


raw_diff = np.abs(
    raw_compare["PRED_NOW"].to_numpy()
    -
    raw_compare[
        "RENDIMIENTO_T_HA_PRED_RAW"
    ].to_numpy()
)

max_raw_diff = float(
    raw_diff.max()
)

mean_raw_diff = float(
    raw_diff.mean()
)


if max_raw_diff > RAW_TOLERANCE:
    raise RuntimeError(
        "Predicciones RAW cambiaron."
    )


submission = pd.read_csv(
    SUBMISSION_PATH
)

submission_compare = current.merge(
    submission,
    on="ID_POLIGONO",
    validate="one_to_one",
)


submission_diff = np.abs(
    submission_compare[
        "PRED_NOW"
    ].to_numpy()
    -
    submission_compare[
        "RENDIMIENTO_T_HA_PRED"
    ].to_numpy()
)

max_submission_diff = float(
    submission_diff.max()
)


if (
    max_submission_diff
    > SUBMISSION_TOLERANCE
):
    raise RuntimeError(
        "Submission no coincide con "
        "redondeo de cuatro decimales."
    )


print(
    "  Max RAW diff :",
    f"{max_raw_diff:.12g}",
)

print(
    "  Mean RAW diff:",
    f"{mean_raw_diff:.12g}",
)

print(
    "  Max CSV diff :",
    f"{max_submission_diff:.12g}",
)

print("  Predictions  : PASS")


# ============================================================
# 4. SCIENTIFIC DECISIONS
# ============================================================

print("\n[4/6] Gates científicos")

phase4 = load_json(
    PRECISION
    / "PRECISION_LAB_PHASE4_TEMPORAL_CHALLENGER.json"
)

phase6 = load_json(
    PRECISION
    / "PRECISION_LAB_PHASE6_SOIL_TOURNAMENT.json"
)

phase7 = load_json(
    PRECISION
    / "PRECISION_LAB_PHASE7_SPATIAL_RESIDUAL_GATE.json"
)


expected_decisions = {
    "temporal":
        "NO_TEMPORAL_CHALLENGER_PASSED",

    "soil":
        "NO_SOIL_CHALLENGER_PASSED",

    "spatial":
        "NO_ACTIONABLE_SPATIAL_RESIDUAL_SIGNAL",
}


actual_decisions = {
    "temporal":
        phase4["decision"],

    "soil":
        phase6["decision"],

    "spatial":
        phase7["decision"],
}


for key in expected_decisions:

    if (
        actual_decisions[key]
        != expected_decisions[key]
    ):
        raise RuntimeError(
            f"Gate inesperado {key}: "
            f"{actual_decisions[key]}"
        )


for key, value in (
    actual_decisions.items()
):
    print(
        f"  {key:8}: {value}"
    )

print("  Scientific gates: PASS")


# ============================================================
# 5. WRITE EVIDENCE PACK
# ============================================================

print("\n[5/6] Evidence pack")

certification = {
    "project":
        "AgroCebada 2026",

    "champion":
        "final_v2",

    "champion_status":
        "FROZEN",

    "model_selection":
        "CLOSED",

    "promotion_decision":
        "KEEP_FINAL_V2",

    "model_sha256":
        hash_before,

    "bundle_version":
        bundle["version"],

    "training_rows":
        138,

    "hidden_rows":
        59,

    "feature_count":
        39,

    "n_estimators":
        500,

    "max_raw_prediction_difference_t_ha":
        max_raw_diff,

    "semantic_tolerance_t_ha":
        RAW_TOLERANCE,

    "max_submission_difference_t_ha":
        max_submission_diff,

    "hidden_targets_used_for_selection":
        False,

    "challenger_decisions":
        actual_decisions,
}


cert_path = (
    OUT
    / "FINAL_V2_CERTIFICATION.json"
)

cert_path.write_text(
    json.dumps(
        certification,
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)


freeze_path = (
    OUT
    / "SCIENTIFIC_MODEL_FREEZE.md"
)


freeze_path.write_text(
    f"""# AgroCebada 2026 — Scientific Model Freeze

## Modelo seleccionado

`final_v2`

Estado: **FROZEN**

Selección de modelos: **CLOSED**

SHA-256:

`{hash_before}`

## Integridad

El champion contiene:

- 138 parcelas etiquetadas de entrenamiento.
- 59 parcelas de predicción.
- 39 variables predictoras.
- Random Forest de 500 árboles.

La diferencia máxima al reproducir el snapshot RAW fue
`{max_raw_diff:.12g} t/ha`.

La tolerancia numérica establecida fue
`{RAW_TOLERANCE:.1e} t/ha`.

La diferencia máxima respecto al CSV de entrega fue
`{max_submission_diff:.12g} t/ha`, compatible con el
redondeo de cuatro decimales.

## Challengers

Temporal:
`{actual_decisions["temporal"]}`

Suelo:
`{actual_decisions["soil"]}`

Estructura espacial residual:
`{actual_decisions["spatial"]}`

## Decisión

Se conserva `final_v2`.

Ningún challenger demostró una mejora suficientemente
grande, estable y robusta para justificar reemplazarlo.

Los targets ocultos de las 59 parcelas no fueron utilizados
para selección ni promoción del modelo.
""",
    encoding="utf-8",
)


print("  JSON:", cert_path)
print("  MD  :", freeze_path)


# ============================================================
# 6. FINAL HASH
# ============================================================

print("\n[6/6] Revalidación final")

hash_after = sha256(
    MODEL_PATH
)

print("  Before:", hash_before)
print("  After :", hash_after)


if hash_after != EXPECTED_HASH:
    raise RuntimeError(
        "El modelo cambió durante "
        "la certificación."
    )

if hash_after != hash_before:
    raise RuntimeError(
        "El hash cambió durante "
        "la certificación."
    )


print("  Post-run integrity: PASS")


print()
print("=" * 62)
print(" AGROCEBADA FINAL_V2 CERTIFICATION: PASS")
print("=" * 62)
print(" Champion          : final_v2")
print(" Status            : FROZEN")
print(" Model selection   : CLOSED")
print(" SHA256            :", hash_after)
print(" Hidden target use : NO")
print("=" * 62)
