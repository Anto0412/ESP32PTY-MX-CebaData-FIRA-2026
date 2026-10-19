from __future__ import annotations

import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd


ROOT = Path.cwd()
MODELADO = ROOT / "IA-Engine" / "Modelado"

AUDIT_DIR = MODELADO / "reports" / "scientific_audit_v1"
AUDIT_DIR.mkdir(parents=True, exist_ok=True)

MASTER = ROOT / "Limpieza" / "data" / "processed" / "master_features_agrocebada_2025.csv"

MODEL = (
    MODELADO
    / "models"
    / "final_v2"
    / "random_forest_agrocebada_v2.joblib"
)

SUBMISSION = (
    MODELADO
    / "predictions"
    / "final_v2"
    / "predicciones_59_rf_v2_submission.csv"
)

INTERNAL = (
    MODELADO
    / "predictions"
    / "final_v2"
    / "predicciones_59_rf_v2_internal.csv"
)

EXPLANATIONS = (
    MODELADO
    / "predictions"
    / "final_v2"
    / "predicciones_59_rf_v2_explicacion_productor.csv"
)

INTERVALS = (
    MODELADO
    / "predictions"
    / "final_v2"
    / "predicciones_59_rf_v2_con_intervalos.csv"
)

OOF = (
    MODELADO
    / "reports"
    / "evaluation_v2"
    / "final_rf_fixed_oof_for_uncertainty.csv"
)

MANIFEST = (
    MODELADO
    / "reports"
    / "evaluation_v2"
    / "final_model_manifest.json"
)

UNCERTAINTY = (
    MODELADO
    / "reports"
    / "evaluation_v2"
    / "conformal_uncertainty_report.json"
)

SHAP_GLOBAL = (
    MODELADO
    / "reports"
    / "evaluation_v2"
    / "shap_global_importance_training.csv"
)

SHAP_AGRONOMIC = (
    MODELADO
    / "reports"
    / "evaluation_v2"
    / "shap_agronomic_importance_training.csv"
)


EXPECTED_MODEL_SHA256 = (
    "e50dcc9940bff728a70b212dbf8f85a20c8c2ea2ecf61837e76f21ee2328cd4d"
)

FORBIDDEN_MODEL_COLUMNS = {
    "ID_POLIGONO",
    "CONJUNTO",
    "RENDIMIENTO_T_HA",
    "Cultivo",
    "Estado",
    "Municipio",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()


def inspect_csv(path: Path) -> dict:
    if not path.exists():
        return {
            "exists": False,
            "path": str(path),
        }

    df = pd.read_csv(path)

    return {
        "exists": True,
        "path": str(path),
        "rows": int(len(df)),
        "columns_count": int(len(df.columns)),
        "columns": df.columns.tolist(),
    }


required_files = [
    MASTER,
    MODEL,
    SUBMISSION,
    EXPLANATIONS,
    INTERVALS,
    OOF,
    MANIFEST,
    UNCERTAINTY,
    SHAP_GLOBAL,
    SHAP_AGRONOMIC,
]

missing = [
    str(path)
    for path in required_files
    if not path.exists()
]

if missing:
    print("\nERROR — Faltan archivos críticos:")
    for item in missing:
        print(" -", item)
    sys.exit(1)


print("\n[1/8] Dataset maestro")

master = pd.read_csv(MASTER)

assert len(master) == 197, f"Esperadas 197 parcelas; encontradas {len(master)}"

assert master["ID_POLIGONO"].nunique() == 197, (
    "Hay IDs duplicados en master."
)

train = master[
    master["CONJUNTO"] == "ENTRENAMIENTO"
].copy()

hidden = master[
    master["CONJUNTO"] == "PREDICCION"
].copy()

assert len(train) == 138, f"Train != 138: {len(train)}"
assert len(hidden) == 59, f"Hidden != 59: {len(hidden)}"

assert train["RENDIMIENTO_T_HA"].notna().all(), (
    "Hay targets faltantes en entrenamiento."
)

assert hidden["RENDIMIENTO_T_HA"].isna().all(), (
    "ALERTA: el conjunto de predicción contiene targets."
)

assert set(train["ID_POLIGONO"]).isdisjoint(
    set(hidden["ID_POLIGONO"])
), "Hay contaminación entre train y hidden."

print("  Parcelas totales :", len(master))
print("  Entrenamiento    :", len(train))
print("  Predicción       :", len(hidden))
print("  IDs únicos       :", master["ID_POLIGONO"].nunique())
print("  Leakage target   : NO DETECTADO")


print("\n[2/8] Artefacto final")

bundle = joblib.load(MODEL)

assert isinstance(bundle, dict), (
    "El artefacto final no tiene estructura bundle dict."
)

for key in [
    "model",
    "feature_names",
    "target_column",
    "id_column",
    "version",
]:
    assert key in bundle, f"Falta clave en bundle: {key}"

features = list(bundle["feature_names"])

assert len(features) == 39, (
    f"Se esperaban 39 features; encontradas {len(features)}"
)

assert len(set(features)) == 39, (
    "Hay features duplicadas."
)

forbidden_present = sorted(
    set(features) & FORBIDDEN_MODEL_COLUMNS
)

assert not forbidden_present, (
    f"Leakage/metadata dentro del modelo: {forbidden_present}"
)

model_sha = sha256_file(MODEL)

assert model_sha == EXPECTED_MODEL_SHA256, (
    "HASH DEL MODELO NO COINCIDE.\n"
    f"Esperado: {EXPECTED_MODEL_SHA256}\n"
    f"Actual:   {model_sha}"
)

print("  Versión          :", bundle.get("version"))
print("  Features         :", len(features))
print("  Training rows    :", bundle.get("training_rows"))
print("  Hidden rows      :", bundle.get("hidden_rows"))
print("  SHA-256          :", model_sha)
print("  Integridad       : VERIFICADA")


print("\n[3/8] Predicciones oficiales")

submission = pd.read_csv(SUBMISSION)

assert len(submission) == 59, (
    f"Submission != 59 filas: {len(submission)}"
)

assert submission["ID_POLIGONO"].nunique() == 59

assert set(submission["ID_POLIGONO"]) == set(
    hidden["ID_POLIGONO"]
), "IDs del submission no coinciden con las 59 parcelas hidden."

numeric_submission_columns = [
    c
    for c in submission.columns
    if c != "ID_POLIGONO"
    and pd.api.types.is_numeric_dtype(submission[c])
]

for col in numeric_submission_columns:
    assert submission[col].notna().all(), (
        f"NaN en submission: {col}"
    )

print("  Filas            :", len(submission))
print("  IDs únicos       :", submission["ID_POLIGONO"].nunique())
print("  Match hidden     : 100%")
print("  Columnas         :", submission.columns.tolist())


print("\n[4/8] Explicabilidad productor")

explanations = pd.read_csv(EXPLANATIONS)

assert len(explanations) == 59
assert explanations["ID_POLIGONO"].nunique() == 59

assert set(explanations["ID_POLIGONO"]) == set(
    hidden["ID_POLIGONO"]
)

principal = "FACTOR_AGRONOMICO_PRINCIPAL"

if principal in explanations.columns:
    assert explanations[principal].notna().all()

print("  Explicaciones    :", len(explanations))
print("  IDs únicos       :", explanations["ID_POLIGONO"].nunique())
print("  Cobertura hidden : 100%")


print("\n[5/8] Incertidumbre")

intervals = pd.read_csv(INTERVALS)

assert len(intervals) == 59
assert intervals["ID_POLIGONO"].nunique() == 59

with UNCERTAINTY.open(
    "r",
    encoding="utf-8",
) as f:
    uncertainty_report = json.load(f)

print("  Filas intervalos :", len(intervals))

for key, value in uncertainty_report.items():
    if isinstance(value, (int, float, str, bool)):
        print(f"  {key}: {value}")


print("\n[6/8] OOF científico")

oof = pd.read_csv(OOF)

print("  Filas OOF        :", len(oof))
print("  Columnas OOF:")

for col in oof.columns:
    print("   -", col)

print("\n  Primeras 3 filas OOF:")
print(oof.head(3).to_string(index=False))


print("\n[7/8] SHAP")

shap_global = pd.read_csv(SHAP_GLOBAL)
shap_agro = pd.read_csv(SHAP_AGRONOMIC)

print("  Global rows      :", len(shap_global))
print("  Agronomic rows   :", len(shap_agro))

print("\n  Top global:")
print(shap_global.head(10).to_string(index=False))

print("\n  Top agronómico:")
print(shap_agro.head(10).to_string(index=False))


print("\n[8/8] Fingerprints")

tracked_files = {
    "master_dataset": MASTER,
    "final_model": MODEL,
    "submission": SUBMISSION,
    "internal_predictions": INTERNAL,
    "producer_explanations": EXPLANATIONS,
    "interval_predictions": INTERVALS,
    "oof_uncertainty": OOF,
    "manifest": MANIFEST,
    "uncertainty_report": UNCERTAINTY,
    "shap_global": SHAP_GLOBAL,
    "shap_agronomic": SHAP_AGRONOMIC,
}

hash_rows = []

for name, path in tracked_files.items():

    if not path.exists():
        continue

    value = sha256_file(path)

    hash_rows.append(
        {
            "artifact": name,
            "path": str(path.relative_to(ROOT)),
            "sha256": value,
            "size_bytes": path.stat().st_size,
        }
    )

hash_csv = AUDIT_DIR / "artifact_hashes.csv"

pd.DataFrame(hash_rows).to_csv(
    hash_csv,
    index=False,
)


inventory = {
    "audit_version": "scientific_audit_v1_phase0",
    "created_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "dataset": {
        "rows": len(master),
        "train_rows": len(train),
        "hidden_rows": len(hidden),
        "unique_ids": master["ID_POLIGONO"].nunique(),
        "train_target_complete": bool(
            train["RENDIMIENTO_T_HA"].notna().all()
        ),
        "hidden_target_absent": bool(
            hidden["RENDIMIENTO_T_HA"].isna().all()
        ),
    },
    "model": {
        "version": bundle.get("version"),
        "features": features,
        "feature_count": len(features),
        "model_sha256": model_sha,
        "integrity_verified": (
            model_sha == EXPECTED_MODEL_SHA256
        ),
        "hyperparameters": bundle.get(
            "hyperparameters"
        ),
    },
    "submission": inspect_csv(
        SUBMISSION
    ),
    "explanations": inspect_csv(
        EXPLANATIONS
    ),
    "intervals": inspect_csv(
        INTERVALS
    ),
    "oof": inspect_csv(
        OOF
    ),
    "shap_global": inspect_csv(
        SHAP_GLOBAL
    ),
    "shap_agronomic": inspect_csv(
        SHAP_AGRONOMIC
    ),
    "artifact_hashes_file": str(
        hash_csv.relative_to(ROOT)
    ),
}


inventory_json = (
    AUDIT_DIR
    / "AUDIT_BASELINE.json"
)

with inventory_json.open(
    "w",
    encoding="utf-8",
) as f:
    json.dump(
        inventory,
        f,
        indent=2,
        ensure_ascii=False,
        default=str,
    )


baseline_md = (
    AUDIT_DIR
    / "AUDIT_BASELINE.md"
)

baseline_md.write_text(
    f"""# AgroCebada 2026 — Scientific Audit Baseline

## Estado

**PASS — línea base científica verificada.**

## Dataset

- Parcelas totales: {len(master)}
- Entrenamiento: {len(train)}
- Predicción oculta: {len(hidden)}
- IDs únicos: {master["ID_POLIGONO"].nunique()}
- Targets de entrenamiento completos: sí
- Targets ocultos presentes: no
- Intersección train/hidden: 0

## Modelo champion

- Versión: {bundle.get("version")}
- Variables: {len(features)}
- SHA-256: `{model_sha}`
- Integridad del artefacto: verificada

## Predicciones

- Parcelas predichas: {len(submission)}
- Coincidencia de IDs con hidden: 100 %

## Explicabilidad

- Explicaciones disponibles: {len(explanations)}
- Cobertura del conjunto oculto: 100 %

## Política

Este baseline no modifica el modelo ni las predicciones.
Todo experimento posterior deberá compararse contra esta línea base.
""",
    encoding="utf-8",
)


print("\n==========================================================")
print(" AGROCEBADA SCIENTIFIC BASELINE: PASS")
print("==========================================================")
print("Audit dir :", AUDIT_DIR)
print("JSON      :", inventory_json.name)
print("Markdown  :", baseline_md.name)
print("Hashes    :", hash_csv.name)
print("Modelo    :", model_sha)
print("Features  :", len(features))
print("Train     :", len(train))
print("Hidden    :", len(hidden))
print("==========================================================")
