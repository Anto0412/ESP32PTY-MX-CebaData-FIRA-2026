from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path.cwd()

MODELADO = (
    ROOT
    / "IA-Engine"
    / "Modelado"
)

REPORTS = (
    MODELADO
    / "reports"
)

EVAL = (
    REPORTS
    / "evaluation_v2"
)

AUDIT = (
    REPORTS
    / "scientific_audit_v1"
)

PRECISION = (
    REPORTS
    / "precision_lab_v1"
)

FINAL = (
    REPORTS
    / "final_evidence_pack"
)

FINAL.mkdir(
    parents=True,
    exist_ok=True,
)


MODEL_PATH = (
    MODELADO
    / "models"
    / "final_v2"
    / "random_forest_agrocebada_v2.joblib"
)

SUBMISSION_PATH = (
    MODELADO
    / "predictions"
    / "final_v2"
    / "predicciones_59_rf_v2_submission.csv"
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


def load_json(path: Path):

    if not path.exists():
        raise FileNotFoundError(path)

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


print("\n[1/7] Verificando champion...")


assert MODEL_PATH.exists()
assert SUBMISSION_PATH.exists()


model_hash = sha256(
    MODEL_PATH
)

submission_hash = sha256(
    SUBMISSION_PATH
)


EXPECTED_MODEL_HASH = (
    "e50dcc9940bff728a70b212dbf8f85a20c8ea2ecf61837e76f21ee2328cd4d"
)


assert model_hash == EXPECTED_MODEL_HASH, (
    "El modelo final_v2 cambió."
)


submission = pd.read_csv(
    SUBMISSION_PATH
)

assert len(submission) == 59
assert submission["ID_POLIGONO"].nunique() == 59


print("  Model SHA256     :", model_hash)
print("  Submission SHA256:", submission_hash)
print("  Hidden rows       :", len(submission))


print("\n[2/7] Cargando auditorías...")


phase1 = load_json(
    AUDIT
    / "SCIENTIFIC_AUDIT_PHASE1.json"
)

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


print("  Phase 1: OK")
print("  Phase 4: OK")
print("  Phase 6: OK")
print("  Phase 7: OK")


print("\n[3/7] Consolidando benchmark...")


champ = phase1[
    "model_pooled_metrics"
]


benchmark = {
    "rmse_t_ha":
        champ[
            "rmse_t_ha"
        ],

    "mae_t_ha":
        champ[
            "mae_t_ha"
        ],

    "r2":
        champ[
            "r2"
        ],

    "bias_y_minus_pred_t_ha":
        champ[
            "bias_y_minus_pred_t_ha"
        ],

    "bootstrap_rmse_ci95":
        phase1[
            "bootstrap"
        ][
            "model_rmse_ci95"
        ],

    "bootstrap_mae_ci95":
        phase1[
            "bootstrap"
        ][
            "model_mae_ci95"
        ],

    "bootstrap_r2_ci95":
        phase1[
            "bootstrap"
        ][
            "model_r2_ci95"
        ],

    "q90_t_ha":
        phase1[
            "q90_t_ha"
        ],
}


print(
    json.dumps(
        benchmark,
        indent=2,
        ensure_ascii=False,
    )
)


print("\n[4/7] Consolidando experimentos rechazados...")


temporal_summary = pd.read_csv(
    PRECISION
    / "temporal_challenger_summary.csv"
)

soil_comp = pd.read_csv(
    PRECISION
    / "soil_challenger_summary_competition.csv"
)

soil_spatial = pd.read_csv(
    PRECISION
    / "soil_challenger_summary_spatial.csv"
)

soil_gate = pd.read_csv(
    PRECISION
    / "soil_challenger_gate.csv"
)

spatial_gate = pd.read_csv(
    PRECISION
    / "residual_spatial_permutation.csv"
)


experiment_rows = []


for _, row in temporal_summary.iterrows():

    candidate = str(
        row[
            "candidate"
        ]
    )

    if candidate == "CHAMPION39":
        continue

    experiment_rows.append(
        {
            "family":
                "temporal",

            "candidate":
                candidate,

            "competition_rmse":
                float(
                    row[
                        "rmse"
                    ]
                ),

            "delta_rmse_vs_champion":
                float(
                    row[
                        "delta_rmse_vs_rebuilt_champion"
                    ]
                ),

            "decision":
                "REJECTED",
        }
    )


for _, row in soil_gate.iterrows():

    experiment_rows.append(
        {
            "family":
                "soil",

            "candidate":
                str(
                    row[
                        "candidate"
                    ]
                ),

            "competition_rmse":
                float(
                    row[
                        "competition_rmse"
                    ]
                ),

            "delta_rmse_vs_champion":
                -float(
                    row[
                        "improvement_t_ha"
                    ]
                ),

            "decision":
                (
                    "ADVANCE"
                    if bool(
                        row[
                            "advances_to_validation"
                        ]
                    )
                    else "REJECTED"
                ),
        }
    )


experiments = pd.DataFrame(
    experiment_rows
)


assert (
    experiments[
        "decision"
    ]
    == "REJECTED"
).all(), (
    "Hay un challenger marcado para avance."
)


experiments.to_csv(
    FINAL
    / "EXPERIMENT_REGISTRY.csv",
    index=False,
)


print(
    experiments.to_string(
        index=False
    )
)


print("\n[5/7] Registrando decisión científica...")


spatial_actionable = int(
    spatial_gate[
        "actionable"
    ].sum()
)


assert spatial_actionable == 0


decision = {
    "champion":
        "final_v2",

    "champion_status":
        "FROZEN",

    "promotion_decision":
        "KEEP_FINAL_V2",

    "reason":
        (
            "No tested challenger demonstrated "
            "a sufficiently large, stable and "
            "spatially robust improvement."
        ),

    "temporal_challenger":
        phase4[
            "decision"
        ],

    "soil_challenger":
        phase6[
            "decision"
        ],

    "spatial_residual_gate":
        phase7[
            "decision"
        ],

    "spatial_actionable_k":
        spatial_actionable,

    "hidden_targets_used_for_selection":
        False,

    "model_sha256":
        model_hash,

    "submission_sha256":
        submission_hash,
}


(
    FINAL
    / "FINAL_MODEL_DECISION.json"
).write_text(
    json.dumps(
        decision,
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)


print(
    json.dumps(
        decision,
        indent=2,
        ensure_ascii=False,
    )
)


print("\n[6/7] Generando defensa técnica...")


text = f"""# AgroCebada 2026 — Scientific Model Freeze

## Champion

**Modelo:** `final_v2`

**Estado:** FROZEN

**SHA-256 modelo:** `{model_hash}`

No se utilizaron los rendimientos ocultos de las 59 parcelas para selección,
ajuste, promoción de modelos o evaluación.

## Desempeño interno principal

Validación OOF repetida bajo particiones competition-like:

- RMSE: {benchmark['rmse_t_ha']:.4f} t/ha
- MAE: {benchmark['mae_t_ha']:.4f} t/ha
- R²: {benchmark['r2']:.4f}
- Bias (real - predicción): {benchmark['bias_y_minus_pred_t_ha']:.4f} t/ha

### IC95 % bootstrap por parcela

RMSE:
{benchmark['bootstrap_rmse_ci95']['lower']:.4f}
a
{benchmark['bootstrap_rmse_ci95']['upper']:.4f} t/ha

MAE:
{benchmark['bootstrap_mae_ci95']['lower']:.4f}
a
{benchmark['bootstrap_mae_ci95']['upper']:.4f} t/ha

R²:
{benchmark['bootstrap_r2_ci95']['lower']:.4f}
a
{benchmark['bootstrap_r2_ci95']['upper']:.4f}

## Incertidumbre

Intervalo interno conformal-style nominal al 90 %:

± {benchmark['q90_t_ha']:.4f} t/ha

La cobertura observada en validación interna fue aproximadamente coherente
con el nivel nominal, pero no implica garantía sobre el conjunto oculto.

## Challenger temporal

Resultado:

`{phase4['decision']}`

Las nuevas dinámicas 2025 de Sentinel-2 y Planet no mejoraron de manera
estable el RMSE frente al champion.

## Challenger edáfico

Resultado:

`{phase6['decision']}`

Las propiedades SoilGrids mostraron señal predictiva marginal, pero la
ganancia competition-like fue demasiado pequeña e inestable y algunos
conjuntos empeoraron el stress-test espacial.

## Residuos espaciales

Resultado:

`{phase7['decision']}`

No se observó una estructura residual espacial positiva suficientemente
consistente bajo pruebas de permutación para justificar un corrector espacial.

## Decisión

Se conserva `final_v2`.

Agregar complejidad adicional sin evidencia suficientemente fuerte aumentaría
el riesgo de sobreajuste sobre las 138 parcelas etiquetadas.

## Interpretación

El error remanente puede incluir información no observada por las covariables
disponibles, como manejo agronómico, variedad específica por parcela,
fertilización, daños bióticos o abióticos, condiciones micro-locales y
variabilidad del rendimiento reportado.

Esto debe interpretarse como una limitación del dominio y de la información
disponible, no como prueba de error irreducible.

## Principio de integridad

Las 59 parcelas de predicción permanecieron sin target durante todo el proceso
de selección científica.
"""


(
    FINAL
    / "SCIENTIFIC_MODEL_FREEZE.md"
).write_text(
    text,
    encoding="utf-8",
)


print(
    "  SCIENTIFIC_MODEL_FREEZE.md"
)


print("\n[7/7] Generando snapshot para jurado...")


jury = f"""# Technical Defense — AgroCebada

## Pregunta: ¿Por qué eligieron Random Forest?

Porque bajo la validación interna definida para el proyecto produjo el mejor
balance entre error predictivo, estabilidad, interpretabilidad y robustez.
Modelos y ensambles alternativos fueron evaluados, pero no demostraron una
ventaja suficientemente consistente.

## Pregunta: ¿Intentaron mejorar el modelo?

Sí. Se evaluaron tres líneas posteriores al champion:

1. dinámica temporal adicional de Sentinel-2 y Planet;
2. propiedades edáficas SoilGrids;
3. estructura espacial de los residuos.

Ninguna superó el criterio de promoción establecido.

## Pregunta: ¿Por qué no utilizaron el modelo con menor RMSE observado?

Porque una diferencia mínima de una sola estimación no es suficiente.
Exigimos consistencia entre particiones, evidencia bootstrap y ausencia de un
deterioro material del stress-test espacial.

## Pregunta: ¿Por qué aparecen coordenadas como variables importantes?

Las coordenadas capturan estructura territorial residual de la región.
Se conservaron porque las pruebas de ablación mostraron utilidad predictiva,
pero se separan explícitamente de la explicación agronómica y no se interpretan
como causas del rendimiento.

## Pregunta: ¿El modelo generaliza a cualquier región de México?

No.

El sistema fue desarrollado para el dominio geográfico y agroclimático
representado por las parcelas del reto. Su aplicación a otras regiones
requeriría validación y, posiblemente, recalibración o reentrenamiento.

## Pregunta: ¿Cuál es la precisión?

No expresamos regresión como porcentaje de accuracy.

Las métricas internas principales son:

- RMSE: {benchmark['rmse_t_ha']:.4f} t/ha
- MAE: {benchmark['mae_t_ha']:.4f} t/ha
- R²: {benchmark['r2']:.4f}

## Pregunta: ¿Qué tan confiables son los intervalos?

Se utiliza un intervalo interno conformal-style nominal al 90 %, calibrado
mediante residuos OOF.

No se afirma cobertura garantizada sobre las 59 parcelas ocultas.

## Pregunta: ¿Usaron las 59 respuestas ocultas para mejorar el modelo?

No.

Las etiquetas ocultas nunca estuvieron disponibles ni fueron utilizadas
durante selección, tuning, explicación o validación.
"""


(
    FINAL
    / "JURY_TECHNICAL_DEFENSE.md"
).write_text(
    jury,
    encoding="utf-8",
)


print(
    "\n======================================================"
)

print(
    " AGROCEBADA SCIENTIFIC FREEZE: PASS"
)

print(
    "======================================================"
)

print(
    "Champion          : final_v2"
)

print(
    "Model hash        :",
    model_hash,
)

print(
    "Model selection   : CLOSED"
)

print(
    "Hidden target use : NO"
)

print(
    "Outputs           :",
    FINAL,
)

print(
    "======================================================"
)
