from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.stats import (
    ks_2samp,
    spearmanr,
)

from sklearn.metrics import (
    pairwise_distances,
)

from sklearn.preprocessing import (
    StandardScaler,
)


ROOT = Path.cwd()

MODELADO = (
    ROOT
    / "IA-Engine"
    / "Modelado"
)

AUDIT = (
    MODELADO
    / "reports"
    / "scientific_audit_v1"
)

OUT = (
    MODELADO
    / "reports"
    / "precision_lab_v1"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


MASTER_PATH = (
    ROOT
    / "Limpieza"
    / "data"
    / "processed"
    / "master_features_agrocebada_2025.csv"
)

OOF_PATH = (
    MODELADO
    / "reports"
    / "evaluation_v2"
    / "final_rf_fixed_oof_for_uncertainty.csv"
)

MODEL_PATH = (
    MODELADO
    / "models"
    / "final_v2"
    / "random_forest_agrocebada_v2.joblib"
)

UNCERTAINTY_PATH = (
    MODELADO
    / "reports"
    / "evaluation_v2"
    / "conformal_uncertainty_report.json"
)


def bh_fdr(pvalues):
    p = np.asarray(
        pvalues,
        dtype=float,
    )

    n = len(p)

    order = np.argsort(p)

    ranked = p[order]

    q = (
        ranked
        * n
        / np.arange(
            1,
            n + 1,
        )
    )

    q = np.minimum.accumulate(
        q[::-1]
    )[::-1]

    q = np.clip(
        q,
        0,
        1,
    )

    result = np.empty(
        n,
        dtype=float,
    )

    result[order] = q

    return result


def regression_metrics(
    y,
    pred,
):
    y = np.asarray(
        y,
        dtype=float,
    )

    pred = np.asarray(
        pred,
        dtype=float,
    )

    residual = (
        y - pred
    )

    rmse = float(
        np.sqrt(
            np.mean(
                residual ** 2
            )
        )
    )

    mae = float(
        np.mean(
            np.abs(
                residual
            )
        )
    )

    ss_res = float(
        np.sum(
            residual ** 2
        )
    )

    ss_tot = float(
        np.sum(
            (
                y
                - np.mean(y)
            )
            ** 2
        )
    )

    r2 = (
        1
        - ss_res / ss_tot
        if ss_tot > 0
        else np.nan
    )

    return {
        "rmse_t_ha": rmse,
        "mae_t_ha": mae,
        "r2": float(r2),
        "bias_y_minus_pred": float(
            np.mean(
                residual
            )
        ),
    }


print(
    "\n[1/8] Cargando datos..."
)

master = pd.read_csv(
    MASTER_PATH
)

oof = pd.read_csv(
    OOF_PATH
)

bundle = joblib.load(
    MODEL_PATH
)

with UNCERTAINTY_PATH.open(
    "r",
    encoding="utf-8",
) as f:
    uncertainty = json.load(f)


features = list(
    bundle[
        "feature_names"
    ]
)

assert len(features) == 39


non_geo_features = [
    feature
    for feature
    in features
    if feature
    not in {
        "lat_centroid",
        "lon_centroid",
    }
]


train = master[
    master[
        "CONJUNTO"
    ]
    == "ENTRENAMIENTO"
].copy()

hidden = master[
    master[
        "CONJUNTO"
    ]
    == "PREDICCION"
].copy()


assert len(train) == 138
assert len(hidden) == 59


# ============================================================
# 2. PARCEL-LEVEL OOF
# ============================================================

print(
    "\n[2/8] Consolidando OOF por parcela..."
)

parcel = (
    oof.groupby(
        "ID_POLIGONO",
        as_index=False,
    )
    .agg(
        y_true=(
            "y_true",
            "first",
        ),
        y_pred_mean=(
            "y_pred",
            "mean",
        ),
        y_pred_std=(
            "y_pred",
            "std",
        ),
    )
)


parcel[
    "residual"
] = (
    parcel[
        "y_true"
    ]
    - parcel[
        "y_pred_mean"
    ]
)

parcel[
    "abs_error"
] = np.abs(
    parcel[
        "residual"
    ]
)


parcel = parcel.merge(
    train[
        [
            "ID_POLIGONO",
            "Estado",
            "Municipio",
            *features,
        ]
    ],
    on="ID_POLIGONO",
    how="left",
    validate="one_to_one",
)


parcel[
    "yield_quintile"
] = pd.qcut(
    parcel[
        "y_true"
    ],
    q=5,
    labels=[
        "Q1",
        "Q2",
        "Q3",
        "Q4",
        "Q5",
    ],
    duplicates="drop",
)


print(
    "  Parcelas:",
    len(parcel),
)


# ============================================================
# 3. PERFORMANCE MUNICIPAL — UNA FILA POR PARCELA
# ============================================================

print(
    "\n[3/8] Rendimiento por municipio..."
)

municipality_rows = []

for municipio, group in parcel.groupby(
    "Municipio"
):

    metrics = regression_metrics(
        group[
            "y_true"
        ],
        group[
            "y_pred_mean"
        ],
    )

    municipality_rows.append(
        {
            "Municipio":
                municipio,

            "n_parcels":
                len(group),

            **metrics,
        }
    )


municipality = pd.DataFrame(
    municipality_rows
).sort_values(
    [
        "n_parcels",
        "rmse_t_ha",
    ],
    ascending=[
        False,
        False,
    ],
)


municipality.to_csv(
    OUT
    / "municipality_performance.csv",
    index=False,
)


print(
    municipality.to_string(
        index=False
    )
)


# ============================================================
# 4. RELIABILITY / REGRESSION TO MEAN
# ============================================================

print(
    "\n[4/8] Curva de confiabilidad..."
)

parcel[
    "prediction_bin"
] = pd.qcut(
    parcel[
        "y_pred_mean"
    ],
    q=6,
    duplicates="drop",
)


reliability = (
    parcel.groupby(
        "prediction_bin",
        observed=True,
    )
    .agg(
        n=(
            "ID_POLIGONO",
            "size",
        ),
        pred_mean=(
            "y_pred_mean",
            "mean",
        ),
        actual_mean=(
            "y_true",
            "mean",
        ),
        bias_y_minus_pred=(
            "residual",
            "mean",
        ),
        mae=(
            "abs_error",
            "mean",
        ),
    )
    .reset_index()
)


reliability[
    "prediction_bin"
] = reliability[
    "prediction_bin"
].astype(str)


reliability.to_csv(
    OUT
    / "reliability_bins.csv",
    index=False,
)


print(
    reliability.to_string(
        index=False
    )
)


# ============================================================
# 5. FEATURE ASSOCIATIONS WITH ERROR
# ============================================================

print(
    "\n[5/8] Buscando señales residuales..."
)

association_rows = []


for feature in features:

    values = parcel[
        feature
    ].to_numpy(
        dtype=float
    )


    residual_result = spearmanr(
        values,
        parcel[
            "residual"
        ],
    )


    error_result = spearmanr(
        values,
        parcel[
            "abs_error"
        ],
    )


    association_rows.append(
        {
            "feature":
                feature,

            "rho_residual":
                float(
                    residual_result.statistic
                ),

            "p_residual":
                float(
                    residual_result.pvalue
                ),

            "rho_abs_error":
                float(
                    error_result.statistic
                ),

            "p_abs_error":
                float(
                    error_result.pvalue
                ),
        }
    )


associations = pd.DataFrame(
    association_rows
)


associations[
    "q_residual"
] = bh_fdr(
    associations[
        "p_residual"
    ]
)


associations[
    "q_abs_error"
] = bh_fdr(
    associations[
        "p_abs_error"
    ]
)


associations[
    "max_abs_rho"
] = associations[
    [
        "rho_residual",
        "rho_abs_error",
    ]
].abs().max(
    axis=1
)


associations = associations.sort_values(
    "max_abs_rho",
    ascending=False,
)


associations.to_csv(
    OUT
    / "residual_feature_associations.csv",
    index=False,
)


print(
    associations[
        [
            "feature",
            "rho_residual",
            "q_residual",
            "rho_abs_error",
            "q_abs_error",
        ]
    ]
    .head(15)
    .to_string(
        index=False
    )
)


# ============================================================
# 6. FEATURE TWINS
# ============================================================

print(
    "\n[6/8] Buscando parcelas casi gemelas..."
)

scaler = StandardScaler()

X_non_geo = scaler.fit_transform(
    train[
        non_geo_features
    ]
)


distance_matrix = pairwise_distances(
    X_non_geo,
    metric="euclidean",
)


np.fill_diagonal(
    distance_matrix,
    np.inf,
)


ids = train[
    "ID_POLIGONO"
].to_numpy()

targets = train[
    "RENDIMIENTO_T_HA"
].to_numpy(
    dtype=float
)


twin_rows = []


for i in range(
    len(train)
):

    j = int(
        np.argmin(
            distance_matrix[i]
        )
    )

    distance = float(
        distance_matrix[
            i,
            j,
        ]
    )

    yield_gap = float(
        abs(
            targets[i]
            - targets[j]
        )
    )

    twin_rows.append(
        {
            "ID_POLIGONO":
                ids[i],

            "nearest_ID":
                ids[j],

            "nongeo_distance":
                distance,

            "yield":
                targets[i],

            "nearest_yield":
                targets[j],

            "yield_gap_t_ha":
                yield_gap,

            "twin_risk":
                yield_gap
                / (
                    distance
                    + 1e-6
                ),
        }
    )


twins = pd.DataFrame(
    twin_rows
).sort_values(
    "twin_risk",
    ascending=False,
)


twins.to_csv(
    OUT
    / "feature_twins_non_geospatial.csv",
    index=False,
)


print(
    twins.head(
        15
    ).to_string(
        index=False
    )
)


# ============================================================
# 7. TRAIN ↔ HIDDEN DOMAIN SHIFT
# ============================================================

print(
    "\n[7/8] Auditando domain shift train → hidden..."
)

shift_rows = []


for feature in features:

    train_values = train[
        feature
    ].to_numpy(
        dtype=float
    )

    hidden_values = hidden[
        feature
    ].to_numpy(
        dtype=float
    )


    train_mean = float(
        np.mean(
            train_values
        )
    )

    train_std = float(
        np.std(
            train_values,
            ddof=1,
        )
    )

    hidden_mean = float(
        np.mean(
            hidden_values
        )
    )


    smd = (
        (
            hidden_mean
            - train_mean
        )
        / train_std
        if train_std > 0
        else 0.0
    )


    train_min = float(
        np.min(
            train_values
        )
    )

    train_max = float(
        np.max(
            train_values
        )
    )


    outside = (
        (
            hidden_values
            < train_min
        )
        |
        (
            hidden_values
            > train_max
        )
    )


    ks = ks_2samp(
        train_values,
        hidden_values,
    )


    shift_rows.append(
        {
            "feature":
                feature,

            "train_mean":
                train_mean,

            "hidden_mean":
                hidden_mean,

            "standardized_mean_difference":
                float(
                    smd
                ),

            "ks_statistic":
                float(
                    ks.statistic
                ),

            "ks_p":
                float(
                    ks.pvalue
                ),

            "hidden_outside_train_range_n":
                int(
                    outside.sum()
                ),

            "hidden_outside_train_range_pct":
                float(
                    outside.mean()
                ),
        }
    )


shift = pd.DataFrame(
    shift_rows
)


shift[
    "ks_q"
] = bh_fdr(
    shift[
        "ks_p"
    ]
)


shift[
    "abs_smd"
] = shift[
    "standardized_mean_difference"
].abs()


shift = shift.sort_values(
    [
        "abs_smd",
        "ks_statistic",
    ],
    ascending=False,
)


shift.to_csv(
    OUT
    / "hidden_feature_shift.csv",
    index=False,
)


print(
    shift[
        [
            "feature",
            "standardized_mean_difference",
            "ks_statistic",
            "ks_q",
            "hidden_outside_train_range_n",
        ]
    ]
    .head(15)
    .to_string(
        index=False
    )
)


# MULTIVARIATE NON-GEO DISTANCE

scaler_domain = StandardScaler()

X_train_domain = scaler_domain.fit_transform(
    train[
        non_geo_features
    ]
)

X_hidden_domain = scaler_domain.transform(
    hidden[
        non_geo_features
    ]
)


train_dist = pairwise_distances(
    X_train_domain,
    X_train_domain,
)

np.fill_diagonal(
    train_dist,
    np.inf,
)


train_nn = np.min(
    train_dist,
    axis=1,
)


hidden_dist = pairwise_distances(
    X_hidden_domain,
    X_train_domain,
)


hidden_nn = np.min(
    hidden_dist,
    axis=1,
)


threshold95 = float(
    np.quantile(
        train_nn,
        0.95,
    )
)


domain_df = pd.DataFrame(
    {
        "ID_POLIGONO":
            hidden[
                "ID_POLIGONO"
            ].to_numpy(),

        "nearest_train_distance_non_geo":
            hidden_nn,

        "outside_train_nn_95pct":
            hidden_nn
            > threshold95,
    }
)


domain_df = domain_df.sort_values(
    "nearest_train_distance_non_geo",
    ascending=False,
)


domain_df.to_csv(
    OUT
    / "hidden_domain_distance.csv",
    index=False,
)


print(
    "\n  Train NN P95:",
    round(
        threshold95,
        4,
    )
)

print(
    "  Hidden fuera P95:",
    int(
        domain_df[
            "outside_train_nn_95pct"
        ].sum()
    ),
    "/",
    len(
        domain_df
    ),
)


# ============================================================
# 8. UNCERTAINTY FAILURES + SUMMARY
# ============================================================

print(
    "\n[8/8] Analizando fallos de incertidumbre..."
)

q90 = float(
    uncertainty[
        "q90_absolute_error_t_ha"
    ]
)


diagnostic = oof[
    oof[
        "repeat"
    ].isin(
        [
            2,
            3,
        ]
    )
].copy()


diagnostic = diagnostic.merge(
    train[
        [
            "ID_POLIGONO",
            "Estado",
            "Municipio",
        ]
    ],
    on="ID_POLIGONO",
    how="left",
)


diagnostic[
    "covered"
] = (
    diagnostic[
        "abs_residual"
    ]
    <= q90
)


diagnostic[
    "yield_quintile"
] = diagnostic[
    "ID_POLIGONO"
].map(
    dict(
        zip(
            parcel[
                "ID_POLIGONO"
            ],
            parcel[
                "yield_quintile"
            ].astype(str),
        )
    )
)


coverage_state = (
    diagnostic.groupby(
        "Estado"
    )
    .agg(
        n=(
            "ID_POLIGONO",
            "size",
        ),
        coverage=(
            "covered",
            "mean",
        ),
        mae=(
            "abs_residual",
            "mean",
        ),
    )
    .reset_index()
)


coverage_quintile = (
    diagnostic.groupby(
        "yield_quintile"
    )
    .agg(
        n=(
            "ID_POLIGONO",
            "size",
        ),
        coverage=(
            "covered",
            "mean",
        ),
        mae=(
            "abs_residual",
            "mean",
        ),
    )
    .reset_index()
)


coverage_state.to_csv(
    OUT
    / "diagnostic_coverage_by_state.csv",
    index=False,
)


coverage_quintile.to_csv(
    OUT
    / "diagnostic_coverage_by_quintile.csv",
    index=False,
)


summary = {
    "phase":
        "precision_lab_phase2_error_anatomy",

    "model_changed":
        False,

    "hidden_targets_used":
        False,

    "champion":
        "final_v2",

    "training_parcels":
        len(train),

    "hidden_parcels":
        len(hidden),

    "non_geospatial_features":
        len(non_geo_features),

    "train_nn_p95_non_geo":
        threshold95,

    "hidden_outside_domain_p95":
        int(
            domain_df[
                "outside_train_nn_95pct"
            ].sum()
        ),

    "largest_feature_shifts":
        shift[
            [
                "feature",
                "standardized_mean_difference",
                "ks_q",
            ]
        ]
        .head(10)
        .to_dict(
            orient="records"
        ),

    "top_residual_associations":
        associations[
            [
                "feature",
                "rho_residual",
                "q_residual",
                "rho_abs_error",
                "q_abs_error",
            ]
        ]
        .head(10)
        .to_dict(
            orient="records"
        ),
}


with (
    OUT
    / "PRECISION_LAB_PHASE2.json"
).open(
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        summary,
        f,
        indent=2,
        ensure_ascii=False,
    )


report = f"""# AgroCebada — Precision Lab Phase 2

## Objetivo

Analizar la anatomía del error del modelo champion `final_v2`
sin modificar sus predicciones oficiales.

## Hallazgos buscados

1. Regresión hacia la media.
2. Municipios con error concentrado.
3. Variables asociadas con residuos.
4. Parcelas casi idénticas en covariables pero con rendimientos diferentes.
5. Domain shift entre entrenamiento y las 59 parcelas ocultas.
6. Cobertura de incertidumbre por subgrupo.

## Principio de evaluación

El rendimiento oculto de las 59 parcelas no fue utilizado.

## Domain shift multivariado

- Umbral P95 de distancia nearest-neighbor del entrenamiento:
  {threshold95:.4f}
- Parcelas hidden por encima de dicho umbral:
  {int(domain_df['outside_train_nn_95pct'].sum())} / {len(domain_df)}

Los archivos CSV asociados contienen el detalle completo.
"""


(
    OUT
    / "PRECISION_LAB_PHASE2.md"
).write_text(
    report,
    encoding="utf-8",
)


print(
    "\n========================================================="
)

print(
    " AGROCEBADA PRECISION LAB PHASE 2: PASS"
)

print(
    "========================================================="
)

print(
    "Champion modificado       : NO"
)

print(
    "Hidden targets utilizados : NO"
)

print(
    "Outputs                   :",
    OUT,
)

print(
    "========================================================="
)
