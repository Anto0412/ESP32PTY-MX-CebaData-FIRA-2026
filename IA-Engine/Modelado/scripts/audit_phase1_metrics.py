from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import (
    pearsonr,
    spearmanr,
    wilcoxon,
)


# ============================================================
# CONFIG
# ============================================================

ROOT = Path.cwd()

MODELADO = (
    ROOT
    / "IA-Engine"
    / "Modelado"
)

AUDIT_DIR = (
    MODELADO
    / "reports"
    / "scientific_audit_v1"
)

AUDIT_DIR.mkdir(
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

UNCERTAINTY_PATH = (
    MODELADO
    / "reports"
    / "evaluation_v2"
    / "conformal_uncertainty_report.json"
)

BOOTSTRAP_ITERATIONS = 10_000
RANDOM_SEED = 20261013


# ============================================================
# HELPERS
# ============================================================

def safe_r2(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:

    ss_res = float(
        np.sum(
            (y_true - y_pred) ** 2
        )
    )

    mean_y = float(
        np.mean(y_true)
    )

    ss_tot = float(
        np.sum(
            (y_true - mean_y) ** 2
        )
    )

    if ss_tot <= 0:
        return float("nan")

    return 1.0 - (
        ss_res / ss_tot
    )


def metric_dict(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict:

    y_true = np.asarray(
        y_true,
        dtype=float,
    )

    y_pred = np.asarray(
        y_pred,
        dtype=float,
    )

    residual = (
        y_true - y_pred
    )

    abs_error = np.abs(
        residual
    )

    sq_error = (
        residual ** 2
    )

    rmse = float(
        np.sqrt(
            np.mean(sq_error)
        )
    )

    mae = float(
        np.mean(abs_error)
    )

    median_ae = float(
        np.median(abs_error)
    )

    p90_ae = float(
        np.quantile(
            abs_error,
            0.90,
        )
    )

    bias = float(
        np.mean(residual)
    )

    mean_yield = float(
        np.mean(y_true)
    )

    r2 = safe_r2(
        y_true,
        y_pred,
    )

    within_025 = float(
        np.mean(
            abs_error <= 0.25
        )
    )

    within_050 = float(
        np.mean(
            abs_error <= 0.50
        )
    )

    within_100 = float(
        np.mean(
            abs_error <= 1.00
        )
    )

    tolerance_10pct = (
        np.abs(y_true) * 0.10
    )

    within_10pct = float(
        np.mean(
            abs_error
            <= tolerance_10pct
        )
    )

    return {
        "n": int(len(y_true)),
        "mean_yield_t_ha": mean_yield,
        "rmse_t_ha": rmse,
        "mae_t_ha": mae,
        "median_abs_error_t_ha": median_ae,
        "p90_abs_error_t_ha": p90_ae,
        "r2": r2,
        "bias_y_minus_pred_t_ha": bias,
        "nrmse_vs_mean": (
            rmse / mean_yield
            if mean_yield != 0
            else float("nan")
        ),
        "nmae_vs_mean": (
            mae / mean_yield
            if mean_yield != 0
            else float("nan")
        ),
        "within_0_25_t_ha": within_025,
        "within_0_50_t_ha": within_050,
        "within_1_00_t_ha": within_100,
        "within_10_percent": within_10pct,
    }


def percentile_ci(
    values: np.ndarray,
    alpha: float = 0.05,
) -> dict:

    values = np.asarray(
        values,
        dtype=float,
    )

    values = values[
        np.isfinite(values)
    ]

    return {
        "lower": float(
            np.quantile(
                values,
                alpha / 2,
            )
        ),
        "median": float(
            np.quantile(
                values,
                0.50,
            )
        ),
        "upper": float(
            np.quantile(
                values,
                1 - alpha / 2,
            )
        ),
    }


def subgroup_metrics(
    frame: pd.DataFrame,
    group_column: str,
) -> pd.DataFrame:

    rows = []

    for value, group in frame.groupby(
        group_column,
        dropna=False,
        observed=False,
    ):

        y_true = group[
            "y_true"
        ].to_numpy(
            dtype=float
        )

        y_pred = group[
            "y_pred"
        ].to_numpy(
            dtype=float
        )

        result = metric_dict(
            y_true,
            y_pred,
        )

        result[group_column] = (
            str(value)
        )

        result[
            "n_parcels"
        ] = int(
            group[
                "ID_POLIGONO"
            ].nunique()
        )

        result[
            "descriptive_only"
        ] = bool(
            result[
                "n_parcels"
            ] < 5
        )

        rows.append(result)

    result_df = pd.DataFrame(
        rows
    )

    first_columns = [
        group_column,
        "n_parcels",
        "descriptive_only",
    ]

    other_columns = [
        c
        for c in result_df.columns
        if c not in first_columns
    ]

    return result_df[
        first_columns
        + other_columns
    ]


def to_python(value):

    if isinstance(
        value,
        np.generic,
    ):
        return value.item()

    if isinstance(
        value,
        dict,
    ):
        return {
            k: to_python(v)
            for k, v
            in value.items()
        }

    if isinstance(
        value,
        list,
    ):
        return [
            to_python(v)
            for v in value
        ]

    return value


# ============================================================
# 1. LOAD
# ============================================================

print(
    "\n[1/10] Cargando evidencia..."
)

master = pd.read_csv(
    MASTER_PATH
)

oof = pd.read_csv(
    OOF_PATH
)

with UNCERTAINTY_PATH.open(
    "r",
    encoding="utf-8",
) as f:

    uncertainty = json.load(f)


required_oof_columns = {
    "repeat",
    "fold",
    "ID_POLIGONO",
    "y_true",
    "y_pred",
    "residual",
    "abs_residual",
}

missing = (
    required_oof_columns
    - set(oof.columns)
)

assert not missing, (
    f"Faltan columnas OOF: {missing}"
)


train_master = master[
    master[
        "CONJUNTO"
    ]
    == "ENTRENAMIENTO"
].copy()

hidden_master = master[
    master[
        "CONJUNTO"
    ]
    == "PREDICCION"
].copy()

assert len(
    train_master
) == 138

assert len(
    hidden_master
) == 59

assert hidden_master[
    "RENDIMIENTO_T_HA"
].isna().all()

assert len(
    oof
) == 414

assert oof[
    "ID_POLIGONO"
].nunique() == 138


counts_per_id = (
    oof.groupby(
        "ID_POLIGONO"
    )
    .size()
)

assert (
    counts_per_id == 3
).all(), (
    "Cada parcela debe tener "
    "exactamente 3 predicciones OOF."
)


repeat_id_counts = (
    oof.groupby(
        [
            "repeat",
            "ID_POLIGONO",
        ]
    )
    .size()
)

assert (
    repeat_id_counts == 1
).all(), (
    "Una parcela aparece más de una vez "
    "dentro de un repeat."
)


residual_check = (
    oof["y_true"]
    - oof["y_pred"]
)

assert np.allclose(
    residual_check,
    oof["residual"],
    atol=1e-10,
)

assert np.allclose(
    np.abs(
        residual_check
    ),
    oof[
        "abs_residual"
    ],
    atol=1e-10,
)


print(
    "  OOF rows       :",
    len(oof),
)

print(
    "  Parcelas únicas:",
    oof[
        "ID_POLIGONO"
    ].nunique(),
)

print(
    "  Repeticiones   :",
    sorted(
        oof[
            "repeat"
        ].unique()
    ),
)

print(
    "  Hidden utilizado: NO"
)


# ============================================================
# 2. METADATA
# ============================================================

print(
    "\n[2/10] Integrando metadata agronómica..."
)

metadata = train_master[
    [
        "ID_POLIGONO",
        "Estado",
        "Municipio",
        "AREA_HA",
        "lat_centroid",
        "lon_centroid",
    ]
].copy()


oof = oof.merge(
    metadata,
    on="ID_POLIGONO",
    how="left",
    validate="many_to_one",
)

assert oof[
    "Estado"
].notna().all()

assert oof[
    "Municipio"
].notna().all()


target_per_parcel = (
    oof.groupby(
        "ID_POLIGONO",
        as_index=False,
    )
    .agg(
        y_true=(
            "y_true",
            "first",
        )
    )
)


q_codes = pd.qcut(
    target_per_parcel[
        "y_true"
    ],
    q=5,
    labels=False,
    duplicates="drop",
)

target_per_parcel[
    "yield_quintile"
] = [
    f"Q{int(code) + 1}"
    for code in q_codes
]


quintile_map = dict(
    zip(
        target_per_parcel[
            "ID_POLIGONO"
        ],
        target_per_parcel[
            "yield_quintile"
        ],
    )
)

oof[
    "yield_quintile"
] = oof[
    "ID_POLIGONO"
].map(
    quintile_map
)


print(
    "  Estados     :",
    oof[
        "Estado"
    ].nunique(),
)

print(
    "  Municipios  :",
    oof[
        "Municipio"
    ].nunique(),
)

print(
    "  Quintiles   :",
    sorted(
        oof[
            "yield_quintile"
        ].unique()
    ),
)


# ============================================================
# 3. DUMMY BASELINE SIN LEAKAGE
# ============================================================

print(
    "\n[3/10] Construyendo Dummy fold-safe..."
)

oof[
    "dummy_pred"
] = np.nan


for repeat in sorted(
    oof[
        "repeat"
    ].unique()
):

    repeat_mask = (
        oof[
            "repeat"
        ]
        == repeat
    )

    repeat_df = oof.loc[
        repeat_mask
    ]

    total_sum = float(
        repeat_df[
            "y_true"
        ].sum()
    )

    total_n = int(
        len(
            repeat_df
        )
    )

    for fold in sorted(
        repeat_df[
            "fold"
        ].unique()
    ):

        fold_mask = (
            repeat_mask
            & (
                oof[
                    "fold"
                ]
                == fold
            )
        )

        fold_y = oof.loc[
            fold_mask,
            "y_true",
        ]

        train_sum = (
            total_sum
            - float(
                fold_y.sum()
            )
        )

        train_n = (
            total_n
            - len(
                fold_y
            )
        )

        assert train_n > 0

        train_mean = (
            train_sum
            / train_n
        )

        oof.loc[
            fold_mask,
            "dummy_pred",
        ] = train_mean


assert oof[
    "dummy_pred"
].notna().all()

print(
    "  Baseline construido usando "
    "solo datos del outer-train."
)


# ============================================================
# 4. METRICAS GLOBALES
# ============================================================

print(
    "\n[4/10] Calculando métricas globales..."
)

y_true = oof[
    "y_true"
].to_numpy(
    dtype=float
)

y_pred = oof[
    "y_pred"
].to_numpy(
    dtype=float
)

dummy_pred = oof[
    "dummy_pred"
].to_numpy(
    dtype=float
)


model_pooled = metric_dict(
    y_true,
    y_pred,
)

dummy_pooled = metric_dict(
    y_true,
    dummy_pred,
)


rmse_reduction = (
    1
    - (
        model_pooled[
            "rmse_t_ha"
        ]
        / dummy_pooled[
            "rmse_t_ha"
        ]
    )
)

mae_reduction = (
    1
    - (
        model_pooled[
            "mae_t_ha"
        ]
        / dummy_pooled[
            "mae_t_ha"
        ]
    )
)


print(
    "  RF RMSE  :",
    f"{model_pooled['rmse_t_ha']:.6f}",
)

print(
    "  RF MAE   :",
    f"{model_pooled['mae_t_ha']:.6f}",
)

print(
    "  RF R2    :",
    f"{model_pooled['r2']:.6f}",
)

print(
    "  Dummy RMSE:",
    f"{dummy_pooled['rmse_t_ha']:.6f}",
)

print(
    "  Dummy MAE :",
    f"{dummy_pooled['mae_t_ha']:.6f}",
)

print(
    "  Reducción RMSE:",
    f"{rmse_reduction * 100:.2f}%",
)


# ============================================================
# 5. METRICAS POR REPEAT
# ============================================================

print(
    "\n[5/10] Analizando estabilidad por repetición..."
)

repeat_rows = []

for repeat, group in oof.groupby(
    "repeat"
):

    model_metrics = metric_dict(
        group[
            "y_true"
        ].to_numpy(),
        group[
            "y_pred"
        ].to_numpy(),
    )

    dummy_metrics = metric_dict(
        group[
            "y_true"
        ].to_numpy(),
        group[
            "dummy_pred"
        ].to_numpy(),
    )

    repeat_rows.append(
        {
            "repeat": int(
                repeat
            ),
            "rmse_model": model_metrics[
                "rmse_t_ha"
            ],
            "mae_model": model_metrics[
                "mae_t_ha"
            ],
            "r2_model": model_metrics[
                "r2"
            ],
            "bias_model": model_metrics[
                "bias_y_minus_pred_t_ha"
            ],
            "rmse_dummy": dummy_metrics[
                "rmse_t_ha"
            ],
            "mae_dummy": dummy_metrics[
                "mae_t_ha"
            ],
            "r2_dummy": dummy_metrics[
                "r2"
            ],
            "rmse_gain_t_ha": (
                dummy_metrics[
                    "rmse_t_ha"
                ]
                - model_metrics[
                    "rmse_t_ha"
                ]
            ),
        }
    )


repeat_df = pd.DataFrame(
    repeat_rows
)

repeat_df.to_csv(
    AUDIT_DIR
    / "metrics_by_repeat.csv",
    index=False,
)

print(
    repeat_df.to_string(
        index=False
    )
)


# ============================================================
# 6. CLUSTER BOOTSTRAP
# ============================================================

print(
    "\n[6/10] Bootstrap cluster por parcela (10,000x)..."
)

unique_ids = np.array(
    sorted(
        oof[
            "ID_POLIGONO"
        ].unique()
    )
)

groups = {
    parcel_id: (
        oof[
            oof[
                "ID_POLIGONO"
            ]
            == parcel_id
        ]
        .sort_values(
            "repeat"
        )
    )
    for parcel_id
    in unique_ids
}


for parcel_id, group in groups.items():

    assert len(
        group
    ) == 3

    assert group[
        "y_true"
    ].nunique() == 1


y_matrix = np.vstack(
    [
        groups[
            parcel_id
        ][
            "y_true"
        ].to_numpy(
            dtype=float
        )
        for parcel_id
        in unique_ids
    ]
)

pred_matrix = np.vstack(
    [
        groups[
            parcel_id
        ][
            "y_pred"
        ].to_numpy(
            dtype=float
        )
        for parcel_id
        in unique_ids
    ]
)

dummy_matrix = np.vstack(
    [
        groups[
            parcel_id
        ][
            "dummy_pred"
        ].to_numpy(
            dtype=float
        )
        for parcel_id
        in unique_ids
    ]
)


rng = np.random.default_rng(
    RANDOM_SEED
)

bootstrap_rows = []

n_clusters = len(
    unique_ids
)


for iteration in range(
    1,
    BOOTSTRAP_ITERATIONS + 1,
):

    sampled = rng.integers(
        0,
        n_clusters,
        size=n_clusters,
    )

    y_b = y_matrix[
        sampled
    ].reshape(-1)

    p_b = pred_matrix[
        sampled
    ].reshape(-1)

    d_b = dummy_matrix[
        sampled
    ].reshape(-1)


    model_m = metric_dict(
        y_b,
        p_b,
    )

    dummy_m = metric_dict(
        y_b,
        d_b,
    )


    bootstrap_rows.append(
        {
            "iteration": iteration,

            "model_rmse": model_m[
                "rmse_t_ha"
            ],

            "model_mae": model_m[
                "mae_t_ha"
            ],

            "model_r2": model_m[
                "r2"
            ],

            "model_bias": model_m[
                "bias_y_minus_pred_t_ha"
            ],

            "dummy_rmse": dummy_m[
                "rmse_t_ha"
            ],

            "dummy_mae": dummy_m[
                "mae_t_ha"
            ],

            "dummy_r2": dummy_m[
                "r2"
            ],

            "delta_rmse_dummy_minus_model": (
                dummy_m[
                    "rmse_t_ha"
                ]
                - model_m[
                    "rmse_t_ha"
                ]
            ),

            "delta_mae_dummy_minus_model": (
                dummy_m[
                    "mae_t_ha"
                ]
                - model_m[
                    "mae_t_ha"
                ]
            ),

            "delta_r2_model_minus_dummy": (
                model_m[
                    "r2"
                ]
                - dummy_m[
                    "r2"
                ]
            ),
        }
    )


bootstrap_df = pd.DataFrame(
    bootstrap_rows
)

bootstrap_df.to_csv(
    AUDIT_DIR
    / "bootstrap_metrics_10000.csv",
    index=False,
)


bootstrap_summary = {
    "iterations":
        BOOTSTRAP_ITERATIONS,

    "seed":
        RANDOM_SEED,

    "method":
        (
            "Cluster bootstrap by parcel ID; "
            "all three repeated-CV OOF predictions "
            "for each sampled parcel are retained "
            "as one cluster."
        ),

    "model_rmse_ci95":
        percentile_ci(
            bootstrap_df[
                "model_rmse"
            ].to_numpy()
        ),

    "model_mae_ci95":
        percentile_ci(
            bootstrap_df[
                "model_mae"
            ].to_numpy()
        ),

    "model_r2_ci95":
        percentile_ci(
            bootstrap_df[
                "model_r2"
            ].to_numpy()
        ),

    "model_bias_ci95":
        percentile_ci(
            bootstrap_df[
                "model_bias"
            ].to_numpy()
        ),

    "delta_rmse_ci95":
        percentile_ci(
            bootstrap_df[
                "delta_rmse_dummy_minus_model"
            ].to_numpy()
        ),

    "delta_mae_ci95":
        percentile_ci(
            bootstrap_df[
                "delta_mae_dummy_minus_model"
            ].to_numpy()
        ),

    "prob_model_beats_dummy_rmse":
        float(
            np.mean(
                bootstrap_df[
                    "delta_rmse_dummy_minus_model"
                ]
                > 0
            )
        ),

    "prob_model_beats_dummy_mae":
        float(
            np.mean(
                bootstrap_df[
                    "delta_mae_dummy_minus_model"
                ]
                > 0
            )
        ),
}


with (
    AUDIT_DIR
    / "bootstrap_summary.json"
).open(
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        bootstrap_summary,
        f,
        indent=2,
        ensure_ascii=False,
    )


print(
    "  RMSE IC95:",
    bootstrap_summary[
        "model_rmse_ci95"
    ],
)

print(
    "  MAE IC95 :",
    bootstrap_summary[
        "model_mae_ci95"
    ],
)

print(
    "  R2 IC95  :",
    bootstrap_summary[
        "model_r2_ci95"
    ],
)

print(
    "  P(RF mejor Dummy | RMSE):",
    f"{bootstrap_summary['prob_model_beats_dummy_rmse']:.4f}",
)


# ============================================================
# 7. PARCEL LEVEL
# ============================================================

print(
    "\n[7/10] Analizando parcelas individuales..."
)

parcel_level = (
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
        dummy_pred_mean=(
            "dummy_pred",
            "mean",
        ),
        Estado=(
            "Estado",
            "first",
        ),
        Municipio=(
            "Municipio",
            "first",
        ),
        AREA_HA=(
            "AREA_HA",
            "first",
        ),
        lat_centroid=(
            "lat_centroid",
            "first",
        ),
        lon_centroid=(
            "lon_centroid",
            "first",
        ),
        yield_quintile=(
            "yield_quintile",
            "first",
        ),
    )
)


parcel_level[
    "residual_y_minus_pred"
] = (
    parcel_level[
        "y_true"
    ]
    - parcel_level[
        "y_pred_mean"
    ]
)

parcel_level[
    "abs_error"
] = np.abs(
    parcel_level[
        "residual_y_minus_pred"
    ]
)

parcel_level[
    "squared_error"
] = (
    parcel_level[
        "residual_y_minus_pred"
    ]
    ** 2
)

parcel_level[
    "relative_abs_error"
] = (
    parcel_level[
        "abs_error"
    ]
    / parcel_level[
        "y_true"
    ].abs()
)


parcel_level = parcel_level.sort_values(
    "abs_error",
    ascending=False,
)


parcel_level.to_csv(
    AUDIT_DIR
    / "residuals_parcel_level.csv",
    index=False,
)


worst_cases = parcel_level.head(
    20
).copy()

worst_cases.to_csv(
    AUDIT_DIR
    / "worst_cases_top20.csv",
    index=False,
)


parcel_avg_metrics = metric_dict(
    parcel_level[
        "y_true"
    ].to_numpy(),
    parcel_level[
        "y_pred_mean"
    ].to_numpy(),
)


print(
    "  Parcel-avg RMSE:",
    f"{parcel_avg_metrics['rmse_t_ha']:.6f}",
)

print(
    "  Parcel-avg MAE :",
    f"{parcel_avg_metrics['mae_t_ha']:.6f}",
)

print(
    "  Parcel-avg R2  :",
    f"{parcel_avg_metrics['r2']:.6f}",
)

print(
    "\n  Top 10 errores:"
)

print(
    worst_cases[
        [
            "ID_POLIGONO",
            "Estado",
            "Municipio",
            "y_true",
            "y_pred_mean",
            "abs_error",
            "y_pred_std",
        ]
    ]
    .head(10)
    .to_string(
        index=False
    )
)


# ============================================================
# 8. SUBGROUPS
# ============================================================

print(
    "\n[8/10] Métricas por subgrupos..."
)

estado_metrics = subgroup_metrics(
    oof,
    "Estado",
)

municipio_metrics = subgroup_metrics(
    oof,
    "Municipio",
)

quintile_metrics = subgroup_metrics(
    oof,
    "yield_quintile",
)


estado_metrics.to_csv(
    AUDIT_DIR
    / "residuals_by_estado.csv",
    index=False,
)

municipio_metrics.to_csv(
    AUDIT_DIR
    / "residuals_by_municipio.csv",
    index=False,
)

quintile_metrics.to_csv(
    AUDIT_DIR
    / "residuals_by_yield_quintile.csv",
    index=False,
)


print(
    "\n  ESTADO"
)

print(
    estado_metrics[
        [
            "Estado",
            "n_parcels",
            "rmse_t_ha",
            "mae_t_ha",
            "r2",
            "bias_y_minus_pred_t_ha",
        ]
    ].to_string(
        index=False
    )
)


print(
    "\n  QUINTILES"
)

print(
    quintile_metrics[
        [
            "yield_quintile",
            "n_parcels",
            "rmse_t_ha",
            "mae_t_ha",
            "bias_y_minus_pred_t_ha",
        ]
    ].to_string(
        index=False
    )
)


# ============================================================
# 9. INCERTIDUMBRE + CALIBRACION + RESIDUOS
# ============================================================

print(
    "\n[9/10] Incertidumbre y diagnóstico residual..."
)

q90 = float(
    uncertainty[
        "q90_absolute_error_t_ha"
    ]
)


oof[
    "covered_q90"
] = (
    oof[
        "abs_residual"
    ]
    <= q90
)


coverage_repeat = (
    oof.groupby(
        "repeat"
    )
    .agg(
        rows=(
            "ID_POLIGONO",
            "size",
        ),
        parcels=(
            "ID_POLIGONO",
            "nunique",
        ),
        coverage=(
            "covered_q90",
            "mean",
        ),
        mean_abs_error=(
            "abs_residual",
            "mean",
        ),
    )
    .reset_index()
)


coverage_repeat.to_csv(
    AUDIT_DIR
    / "coverage_by_repeat.csv",
    index=False,
)


repeat1 = oof[
    oof[
        "repeat"
    ]
    == 1
].copy()


coverage_estado = (
    repeat1.groupby(
        "Estado"
    )
    .agg(
        parcels=(
            "ID_POLIGONO",
            "nunique",
        ),
        coverage=(
            "covered_q90",
            "mean",
        ),
        mean_abs_error=(
            "abs_residual",
            "mean",
        ),
    )
    .reset_index()
)


coverage_municipio = (
    repeat1.groupby(
        "Municipio"
    )
    .agg(
        parcels=(
            "ID_POLIGONO",
            "nunique",
        ),
        coverage=(
            "covered_q90",
            "mean",
        ),
        mean_abs_error=(
            "abs_residual",
            "mean",
        ),
    )
    .reset_index()
)


coverage_estado.to_csv(
    AUDIT_DIR
    / "coverage_repeat1_by_estado.csv",
    index=False,
)

coverage_municipio.to_csv(
    AUDIT_DIR
    / "coverage_repeat1_by_municipio.csv",
    index=False,
)


pearson_resid_pred = pearsonr(
    parcel_level[
        "y_pred_mean"
    ],
    parcel_level[
        "residual_y_minus_pred"
    ],
)

spearman_abs_pred = spearmanr(
    parcel_level[
        "y_pred_mean"
    ],
    parcel_level[
        "abs_error"
    ],
)

spearman_abs_true = spearmanr(
    parcel_level[
        "y_true"
    ],
    parcel_level[
        "abs_error"
    ],
)


slope, intercept = np.polyfit(
    parcel_level[
        "y_pred_mean"
    ],
    parcel_level[
        "y_true"
    ],
    1,
)


repeat1_model_abs = (
    repeat1[
        "y_true"
    ]
    - repeat1[
        "y_pred"
    ]
).abs()

repeat1_dummy_abs = (
    repeat1[
        "y_true"
    ]
    - repeat1[
        "dummy_pred"
    ]
).abs()


wilcoxon_result = wilcoxon(
    repeat1_model_abs,
    repeat1_dummy_abs,
    alternative="less",
)


residual_diagnostics = {
    "residual_definition":
        "y_true - y_pred",

    "positive_bias_means":
        "model underprediction",

    "pearson_residual_vs_prediction": {
        "r": float(
            pearson_resid_pred.statistic
        ),
        "p_value": float(
            pearson_resid_pred.pvalue
        ),
    },

    "spearman_abs_error_vs_prediction": {
        "rho": float(
            spearman_abs_pred.statistic
        ),
        "p_value": float(
            spearman_abs_pred.pvalue
        ),
    },

    "spearman_abs_error_vs_true_yield": {
        "rho": float(
            spearman_abs_true.statistic
        ),
        "p_value": float(
            spearman_abs_true.pvalue
        ),
    },

    "calibration_line_y_true_equals_intercept_plus_slope_pred": {
        "intercept": float(
            intercept
        ),
        "slope": float(
            slope
        ),
    },

    "wilcoxon_repeat1_abs_error_model_less_than_dummy": {
        "statistic": float(
            wilcoxon_result.statistic
        ),
        "p_value": float(
            wilcoxon_result.pvalue
        ),
        "note":
            (
                "Repeat 1 only, so each parcel contributes "
                "one OOF comparison."
            ),
    },
}


with (
    AUDIT_DIR
    / "residual_diagnostics.json"
).open(
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        residual_diagnostics,
        f,
        indent=2,
        ensure_ascii=False,
    )


print(
    coverage_repeat.to_string(
        index=False
    )
)

print(
    "\n  Calibration slope:",
    f"{slope:.4f}",
)

print(
    "  Calibration intercept:",
    f"{intercept:.4f}",
)

print(
    "  Wilcoxon repeat1 p:",
    f"{wilcoxon_result.pvalue:.6g}",
)


# ============================================================
# 10. MASTER REPORT
# ============================================================

print(
    "\n[10/10] Generando reporte maestro..."
)


model_vs_dummy = {
    "model": model_pooled,
    "dummy": dummy_pooled,

    "rmse_reduction_fraction":
        float(
            rmse_reduction
        ),

    "mae_reduction_fraction":
        float(
            mae_reduction
        ),
}


master_report = {
    "audit_phase":
        "phase1_statistical_validation",

    "hidden_target_used":
        False,

    "oof_rows":
        int(len(oof)),

    "training_parcels":
        int(
            oof[
                "ID_POLIGONO"
            ].nunique()
        ),

    "repeated_cv_repeats":
        int(
            oof[
                "repeat"
            ].nunique()
        ),

    "model_pooled_metrics":
        model_pooled,

    "dummy_pooled_metrics":
        dummy_pooled,

    "parcel_average_metrics":
        parcel_avg_metrics,

    "model_vs_dummy":
        model_vs_dummy,

    "bootstrap":
        bootstrap_summary,

    "q90_t_ha":
        q90,

    "coverage_by_repeat":
        coverage_repeat.to_dict(
            orient="records"
        ),

    "residual_diagnostics":
        residual_diagnostics,
}


master_report = to_python(
    master_report
)


with (
    AUDIT_DIR
    / "SCIENTIFIC_AUDIT_PHASE1.json"
).open(
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        master_report,
        f,
        indent=2,
        ensure_ascii=False,
    )


rmse_ci = bootstrap_summary[
    "model_rmse_ci95"
]

mae_ci = bootstrap_summary[
    "model_mae_ci95"
]

r2_ci = bootstrap_summary[
    "model_r2_ci95"
]


markdown = f"""# AgroCebada 2026 — Scientific Audit Phase 1

## Alcance

Auditoría estadística del modelo champion `final_v2`.

El conjunto oculto de 59 parcelas no fue utilizado para calcular métricas,
seleccionar hiperparámetros ni construir intervalos de confianza de desempeño.

## Diseño de evaluación

- Parcelas etiquetadas: 138
- Predicciones OOF: {len(oof)}
- Repeticiones: {oof['repeat'].nunique()}
- Bootstrap: {BOOTSTRAP_ITERATIONS:,} remuestras
- Unidad de remuestreo bootstrap: parcela
- Comparador: predictor medio calculado exclusivamente con el outer-train de cada fold

## Desempeño OOF pooled

- RMSE: {model_pooled['rmse_t_ha']:.4f} t/ha
- MAE: {model_pooled['mae_t_ha']:.4f} t/ha
- R²: {model_pooled['r2']:.4f}
- Bias (y - pred): {model_pooled['bias_y_minus_pred_t_ha']:.4f} t/ha
- RMSE relativo al rendimiento medio: {model_pooled['nrmse_vs_mean'] * 100:.2f} %
- MAE relativo al rendimiento medio: {model_pooled['nmae_vs_mean'] * 100:.2f} %

## Bootstrap cluster IC95 %

### RMSE
{rmse_ci['lower']:.4f} — {rmse_ci['upper']:.4f} t/ha

### MAE
{mae_ci['lower']:.4f} — {mae_ci['upper']:.4f} t/ha

### R²
{r2_ci['lower']:.4f} — {r2_ci['upper']:.4f}

## Comparación contra baseline fold-safe

- Dummy RMSE: {dummy_pooled['rmse_t_ha']:.4f} t/ha
- Dummy MAE: {dummy_pooled['mae_t_ha']:.4f} t/ha
- Reducción RMSE: {rmse_reduction * 100:.2f} %
- Reducción MAE: {mae_reduction * 100:.2f} %
- Probabilidad bootstrap RF mejor que Dummy por RMSE:
  {bootstrap_summary['prob_model_beats_dummy_rmse'] * 100:.2f} %

## Incertidumbre

- q90 absoluto: {q90:.4f} t/ha
- Cobertura nominal: 90 %

La cobertura por repeat está disponible en `coverage_by_repeat.csv`.

## Calibración

Ajuste descriptivo:

`y_real = {intercept:.4f} + {slope:.4f} × y_pred`

Una pendiente igual a 1 e intercepto igual a 0 representan calibración ideal.

## Advertencias metodológicas

1. Los tres repeats reutilizan las mismas 138 parcelas y no son observaciones independientes.
2. Por esta razón el bootstrap se realiza por cluster de parcela.
3. Los subgrupos con menos de cinco parcelas son exclusivamente descriptivos.
4. El conjunto oficial oculto de 59 parcelas permanece sin target conocido.
5. Estos intervalos cuantifican incertidumbre interna de validación y no garantizan desempeño fuera del dominio geográfico estudiado.
"""


(
    AUDIT_DIR
    / "SCIENTIFIC_AUDIT_PHASE1.md"
).write_text(
    markdown,
    encoding="utf-8",
)


print(
    "\n=============================================================="
)

print(
    " AGROCEBADA SCIENTIFIC AUDIT PHASE 1: PASS"
)

print(
    "=============================================================="
)

print(
    f"RF RMSE       : {model_pooled['rmse_t_ha']:.6f}"
)

print(
    f"RF MAE        : {model_pooled['mae_t_ha']:.6f}"
)

print(
    f"RF R2         : {model_pooled['r2']:.6f}"
)

print(
    f"Dummy RMSE    : {dummy_pooled['rmse_t_ha']:.6f}"
)

print(
    f"RMSE reduction: {rmse_reduction * 100:.2f}%"
)

print(
    "Bootstrap P(RF > Dummy): "
    f"{bootstrap_summary['prob_model_beats_dummy_rmse'] * 100:.2f}%"
)

print(
    f"q90           : ±{q90:.6f} t/ha"
)

print(
    "Outputs       :",
    AUDIT_DIR,
)

print(
    "=============================================================="
)
