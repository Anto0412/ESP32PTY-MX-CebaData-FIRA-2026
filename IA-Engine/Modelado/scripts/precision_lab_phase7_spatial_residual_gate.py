from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import (
    pearsonr,
    spearmanr,
)


# ============================================================
# PATHS
# ============================================================

ROOT = Path.cwd()

MODELADO = (
    ROOT
    / "IA-Engine"
    / "Modelado"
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


N_PERMUTATIONS = 10_000
SEED = 20261013

K_VALUES = [
    1,
    3,
    5,
    10,
]


# ============================================================
# DISTANCE
# ============================================================

def haversine_matrix(
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
) -> np.ndarray:

    radius_km = 6371.0088

    lat = np.radians(
        lat_deg
    )

    lon = np.radians(
        lon_deg
    )

    lat1 = lat[
        :,
        None,
    ]

    lat2 = lat[
        None,
        :,
    ]

    dlat = (
        lat2
        - lat1
    )

    dlon = (
        lon[
            None,
            :
        ]
        - lon[
            :,
            None
        ]
    )


    a = (
        np.sin(
            dlat / 2
        )
        ** 2
        +
        np.cos(
            lat1
        )
        *
        np.cos(
            lat2
        )
        *
        np.sin(
            dlon / 2
        )
        ** 2
    )


    c = (
        2
        * np.arcsin(
            np.sqrt(
                np.clip(
                    a,
                    0,
                    1,
                )
            )
        )
    )

    return (
        radius_km
        * c
    )


def knn_indices(
    distance_matrix: np.ndarray,
    k: int,
) -> np.ndarray:

    return np.argsort(
        distance_matrix,
        axis=1,
    )[
        :,
        1:k + 1,
    ]


def neighbor_mean(
    residuals: np.ndarray,
    neighbors: np.ndarray,
) -> np.ndarray:

    return residuals[
        neighbors
    ].mean(
        axis=1
    )


def safe_spearman(
    a,
    b,
):
    result = spearmanr(
        a,
        b,
    )

    return (
        float(
            result.statistic
        ),
        float(
            result.pvalue
        ),
    )


def safe_pearson(
    a,
    b,
):
    result = pearsonr(
        a,
        b,
    )

    return (
        float(
            result.statistic
        ),
        float(
            result.pvalue
        ),
    )


# ============================================================
# LOAD
# ============================================================

print(
    "\n[1/7] Cargando datos..."
)

master = pd.read_csv(
    MASTER_PATH
)

oof = pd.read_csv(
    OOF_PATH
)


train_meta = master[
    master[
        "CONJUNTO"
    ]
    == "ENTRENAMIENTO"
][
    [
        "ID_POLIGONO",
        "Estado",
        "Municipio",
        "lat_centroid",
        "lon_centroid",
        "RENDIMIENTO_T_HA",
    ]
].copy()


assert len(
    train_meta
) == 138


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
    train_meta.drop(
        columns=[
            "RENDIMIENTO_T_HA",
        ]
    ),
    on="ID_POLIGONO",
    how="left",
    validate="one_to_one",
)


assert len(
    parcel
) == 138

assert parcel[
    [
        "lat_centroid",
        "lon_centroid",
    ]
].notna().all().all()


print(
    "  Parcelas:",
    len(
        parcel
    )
)

print(
    "  Hidden targets usados: NO"
)


# ============================================================
# DISTANCE MATRIX
# ============================================================

print(
    "\n[2/7] Calculando distancias geodésicas..."
)


distance = haversine_matrix(
    parcel[
        "lat_centroid"
    ].to_numpy(
        dtype=float
    ),

    parcel[
        "lon_centroid"
    ].to_numpy(
        dtype=float
    ),
)


np.fill_diagonal(
    distance,
    0.0,
)


nearest_distance = np.partition(
    np.where(
        distance == 0,
        np.inf,
        distance,
    ),
    0,
    axis=1,
)[
    :,
    0,
]


parcel[
    "nearest_neighbor_km"
] = (
    nearest_distance
)


print(
    "  NN median:",
    round(
        float(
            np.median(
                nearest_distance
            )
        ),
        3,
    ),
    "km"
)

print(
    "  NN P90   :",
    round(
        float(
            np.quantile(
                nearest_distance,
                0.90,
            )
        ),
        3,
    ),
    "km"
)


# ============================================================
# KNN RESIDUAL STRUCTURE
# ============================================================

print(
    "\n[3/7] Correlación residual con vecinos..."
)


residuals = parcel[
    "residual"
].to_numpy(
    dtype=float
)


observed_rows = []

neighbor_sets = {}


for k in K_VALUES:

    neighbors = knn_indices(
        distance,
        k,
    )

    neighbor_sets[
        k
    ] = neighbors


    local_mean = neighbor_mean(
        residuals,
        neighbors,
    )


    rho, rho_p = safe_spearman(
        residuals,
        local_mean,
    )


    r, r_p = safe_pearson(
        residuals,
        local_mean,
    )


    observed_rows.append(
        {
            "k":
                k,

            "spearman_rho":
                rho,

            "spearman_naive_p":
                rho_p,

            "pearson_r":
                r,

            "pearson_naive_p":
                r_p,
        }
    )


observed = pd.DataFrame(
    observed_rows
)


print(
    observed.to_string(
        index=False
    )
)


# ============================================================
# PERMUTATION TEST
# ============================================================

print(
    "\n[4/7] Permutation test 10,000x..."
)


rng = np.random.default_rng(
    SEED
)


perm_counts = {
    k: 0
    for k
    in K_VALUES
}


observed_rho = {
    int(
        row[
            "k"
        ]
    ):
        float(
            row[
                "spearman_rho"
            ]
        )

    for _, row
    in observed.iterrows()
}


for iteration in range(
    N_PERMUTATIONS
):

    shuffled = rng.permutation(
        residuals
    )


    for k in K_VALUES:

        local_mean = neighbor_mean(
            shuffled,
            neighbor_sets[
                k
            ],
        )


        rho = spearmanr(
            shuffled,
            local_mean,
        ).statistic


        # One-sided:
        # buscamos autocorrelación positiva.
        if rho >= observed_rho[
            k
        ]:

            perm_counts[
                k
            ] += 1


perm_rows = []


for k in K_VALUES:

    p_perm = (
        perm_counts[
            k
        ]
        + 1
    ) / (
        N_PERMUTATIONS
        + 1
    )


    perm_rows.append(
        {
            "k":
                k,

            "spearman_rho":
                observed_rho[
                    k
                ],

            "permutation_p_positive":
                float(
                    p_perm
                ),

            "actionable":
                bool(
                    observed_rho[
                        k
                    ]
                    >= 0.15
                    and
                    p_perm
                    < 0.05
                ),
        }
    )


perm = pd.DataFrame(
    perm_rows
)


print(
    perm.to_string(
        index=False
    )
)


# ============================================================
# NEAREST-PAIR ANALYSIS
# ============================================================

print(
    "\n[5/7] Pares espaciales conflictivos..."
)


pair_rows = []


nearest_idx = knn_indices(
    distance,
    1,
).reshape(
    -1
)


seen = set()


for i, j in enumerate(
    nearest_idx
):

    pair_key = tuple(
        sorted(
            (
                int(i),
                int(j),
            )
        )
    )


    if pair_key in seen:
        continue


    seen.add(
        pair_key
    )


    row_i = parcel.iloc[
        i
    ]

    row_j = parcel.iloc[
        j
    ]


    pair_rows.append(
        {
            "ID_A":
                row_i[
                    "ID_POLIGONO"
                ],

            "ID_B":
                row_j[
                    "ID_POLIGONO"
                ],

            "distance_km":
                float(
                    distance[
                        i,
                        j,
                    ]
                ),

            "municipio_A":
                row_i[
                    "Municipio"
                ],

            "municipio_B":
                row_j[
                    "Municipio"
                ],

            "yield_A":
                float(
                    row_i[
                        "y_true"
                    ]
                ),

            "yield_B":
                float(
                    row_j[
                        "y_true"
                    ]
                ),

            "yield_gap":
                float(
                    abs(
                        row_i[
                            "y_true"
                        ]
                        - row_j[
                            "y_true"
                        ]
                    )
                ),

            "residual_A":
                float(
                    row_i[
                        "residual"
                    ]
                ),

            "residual_B":
                float(
                    row_j[
                        "residual"
                    ]
                ),

            "residual_gap":
                float(
                    abs(
                        row_i[
                            "residual"
                        ]
                        - row_j[
                            "residual"
                        ]
                    )
                ),

            "same_residual_sign":
                bool(
                    np.sign(
                        row_i[
                            "residual"
                        ]
                    )
                    ==
                    np.sign(
                        row_j[
                            "residual"
                        ]
                    )
                ),
        }
    )


pairs = pd.DataFrame(
    pair_rows
)


pairs[
    "conflict_score"
] = (
    pairs[
        "yield_gap"
    ]
    /
    (
        pairs[
            "distance_km"
        ]
        + 0.25
    )
)


pairs = pairs.sort_values(
    "conflict_score",
    ascending=False,
)


print(
    pairs[
        [
            "ID_A",
            "ID_B",
            "distance_km",
            "municipio_A",
            "yield_A",
            "yield_B",
            "yield_gap",
            "residual_A",
            "residual_B",
        ]
    ]
    .head(
        15
    )
    .to_string(
        index=False
    )
)


# ============================================================
# ERROR VS SPATIAL ISOLATION
# ============================================================

print(
    "\n[6/7] Error vs aislamiento espacial..."
)


rho_iso, p_iso = safe_spearman(
    parcel[
        "nearest_neighbor_km"
    ],
    parcel[
        "abs_error"
    ],
)


print(
    "  Spearman NN-distance vs abs error:"
)

print(
    "    rho =",
    round(
        rho_iso,
        4,
    )
)

print(
    "    p   =",
    f"{p_iso:.6g}"
)


# ============================================================
# DECISION
# ============================================================

print(
    "\n[7/7] Gate..."
)


actionable_count = int(
    perm[
        "actionable"
    ].sum()
)


if actionable_count >= 2:

    decision = (
        "SPATIAL_RESIDUAL_SIGNAL"
    )

else:

    decision = (
        "NO_ACTIONABLE_SPATIAL_RESIDUAL_SIGNAL"
    )


observed.to_csv(
    OUT
    / "residual_spatial_correlations.csv",
    index=False,
)


perm.to_csv(
    OUT
    / "residual_spatial_permutation.csv",
    index=False,
)


pairs.to_csv(
    OUT
    / "residual_spatial_pairs.csv",
    index=False,
)


parcel.to_csv(
    OUT
    / "residual_spatial_parcel_level.csv",
    index=False,
)


report = {
    "phase":
        "precision_lab_phase7_spatial_residual_gate",

    "champion_modified":
        False,

    "hidden_targets_used":
        False,

    "n_parcels":
        len(
            parcel
        ),

    "permutations":
        N_PERMUTATIONS,

    "nearest_neighbor_km_median":
        float(
            np.median(
                nearest_distance
            )
        ),

    "nearest_neighbor_km_p90":
        float(
            np.quantile(
                nearest_distance,
                0.90,
            )
        ),

    "error_vs_isolation": {
        "spearman_rho":
            rho_iso,

        "p_value":
            p_iso,
    },

    "actionable_k_count":
        actionable_count,

    "decision":
        decision,
}


with (
    OUT
    / "PRECISION_LAB_PHASE7_SPATIAL_RESIDUAL_GATE.json"
).open(
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        report,
        f,
        indent=2,
        ensure_ascii=False,
    )


print(
    "\n=========================================================="
)

print(
    " AGROCEBADA PHASE 7 SPATIAL RESIDUAL GATE: PASS"
)

print(
    "=========================================================="
)

print(
    "Champion modificado       : NO"
)

print(
    "Hidden targets utilizados : NO"
)

print(
    "Actionable k              :",
    actionable_count,
)

print(
    "Decision                  :",
    decision,
)

print(
    "=========================================================="
)
