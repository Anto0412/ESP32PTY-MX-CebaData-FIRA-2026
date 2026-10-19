from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.pipeline import Pipeline


# ============================================================
# PATHS
# ============================================================

ROOT = Path.cwd()

DATASET = (
    ROOT
    / "DATASET_RETO_AGRO_2026"
)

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

BASIC_PATH = (
    DATASET
    / "Conjunto_datos_BASICO_AgroCebada2026.csv"
)

PRO_PATH = (
    DATASET
    / "Conjunto_datos_PRO_AgroCebada.csv"
)

MODEL_PATH = (
    MODELADO
    / "models"
    / "final_v2"
    / "random_forest_agrocebada_v2.joblib"
)

SPLITS_PATH = (
    MODELADO
    / "reports"
    / "evaluation_v2"
    / "competition_like_splits.csv"
)

REFERENCE_OOF_PATH = (
    MODELADO
    / "reports"
    / "evaluation_v2"
    / "final_rf_fixed_oof_for_uncertainty.csv"
)


# ============================================================
# CONFIG
# ============================================================

CLOUD_MAX = 30.0

SEASON_START = pd.Timestamp(
    "2025-05-01"
)

SEASON_END = pd.Timestamp(
    "2025-10-31"
)

EARLY = (
    pd.Timestamp(
        "2025-05-01"
    ),
    pd.Timestamp(
        "2025-06-30"
    ),
)

MID = (
    pd.Timestamp(
        "2025-07-01"
    ),
    pd.Timestamp(
        "2025-08-31"
    ),
)

LATE = (
    pd.Timestamp(
        "2025-09-01"
    ),
    pd.Timestamp(
        "2025-10-31"
    ),
)


BASIC_VARS = [
    "ndvi_promedio",
    "evi_promedio",
    "lai_promedio",
    "fapar_promedio",
    "ndwi_promedio",
    "msi_promedio",
    "nddi_promedio",
    "enddi_promedio",
    "dswi4_promedio",
    "ndsvi_promedio",
]


BASIC_PEAK_VARS = {
    "ndvi_promedio",
    "evi_promedio",
    "lai_promedio",
    "fapar_promedio",
}


PRO_VARS = [
    "ndvi_promedio",
    "evi_promedio",
    "lai_promedio",
    "msavi_promedio",
]


PRO_PEAK_VARS = set(
    PRO_VARS
)


# ============================================================
# HELPERS
# ============================================================

def parse_dates(
    series: pd.Series,
) -> pd.Series:

    return pd.to_datetime(
        series.astype(
            str
        ).str.strip(),
        format="%d/%m/%Y",
        errors="coerce",
    )


def normalize_cloud(
    series: pd.Series,
) -> pd.Series:

    values = pd.to_numeric(
        series,
        errors="coerce",
    )

    finite = values.dropna()

    if (
        len(finite)
        and finite.quantile(
            0.95
        )
        <= 1.0
    ):

        values = (
            values
            * 100.0
        )

    return values


def finite_mean(
    series: pd.Series,
) -> float:

    values = pd.to_numeric(
        series,
        errors="coerce",
    ).dropna()

    if values.empty:
        return np.nan

    return float(
        values.mean()
    )


def window_mean(
    group: pd.DataFrame,
    variable: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> float:

    subset = group[
        (
            group[
                "fecha"
            ]
            >= start
        )
        &
        (
            group[
                "fecha"
            ]
            <= end
        )
    ]

    return finite_mean(
        subset[
            variable
        ]
    )


def temporal_auc_normalized(
    group: pd.DataFrame,
    variable: str,
) -> float:

    subset = (
        group[
            [
                "fecha",
                variable,
            ]
        ]
        .dropna()
        .copy()
    )

    if len(
        subset
    ) < 2:
        return np.nan


    # En caso de más de una observación del mismo día,
    # primero se promedian.
    subset = (
        subset.groupby(
            "fecha",
            as_index=False,
        )[
            variable
        ]
        .mean()
        .sort_values(
            "fecha"
        )
    )


    if len(
        subset
    ) < 2:
        return np.nan


    x = (
        subset[
            "fecha"
        ]
        - subset[
            "fecha"
        ].min()
    ).dt.days.to_numpy(
        dtype=float
    )

    y = subset[
        variable
    ].to_numpy(
        dtype=float
    )


    span = (
        x.max()
        - x.min()
    )

    if span <= 0:
        return np.nan


    auc = np.trapezoid(
        y,
        x,
    )

    return float(
        auc / span
    )


def peak_doy(
    group: pd.DataFrame,
    variable: str,
) -> float:

    subset = (
        group[
            [
                "fecha",
                variable,
            ]
        ]
        .dropna()
    )

    if subset.empty:
        return np.nan


    daily = (
        subset.groupby(
            "fecha",
            as_index=False,
        )[
            variable
        ]
        .mean()
    )


    idx = daily[
        variable
    ].idxmax()

    peak_date = daily.loc[
        idx,
        "fecha",
    ]

    return float(
        peak_date.dayofyear
    )


def amplitude_p90_p10(
    group: pd.DataFrame,
    variable: str,
) -> float:

    values = pd.to_numeric(
        group[
            variable
        ],
        errors="coerce",
    ).dropna()

    if len(
        values
    ) < 3:
        return np.nan

    return float(
        values.quantile(
            0.90
        )
        - values.quantile(
            0.10
        )
    )


def build_temporal_features(
    raw: pd.DataFrame,
    source_name: str,
    sensor_name: str,
    variables: list[str],
    peak_variables: set[str],
) -> pd.DataFrame:

    df = raw.copy()

    df[
        "fecha"
    ] = parse_dates(
        df[
            "fecha_captura"
        ]
    )

    assert df[
        "fecha"
    ].notna().all(), (
        f"{source_name}: "
        "fechas inválidas."
    )


    df[
        "cloud_pct"
    ] = normalize_cloud(
        df[
            "porcentaje_nubosidad"
        ]
    )


    df = df[
        (
            df[
                "sensor"
            ]
            == sensor_name
        )
        &
        (
            df[
                "fecha"
            ]
            >= SEASON_START
        )
        &
        (
            df[
                "fecha"
            ]
            <= SEASON_END
        )
        &
        (
            df[
                "cloud_pct"
            ]
            <= CLOUD_MAX
        )
    ].copy()


    print(
        f"  {source_name}: "
        f"{len(df)} observaciones limpias"
    )

    print(
        f"  {source_name}: "
        f"{df['ID_POLIGONO'].nunique()} parcelas"
    )


    missing_vars = [
        variable
        for variable
        in variables
        if variable
        not in df.columns
    ]

    assert not missing_vars, (
        f"{source_name}: "
        f"faltan variables {missing_vars}"
    )


    rows = []


    for parcel_id, group in df.groupby(
        "ID_POLIGONO"
    ):

        row = {
            "ID_POLIGONO":
                parcel_id,

            f"T25_{source_name}_NOBS":
                int(
                    len(
                        group
                    )
                ),

            f"T25_{source_name}_NDATES":
                int(
                    group[
                        "fecha"
                    ].nunique()
                ),

            f"T25_{source_name}_CLOUD_MEAN":
                float(
                    group[
                        "cloud_pct"
                    ].mean()
                ),
        }


        for variable in variables:

            prefix = (
                f"T25_{source_name}_"
                f"{variable.replace('_promedio', '').upper()}"
            )


            row[
                f"{prefix}_EARLY"
            ] = window_mean(
                group,
                variable,
                *EARLY,
            )


            row[
                f"{prefix}_MID"
            ] = window_mean(
                group,
                variable,
                *MID,
            )


            row[
                f"{prefix}_LATE"
            ] = window_mean(
                group,
                variable,
                *LATE,
            )


            row[
                f"{prefix}_AMP"
            ] = amplitude_p90_p10(
                group,
                variable,
            )


            row[
                f"{prefix}_AUCN"
            ] = temporal_auc_normalized(
                group,
                variable,
            )


            if variable in peak_variables:

                row[
                    f"{prefix}_PEAK_DOY"
                ] = peak_doy(
                    group,
                    variable,
                )


        rows.append(
            row
        )


    features = pd.DataFrame(
        rows
    )


    return features


def metrics(
    y_true,
    y_pred,
):

    return {
        "rmse":
            float(
                mean_squared_error(
                    y_true,
                    y_pred,
                )
                ** 0.5
            ),

        "mae":
            float(
                mean_absolute_error(
                    y_true,
                    y_pred,
                )
            ),

        "r2":
            float(
                r2_score(
                    y_true,
                    y_pred,
                )
            ),

        "bias":
            float(
                np.mean(
                    np.asarray(
                        y_true
                    )
                    - np.asarray(
                        y_pred
                    )
                )
            ),
    }


# ============================================================
# LOAD
# ============================================================

print(
    "\n[1/8] Cargando..."
)

master = pd.read_csv(
    MASTER_PATH
)

basic = pd.read_csv(
    BASIC_PATH
)

pro = pd.read_csv(
    PRO_PATH
)

splits = pd.read_csv(
    SPLITS_PATH
)

reference_oof = pd.read_csv(
    REFERENCE_OOF_PATH
)

bundle = joblib.load(
    MODEL_PATH
)


champion_features = list(
    bundle[
        "feature_names"
    ]
)


assert len(
    champion_features
) == 39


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


print(
    "  Train :",
    len(train),
)

print(
    "  Hidden:",
    len(hidden),
)


# ============================================================
# FEATURE FACTORY
# ============================================================

print(
    "\n[2/8] Sentinel-2 temporal..."
)

s2_features = build_temporal_features(
    basic,
    "S2",
    "Sentinel-2",
    BASIC_VARS,
    BASIC_PEAK_VARS,
)


print(
    "\n[3/8] Planet temporal..."
)

planet_features = build_temporal_features(
    pro,
    "PLANET",
    "Planet",
    PRO_VARS,
    PRO_PEAK_VARS,
)


assert s2_features[
    "ID_POLIGONO"
].nunique() == 197

assert planet_features[
    "ID_POLIGONO"
].nunique() == 197


s2_feature_names = [
    c
    for c in s2_features.columns
    if c != "ID_POLIGONO"
]

planet_feature_names = [
    c
    for c in planet_features.columns
    if c != "ID_POLIGONO"
]


print(
    "  Features Sentinel:",
    len(
        s2_feature_names
    )
)

print(
    "  Features Planet  :",
    len(
        planet_feature_names
    )
)


# ============================================================
# MERGE
# ============================================================

print(
    "\n[4/8] Integrando features..."
)


full = (
    master.merge(
        s2_features,
        on="ID_POLIGONO",
        how="left",
        validate="one_to_one",
    )
    .merge(
        planet_features,
        on="ID_POLIGONO",
        how="left",
        validate="one_to_one",
    )
)


assert len(
    full
) == 197


full.to_csv(
    OUT
    / "temporal_features_2025_all_parcels.csv",
    index=False,
)


# ============================================================
# CANDIDATES
# ============================================================

candidate_sets = {
    "CHAMPION39":
        champion_features,

    "CHAMPION39_PLUS_S2":
        champion_features
        + s2_feature_names,

    "CHAMPION39_PLUS_PLANET":
        champion_features
        + planet_feature_names,

    "CHAMPION39_PLUS_S2_PLANET":
        champion_features
        + s2_feature_names
        + planet_feature_names,
}


print(
    "\n[5/8] Configuración de challengers..."
)

for name, cols in candidate_sets.items():

    print(
        f"  {name}: "
        f"{len(cols)} features"
    )


# ============================================================
# MODEL CONFIG
# ============================================================

hyper = dict(
    bundle.get(
        "hyperparameters",
        {}
    )
)


rf_params = {
    "n_estimators":
        int(
            hyper.get(
                "n_estimators",
                500,
            )
        ),

    "max_features":
        hyper.get(
            "max_features",
            0.5,
        ),

    "min_samples_leaf":
        int(
            hyper.get(
                "min_samples_leaf",
                2,
            )
        ),

    "max_depth":
        hyper.get(
            "max_depth",
            None,
        ),

    "random_state":
        int(
            hyper.get(
                "random_state",
                42,
            )
        ),

    "n_jobs":
        -1,
}


print(
    "\nRF PARAMS:"
)

print(
    json.dumps(
        rf_params,
        indent=2,
        default=str,
    )
)


# ============================================================
# FROZEN CV SCREEN
# ============================================================

print(
    "\n[6/8] Ejecutando frozen CV..."
)


train_full = full[
    full[
        "CONJUNTO"
    ]
    == "ENTRENAMIENTO"
].copy()


all_train_ids = set(
    train_full[
        "ID_POLIGONO"
    ]
)


oof_rows = []


for candidate_name, feature_list in candidate_sets.items():

    print(
        f"\n  >>> {candidate_name}"
    )


    for repeat in sorted(
        splits[
            "repeat"
        ].unique()
    ):

        for fold in sorted(
            splits[
                splits[
                    "repeat"
                ]
                == repeat
            ][
                "fold"
            ].unique()
        ):

            val_ids = set(
                splits[
                    (
                        splits[
                            "repeat"
                        ]
                        == repeat
                    )
                    &
                    (
                        splits[
                            "fold"
                        ]
                        == fold
                    )
                ][
                    "ID_POLIGONO"
                ]
            )


            train_ids = (
                all_train_ids
                - val_ids
            )


            train_fold = train_full[
                train_full[
                    "ID_POLIGONO"
                ].isin(
                    train_ids
                )
            ]


            val_fold = train_full[
                train_full[
                    "ID_POLIGONO"
                ].isin(
                    val_ids
                )
            ]


            assert (
                len(train_fold)
                + len(val_fold)
                == 138
            )


            X_train = train_fold[
                feature_list
            ]

            y_train = train_fold[
                "RENDIMIENTO_T_HA"
            ]


            X_val = val_fold[
                feature_list
            ]

            y_val = val_fold[
                "RENDIMIENTO_T_HA"
            ]


            pipeline = Pipeline(
                steps=[
                    (
                        "imputer",
                        SimpleImputer(
                            strategy="median",
                        ),
                    ),
                    (
                        "rf",
                        RandomForestRegressor(
                            **rf_params
                        ),
                    ),
                ]
            )


            pipeline.fit(
                X_train,
                y_train,
            )


            pred = pipeline.predict(
                X_val
            )


            for (
                parcel_id,
                y_true_value,
                y_pred_value,
            ) in zip(
                val_fold[
                    "ID_POLIGONO"
                ],
                y_val,
                pred,
            ):

                oof_rows.append(
                    {
                        "candidate":
                            candidate_name,

                        "repeat":
                            int(
                                repeat
                            ),

                        "fold":
                            int(
                                fold
                            ),

                        "ID_POLIGONO":
                            parcel_id,

                        "y_true":
                            float(
                                y_true_value
                            ),

                        "y_pred":
                            float(
                                y_pred_value
                            ),
                    }
                )


oof = pd.DataFrame(
    oof_rows
)


oof[
    "residual"
] = (
    oof[
        "y_true"
    ]
    - oof[
        "y_pred"
    ]
)


oof[
    "abs_error"
] = np.abs(
    oof[
        "residual"
    ]
)


oof.to_csv(
    OUT
    / "temporal_challenger_oof.csv",
    index=False,
)


# ============================================================
# METRICS
# ============================================================

print(
    "\n[7/8] Comparando challengers..."
)


summary_rows = []


for candidate, group in oof.groupby(
    "candidate"
):

    m = metrics(
        group[
            "y_true"
        ],
        group[
            "y_pred"
        ],
    )


    repeat_rmse = []


    for repeat, repeat_group in group.groupby(
        "repeat"
    ):

        repeat_m = metrics(
            repeat_group[
                "y_true"
            ],
            repeat_group[
                "y_pred"
            ],
        )

        repeat_rmse.append(
            repeat_m[
                "rmse"
            ]
        )


    summary_rows.append(
        {
            "candidate":
                candidate,

            "n_features":
                len(
                    candidate_sets[
                        candidate
                    ]
                ),

            **m,

            "repeat1_rmse":
                repeat_rmse[
                    0
                ],

            "repeat2_rmse":
                repeat_rmse[
                    1
                ],

            "repeat3_rmse":
                repeat_rmse[
                    2
                ],
        }
    )


summary = pd.DataFrame(
    summary_rows
).sort_values(
    "rmse"
)


champion_rebuilt = float(
    summary.loc[
        summary[
            "candidate"
        ]
        == "CHAMPION39",
        "rmse",
    ].iloc[
        0
    ]
)


summary[
    "delta_rmse_vs_rebuilt_champion"
] = (
    summary[
        "rmse"
    ]
    - champion_rebuilt
)


reference_metrics = metrics(
    reference_oof[
        "y_true"
    ],
    reference_oof[
        "y_pred"
    ],
)


official_reference_rmse = (
    reference_metrics[
        "rmse"
    ]
)


summary[
    "delta_rmse_vs_reference_oof"
] = (
    summary[
        "rmse"
    ]
    - official_reference_rmse
)


summary.to_csv(
    OUT
    / "temporal_challenger_summary.csv",
    index=False,
)


print(
    summary.to_string(
        index=False
    )
)


print(
    "\nReferencia OOF congelada:"
)

print(
    f"  RMSE: "
    f"{reference_metrics['rmse']:.6f}"
)

print(
    f"  MAE : "
    f"{reference_metrics['mae']:.6f}"
)

print(
    f"  R2  : "
    f"{reference_metrics['r2']:.6f}"
)


reconstruction_gap = abs(
    champion_rebuilt
    - official_reference_rmse
)


print(
    "\nGap reconstrucción champion:"
)

print(
    f"  {reconstruction_gap:.6f} t/ha"
)


# No abortamos por diferencias pequeñas
# de aleatoriedad, pero sí si la reconstrucción
# se aleja demasiado.
assert reconstruction_gap < 0.03, (
    "La reconstrucción del champion "
    "no es suficientemente comparable "
    "con el OOF congelado."
)


# ============================================================
# DECISION
# ============================================================

print(
    "\n[8/8] Gate de promoción..."
)


winner = summary.iloc[
    0
].to_dict()


champion_row = summary[
    summary[
        "candidate"
    ]
    == "CHAMPION39"
].iloc[
    0
]


challengers = summary[
    summary[
        "candidate"
    ]
    != "CHAMPION39"
].copy()


challengers[
    "repeat_wins"
] = (
    challengers[
        [
            "repeat1_rmse",
            "repeat2_rmse",
            "repeat3_rmse",
        ]
    ]
    .to_numpy()
    <
    champion_row[
        [
            "repeat1_rmse",
            "repeat2_rmse",
            "repeat3_rmse",
        ]
    ]
    .to_numpy()
).sum(
    axis=1
)


challengers[
    "improvement_pct"
] = (
    (
        champion_rebuilt
        - challengers[
            "rmse"
        ]
    )
    /
    champion_rebuilt
    * 100
)


challengers[
    "passes_screen"
] = (
    (
        challengers[
            "rmse"
        ]
        < champion_rebuilt
    )
    &
    (
        challengers[
            "repeat_wins"
        ]
        >= 2
    )
)


challengers.to_csv(
    OUT
    / "temporal_challenger_gate.csv",
    index=False,
)


print(
    challengers[
        [
            "candidate",
            "rmse",
            "mae",
            "r2",
            "improvement_pct",
            "repeat_wins",
            "passes_screen",
        ]
    ].to_string(
        index=False
    )
)


passing = challengers[
    challengers[
        "passes_screen"
    ]
]


if len(
    passing
):

    best = passing.sort_values(
        "rmse"
    ).iloc[
        0
    ]

    decision = (
        "TEMPORAL_SIGNAL_PROMISING"
    )

    best_candidate = str(
        best[
            "candidate"
        ]
    )

else:

    decision = (
        "NO_TEMPORAL_CHALLENGER_PASSED"
    )

    best_candidate = None


report = {
    "phase":
        "precision_lab_phase4_temporal_challenger",

    "champion_modified":
        False,

    "hidden_targets_used":
        False,

    "cloud_threshold_pct":
        CLOUD_MAX,

    "season_window":
        [
            str(
                SEASON_START.date()
            ),
            str(
                SEASON_END.date()
            ),
        ],

    "calendar_windows_are_exact_phenology":
        False,

    "official_reference_rmse":
        official_reference_rmse,

    "rebuilt_champion_rmse":
        champion_rebuilt,

    "reconstruction_gap":
        reconstruction_gap,

    "decision":
        decision,

    "best_passing_candidate":
        best_candidate,
}


with (
    OUT
    / "PRECISION_LAB_PHASE4_TEMPORAL_CHALLENGER.json"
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
    "\n========================================================"
)

print(
    " AGROCEBADA PHASE 4 TEMPORAL CHALLENGER: PASS"
)

print(
    "========================================================"
)

print(
    "Champion oficial modificado : NO"
)

print(
    "Hidden targets utilizados   : NO"
)

print(
    "Decision                    :",
    decision,
)

print(
    "Best passing candidate      :",
    best_candidate,
)

print(
    "========================================================"
)
