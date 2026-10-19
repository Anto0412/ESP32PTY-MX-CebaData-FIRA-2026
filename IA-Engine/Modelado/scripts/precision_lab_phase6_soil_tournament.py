from __future__ import annotations

import json
from pathlib import Path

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

SOIL_PATH = (
    ROOT
    / "Limpieza"
    / "data"
    / "external"
    / "soilgrids_v2_250m_features.csv"
)

MODEL_PATH = (
    MODELADO
    / "models"
    / "final_v2"
    / "random_forest_agrocebada_v2.joblib"
)

COMP_SPLITS_PATH = (
    MODELADO
    / "reports"
    / "evaluation_v2"
    / "competition_like_splits.csv"
)

SPATIAL_SPLITS_PATH = (
    MODELADO
    / "reports"
    / "evaluation_v2"
    / "spatial_group_splits.csv"
)

REFERENCE_OOF_PATH = (
    MODELADO
    / "reports"
    / "evaluation_v2"
    / "final_rf_fixed_oof_for_uncertainty.csv"
)


# ============================================================
# PRE-REGISTERED SOIL SETS
# ============================================================

SOIL_PHYSICAL = [
    "SOIL_CLAY_0_30CM",
    "SOIL_SAND_0_30CM",
    "SOIL_BDOD_0_30CM",
    "SOIL_CFVO_0_30CM",
    "SOIL_WV1500_0_30CM",
]

SOIL_CHEMICAL = [
    "SOIL_SOC_0_30CM",
    "SOIL_PHH2O_0_30CM",
    "SOIL_CEC_0_30CM",
    "SOIL_NITROGEN_0_30CM",
]

SOIL_FULL = (
    SOIL_PHYSICAL
    + SOIL_CHEMICAL
)


BOOTSTRAP_ITERATIONS = 10_000
BOOTSTRAP_SEED = 20261013


# ============================================================
# HELPERS
# ============================================================

def metrics(
    y_true,
    y_pred,
):
    y_true = np.asarray(
        y_true,
        dtype=float,
    )

    y_pred = np.asarray(
        y_pred,
        dtype=float,
    )

    residual = (
        y_true
        - y_pred
    )

    return {
        "rmse":
            float(
                np.sqrt(
                    mean_squared_error(
                        y_true,
                        y_pred,
                    )
                )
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

        "bias_y_minus_pred":
            float(
                residual.mean()
            ),
    }


def build_rf(
    params: dict,
):
    return RandomForestRegressor(
        n_estimators=int(
            params.get(
                "n_estimators",
                500,
            )
        ),

        max_features=params.get(
            "max_features",
            0.5,
        ),

        min_samples_leaf=int(
            params.get(
                "min_samples_leaf",
                2,
            )
        ),

        max_depth=params.get(
            "max_depth",
            None,
        ),

        random_state=int(
            params.get(
                "random_state",
                42,
            )
        ),

        n_jobs=-1,
    )


def run_competition_cv(
    frame: pd.DataFrame,
    feature_sets: dict,
    splits: pd.DataFrame,
    rf_params: dict,
):

    rows = []

    ids_all = set(
        frame[
            "ID_POLIGONO"
        ]
    )


    for candidate, columns in (
        feature_sets.items()
    ):

        print(
            f"\n    COMP >>> {candidate}"
        )


        for repeat in sorted(
            splits[
                "repeat"
            ].unique()
        ):

            repeat_splits = splits[
                splits[
                    "repeat"
                ]
                == repeat
            ]


            for fold in sorted(
                repeat_splits[
                    "fold"
                ].unique()
            ):

                val_ids = set(
                    repeat_splits[
                        repeat_splits[
                            "fold"
                        ]
                        == fold
                    ][
                        "ID_POLIGONO"
                    ]
                )

                train_ids = (
                    ids_all
                    - val_ids
                )


                train_fold = frame[
                    frame[
                        "ID_POLIGONO"
                    ].isin(
                        train_ids
                    )
                ]

                val_fold = frame[
                    frame[
                        "ID_POLIGONO"
                    ].isin(
                        val_ids
                    )
                ]


                X_train = train_fold[
                    columns
                ]

                X_val = val_fold[
                    columns
                ]

                y_train = train_fold[
                    "RENDIMIENTO_T_HA"
                ]

                y_val = val_fold[
                    "RENDIMIENTO_T_HA"
                ]


                assert X_train.notna().all().all()
                assert X_val.notna().all().all()


                model = build_rf(
                    rf_params
                )

                model.fit(
                    X_train,
                    y_train,
                )

                pred = model.predict(
                    X_val
                )


                for (
                    parcel_id,
                    true_value,
                    pred_value,
                ) in zip(
                    val_fold[
                        "ID_POLIGONO"
                    ],
                    y_val,
                    pred,
                ):

                    rows.append(
                        {
                            "candidate":
                                candidate,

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
                                    true_value
                                ),

                            "y_pred":
                                float(
                                    pred_value
                                ),
                        }
                    )


    return pd.DataFrame(
        rows
    )


def run_spatial_cv(
    frame: pd.DataFrame,
    feature_sets: dict,
    splits: pd.DataFrame,
    rf_params: dict,
):

    rows = []

    ids_all = set(
        frame[
            "ID_POLIGONO"
        ]
    )


    for candidate, columns in (
        feature_sets.items()
    ):

        print(
            f"\n    SPATIAL >>> {candidate}"
        )


        for fold in sorted(
            splits[
                "fold"
            ].unique()
        ):

            val_ids = set(
                splits[
                    splits[
                        "fold"
                    ]
                    == fold
                ][
                    "ID_POLIGONO"
                ]
            )

            train_ids = (
                ids_all
                - val_ids
            )


            train_fold = frame[
                frame[
                    "ID_POLIGONO"
                ].isin(
                    train_ids
                )
            ]

            val_fold = frame[
                frame[
                    "ID_POLIGONO"
                ].isin(
                    val_ids
                )
            ]


            model = build_rf(
                rf_params
            )

            model.fit(
                train_fold[
                    columns
                ],
                train_fold[
                    "RENDIMIENTO_T_HA"
                ],
            )


            pred = model.predict(
                val_fold[
                    columns
                ]
            )


            for (
                parcel_id,
                true_value,
                pred_value,
            ) in zip(
                val_fold[
                    "ID_POLIGONO"
                ],
                val_fold[
                    "RENDIMIENTO_T_HA"
                ],
                pred,
            ):

                rows.append(
                    {
                        "candidate":
                            candidate,

                        "fold":
                            int(
                                fold
                            ),

                        "ID_POLIGONO":
                            parcel_id,

                        "Municipio":
                            val_fold.loc[
                                val_fold[
                                    "ID_POLIGONO"
                                ]
                                == parcel_id,
                                "Municipio",
                            ].iloc[
                                0
                            ],

                        "y_true":
                            float(
                                true_value
                            ),

                        "y_pred":
                            float(
                                pred_value
                            ),
                    }
                )


    return pd.DataFrame(
        rows
    )


def parcel_average(
    group: pd.DataFrame,
):
    return (
        group.groupby(
            "ID_POLIGONO",
            as_index=False,
        )
        .agg(
            y_true=(
                "y_true",
                "first",
            ),

            y_pred=(
                "y_pred",
                "mean",
            ),
        )
    )


def bootstrap_delta(
    champion: pd.DataFrame,
    challenger: pd.DataFrame,
):

    merged = champion.merge(
        challenger,
        on="ID_POLIGONO",
        suffixes=(
            "_champ",
            "_chall",
        ),
        validate="one_to_one",
    )


    assert len(
        merged
    ) == 138

    rng = np.random.default_rng(
        BOOTSTRAP_SEED
    )

    y = merged[
        "y_true_champ"
    ].to_numpy(
        dtype=float
    )

    champ = merged[
        "y_pred_champ"
    ].to_numpy(
        dtype=float
    )

    chall = merged[
        "y_pred_chall"
    ].to_numpy(
        dtype=float
    )


    n = len(
        merged
    )

    deltas = np.empty(
        BOOTSTRAP_ITERATIONS,
        dtype=float,
    )


    for i in range(
        BOOTSTRAP_ITERATIONS
    ):

        idx = rng.integers(
            0,
            n,
            size=n,
        )

        rmse_champ = np.sqrt(
            np.mean(
                (
                    y[
                        idx
                    ]
                    - champ[
                        idx
                    ]
                )
                ** 2
            )
        )

        rmse_chall = np.sqrt(
            np.mean(
                (
                    y[
                        idx
                    ]
                    - chall[
                        idx
                    ]
                )
                ** 2
            )
        )

        # Positivo = challenger mejor.
        deltas[
            i
        ] = (
            rmse_champ
            - rmse_chall
        )


    return {
        "delta_rmse_median":
            float(
                np.median(
                    deltas
                )
            ),

        "delta_rmse_ci95_low":
            float(
                np.quantile(
                    deltas,
                    0.025,
                )
            ),

        "delta_rmse_ci95_high":
            float(
                np.quantile(
                    deltas,
                    0.975,
                )
            ),

        "p_challenger_better":
            float(
                np.mean(
                    deltas > 0
                )
            ),
    }


# ============================================================
# LOAD
# ============================================================

print(
    "\n[1/9] Cargando evidencia..."
)

master = pd.read_csv(
    MASTER_PATH
)

soil = pd.read_csv(
    SOIL_PATH
)

comp_splits = pd.read_csv(
    COMP_SPLITS_PATH
)

spatial_splits = pd.read_csv(
    SPATIAL_SPLITS_PATH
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

assert len(
    soil
) == 197

assert soil[
    "ID_POLIGONO"
].nunique() == 197


required_soil = set(
    SOIL_FULL
)

missing_soil = (
    required_soil
    - set(
        soil.columns
    )
)

assert not missing_soil, (
    f"Faltan soil features: "
    f"{missing_soil}"
)


# ============================================================
# MERGE
# ============================================================

print(
    "\n[2/9] Integrando suelo..."
)


full = master.merge(
    soil[
        [
            "ID_POLIGONO",
            *SOIL_FULL,
        ]
    ],
    on="ID_POLIGONO",
    how="left",
    validate="one_to_one",
)


assert len(
    full
) == 197


train = full[
    full[
        "CONJUNTO"
    ]
    == "ENTRENAMIENTO"
].copy()


hidden = full[
    full[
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

print(
    "  Missing soil:",
    int(
        train[
            SOIL_FULL
        ]
        .isna()
        .sum()
        .sum()
    ),
)


# ============================================================
# FEATURE SETS
# ============================================================

feature_sets = {
    "CHAMPION39":
        champion_features,

    "CHAMPION39_PLUS_SOIL_PHYSICAL":
        champion_features
        + SOIL_PHYSICAL,

    "CHAMPION39_PLUS_SOIL_CHEMICAL":
        champion_features
        + SOIL_CHEMICAL,

    "CHAMPION39_PLUS_SOIL_FULL":
        champion_features
        + SOIL_FULL,
}


print(
    "\n[3/9] Feature sets..."
)

for name, columns in (
    feature_sets.items()
):

    print(
        f"  {name}: "
        f"{len(columns)}"
    )


hyper = dict(
    bundle.get(
        "hyperparameters",
        {}
    )
)


# ============================================================
# COMPETITION CV
# ============================================================

print(
    "\n[4/9] Competition-like frozen CV..."
)


comp_oof = run_competition_cv(
    train,
    feature_sets,
    comp_splits,
    hyper,
)


assert len(
    comp_oof
) == (
    414
    * len(
        feature_sets
    )
)


comp_oof[
    "residual"
] = (
    comp_oof[
        "y_true"
    ]
    - comp_oof[
        "y_pred"
    ]
)


comp_oof.to_csv(
    OUT
    / "soil_challenger_oof_competition.csv",
    index=False,
)


# ============================================================
# COMP METRICS
# ============================================================

print(
    "\n[5/9] Competition metrics..."
)


comp_summary_rows = []


for candidate, group in (
    comp_oof.groupby(
        "candidate"
    )
):

    result = metrics(
        group[
            "y_true"
        ],
        group[
            "y_pred"
        ],
    )


    repeats = {}


    for repeat, rg in group.groupby(
        "repeat"
    ):

        repeats[
            int(
                repeat
            )
        ] = metrics(
            rg[
                "y_true"
            ],
            rg[
                "y_pred"
            ],
        )[
            "rmse"
        ]


    comp_summary_rows.append(
        {
            "candidate":
                candidate,

            "n_features":
                len(
                    feature_sets[
                        candidate
                    ]
                ),

            **result,

            "repeat1_rmse":
                repeats[
                    1
                ],

            "repeat2_rmse":
                repeats[
                    2
                ],

            "repeat3_rmse":
                repeats[
                    3
                ],
        }
    )


comp_summary = pd.DataFrame(
    comp_summary_rows
).sort_values(
    "rmse"
)


champ_row = comp_summary[
    comp_summary[
        "candidate"
    ]
    == "CHAMPION39"
].iloc[
    0
]


champ_rmse = float(
    champ_row[
        "rmse"
    ]
)


comp_summary[
    "delta_rmse_vs_champion"
] = (
    comp_summary[
        "rmse"
    ]
    - champ_rmse
)


print(
    comp_summary.to_string(
        index=False
    )
)


# Validate exact reconstruction

reference_rmse = metrics(
    reference_oof[
        "y_true"
    ],
    reference_oof[
        "y_pred"
    ],
)[
    "rmse"
]


reconstruction_gap = abs(
    champ_rmse
    - reference_rmse
)


print(
    "\n  Reference RMSE:",
    f"{reference_rmse:.6f}"
)

print(
    "  Rebuilt RMSE  :",
    f"{champ_rmse:.6f}"
)

print(
    "  Gap           :",
    f"{reconstruction_gap:.8f}"
)


assert reconstruction_gap < 1e-6, (
    "Champion reconstruction mismatch."
)


# ============================================================
# SPATIAL CV
# ============================================================

print(
    "\n[6/9] Spatial GroupKFold stress-test..."
)


spatial_oof = run_spatial_cv(
    train,
    feature_sets,
    spatial_splits,
    hyper,
)


spatial_oof.to_csv(
    OUT
    / "soil_challenger_oof_spatial.csv",
    index=False,
)


spatial_rows = []


for candidate, group in (
    spatial_oof.groupby(
        "candidate"
    )
):

    result = metrics(
        group[
            "y_true"
        ],
        group[
            "y_pred"
        ],
    )


    spatial_rows.append(
        {
            "candidate":
                candidate,

            **result,
        }
    )


spatial_summary = pd.DataFrame(
    spatial_rows
).sort_values(
    "rmse"
)


spatial_champ_rmse = float(
    spatial_summary.loc[
        spatial_summary[
            "candidate"
        ]
        == "CHAMPION39",
        "rmse",
    ].iloc[
        0
    ]
)


spatial_summary[
    "delta_rmse_vs_champion"
] = (
    spatial_summary[
        "rmse"
    ]
    - spatial_champ_rmse
)


print(
    spatial_summary.to_string(
        index=False
    )
)


# ============================================================
# ERROR SUBGROUPS
# ============================================================

print(
    "\n[7/9] Q1/Q5 + Chignahuapan..."
)


parcel_meta = train[
    [
        "ID_POLIGONO",
        "Estado",
        "Municipio",
        "RENDIMIENTO_T_HA",
    ]
].copy()


parcel_meta[
    "yield_quintile"
] = pd.qcut(
    parcel_meta[
        "RENDIMIENTO_T_HA"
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


subgroup_rows = []


for candidate, group in (
    comp_oof.groupby(
        "candidate"
    )
):

    avg = parcel_average(
        group
    ).merge(
        parcel_meta[
            [
                "ID_POLIGONO",
                "Municipio",
                "yield_quintile",
            ]
        ],
        on="ID_POLIGONO",
        how="left",
        validate="one_to_one",
    )


    for subgroup_name, mask in {
        "Q1":
            avg[
                "yield_quintile"
            ]
            == "Q1",

        "Q5":
            avg[
                "yield_quintile"
            ]
            == "Q5",

        "Chignahuapan":
            avg[
                "Municipio"
            ]
            == "Chignahuapan",
    }.items():

        subset = avg[
            mask
        ]

        result = metrics(
            subset[
                "y_true"
            ],
            subset[
                "y_pred"
            ],
        )


        subgroup_rows.append(
            {
                "candidate":
                    candidate,

                "subgroup":
                    subgroup_name,

                "n":
                    len(
                        subset
                    ),

                **result,
            }
        )


subgroups = pd.DataFrame(
    subgroup_rows
)


print(
    subgroups.to_string(
        index=False
    )
)


# ============================================================
# PAIRED BOOTSTRAP
# ============================================================

print(
    "\n[8/9] Paired cluster bootstrap 10,000x..."
)


champ_avg = parcel_average(
    comp_oof[
        comp_oof[
            "candidate"
        ]
        == "CHAMPION39"
    ]
)


bootstrap_rows = []


for candidate in (
    feature_sets.keys()
):

    if candidate == "CHAMPION39":
        continue


    chall_avg = parcel_average(
        comp_oof[
            comp_oof[
                "candidate"
            ]
            == candidate
        ]
    )


    result = bootstrap_delta(
        champ_avg,
        chall_avg,
    )


    bootstrap_rows.append(
        {
            "candidate":
                candidate,

            **result,
        }
    )


bootstrap_df = pd.DataFrame(
    bootstrap_rows
)


print(
    bootstrap_df.to_string(
        index=False
    )
)


# ============================================================
# PROMOTION GATE
# ============================================================

print(
    "\n[9/9] Promotion gate..."
)


gate_rows = []


for candidate in (
    feature_sets.keys()
):

    if candidate == "CHAMPION39":
        continue


    comp_row = comp_summary[
        comp_summary[
            "candidate"
        ]
        == candidate
    ].iloc[
        0
    ]


    spatial_row = spatial_summary[
        spatial_summary[
            "candidate"
        ]
        == candidate
    ].iloc[
        0
    ]


    boot_row = bootstrap_df[
        bootstrap_df[
            "candidate"
        ]
        == candidate
    ].iloc[
        0
    ]


    repeat_wins = sum(
        [
            float(
                comp_row[
                    f"repeat{i}_rmse"
                ]
            )
            <
            float(
                champ_row[
                    f"repeat{i}_rmse"
                ]
            )

            for i in [
                1,
                2,
                3,
            ]
        ]
    )


    improvement = (
        champ_rmse
        - float(
            comp_row[
                "rmse"
            ]
        )
    )


    improvement_pct = (
        improvement
        / champ_rmse
        * 100
    )


    spatial_delta = (
        float(
            spatial_row[
                "rmse"
            ]
        )
        - spatial_champ_rmse
    )


    advances = bool(
        improvement > 0
        and repeat_wins >= 2
        and float(
            boot_row[
                "p_challenger_better"
            ]
        ) >= 0.90
        and spatial_delta <= 0.02
    )


    gate_rows.append(
        {
            "candidate":
                candidate,

            "competition_rmse":
                float(
                    comp_row[
                        "rmse"
                    ]
                ),

            "improvement_t_ha":
                improvement,

            "improvement_pct":
                improvement_pct,

            "repeat_wins":
                repeat_wins,

            "bootstrap_p_better":
                float(
                    boot_row[
                        "p_challenger_better"
                    ]
                ),

            "spatial_rmse":
                float(
                    spatial_row[
                        "rmse"
                    ]
                ),

            "spatial_delta":
                spatial_delta,

            "advances_to_validation":
                advances,
        }
    )


gate = pd.DataFrame(
    gate_rows
).sort_values(
    "competition_rmse"
)


print(
    gate.to_string(
        index=False
    )
)


passing = gate[
    gate[
        "advances_to_validation"
    ]
]


if len(
    passing
):

    best = passing.sort_values(
        "competition_rmse"
    ).iloc[
        0
    ]

    decision = (
        "SOIL_CHALLENGER_PROMISING"
    )

    best_candidate = str(
        best[
            "candidate"
        ]
    )

else:

    decision = (
        "NO_SOIL_CHALLENGER_PASSED"
    )

    best_candidate = None


# ============================================================
# SAVE
# ============================================================

comp_summary.to_csv(
    OUT
    / "soil_challenger_summary_competition.csv",
    index=False,
)

spatial_summary.to_csv(
    OUT
    / "soil_challenger_summary_spatial.csv",
    index=False,
)

subgroups.to_csv(
    OUT
    / "soil_challenger_subgroups.csv",
    index=False,
)

bootstrap_df.to_csv(
    OUT
    / "soil_challenger_bootstrap.csv",
    index=False,
)

gate.to_csv(
    OUT
    / "soil_challenger_gate.csv",
    index=False,
)


report = {
    "phase":
        "precision_lab_phase6_soil_tournament",

    "champion_modified":
        False,

    "hidden_targets_used":
        False,

    "reference_rmse":
        reference_rmse,

    "rebuilt_champion_rmse":
        champ_rmse,

    "champion_spatial_rmse":
        spatial_champ_rmse,

    "soil_physical_features":
        SOIL_PHYSICAL,

    "soil_chemical_features":
        SOIL_CHEMICAL,

    "decision":
        decision,

    "best_passing_candidate":
        best_candidate,
}


with (
    OUT
    / "PRECISION_LAB_PHASE6_SOIL_TOURNAMENT.json"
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
    "\n============================================================"
)

print(
    " AGROCEBADA PHASE 6 SOIL TOURNAMENT: PASS"
)

print(
    "============================================================"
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
    "============================================================"
)
