from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.model_selection import (
    StratifiedKFold,
    GroupKFold,
)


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

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

COMPETITION_CSV = (
    REPORT_DIR
    / "competition_like_splits.csv"
)

SPATIAL_CSV = (
    REPORT_DIR
    / "spatial_group_splits.csv"
)

MANIFEST_JSON = (
    REPORT_DIR
    / "split_manifest.json"
)


# ---------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------

ID_COL = "ID_POLIGONO"
TARGET_COL = "RENDIMIENTO_T_HA"
SPLIT_COL = "CONJUNTO"
MUNICIPIO_COL = "Municipio"

TRAIN_LABEL = "ENTRENAMIENTO"
PRED_LABEL = "PREDICCION"

N_SPLITS = 5
N_REPEATS = 3
RANDOM_STATE = 42


# ---------------------------------------------------------------------
# Load ONLY labeled training data
# ---------------------------------------------------------------------

df = pd.read_csv(MASTER_CSV)

train = (
    df.loc[
        df[SPLIT_COL] == TRAIN_LABEL
    ]
    .copy()
    .reset_index(drop=True)
)

pred = (
    df.loc[
        df[SPLIT_COL] == PRED_LABEL
    ]
    .copy()
    .reset_index(drop=True)
)

assert len(train) == 138
assert len(pred) == 59

assert train[TARGET_COL].notna().all()
assert pred[TARGET_COL].isna().all()

assert set(
    train[ID_COL]
).isdisjoint(
    set(pred[ID_COL])
)


# ---------------------------------------------------------------------
# Competition-like stratification
# ---------------------------------------------------------------------
#
# FIRA confirmed stratified random sampling, but did not publish
# the actual strata.
#
# Therefore this is explicitly an APPROXIMATION.
#
# We stratify the labeled dataset by target quintiles solely to keep
# yield distributions reasonably balanced across validation folds.
# ---------------------------------------------------------------------

target_bins = pd.qcut(
    train[TARGET_COL],
    q=5,
    labels=False,
    duplicates="drop",
)

target_bins = target_bins.astype(int)

n_bins = int(
    target_bins.nunique()
)

if n_bins < 3:
    raise RuntimeError(
        "Insufficient target bins for competition-like CV."
    )

bin_counts = (
    target_bins
    .value_counts()
    .sort_index()
)

if int(bin_counts.min()) < N_SPLITS:
    raise RuntimeError(
        "At least one target bin has fewer samples "
        "than the number of CV folds."
    )


competition_rows = []
competition_summary = []

all_train_ids = set(
    train[ID_COL]
)

for repeat in range(N_REPEATS):

    seed = RANDOM_STATE + repeat

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=seed,
    )

    fold_validation_union = set()

    for fold, (
        train_idx,
        valid_idx,
    ) in enumerate(
        cv.split(
            train,
            target_bins,
        ),
        start=1,
    ):

        fold_train = train.iloc[
            train_idx
        ]

        fold_valid = train.iloc[
            valid_idx
        ]

        train_ids = set(
            fold_train[ID_COL]
        )

        valid_ids = set(
            fold_valid[ID_COL]
        )

        assert train_ids.isdisjoint(
            valid_ids
        )

        assert (
            train_ids
            | valid_ids
        ) == all_train_ids

        fold_validation_union.update(
            valid_ids
        )

        for idx in valid_idx:

            competition_rows.append(
                {
                    "repeat": (
                        repeat + 1
                    ),
                    "fold": fold,
                    "seed": seed,
                    "ID_POLIGONO": train.loc[
                        idx,
                        ID_COL,
                    ],
                    "Municipio": train.loc[
                        idx,
                        MUNICIPIO_COL,
                    ],
                    "RENDIMIENTO_T_HA": float(
                        train.loc[
                            idx,
                            TARGET_COL,
                        ]
                    ),
                    "target_bin": int(
                        target_bins.loc[
                            idx
                        ]
                    ),
                }
            )

        competition_summary.append(
            {
                "repeat": (
                    repeat + 1
                ),
                "fold": fold,
                "seed": seed,
                "train_size": int(
                    len(train_idx)
                ),
                "valid_size": int(
                    len(valid_idx)
                ),
                "valid_target_mean": float(
                    fold_valid[
                        TARGET_COL
                    ].mean()
                ),
                "valid_target_std": float(
                    fold_valid[
                        TARGET_COL
                    ].std()
                ),
                "valid_target_min": float(
                    fold_valid[
                        TARGET_COL
                    ].min()
                ),
                "valid_target_max": float(
                    fold_valid[
                        TARGET_COL
                    ].max()
                ),
            }
        )

    assert (
        fold_validation_union
        == all_train_ids
    ), (
        "Not every training parcel appeared "
        "exactly once as validation within a repeat."
    )


competition_df = pd.DataFrame(
    competition_rows
)

expected_competition_rows = (
    len(train)
    * N_REPEATS
)

assert len(
    competition_df
) == expected_competition_rows

validation_counts = (
    competition_df[
        ID_COL
    ]
    .value_counts()
)

assert (
    validation_counts
    == N_REPEATS
).all(), (
    "Each training parcel must appear "
    "once as validation per repeat."
)


# ---------------------------------------------------------------------
# Spatial robustness: GroupKFold by Municipio
# ---------------------------------------------------------------------

groups = train[
    MUNICIPIO_COL
]

unique_groups = int(
    groups.nunique()
)

assert unique_groups >= N_SPLITS

spatial_cv = GroupKFold(
    n_splits=N_SPLITS
)

spatial_rows = []
spatial_summary = []

spatial_validation_union = set()

for fold, (
    train_idx,
    valid_idx,
) in enumerate(
    spatial_cv.split(
        train,
        train[TARGET_COL],
        groups=groups,
    ),
    start=1,
):

    fold_train = train.iloc[
        train_idx
    ]

    fold_valid = train.iloc[
        valid_idx
    ]

    train_ids = set(
        fold_train[ID_COL]
    )

    valid_ids = set(
        fold_valid[ID_COL]
    )

    assert train_ids.isdisjoint(
        valid_ids
    )

    train_municipalities = set(
        fold_train[
            MUNICIPIO_COL
        ]
    )

    valid_municipalities = set(
        fold_valid[
            MUNICIPIO_COL
        ]
    )

    assert train_municipalities.isdisjoint(
        valid_municipalities
    ), (
        "Municipality leakage detected "
        "inside spatial CV."
    )

    spatial_validation_union.update(
        valid_ids
    )

    for idx in valid_idx:

        spatial_rows.append(
            {
                "fold": fold,
                "ID_POLIGONO": train.loc[
                    idx,
                    ID_COL,
                ],
                "Municipio": train.loc[
                    idx,
                    MUNICIPIO_COL,
                ],
                "RENDIMIENTO_T_HA": float(
                    train.loc[
                        idx,
                        TARGET_COL,
                    ]
                ),
            }
        )

    spatial_summary.append(
        {
            "fold": fold,
            "train_size": int(
                len(train_idx)
            ),
            "valid_size": int(
                len(valid_idx)
            ),
            "train_municipalities": sorted(
                train_municipalities
            ),
            "valid_municipalities": sorted(
                valid_municipalities
            ),
            "valid_target_mean": float(
                fold_valid[
                    TARGET_COL
                ].mean()
            ),
            "valid_target_std": float(
                fold_valid[
                    TARGET_COL
                ].std()
            ),
            "valid_target_min": float(
                fold_valid[
                    TARGET_COL
                ].min()
            ),
            "valid_target_max": float(
                fold_valid[
                    TARGET_COL
                ].max()
            ),
        }
    )


assert (
    spatial_validation_union
    == all_train_ids
)

spatial_df = pd.DataFrame(
    spatial_rows
)

assert len(
    spatial_df
) == len(train)

assert spatial_df[
    ID_COL
].is_unique


# ---------------------------------------------------------------------
# Explicit prediction-set isolation check
# ---------------------------------------------------------------------

hidden_ids = set(
    pred[ID_COL]
)

assert hidden_ids.isdisjoint(
    set(
        competition_df[
            ID_COL
        ]
    )
)

assert hidden_ids.isdisjoint(
    set(
        spatial_df[
            ID_COL
        ]
    )
)


# ---------------------------------------------------------------------
# Save frozen splits
# ---------------------------------------------------------------------

competition_df.to_csv(
    COMPETITION_CSV,
    index=False,
    encoding="utf-8",
)

spatial_df.to_csv(
    SPATIAL_CSV,
    index=False,
    encoding="utf-8",
)


manifest = {
    "methodology": {
        "competition_like": {
            "purpose": (
                "Approximation to stratified random "
                "sampling; official FIRA strata "
                "were not published."
            ),
            "strategy": (
                "StratifiedKFold using target "
                "quintiles."
            ),
            "n_splits": N_SPLITS,
            "n_repeats": N_REPEATS,
            "seeds": [
                RANDOM_STATE + i
                for i in range(
                    N_REPEATS
                )
            ],
            "target_bins": n_bins,
        },
        "spatial": {
            "purpose": (
                "Territorial generalization "
                "stress-test."
            ),
            "strategy": (
                "GroupKFold by Municipio."
            ),
            "n_splits": N_SPLITS,
            "unique_municipalities": (
                unique_groups
            ),
        },
    },
    "dataset": {
        "training_rows": int(
            len(train)
        ),
        "hidden_prediction_rows": int(
            len(pred)
        ),
        "hidden_prediction_rows_used": 0,
    },
    "target_bin_counts": {
        str(k): int(v)
        for k, v in (
            bin_counts.items()
        )
    },
    "competition_folds": (
        competition_summary
    ),
    "spatial_folds": (
        spatial_summary
    ),
}


with MANIFEST_JSON.open(
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        manifest,
        f,
        indent=2,
        ensure_ascii=False,
    )


# ---------------------------------------------------------------------
# Console report
# ---------------------------------------------------------------------

print("=" * 76)
print("AGROCEBADA - FROZEN VALIDATION SPLITS")
print("=" * 76)

print(
    f"Training parcels:              "
    f"{len(train)}"
)

print(
    f"Hidden prediction parcels:     "
    f"{len(pred)}"
)

print(
    f"Hidden parcels used in CV:     "
    f"0"
)

print(
    f"Competition-like folds:        "
    f"{N_SPLITS} x {N_REPEATS} "
    f"= {N_SPLITS * N_REPEATS}"
)

print(
    f"Target quantile bins:          "
    f"{n_bins}"
)

print(
    f"Competition validation rows:   "
    f"{len(competition_df)}"
)

print(
    f"Spatial folds:                 "
    f"{N_SPLITS}"
)

print(
    f"Municipalities:                "
    f"{unique_groups}"
)

print(
    f"Spatial validation rows:       "
    f"{len(spatial_df)}"
)


print("\nTARGET BIN COUNTS")

for bin_id, count in (
    bin_counts.items()
):
    print(
        f"Bin {int(bin_id)}: "
        f"{int(count)}"
    )


print("\nCOMPETITION-LIKE FOLDS")

for row in competition_summary:

    print(
        f"R{row['repeat']} "
        f"F{row['fold']} | "
        f"train={row['train_size']:3d} | "
        f"valid={row['valid_size']:2d} | "
        f"mean={row['valid_target_mean']:.3f}"
    )


print("\nSPATIAL FOLDS")

for row in spatial_summary:

    municipios = ", ".join(
        row[
            "valid_municipalities"
        ]
    )

    print(
        f"F{row['fold']} | "
        f"train={row['train_size']:3d} | "
        f"valid={row['valid_size']:2d} | "
        f"municipios=[{municipios}] | "
        f"mean={row['valid_target_mean']:.3f}"
    )


print("\n[OK] Validation splits frozen successfully.")

print(
    f"Competition splits: {COMPETITION_CSV}"
)

print(
    f"Spatial splits:     {SPATIAL_CSV}"
)

print(
    f"Manifest:           {MANIFEST_JSON}"
)
