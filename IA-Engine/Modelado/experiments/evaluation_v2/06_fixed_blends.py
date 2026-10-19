from pathlib import Path
import math

import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = THIS_FILE.parents[4]

REPORT_DIR = (
    PROJECT_ROOT
    / "IA-Engine"
    / "Modelado"
    / "reports"
    / "evaluation_v2"
)

COMP_FILE = (
    REPORT_DIR
    / "base_oof_predictions_competition.csv"
)

SPATIAL_FILE = (
    REPORT_DIR
    / "base_oof_predictions_spatial.csv"
)

OUTPUT = (
    REPORT_DIR
    / "fixed_blends_comparison.csv"
)


def metrics(y_true, y_pred):

    return {
        "rmse": math.sqrt(
            mean_squared_error(
                y_true,
                y_pred,
            )
        ),
        "mae": mean_absolute_error(
            y_true,
            y_pred,
        ),
        "r2": r2_score(
            y_true,
            y_pred,
        ),
    }


BLENDS = {
    "RF_ET_MEAN": {
        "models": [
            "RandomForest",
            "ExtraTrees",
        ],
        "method": "mean",
    },

    "RF_ET_LGBM_MEAN": {
        "models": [
            "RandomForest",
            "ExtraTrees",
            "LightGBM",
        ],
        "method": "mean",
    },

    "RF_ET_LGBM_MEDIAN": {
        "models": [
            "RandomForest",
            "ExtraTrees",
            "LightGBM",
        ],
        "method": "median",
    },
}


def evaluate_family(
    file_path,
    family,
):

    raw = pd.read_csv(
        file_path
    )

    index_cols = [
        "repeat",
        "fold",
        "ID_POLIGONO",
        "y_true",
    ]

    wide = (
        raw
        .pivot_table(
            index=index_cols,
            columns="model",
            values="y_pred",
            aggfunc="first",
        )
        .reset_index()
    )

    required_models = {
        "RandomForest",
        "ExtraTrees",
        "LightGBM",
    }

    missing = (
        required_models
        - set(wide.columns)
    )

    assert not missing, (
        f"Missing models: {missing}"
    )

    rows = []

    # Individual RF baseline
    base = metrics(
        wide["y_true"],
        wide["RandomForest"],
    )

    rows.append(
        {
            "family": family,
            "candidate": (
                "RandomForest"
            ),
            **base,
        }
    )

    for name, config in (
        BLENDS.items()
    ):

        matrix = wide[
            config["models"]
        ].to_numpy(
            dtype=float
        )

        if (
            config["method"]
            == "mean"
        ):

            prediction = (
                matrix.mean(
                    axis=1
                )
            )

        elif (
            config["method"]
            == "median"
        ):

            prediction = (
                np.median(
                    matrix,
                    axis=1,
                )
            )

        else:
            raise ValueError(
                config["method"]
            )

        result = metrics(
            wide["y_true"],
            prediction,
        )

        rows.append(
            {
                "family": family,
                "candidate": name,
                **result,
            }
        )

    return pd.DataFrame(
        rows
    )


competition = evaluate_family(
    COMP_FILE,
    "competition",
)

spatial = evaluate_family(
    SPATIAL_FILE,
    "spatial",
)

results = pd.concat(
    [
        competition,
        spatial,
    ],
    ignore_index=True,
)

results.to_csv(
    OUTPUT,
    index=False,
)


print(
    "=" * 76
)

print(
    "FIXED ENSEMBLE CHECK"
)

print(
    "=" * 76
)

for family in [
    "competition",
    "spatial",
]:

    subset = (
        results.loc[
            results[
                "family"
            ]
            == family
        ]
        .sort_values(
            "rmse"
        )
    )

    print(
        f"\n{family.upper()}"
    )

    print(
        subset[
            [
                "candidate",
                "rmse",
                "mae",
                "r2",
            ]
        ]
        .to_string(
            index=False,
            float_format=lambda x: (
                f"{x:.4f}"
            ),
        )
    )


rf = float(
    competition.loc[
        competition[
            "candidate"
        ]
        == "RandomForest",
        "rmse",
    ].iloc[0]
)

best = (
    competition
    .sort_values(
        "rmse"
    )
    .iloc[0]
)

delta = (
    float(best["rmse"])
    - rf
)


print(
    "\nBEST COMPETITION CANDIDATE"
)

print(
    f"Candidate: "
    f"{best['candidate']}"
)

print(
    f"RMSE:      "
    f"{best['rmse']:.4f}"
)

print(
    f"Delta vs RF: "
    f"{delta:+.4f}"
)

print(
    f"\nReport: {OUTPUT}"
)

print(
    "\n[OK] Fixed blend check completed."
)
