from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import (
    ttest_rel,
    wilcoxon,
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

BASE_FILE = (
    REPORT_DIR
    / "base_fold_metrics_competition.csv"
)

TUNED_FILE = (
    REPORT_DIR
    / "rf_tuned_folds_competition.csv"
)

OUTPUT = (
    REPORT_DIR
    / "rf_tuning_stability.csv"
)


base = pd.read_csv(
    BASE_FILE
)

base = (
    base.loc[
        base["model"]
        == "RandomForest"
    ][
        [
            "repeat",
            "fold",
            "rmse",
            "mae",
        ]
    ]
    .rename(
        columns={
            "rmse": "baseline_rmse",
            "mae": "baseline_mae",
        }
    )
)


tuned = pd.read_csv(
    TUNED_FILE
)

tuned = tuned[
    [
        "repeat",
        "fold",
        "outer_rmse",
        "outer_mae",
        "max_features",
        "min_samples_leaf",
        "max_depth",
    ]
].rename(
    columns={
        "outer_rmse": "tuned_rmse",
        "outer_mae": "tuned_mae",
    }
)


comparison = base.merge(
    tuned,
    on=[
        "repeat",
        "fold",
    ],
    how="inner",
    validate="one_to_one",
)

assert len(comparison) == 15


comparison[
    "rmse_delta"
] = (
    comparison["tuned_rmse"]
    - comparison["baseline_rmse"]
)

comparison[
    "mae_delta"
] = (
    comparison["tuned_mae"]
    - comparison["baseline_mae"]
)

comparison[
    "rmse_improved"
] = (
    comparison["rmse_delta"]
    < 0
)


wins = int(
    comparison[
        "rmse_improved"
    ].sum()
)

losses = int(
    (
        comparison[
            "rmse_delta"
        ]
        > 0
    ).sum()
)

ties = int(
    (
        np.isclose(
            comparison[
                "rmse_delta"
            ],
            0.0,
            atol=1e-12,
        )
    ).sum()
)


ttest = ttest_rel(
    comparison["tuned_rmse"],
    comparison["baseline_rmse"],
)

wilcox = wilcoxon(
    comparison["tuned_rmse"],
    comparison["baseline_rmse"],
    zero_method="wilcox",
)


comparison.to_csv(
    OUTPUT,
    index=False,
)


print("=" * 84)
print("RANDOM FOREST TUNING STABILITY")
print("=" * 84)

print(
    comparison[
        [
            "repeat",
            "fold",
            "baseline_rmse",
            "tuned_rmse",
            "rmse_delta",
            "max_features",
            "min_samples_leaf",
            "max_depth",
        ]
    ].to_string(
        index=False,
        float_format=lambda x: (
            f"{x:.4f}"
        ),
    )
)

print("\nSUMMARY")

print(
    f"Folds improved:       "
    f"{wins}/15"
)

print(
    f"Folds worsened:       "
    f"{losses}/15"
)

print(
    f"Folds tied:           "
    f"{ties}/15"
)

print(
    f"Mean RMSE delta:      "
    f"{comparison['rmse_delta'].mean():+.4f}"
)

print(
    f"Median RMSE delta:    "
    f"{comparison['rmse_delta'].median():+.4f}"
)

print(
    f"Best fold delta:      "
    f"{comparison['rmse_delta'].min():+.4f}"
)

print(
    f"Worst fold delta:     "
    f"{comparison['rmse_delta'].max():+.4f}"
)

print(
    "\nPAIRED TESTS"
)

print(
    f"Paired t-test p:      "
    f"{ttest.pvalue:.4f}"
)

print(
    f"Wilcoxon p:           "
    f"{wilcox.pvalue:.4f}"
)

print(
    "\nInterpretation:"
)

if wins >= 10:

    print(
        "Improvement is directionally consistent "
        "across most folds."
    )

else:

    print(
        "Improvement is not consistent "
        "across folds."
    )

print(
    "Statistical tests are descriptive only: "
    "the 15 folds are not fully independent "
    "because repeated CV reuses observations."
)

print(
    f"\nReport: {OUTPUT}"
)

print(
    "\n[OK] RF tuning stability check completed."
)
