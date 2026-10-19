from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import shap


# ============================================================
# PATHS
# ============================================================

THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = THIS_FILE.parents[4]

MASTER_CSV = (
    PROJECT_ROOT
    / "Limpieza"
    / "data"
    / "processed"
    / "master_features_agrocebada_2025.csv"
)

MODELADO_DIR = (
    PROJECT_ROOT
    / "IA-Engine"
    / "Modelado"
)

REPORT_DIR = (
    MODELADO_DIR
    / "reports"
    / "evaluation_v2"
)

PRED_DIR = (
    MODELADO_DIR
    / "predictions"
    / "final_v2"
)

MODEL_PATH = (
    MODELADO_DIR
    / "models"
    / "final_v2"
    / "random_forest_agrocebada_v2.joblib"
)

MANIFEST_JSON = (
    REPORT_DIR
    / "final_model_manifest.json"
)

SUBMISSION_CSV = (
    PRED_DIR
    / "predicciones_59_rf_v2_submission.csv"
)

GLOBAL_TRAIN_CSV = (
    REPORT_DIR
    / "shap_global_importance_training.csv"
)

GLOBAL_HIDDEN_CSV = (
    REPORT_DIR
    / "shap_global_importance_hidden.csv"
)

CATEGORY_CSV = (
    REPORT_DIR
    / "shap_category_importance_training.csv"
)

LOCAL_CSV = (
    PRED_DIR
    / "predicciones_59_rf_v2_shap_local.csv"
)

REPORT_JSON = (
    REPORT_DIR
    / "shap_explainability_report.json"
)

BAR_PNG = (
    REPORT_DIR
    / "shap_global_top15_training.png"
)

SUMMARY_PNG = (
    REPORT_DIR
    / "shap_summary_training.png"
)


# ============================================================
# CONSTANTS
# ============================================================

ID_COL = "ID_POLIGONO"
TARGET_COL = "RENDIMIENTO_T_HA"
SPLIT_COL = "CONJUNTO"

TRAIN_LABEL = "ENTRENAMIENTO"
PRED_LABEL = "PREDICCION"


# ============================================================
# FEATURE DOMAINS
# ============================================================

PARCEL_FEATURES = [
    "AREA_HA",
]

GEOSPATIAL_FEATURES = [
    "lat_centroid",
    "lon_centroid",
]

TOPOGRAPHY_FEATURES = [
    "Elevacion_msnm",
    "Elevacion_std",
    "Elevacion_min",
    "Elevacion_max",
    "Pendiente_grados",
    "Pendiente_std",
    "Pendiente_min",
    "Pendiente_max",
]

CLIMATE_FEATURES = [
    "CHIRPS_lluvia_presiembra",
    "CHIRPS_lluvia_vegetativo",
    "CHIRPS_lluvia_floracion",
    "CHIRPS_lluvia_llenado",
    "CHIRPS_lluvia_total_ciclo",
    "GDD_acumulados_ciclo",
    "GDD_floracion_llenado",
    "Tmax_media_ciclo",
    "Tmin_media_ciclo",
    "Tmax_max_agosto",
    "Amplitud_Termica_Media",
]

SATELLITE_FEATURES = [
    "NDVI_AUC_total",
    "LAI_max_pico",
    "LAI_std_pico",
    "EVI_fase_llenado",
    "NDWI_min_agosto",
    "MSI_max_agosto",
    "DSWI4_medio_llenado",
    "CRC_presiembra",
    "NDTI_presiembra",
    "VI6T_llenado_agosto",
    "NDDI_medio_ciclo",
    "ENDDI_medio_ciclo",
    "SAVI_presiembra",
    "MSAVI_presiembra",
    "FAPAR_max_pico",
    "MRA_medio_ciclo",
    "NDSVI_llenado",
]


FEATURE_TO_CATEGORY = {}

for feature in PARCEL_FEATURES:
    FEATURE_TO_CATEGORY[feature] = "Parcela"

for feature in GEOSPATIAL_FEATURES:
    FEATURE_TO_CATEGORY[feature] = "Geoespacial"

for feature in TOPOGRAPHY_FEATURES:
    FEATURE_TO_CATEGORY[feature] = "Topografia"

for feature in CLIMATE_FEATURES:
    FEATURE_TO_CATEGORY[feature] = "Clima"

for feature in SATELLITE_FEATURES:
    FEATURE_TO_CATEGORY[feature] = "Indice_satelital"


# ============================================================
# LOAD MODEL
# ============================================================

bundle = joblib.load(
    MODEL_PATH
)

model = bundle[
    "model"
]

features = list(
    bundle[
        "feature_names"
    ]
)

assert len(features) == 39

assert set(features) == set(
    FEATURE_TO_CATEGORY.keys()
)

assert len(
    FEATURE_TO_CATEGORY
) == 39


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(
    MASTER_CSV
)

train = (
    df.loc[
        df[SPLIT_COL]
        == TRAIN_LABEL
    ]
    .copy()
    .reset_index(drop=True)
)

hidden = (
    df.loc[
        df[SPLIT_COL]
        == PRED_LABEL
    ]
    .copy()
    .reset_index(drop=True)
)

assert len(train) == 138
assert len(hidden) == 59

X_train = (
    train[
        features
    ]
    .astype(float)
)

X_hidden = (
    hidden[
        features
    ]
    .astype(float)
)

assert np.isfinite(
    X_train.to_numpy()
).all()

assert np.isfinite(
    X_hidden.to_numpy()
).all()


# ============================================================
# VERIFY FINAL PREDICTIONS
# ============================================================

model_hidden_pred = np.asarray(
    model.predict(
        X_hidden
    ),
    dtype=float,
)

submission = pd.read_csv(
    SUBMISSION_CSV
)

assert len(submission) == 59

assert submission[
    ID_COL
].tolist() == hidden[
    ID_COL
].tolist()

submission_pred = submission[
    "RENDIMIENTO_T_HA_PRED"
].to_numpy(
    dtype=float
)

max_submission_difference = float(
    np.max(
        np.abs(
            model_hidden_pred
            - submission_pred
        )
    )
)

# Submission is rounded to four decimals.
assert (
    max_submission_difference
    < 0.0001
)


# ============================================================
# SHAP
# ============================================================

explainer = shap.TreeExplainer(
    model
)

train_shap_raw = (
    explainer.shap_values(
        X_train,
        check_additivity=True,
    )
)

hidden_shap_raw = (
    explainer.shap_values(
        X_hidden,
        check_additivity=True,
    )
)


def normalize_shap(values):

    if isinstance(
        values,
        list,
    ):

        if len(values) != 1:
            raise RuntimeError(
                "Unexpected multi-output "
                "SHAP result."
            )

        values = values[0]

    values = np.asarray(
        values,
        dtype=float,
    )

    if (
        values.ndim == 3
        and values.shape[-1] == 1
    ):

        values = values[
            :,
            :,
            0
        ]

    if values.ndim != 2:

        raise RuntimeError(
            f"Unexpected SHAP shape: "
            f"{values.shape}"
        )

    return values


train_shap = normalize_shap(
    train_shap_raw
)

hidden_shap = normalize_shap(
    hidden_shap_raw
)

assert train_shap.shape == (
    138,
    39,
)

assert hidden_shap.shape == (
    59,
    39,
)


# ============================================================
# ADDITIVITY CHECK
# ============================================================

expected_value = float(
    np.asarray(
        explainer.expected_value
    )
    .reshape(-1)[0]
)

train_prediction = np.asarray(
    model.predict(
        X_train
    ),
    dtype=float,
)

hidden_prediction = (
    model_hidden_pred
)

train_reconstructed = (
    expected_value
    + train_shap.sum(
        axis=1
    )
)

hidden_reconstructed = (
    expected_value
    + hidden_shap.sum(
        axis=1
    )
)

train_additivity_error = float(
    np.max(
        np.abs(
            train_prediction
            - train_reconstructed
        )
    )
)

hidden_additivity_error = float(
    np.max(
        np.abs(
            hidden_prediction
            - hidden_reconstructed
        )
    )
)

assert (
    train_additivity_error
    < 1e-6
)

assert (
    hidden_additivity_error
    < 1e-6
)


# ============================================================
# GLOBAL IMPORTANCE
# ============================================================

def global_importance(
    shap_matrix,
):

    mean_abs = np.mean(
        np.abs(
            shap_matrix
        ),
        axis=0,
    )

    mean_signed = np.mean(
        shap_matrix,
        axis=0,
    )

    total = float(
        mean_abs.sum()
    )

    result = pd.DataFrame(
        {
            "feature": features,

            "category": [
                FEATURE_TO_CATEGORY[
                    feature
                ]
                for feature
                in features
            ],

            "mean_abs_shap": (
                mean_abs
            ),

            "mean_signed_shap": (
                mean_signed
            ),
        }
    )

    result[
        "importance_share"
    ] = (
        result[
            "mean_abs_shap"
        ]
        / total
    )

    result = (
        result
        .sort_values(
            "mean_abs_shap",
            ascending=False,
        )
        .reset_index(
            drop=True
        )
    )

    result[
        "rank"
    ] = (
        np.arange(
            1,
            len(result) + 1,
        )
    )

    return result


global_train = global_importance(
    train_shap
)

global_hidden = global_importance(
    hidden_shap
)

global_train.to_csv(
    GLOBAL_TRAIN_CSV,
    index=False,
)

global_hidden.to_csv(
    GLOBAL_HIDDEN_CSV,
    index=False,
)


# ============================================================
# CATEGORY IMPORTANCE
# ============================================================

category = (
    global_train
    .groupby(
        "category",
        as_index=False,
    )
    .agg(
        mean_abs_shap=(
            "mean_abs_shap",
            "sum",
        )
    )
)

category[
    "importance_share"
] = (
    category[
        "mean_abs_shap"
    ]
    / category[
        "mean_abs_shap"
    ].sum()
)

category = (
    category
    .sort_values(
        "mean_abs_shap",
        ascending=False,
    )
    .reset_index(
        drop=True
    )
)

category[
    "rank"
] = np.arange(
    1,
    len(category) + 1,
)

category.to_csv(
    CATEGORY_CSV,
    index=False,
)


# ============================================================
# DOMAIN WINNERS
# ============================================================

top_satellite = (
    global_train.loc[
        global_train[
            "category"
        ]
        == "Indice_satelital"
    ]
    .iloc[0]
)

top_climate = (
    global_train.loc[
        global_train[
            "category"
        ]
        == "Clima"
    ]
    .iloc[0]
)

top_topography = (
    global_train.loc[
        global_train[
            "category"
        ]
        == "Topografia"
    ]
    .iloc[0]
)

top_overall = (
    global_train.iloc[0]
)

coordinate_share = float(
    global_train.loc[
        global_train[
            "feature"
        ].isin(
            GEOSPATIAL_FEATURES
        ),
        "importance_share",
    ].sum()
)


# ============================================================
# LOCAL EXPLANATIONS FOR 59 PARCELS
# ============================================================

local_rows = []

TOP_K = 3

for row_idx in range(
    len(hidden)
):

    shap_row = (
        hidden_shap[
            row_idx
        ]
    )

    values_row = (
        X_hidden.iloc[
            row_idx
        ]
    )

    positive_idx = (
        np.argsort(
            shap_row
        )[::-1]
    )

    positive_idx = [
        idx
        for idx in positive_idx
        if shap_row[idx] > 0
    ][:TOP_K]

    negative_idx = (
        np.argsort(
            shap_row
        )
    )

    negative_idx = [
        idx
        for idx in negative_idx
        if shap_row[idx] < 0
    ][:TOP_K]

    abs_idx = int(
        np.argmax(
            np.abs(
                shap_row
            )
        )
    )

    dominant_feature = (
        features[
            abs_idx
        ]
    )

    output = {
        ID_COL: hidden.iloc[
            row_idx
        ][
            ID_COL
        ],

        "PREDICCION_T_HA": float(
            hidden_prediction[
                row_idx
            ]
        ),

        "BASE_VALUE": float(
            expected_value
        ),

        "FACTOR_DOMINANTE": (
            dominant_feature
        ),

        "CATEGORIA_DOMINANTE": (
            FEATURE_TO_CATEGORY[
                dominant_feature
            ]
        ),

        "VALOR_FACTOR_DOMINANTE": float(
            values_row[
                dominant_feature
            ]
        ),

        "SHAP_FACTOR_DOMINANTE": float(
            shap_row[
                abs_idx
            ]
        ),
    }


    for position in range(
        TOP_K
    ):

        rank = position + 1

        if position < len(
            positive_idx
        ):

            idx = (
                positive_idx[
                    position
                ]
            )

            feature = (
                features[idx]
            )

            output[
                f"POSITIVO_{rank}_FEATURE"
            ] = feature

            output[
                f"POSITIVO_{rank}_CATEGORY"
            ] = (
                FEATURE_TO_CATEGORY[
                    feature
                ]
            )

            output[
                f"POSITIVO_{rank}_VALUE"
            ] = float(
                values_row[
                    feature
                ]
            )

            output[
                f"POSITIVO_{rank}_SHAP"
            ] = float(
                shap_row[idx]
            )

        else:

            output[
                f"POSITIVO_{rank}_FEATURE"
            ] = None

            output[
                f"POSITIVO_{rank}_CATEGORY"
            ] = None

            output[
                f"POSITIVO_{rank}_VALUE"
            ] = None

            output[
                f"POSITIVO_{rank}_SHAP"
            ] = None


        if position < len(
            negative_idx
        ):

            idx = (
                negative_idx[
                    position
                ]
            )

            feature = (
                features[idx]
            )

            output[
                f"NEGATIVO_{rank}_FEATURE"
            ] = feature

            output[
                f"NEGATIVO_{rank}_CATEGORY"
            ] = (
                FEATURE_TO_CATEGORY[
                    feature
                ]
            )

            output[
                f"NEGATIVO_{rank}_VALUE"
            ] = float(
                values_row[
                    feature
                ]
            )

            output[
                f"NEGATIVO_{rank}_SHAP"
            ] = float(
                shap_row[idx]
            )

        else:

            output[
                f"NEGATIVO_{rank}_FEATURE"
            ] = None

            output[
                f"NEGATIVO_{rank}_CATEGORY"
            ] = None

            output[
                f"NEGATIVO_{rank}_VALUE"
            ] = None

            output[
                f"NEGATIVO_{rank}_SHAP"
            ] = None


    local_rows.append(
        output
    )


local = pd.DataFrame(
    local_rows
)

assert len(local) == 59

local.to_csv(
    LOCAL_CSV,
    index=False,
)


# ============================================================
# DOMINANT FACTOR FREQUENCY
# ============================================================

dominant_frequency = (
    local[
        "FACTOR_DOMINANTE"
    ]
    .value_counts()
    .rename_axis(
        "feature"
    )
    .reset_index(
        name="count"
    )
)

dominant_frequency[
    "share"
] = (
    dominant_frequency[
        "count"
    ]
    / len(local)
)


# ============================================================
# PLOTS
# ============================================================

plot_data = (
    global_train
    .head(15)
    .sort_values(
        "mean_abs_shap"
    )
)

plt.figure(
    figsize=(
        9,
        7,
    )
)

plt.barh(
    plot_data[
        "feature"
    ],
    plot_data[
        "mean_abs_shap"
    ],
)

plt.xlabel(
    "Importancia global media |SHAP| (t/ha)"
)

plt.ylabel(
    "Variable"
)

plt.title(
    "AgroCebada - Top 15 variables del Random Forest"
)

plt.tight_layout()

plt.savefig(
    BAR_PNG,
    dpi=180,
    bbox_inches="tight",
)

plt.close()


plt.figure()

shap.summary_plot(
    train_shap,
    X_train,
    feature_names=features,
    max_display=15,
    show=False,
)

plt.tight_layout()

plt.savefig(
    SUMMARY_PNG,
    dpi=180,
    bbox_inches="tight",
)

plt.close()


# ============================================================
# REPORT
# ============================================================

report = {
    "method": (
        "TreeSHAP applied to the final "
        "RandomForestRegressor. SHAP values "
        "describe model contributions and "
        "must not be interpreted as causal effects."
    ),

    "expected_value_t_ha": (
        expected_value
    ),

    "training_rows_explained": int(
        len(train)
    ),

    "hidden_rows_explained": int(
        len(hidden)
    ),

    "feature_count": int(
        len(features)
    ),

    "additivity_check": {
        "train_max_abs_error": (
            train_additivity_error
        ),
        "hidden_max_abs_error": (
            hidden_additivity_error
        ),
    },

    "top_overall": {
        "feature": str(
            top_overall[
                "feature"
            ]
        ),
        "category": str(
            top_overall[
                "category"
            ]
        ),
        "mean_abs_shap": float(
            top_overall[
                "mean_abs_shap"
            ]
        ),
        "importance_share": float(
            top_overall[
                "importance_share"
            ]
        ),
    },

    "top_satellite_index": {
        "feature": str(
            top_satellite[
                "feature"
            ]
        ),
        "mean_abs_shap": float(
            top_satellite[
                "mean_abs_shap"
            ]
        ),
        "importance_share": float(
            top_satellite[
                "importance_share"
            ]
        ),
    },

    "top_climate_variable": {
        "feature": str(
            top_climate[
                "feature"
            ]
        ),
        "mean_abs_shap": float(
            top_climate[
                "mean_abs_shap"
            ]
        ),
        "importance_share": float(
            top_climate[
                "importance_share"
            ]
        ),
    },

    "top_topography_variable": {
        "feature": str(
            top_topography[
                "feature"
            ]
        ),
        "mean_abs_shap": float(
            top_topography[
                "mean_abs_shap"
            ]
        ),
        "importance_share": float(
            top_topography[
                "importance_share"
            ]
        ),
    },

    "coordinate_reliance": {
        "features": (
            GEOSPATIAL_FEATURES
        ),
        "combined_importance_share": (
            coordinate_share
        ),
    },

    "files": {
        "global_training": str(
            GLOBAL_TRAIN_CSV
        ),
        "global_hidden": str(
            GLOBAL_HIDDEN_CSV
        ),
        "category_training": str(
            CATEGORY_CSV
        ),
        "local_hidden": str(
            LOCAL_CSV
        ),
        "bar_plot": str(
            BAR_PNG
        ),
        "summary_plot": str(
            SUMMARY_PNG
        ),
    },
}


with REPORT_JSON.open(
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        report,
        f,
        indent=2,
        ensure_ascii=False,
    )


# ============================================================
# UPDATE MANIFEST
# ============================================================

with MANIFEST_JSON.open(
    "r",
    encoding="utf-8",
) as f:

    manifest = json.load(f)

manifest[
    "explainability"
] = {
    "status": (
        "generated"
    ),

    "method": (
        "TreeSHAP"
    ),

    "warning": (
        "SHAP values represent model "
        "attributions, not causal effects."
    ),

    "top_satellite_index": str(
        top_satellite[
            "feature"
        ]
    ),

    "top_climate_variable": str(
        top_climate[
            "feature"
        ]
    ),

    "coordinate_importance_share": (
        coordinate_share
    ),

    "report": str(
        REPORT_JSON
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


# ============================================================
# CONSOLE
# ============================================================

print("=" * 92)
print("AGROCEBADA SHAP EXPLAINABILITY")
print("=" * 92)

print(
    f"Training parcels explained:   "
    f"{len(train)}"
)

print(
    f"Hidden parcels explained:     "
    f"{len(hidden)}"
)

print(
    f"Features explained:           "
    f"{len(features)}"
)

print(
    f"Expected/base value:          "
    f"{expected_value:.4f} t/ha"
)

print(
    f"Train additivity max error:   "
    f"{train_additivity_error:.10f}"
)

print(
    f"Hidden additivity max error:  "
    f"{hidden_additivity_error:.10f}"
)


print(
    "\nTOP 10 GLOBAL FEATURES"
)

print(
    global_train[
        [
            "rank",
            "feature",
            "category",
            "mean_abs_shap",
            "importance_share",
        ]
    ]
    .head(10)
    .to_string(
        index=False,
        formatters={
            "mean_abs_shap":
                lambda x: (
                    f"{x:.4f}"
                ),

            "importance_share":
                lambda x: (
                    f"{x:.2%}"
                ),
        },
    )
)


print(
    "\nIMPORTANCE BY DOMAIN"
)

print(
    category[
        [
            "rank",
            "category",
            "mean_abs_shap",
            "importance_share",
        ]
    ]
    .to_string(
        index=False,
        formatters={
            "mean_abs_shap":
                lambda x: (
                    f"{x:.4f}"
                ),

            "importance_share":
                lambda x: (
                    f"{x:.2%}"
                ),
        },
    )
)


print(
    "\nDOMAIN WINNERS"
)

print(
    f"Top overall:       "
    f"{top_overall['feature']} "
    f"({top_overall['importance_share']:.2%})"
)

print(
    f"Top satellite:     "
    f"{top_satellite['feature']} "
    f"({top_satellite['importance_share']:.2%})"
)

print(
    f"Top climate:       "
    f"{top_climate['feature']} "
    f"({top_climate['importance_share']:.2%})"
)

print(
    f"Top topography:    "
    f"{top_topography['feature']} "
    f"({top_topography['importance_share']:.2%})"
)

print(
    f"Coordinates total: "
    f"{coordinate_share:.2%}"
)


print(
    "\nTOP DOMINANT FACTORS ACROSS 59 HIDDEN PARCELS"
)

print(
    dominant_frequency
    .head(10)
    .to_string(
        index=False,
        formatters={
            "share":
                lambda x: (
                    f"{x:.2%}"
                )
        },
    )
)


print(
    "\nFIRST 5 LOCAL EXPLANATIONS"
)

print(
    local[
        [
            ID_COL,
            "PREDICCION_T_HA",
            "FACTOR_DOMINANTE",
            "SHAP_FACTOR_DOMINANTE",
            "POSITIVO_1_FEATURE",
            "POSITIVO_1_SHAP",
            "NEGATIVO_1_FEATURE",
            "NEGATIVO_1_SHAP",
        ]
    ]
    .head(5)
    .to_string(
        index=False,
        float_format=lambda x: (
            f"{x:.4f}"
        ),
    )
)


print(
    "\nFILES"
)

print(
    f"Global train: "
    f"{GLOBAL_TRAIN_CSV}"
)

print(
    f"Global hidden: "
    f"{GLOBAL_HIDDEN_CSV}"
)

print(
    f"Categories:    "
    f"{CATEGORY_CSV}"
)

print(
    f"Local 59:      "
    f"{LOCAL_CSV}"
)

print(
    f"Bar plot:      "
    f"{BAR_PNG}"
)

print(
    f"SHAP summary:  "
    f"{SUMMARY_PNG}"
)

print(
    f"Report:        "
    f"{REPORT_JSON}"
)

print(
    "\n[OK] SHAP explainability completed."
)

print(
    "[NOTE] Interpret all SHAP values as "
    "model contributions, not causal effects."
)
