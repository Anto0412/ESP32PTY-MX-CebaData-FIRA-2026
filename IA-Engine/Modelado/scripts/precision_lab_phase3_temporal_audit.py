from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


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


DATASET = (
    ROOT
    / "DATASET_RETO_AGRO_2026"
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

WORST_PATH = (
    MODELADO
    / "reports"
    / "scientific_audit_v1"
    / "worst_cases_top20.csv"
)

TWINS_PATH = (
    MODELADO
    / "reports"
    / "precision_lab_v1"
    / "feature_twins_non_geospatial.csv"
)


# ============================================================
# HELPERS
# ============================================================

def normalize_cloud(series: pd.Series) -> pd.Series:

    values = pd.to_numeric(
        series,
        errors="coerce",
    )

    finite = values.dropna()

    if finite.empty:
        return values

    # Si el dataset está expresado 0–1,
    # lo convertimos únicamente para la auditoría a porcentaje.
    if finite.quantile(0.95) <= 1.0:
        values = values * 100.0

    return values


def audit_dataset(
    frame: pd.DataFrame,
    name: str,
    master: pd.DataFrame,
):

    df = frame.copy()

    required = {
        "ID_POLIGONO",
        "fecha_captura",
        "sensor",
    }

    missing = (
        required
        - set(df.columns)
    )

    assert not missing, (
        f"{name}: faltan columnas {missing}"
    )


    # --------------------------------------------------------
    # Fecha
    # --------------------------------------------------------

    df[
        "fecha_captura_parsed"
    ] = pd.to_datetime(
        df[
            "fecha_captura"
        ],
        errors="coerce",
    )

    invalid_dates = int(
        df[
            "fecha_captura_parsed"
        ].isna().sum()
    )


    # --------------------------------------------------------
    # Nubosidad
    # --------------------------------------------------------

    cloud_col = (
        "porcentaje_nubosidad"
        if "porcentaje_nubosidad"
        in df.columns
        else None
    )

    if cloud_col:

        df[
            "cloud_pct"
        ] = normalize_cloud(
            df[
                cloud_col
            ]
        )

    else:

        df[
            "cloud_pct"
        ] = np.nan


    # --------------------------------------------------------
    # Integración metadata
    # --------------------------------------------------------

    metadata = master[
        [
            "ID_POLIGONO",
            "CONJUNTO",
            "Estado",
            "Municipio",
        ]
    ].drop_duplicates(
        "ID_POLIGONO"
    )

    df = df.merge(
        metadata,
        on="ID_POLIGONO",
        how="left",
        validate="many_to_one",
    )


    unknown_ids = sorted(
        set(
            df[
                "ID_POLIGONO"
            ].dropna()
        )
        - set(
            master[
                "ID_POLIGONO"
            ]
        )
    )


    duplicate_key = int(
        df.duplicated(
            subset=[
                "ID_POLIGONO",
                "fecha_captura",
                "sensor",
            ],
            keep=False,
        ).sum()
    )


    # --------------------------------------------------------
    # Cobertura por parcela
    # --------------------------------------------------------

    rows = []

    for parcel_id, group in df.groupby(
        "ID_POLIGONO"
    ):

        dates = group[
            "fecha_captura_parsed"
        ].dropna()

        clouds = group[
            "cloud_pct"
        ].dropna()

        sensor_counts = (
            group[
                "sensor"
            ]
            .fillna(
                "NA"
            )
            .astype(str)
            .value_counts()
        )

        record = {
            "ID_POLIGONO":
                parcel_id,

            "n_rows":
                int(
                    len(group)
                ),

            "n_unique_dates":
                int(
                    group[
                        "fecha_captura_parsed"
                    ].nunique()
                ),

            "n_sensors":
                int(
                    group[
                        "sensor"
                    ].nunique(
                        dropna=True
                    )
                ),

            "sensors":
                "|".join(
                    f"{sensor}:{count}"
                    for sensor, count
                    in sensor_counts.items()
                ),

            "date_min":
                (
                    dates.min()
                    if not dates.empty
                    else pd.NaT
                ),

            "date_max":
                (
                    dates.max()
                    if not dates.empty
                    else pd.NaT
                ),

            "date_span_days":
                (
                    int(
                        (
                            dates.max()
                            - dates.min()
                        ).days
                    )
                    if len(dates) >= 2
                    else 0
                ),

            "cloud_mean_pct":
                (
                    float(
                        clouds.mean()
                    )
                    if not clouds.empty
                    else np.nan
                ),

            "cloud_median_pct":
                (
                    float(
                        clouds.median()
                    )
                    if not clouds.empty
                    else np.nan
                ),

            "cloud_p90_pct":
                (
                    float(
                        clouds.quantile(
                            0.90
                        )
                    )
                    if not clouds.empty
                    else np.nan
                ),
        }


        for threshold in [
            10,
            20,
            30,
            40,
        ]:

            record[
                f"n_cloud_le_{threshold}"
            ] = int(
                (
                    group[
                        "cloud_pct"
                    ]
                    <= threshold
                ).sum()
            )


        rows.append(
            record
        )


    per_parcel = pd.DataFrame(
        rows
    )


    per_parcel = per_parcel.merge(
        metadata,
        on="ID_POLIGONO",
        how="left",
        validate="one_to_one",
    )


    all_master_ids = set(
        master[
            "ID_POLIGONO"
        ]
    )

    dataset_ids = set(
        per_parcel[
            "ID_POLIGONO"
        ]
    )

    missing_master_ids = sorted(
        all_master_ids
        - dataset_ids
    )


    # --------------------------------------------------------
    # Resumen train / hidden
    # --------------------------------------------------------

    group_summary = (
        per_parcel.groupby(
            "CONJUNTO"
        )
        .agg(
            parcels=(
                "ID_POLIGONO",
                "nunique",
            ),

            obs_mean=(
                "n_rows",
                "mean",
            ),

            obs_median=(
                "n_rows",
                "median",
            ),

            obs_min=(
                "n_rows",
                "min",
            ),

            obs_max=(
                "n_rows",
                "max",
            ),

            unique_dates_mean=(
                "n_unique_dates",
                "mean",
            ),

            cloud_mean=(
                "cloud_mean_pct",
                "mean",
            ),

            clean20_mean=(
                "n_cloud_le_20",
                "mean",
            ),

            clean30_mean=(
                "n_cloud_le_30",
                "mean",
            ),
        )
        .reset_index()
    )


    # --------------------------------------------------------
    # Sensores
    # --------------------------------------------------------

    sensor_summary = (
        df.groupby(
            [
                "CONJUNTO",
                "sensor",
            ],
            dropna=False,
        )
        .size()
        .reset_index(
            name="rows"
        )
    )


    # --------------------------------------------------------
    # Calendario
    # --------------------------------------------------------

    valid_dates = df[
        df[
            "fecha_captura_parsed"
        ].notna()
    ].copy()

    if len(
        valid_dates
    ):

        valid_dates[
            "year"
        ] = valid_dates[
            "fecha_captura_parsed"
        ].dt.year

        valid_dates[
            "month"
        ] = valid_dates[
            "fecha_captura_parsed"
        ].dt.month

        monthly = (
            valid_dates.groupby(
                [
                    "CONJUNTO",
                    "year",
                    "month",
                ]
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

                cloud_mean=(
                    "cloud_pct",
                    "mean",
                ),
            )
            .reset_index()
        )

    else:

        monthly = pd.DataFrame()


    # --------------------------------------------------------
    # Missingness de variables satelitales
    # --------------------------------------------------------

    metadata_cols = {
        "ID_POLIGONO",
        "fecha_captura",
        "fecha_captura_parsed",
        "sensor",
        "porcentaje_nubosidad",
        "cloud_pct",
        "CONJUNTO",
        "Estado",
        "Municipio",
    }


    numeric_candidates = [
        c
        for c in df.columns
        if c not in metadata_cols
        and pd.api.types.is_numeric_dtype(
            df[c]
        )
    ]


    missingness_rows = []

    for col in numeric_candidates:

        missingness_rows.append(
            {
                "variable":
                    col,

                "missing_n":
                    int(
                        df[
                            col
                        ].isna().sum()
                    ),

                "missing_pct":
                    float(
                        df[
                            col
                        ].isna().mean()
                    ),

                "unique_values":
                    int(
                        df[
                            col
                        ].nunique(
                            dropna=True
                        )
                    ),
            }
        )


    missingness = pd.DataFrame(
        missingness_rows
    ).sort_values(
        [
            "missing_pct",
            "variable",
        ]
    )


    summary = {
        "dataset":
            name,

        "rows":
            int(
                len(df)
            ),

        "unique_ids":
            int(
                df[
                    "ID_POLIGONO"
                ].nunique()
            ),

        "invalid_dates":
            invalid_dates,

        "date_min":
            (
                str(
                    df[
                        "fecha_captura_parsed"
                    ].min()
                )
            ),

        "date_max":
            (
                str(
                    df[
                        "fecha_captura_parsed"
                    ].max()
                )
            ),

        "sensors":
            (
                df[
                    "sensor"
                ]
                .fillna(
                    "NA"
                )
                .astype(str)
                .value_counts()
                .to_dict()
            ),

        "duplicate_id_date_sensor_rows":
            duplicate_key,

        "unknown_ids":
            unknown_ids,

        "missing_master_ids":
            missing_master_ids,

        "numeric_satellite_variables":
            len(
                numeric_candidates
            ),
    }


    return {
        "frame":
            df,

        "per_parcel":
            per_parcel,

        "group_summary":
            group_summary,

        "sensor_summary":
            sensor_summary,

        "monthly":
            monthly,

        "missingness":
            missingness,

        "summary":
            summary,
    }


# ============================================================
# LOAD
# ============================================================

print(
    "\n[1/7] Cargando tablas oficiales..."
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


assert len(
    master
) == 197

assert master[
    "ID_POLIGONO"
].nunique() == 197


for raw_name, frame in [
    (
        "BASIC",
        basic,
    ),
    (
        "PRO",
        pro,
    ),
]:

    forbidden = [
        c
        for c in frame.columns
        if "RENDIMIENTO" in c.upper()
    ]

    assert not forbidden, (
        f"{raw_name}: target leakage potencial: {forbidden}"
    )


print(
    "  Master:",
    len(master),
)

print(
    "  BASIC :",
    len(basic),
)

print(
    "  PRO   :",
    len(pro),
)


# ============================================================
# AUDIT
# ============================================================

print(
    "\n[2/7] Auditando BASIC..."
)

basic_audit = audit_dataset(
    basic,
    "BASIC",
    master,
)

print(
    json.dumps(
        basic_audit[
            "summary"
        ],
        indent=2,
        ensure_ascii=False,
        default=str,
    )
)

print(
    "\nBASIC — train vs hidden"
)

print(
    basic_audit[
        "group_summary"
    ].to_string(
        index=False
    )
)


print(
    "\n[3/7] Auditando PRO..."
)

pro_audit = audit_dataset(
    pro,
    "PRO",
    master,
)

print(
    json.dumps(
        pro_audit[
            "summary"
        ],
        indent=2,
        ensure_ascii=False,
        default=str,
    )
)

print(
    "\nPRO — train vs hidden"
)

print(
    pro_audit[
        "group_summary"
    ].to_string(
        index=False
    )
)


# ============================================================
# SENSORS
# ============================================================

print(
    "\n[4/7] Sensores..."
)

print(
    "\nBASIC"
)

print(
    basic_audit[
        "sensor_summary"
    ].to_string(
        index=False
    )
)

print(
    "\nPRO"
)

print(
    pro_audit[
        "sensor_summary"
    ].to_string(
        index=False
    )
)


# ============================================================
# MONTHLY COVERAGE
# ============================================================

print(
    "\n[5/7] Cobertura temporal..."
)

print(
    "\nBASIC"
)

print(
    basic_audit[
        "monthly"
    ].to_string(
        index=False
    )
)

print(
    "\nPRO"
)

print(
    pro_audit[
        "monthly"
    ].to_string(
        index=False
    )
)


# ============================================================
# ERROR CASES + TWINS
# ============================================================

print(
    "\n[6/7] Cobertura de casos difíciles..."
)


error_ids = []

if WORST_PATH.exists():

    worst = pd.read_csv(
        WORST_PATH
    )

    error_ids = (
        worst[
            "ID_POLIGONO"
        ]
        .head(20)
        .tolist()
    )


twin_ids = []

if TWINS_PATH.exists():

    twins = pd.read_csv(
        TWINS_PATH
    )

    twin_ids = sorted(
        set(
            twins[
                "ID_POLIGONO"
            ]
            .head(20)
            .tolist()
        )
        |
        set(
            twins[
                "nearest_ID"
            ]
            .head(20)
            .tolist()
        )
    )


def extract_cases(
    per_parcel: pd.DataFrame,
    ids,
    source,
):

    result = per_parcel[
        per_parcel[
            "ID_POLIGONO"
        ].isin(
            ids
        )
    ].copy()

    result.insert(
        0,
        "source",
        source,
    )

    return result


error_coverage = pd.concat(
    [
        extract_cases(
            basic_audit[
                "per_parcel"
            ],
            error_ids,
            "BASIC",
        ),

        extract_cases(
            pro_audit[
                "per_parcel"
            ],
            error_ids,
            "PRO",
        ),
    ],
    ignore_index=True,
)


twin_coverage = pd.concat(
    [
        extract_cases(
            basic_audit[
                "per_parcel"
            ],
            twin_ids,
            "BASIC",
        ),

        extract_cases(
            pro_audit[
                "per_parcel"
            ],
            twin_ids,
            "PRO",
        ),
    ],
    ignore_index=True,
)


print(
    "\nTOP ERROR CASES"
)

if len(
    error_coverage
):

    print(
        error_coverage[
            [
                "source",
                "ID_POLIGONO",
                "CONJUNTO",
                "Municipio",
                "n_rows",
                "n_unique_dates",
                "cloud_mean_pct",
                "n_cloud_le_20",
                "n_cloud_le_30",
                "date_min",
                "date_max",
                "sensors",
            ]
        ].to_string(
            index=False
        )
    )


print(
    "\nTWIN CASES"
)

if len(
    twin_coverage
):

    print(
        twin_coverage[
            [
                "source",
                "ID_POLIGONO",
                "Municipio",
                "n_rows",
                "n_unique_dates",
                "cloud_mean_pct",
                "n_cloud_le_20",
                "n_cloud_le_30",
                "date_min",
                "date_max",
                "sensors",
            ]
        ]
        .head(
            40
        )
        .to_string(
            index=False
        )
    )


# ============================================================
# SAVE
# ============================================================

print(
    "\n[7/7] Guardando evidencia..."
)


basic_audit[
    "per_parcel"
].to_csv(
    OUT
    / "temporal_basic_per_parcel.csv",
    index=False,
)

pro_audit[
    "per_parcel"
].to_csv(
    OUT
    / "temporal_pro_per_parcel.csv",
    index=False,
)


basic_audit[
    "monthly"
].to_csv(
    OUT
    / "temporal_basic_monthly.csv",
    index=False,
)

pro_audit[
    "monthly"
].to_csv(
    OUT
    / "temporal_pro_monthly.csv",
    index=False,
)


basic_audit[
    "missingness"
].to_csv(
    OUT
    / "temporal_basic_missingness.csv",
    index=False,
)

pro_audit[
    "missingness"
].to_csv(
    OUT
    / "temporal_pro_missingness.csv",
    index=False,
)


error_coverage.to_csv(
    OUT
    / "temporal_error_cases.csv",
    index=False,
)

twin_coverage.to_csv(
    OUT
    / "temporal_twin_cases.csv",
    index=False,
)


report = {
    "phase":
        "precision_lab_phase3_temporal_audit",

    "champion_modified":
        False,

    "hidden_targets_used":
        False,

    "master_parcels":
        len(master),

    "basic":
        basic_audit[
            "summary"
        ],

    "pro":
        pro_audit[
            "summary"
        ],
}


with (
    OUT
    / "PRECISION_LAB_PHASE3_TEMPORAL_AUDIT.json"
).open(
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        report,
        f,
        indent=2,
        ensure_ascii=False,
        default=str,
    )


print(
    "\n========================================================="
)

print(
    " PRECISION LAB PHASE 3 TEMPORAL AUDIT: PASS"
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
    "========================================================="
)
