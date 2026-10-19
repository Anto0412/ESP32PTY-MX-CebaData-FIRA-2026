from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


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


def parse_date_robust(
    series: pd.Series,
) -> tuple[pd.Series, pd.DataFrame]:

    raw = (
        series
        .astype(str)
        .str.strip()
    )

    parsed = pd.Series(
        pd.NaT,
        index=raw.index,
        dtype="datetime64[ns]",
    )

    method = pd.Series(
        "UNPARSED",
        index=raw.index,
        dtype="object",
    )


    # --------------------------------------------------------
    # Formato DD/MM/YYYY
    # --------------------------------------------------------

    mask_dmy = raw.str.match(
        r"^\d{1,2}/\d{1,2}/\d{4}$"
    )

    if mask_dmy.any():

        values = pd.to_datetime(
            raw.loc[mask_dmy],
            format="%d/%m/%Y",
            errors="coerce",
        )

        parsed.loc[
            mask_dmy
        ] = values

        method.loc[
            mask_dmy
            & values.notna()
        ] = "DD/MM/YYYY"


    # --------------------------------------------------------
    # Formato YYYY-MM-DD
    # --------------------------------------------------------

    remaining = parsed.isna()

    mask_iso = (
        remaining
        & raw.str.match(
            r"^\d{4}-\d{1,2}-\d{1,2}$"
        )
    )

    if mask_iso.any():

        values = pd.to_datetime(
            raw.loc[mask_iso],
            format="%Y-%m-%d",
            errors="coerce",
        )

        parsed.loc[
            mask_iso
        ] = values

        method.loc[
            mask_iso
            & values.notna()
        ] = "YYYY-MM-DD"


    # --------------------------------------------------------
    # Formato YYYY/MM/DD
    # --------------------------------------------------------

    remaining = parsed.isna()

    mask_ymd_slash = (
        remaining
        & raw.str.match(
            r"^\d{4}/\d{1,2}/\d{1,2}$"
        )
    )

    if mask_ymd_slash.any():

        values = pd.to_datetime(
            raw.loc[
                mask_ymd_slash
            ],
            format="%Y/%m/%d",
            errors="coerce",
        )

        parsed.loc[
            mask_ymd_slash
        ] = values

        method.loc[
            mask_ymd_slash
            & values.notna()
        ] = "YYYY/MM/DD"


    # --------------------------------------------------------
    # Último intento controlado
    # --------------------------------------------------------

    remaining = parsed.isna()

    if remaining.any():

        fallback = pd.to_datetime(
            raw.loc[
                remaining
            ],
            errors="coerce",
            dayfirst=True,
        )

        parsed.loc[
            remaining
        ] = fallback

        method.loc[
            remaining
            & fallback.notna()
        ] = "FALLBACK_DAYFIRST"


    audit = pd.DataFrame(
        {
            "raw":
                raw,

            "parsed":
                parsed,

            "method":
                method,
        }
    )


    return (
        parsed,
        audit,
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
        not finite.empty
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


def analyse(
    frame: pd.DataFrame,
    name: str,
    master: pd.DataFrame,
):

    df = frame.copy()

    parsed, date_audit = (
        parse_date_robust(
            df[
                "fecha_captura"
            ]
        )
    )

    df[
        "fecha"
    ] = parsed


    invalid = df[
        "fecha"
    ].isna()


    if invalid.any():

        print(
            f"\n{name} — FECHAS NO PARSEADAS:"
        )

        print(
            df.loc[
                invalid,
                "fecha_captura",
            ]
            .value_counts()
            .head(30)
            .to_string()
        )


    cloud_col = (
        "porcentaje_nubosidad"
    )

    df[
        "cloud_pct"
    ] = normalize_cloud(
        df[
            cloud_col
        ]
    )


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


    assert df[
        "CONJUNTO"
    ].notna().all()


    # --------------------------------------------------------
    # TEMPORADA OBJETIVO
    # --------------------------------------------------------

    season = df[
        df[
            "fecha"
        ].dt.year == 2025
    ].copy()


    # --------------------------------------------------------
    # Cobertura por parcela 2025
    # --------------------------------------------------------

    rows = []

    for parcel_id, group in season.groupby(
        "ID_POLIGONO"
    ):

        clean20 = group[
            group[
                "cloud_pct"
            ]
            <= 20
        ]

        clean30 = group[
            group[
                "cloud_pct"
            ]
            <= 30
        ]

        rows.append(
            {
                "ID_POLIGONO":
                    parcel_id,

                "rows_2025":
                    len(
                        group
                    ),

                "unique_dates_2025":
                    group[
                        "fecha"
                    ].nunique(),

                "clean20_rows":
                    len(
                        clean20
                    ),

                "clean20_dates":
                    clean20[
                        "fecha"
                    ].nunique(),

                "clean30_rows":
                    len(
                        clean30
                    ),

                "clean30_dates":
                    clean30[
                        "fecha"
                    ].nunique(),

                "cloud_mean":
                    group[
                        "cloud_pct"
                    ].mean(),

                "cloud_median":
                    group[
                        "cloud_pct"
                    ].median(),

                "first_date":
                    group[
                        "fecha"
                    ].min(),

                "last_date":
                    group[
                        "fecha"
                    ].max(),

                "sensors":
                    "|".join(
                        sorted(
                            group[
                                "sensor"
                            ]
                            .dropna()
                            .astype(str)
                            .unique()
                        )
                    ),
            }
        )


    parcel = pd.DataFrame(
        rows
    )


    parcel = parcel.merge(
        metadata,
        on="ID_POLIGONO",
        how="left",
        validate="one_to_one",
    )


    assert parcel[
        "ID_POLIGONO"
    ].nunique() == 197


    # --------------------------------------------------------
    # Cobertura por mes 2025
    # --------------------------------------------------------

    season[
        "month"
    ] = season[
        "fecha"
    ].dt.month


    monthly = (
        season.groupby(
            [
                "CONJUNTO",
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

            unique_dates=(
                "fecha",
                "nunique",
            ),

            cloud_mean=(
                "cloud_pct",
                "mean",
            ),

            clean20_rows=(
                "cloud_pct",
                lambda x:
                    int(
                        (
                            x <= 20
                        ).sum()
                    ),
            ),

            clean30_rows=(
                "cloud_pct",
                lambda x:
                    int(
                        (
                            x <= 30
                        ).sum()
                    ),
            ),
        )
        .reset_index()
    )


    # --------------------------------------------------------
    # Parse methods
    # --------------------------------------------------------

    parse_methods = (
        date_audit[
            "method"
        ]
        .value_counts(
            dropna=False
        )
        .rename_axis(
            "method"
        )
        .reset_index(
            name="rows"
        )
    )


    summary = {
        "dataset":
            name,

        "raw_rows":
            len(df),

        "parsed_rows":
            int(
                df[
                    "fecha"
                ].notna().sum()
            ),

        "invalid_rows":
            int(
                df[
                    "fecha"
                ].isna().sum()
            ),

        "invalid_pct":
            float(
                df[
                    "fecha"
                ].isna().mean()
            ),

        "date_min":
            str(
                df[
                    "fecha"
                ].min()
            ),

        "date_max":
            str(
                df[
                    "fecha"
                ].max()
            ),

        "rows_2025":
            len(
                season
            ),

        "parcels_2025":
            int(
                season[
                    "ID_POLIGONO"
                ].nunique()
            ),

        "unique_dates_2025":
            int(
                season[
                    "fecha"
                ].nunique()
            ),
    }


    return {
        "frame":
            df,

        "season":
            season,

        "parcel":
            parcel,

        "monthly":
            monthly,

        "parse_methods":
            parse_methods,

        "summary":
            summary,
    }


# ============================================================
# LOAD
# ============================================================

print(
    "\n[1/6] Cargando..."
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


print(
    "  BASIC:",
    len(
        basic
    )
)

print(
    "  PRO  :",
    len(
        pro
    )
)


# ============================================================
# BASIC
# ============================================================

print(
    "\n[2/6] Reparando BASIC..."
)

basic_result = analyse(
    basic,
    "BASIC",
    master,
)

print(
    json.dumps(
        basic_result[
            "summary"
        ],
        indent=2,
        ensure_ascii=False,
    )
)

print(
    "\nParse methods BASIC:"
)

print(
    basic_result[
        "parse_methods"
    ].to_string(
        index=False
    )
)


# ============================================================
# PRO
# ============================================================

print(
    "\n[3/6] Reparando PRO..."
)

pro_result = analyse(
    pro,
    "PRO",
    master,
)

print(
    json.dumps(
        pro_result[
            "summary"
        ],
        indent=2,
        ensure_ascii=False,
    )
)

print(
    "\nParse methods PRO:"
)

print(
    pro_result[
        "parse_methods"
    ].to_string(
        index=False
    )
)


# ============================================================
# ASSERT DATE QUALITY
# ============================================================

print(
    "\n[4/6] Validando integridad temporal..."
)


for result in [
    basic_result,
    pro_result,
]:

    summary = result[
        "summary"
    ]

    assert (
        summary[
            "invalid_rows"
        ]
        == 0
    ), (
        f"{summary['dataset']}: "
        "todavía existen fechas inválidas."
    )

    assert (
        summary[
            "parcels_2025"
        ]
        == 197
    ), (
        f"{summary['dataset']}: "
        "no cubre las 197 parcelas en 2025."
    )


print(
    "  BASIC invalid dates: 0"
)

print(
    "  PRO invalid dates  : 0"
)

print(
    "  Cobertura 2025     : 197/197 en ambos datasets"
)


# ============================================================
# TRAIN VS HIDDEN
# ============================================================

print(
    "\n[5/6] Cobertura 2025 train vs hidden..."
)


for name, result in [
    (
        "BASIC",
        basic_result,
    ),
    (
        "PRO",
        pro_result,
    ),
]:

    summary = (
        result[
            "parcel"
        ]
        .groupby(
            "CONJUNTO"
        )
        .agg(
            parcels=(
                "ID_POLIGONO",
                "nunique",
            ),

            rows_mean=(
                "rows_2025",
                "mean",
            ),

            unique_dates_mean=(
                "unique_dates_2025",
                "mean",
            ),

            clean20_dates_mean=(
                "clean20_dates",
                "mean",
            ),

            clean30_dates_mean=(
                "clean30_dates",
                "mean",
            ),

            cloud_mean=(
                "cloud_mean",
                "mean",
            ),
        )
        .reset_index()
    )


    print(
        f"\n{name}"
    )

    print(
        summary.to_string(
            index=False
        )
    )


    summary.to_csv(
        OUT
        / f"season2025_{name.lower()}_train_hidden.csv",
        index=False,
    )


# ============================================================
# SAVE
# ============================================================

print(
    "\n[6/6] Guardando evidencia corregida..."
)


for name, result in [
    (
        "basic",
        basic_result,
    ),
    (
        "pro",
        pro_result,
    ),
]:

    result[
        "parcel"
    ].to_csv(
        OUT
        / f"season2025_{name}_per_parcel.csv",
        index=False,
    )

    result[
        "monthly"
    ].to_csv(
        OUT
        / f"season2025_{name}_monthly.csv",
        index=False,
    )

    result[
        "parse_methods"
    ].to_csv(
        OUT
        / f"season2025_{name}_date_parse_methods.csv",
        index=False,
    )


master_summary = {
    "phase":
        "precision_lab_phase3b_date_repair",

    "champion_modified":
        False,

    "hidden_targets_used":
        False,

    "basic":
        basic_result[
            "summary"
        ],

    "pro":
        pro_result[
            "summary"
        ],
}


with (
    OUT
    / "PRECISION_LAB_PHASE3B_DATE_REPAIR.json"
).open(
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        master_summary,
        f,
        indent=2,
        ensure_ascii=False,
    )


print(
    "\n======================================================"
)

print(
    " PHASE 3B — DATE REPAIR + 2025 COVERAGE: PASS"
)

print(
    "======================================================"
)

print(
    "Champion modificado       : NO"
)

print(
    "Hidden targets utilizados : NO"
)

print(
    "======================================================"
)
