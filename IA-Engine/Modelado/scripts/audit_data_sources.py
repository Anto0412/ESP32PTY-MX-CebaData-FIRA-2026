from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd


ROOT = Path.cwd()

OUT = (
    ROOT
    / "IA-Engine"
    / "Modelado"
    / "reports"
    / "precision_lab_v1"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


SEARCH_ROOTS = [
    ROOT / "DATASET_RETO_AGRO_2026",
    ROOT / "Limpieza",
    ROOT / "IA-Engine" / "Modelado",
]


EXCLUDE_PARTS = {
    ".venv",
    "__pycache__",
    "node_modules",
    "dist",
    ".git",
    "models",
    "scientific_audit_v1",
    "precision_lab_v1",
}


KEYWORDS = [
    "sentinel",
    "planet",
    "landsat",
    "chirps",
    "clima",
    "climate",
    "precip",
    "lluvia",
    "temperatura",
    "temperature",
    "soil",
    "suelo",
    "edaf",
    "humedad",
    "moisture",
    "evapo",
    "radiacion",
    "radiation",
    "ndvi",
    "evi",
    "savi",
    "lai",
    "fapar",
    "ndwi",
    "msi",
    "nddi",
    "dem",
    "elev",
    "pendiente",
    "slope",
    "geojson",
    "polygon",
    "polig",
]


def excluded(path: Path) -> bool:
    parts = {
        p.lower()
        for p in path.parts
    }

    return any(
        value.lower() in parts
        for value in EXCLUDE_PARTS
    )


rows = []


print("\n[1/5] Inventariando archivos...")


for base in SEARCH_ROOTS:

    if not base.exists():
        print(
            "  NO EXISTE:",
            base,
        )
        continue

    print(
        "  Analizando:",
        base,
    )

    for path in base.rglob("*"):

        if (
            not path.is_file()
            or excluded(path)
        ):
            continue

        try:
            relative = path.relative_to(
                ROOT
            )
        except ValueError:
            relative = path

        suffix = (
            path.suffix.lower()
            if path.suffix
            else "[sin_extension]"
        )

        lower_name = str(
            relative
        ).lower()

        matched = [
            keyword
            for keyword in KEYWORDS
            if keyword in lower_name
        ]

        date_matches = re.findall(
            r"(?:19|20)\d{2}[-_]?\d{2}[-_]?\d{2}",
            path.name,
        )

        rows.append(
            {
                "path":
                    str(relative),

                "filename":
                    path.name,

                "extension":
                    suffix,

                "size_bytes":
                    path.stat().st_size,

                "keywords":
                    "|".join(
                        matched
                    ),

                "possible_dates":
                    "|".join(
                        date_matches
                    ),
            }
        )


inventory = pd.DataFrame(
    rows
)


inventory.to_csv(
    OUT
    / "data_source_inventory.csv",
    index=False,
)


print(
    "  Archivos totales:",
    len(inventory),
)


# ============================================================
# 2. EXTENSIONES
# ============================================================

print(
    "\n[2/5] Tipos de archivo..."
)


if len(inventory):

    counts = (
        inventory[
            "extension"
        ]
        .value_counts()
        .rename_axis(
            "extension"
        )
        .reset_index(
            name="count"
        )
    )

    counts.to_csv(
        OUT
        / "file_extension_counts.csv",
        index=False,
    )

    print(
        counts.head(
            30
        ).to_string(
            index=False
        )
    )


# ============================================================
# 3. CANDIDATOS AGRONOMICOS
# ============================================================

print(
    "\n[3/5] Fuentes potencialmente útiles..."
)


candidates = inventory[
    inventory[
        "keywords"
    ].fillna(
        ""
    ).ne(
        ""
    )
].copy()


candidates.to_csv(
    OUT
    / "candidate_agronomic_files.csv",
    index=False,
)


if len(candidates):

    print(
        candidates[
            [
                "path",
                "extension",
                "keywords",
            ]
        ]
        .head(
            120
        )
        .to_string(
            index=False
        )
    )

else:

    print(
        "  No se detectaron candidatos por nombre."
    )


# ============================================================
# 4. INSPECCION CSV/PARQUET
# ============================================================

print(
    "\n[4/5] Inspeccionando tablas..."
)


table_rows = []


table_files = inventory[
    inventory[
        "extension"
    ].isin(
        [
            ".csv",
            ".parquet",
        ]
    )
]


for relative in table_files[
    "path"
]:

    path = ROOT / relative

    try:

        if path.suffix.lower() == ".csv":

            frame = pd.read_csv(
                path,
                nrows=10,
            )

        else:

            frame = pd.read_parquet(
                path
            ).head(
                10
            )

        table_rows.append(
            {
                "path":
                    relative,

                "columns_count":
                    len(
                        frame.columns
                    ),

                "columns":
                    " | ".join(
                        map(
                            str,
                            frame.columns,
                        )
                    ),
            }
        )

    except Exception as exc:

        table_rows.append(
            {
                "path":
                    relative,

                "columns_count":
                    None,

                "columns":
                    f"ERROR: {exc}",
            }
        )


tables = pd.DataFrame(
    table_rows
)


tables.to_csv(
    OUT
    / "table_schema_inventory.csv",
    index=False,
)


for _, row in tables.iterrows():

    columns = str(
        row[
            "columns"
        ]
    ).lower()

    if any(
        key in columns
        for key in KEYWORDS
    ):

        print(
            "\nTABLE:",
            row[
                "path"
            ],
        )

        print(
            "COLS :",
            row[
                "columns"
            ],
        )


# ============================================================
# 5. RESUMEN
# ============================================================

print(
    "\n[5/5] Resumen para Precision Lab..."
)


raster_exts = {
    ".tif",
    ".tiff",
    ".vrt",
    ".img",
    ".nc",
}


vector_exts = {
    ".geojson",
    ".shp",
    ".gpkg",
    ".json",
}


raster_count = int(
    inventory[
        "extension"
    ].isin(
        raster_exts
    ).sum()
)


vector_count = int(
    inventory[
        "extension"
    ].isin(
        vector_exts
    ).sum()
)


dated_files = int(
    inventory[
        "possible_dates"
    ].fillna(
        ""
    ).ne(
        ""
    ).sum()
)


summary = {
    "total_files":
        len(
            inventory
        ),

    "agronomic_candidate_files":
        len(
            candidates
        ),

    "raster_or_grid_files":
        raster_count,

    "vector_files":
        vector_count,

    "files_with_dates_in_name":
        dated_files,

    "table_files":
        len(
            table_files
        ),
}


with (
    OUT
    / "DATA_SOURCE_AUDIT.json"
).open(
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        summary,
        f,
        indent=2,
        ensure_ascii=False,
    )


print(
    json.dumps(
        summary,
        indent=2,
        ensure_ascii=False,
    )
)


print(
    "\n================================================="
)

print(
    " DATA SOURCE AUDIT: PASS"
)

print(
    "================================================="
)

print(
    "Inventario:",
    OUT
    / "data_source_inventory.csv",
)

print(
    "Candidatos:",
    OUT
    / "candidate_agronomic_files.csv",
)

print(
    "Schemas   :",
    OUT
    / "table_schema_inventory.csv",
)

print(
    "================================================="
)
