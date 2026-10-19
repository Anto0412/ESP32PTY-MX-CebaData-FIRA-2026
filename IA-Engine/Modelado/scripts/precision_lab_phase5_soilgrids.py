from __future__ import annotations

import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import requests
from pyproj import CRS, Transformer


ROOT = Path.cwd()

MODELADO = ROOT / "IA-Engine" / "Modelado"

MASTER_PATH = (
    ROOT
    / "Limpieza"
    / "data"
    / "processed"
    / "master_features_agrocebada_2025.csv"
)

RAW_DIR = (
    MODELADO
    / "data_external"
    / "soilgrids_v2_250m"
)

OUT_DIR = (
    MODELADO
    / "reports"
    / "precision_lab_v1"
)

FEATURE_OUT = (
    ROOT
    / "Limpieza"
    / "data"
    / "external"
    / "soilgrids_v2_250m_features.csv"
)

RAW_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

OUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

FEATURE_OUT.parent.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# CONFIG
# ============================================================

DEPTHS = {
    "0-5cm": 5,
    "5-15cm": 10,
    "15-30cm": 15,
}

TOTAL_DEPTH = sum(
    DEPTHS.values()
)


# SoilGrids mapped-value conversion factors.
PROPERTIES = {
    "clay": 10.0,
    "sand": 10.0,
    "silt": 10.0,
    "soc": 10.0,
    "phh2o": 10.0,
    "cec": 10.0,
    "nitrogen": 100.0,
    "bdod": 100.0,
    "cfvo": 10.0,
    "wv003": 10.0,
    "wv1500": 10.0,
}

OPTIONAL_PROPERTIES = {
    "wv003",
    "wv1500",
}

skipped_properties = []


WCS_CRS_URI = (
    "http://www.opengis.net/"
    "def/crs/EPSG/0/152160"
)

IGH_PROJ = (
    "+proj=igh "
    "+datum=WGS84 "
    "+units=m "
    "+no_defs"
)


# ============================================================
# HELPERS
# ============================================================

def sha256_file(
    path: Path,
) -> str:

    h = hashlib.sha256()

    with path.open(
        "rb"
    ) as f:

        for chunk in iter(
            lambda:
                f.read(
                    1024 * 1024
                ),
            b"",
        ):
            h.update(
                chunk
            )

    return h.hexdigest()


def get_capabilities(
    property_name: str,
) -> list[str]:

    url = (
        "https://maps.isric.org/mapserv"
    )

    params = {
        "map":
            f"/map/{property_name}.map",

        "SERVICE":
            "WCS",

        "VERSION":
            "2.0.0",

        "REQUEST":
            "GetCapabilities",
    }

    response = requests.get(
        url,
        params=params,
        timeout=120,
    )

    response.raise_for_status()

    root = ET.fromstring(
        response.content
    )

    ids = []

    for element in root.iter():

        if element.tag.endswith(
            "CoverageId"
        ):

            if element.text:

                ids.append(
                    element.text.strip()
                )

    if not ids:
        raise RuntimeError(
            f"{property_name}: "
            "no se encontraron CoverageId."
        )

    return ids


def download_coverage(
    property_name: str,
    coverage_id: str,
    bounds: tuple[
        float,
        float,
        float,
        float,
    ],
    destination: Path,
):

    if destination.exists():

        print(
            "    cache:",
            destination.name,
        )

        return


    xmin, ymin, xmax, ymax = (
        bounds
    )


    params = [
        (
            "map",
            f"/map/{property_name}.map",
        ),

        (
            "SERVICE",
            "WCS",
        ),

        (
            "VERSION",
            "2.0.1",
        ),

        (
            "REQUEST",
            "GetCoverage",
        ),

        (
            "COVERAGEID",
            coverage_id,
        ),

        (
            "FORMAT",
            "GEOTIFF_INT16",
        ),

        (
            "SUBSET",
            f"X({xmin:.3f},{xmax:.3f})",
        ),

        (
            "SUBSET",
            f"Y({ymin:.3f},{ymax:.3f})",
        ),

        (
            "SUBSETTINGCRS",
            WCS_CRS_URI,
        ),

        (
            "OUTPUTCRS",
            WCS_CRS_URI,
        ),
    ]


    print(
        "    descargando:",
        coverage_id,
    )


    response = requests.get(
        "https://maps.isric.org/mapserv",
        params=params,
        timeout=180,
    )

    response.raise_for_status()


    payload = response.content


    is_tiff = (
        payload[:4]
        in (
            b"II*\x00",
            b"MM\x00*",
        )
    )


    if not is_tiff:

        preview = payload[
            :1000
        ].decode(
            "utf-8",
            errors="replace",
        )

        raise RuntimeError(
            f"{coverage_id}: "
            "WCS no devolvió GeoTIFF.\n"
            f"{preview}"
        )


    destination.write_bytes(
        payload
    )


def sample_raster(
    raster_path: Path,
    points_xy,
    conversion_factor: float,
):

    values = []

    with rasterio.open(
        raster_path
    ) as src:

        samples = src.sample(
            points_xy,
            masked=True,
        )

        for sample in samples:

            value = sample[
                0
            ]

            if np.ma.is_masked(
                value
            ):
                values.append(
                    np.nan
                )

            else:
                values.append(
                    float(
                        value
                    )
                    / conversion_factor
                )

    return np.asarray(
        values,
        dtype=float,
    )


# ============================================================
# LOAD MASTER
# ============================================================

print(
    "\n[1/7] Cargando 197 parcelas..."
)

master = pd.read_csv(
    MASTER_PATH
)

assert len(master) == 197
assert master[
    "ID_POLIGONO"
].nunique() == 197

assert master[
    [
        "lat_centroid",
        "lon_centroid",
    ]
].notna().all().all()


# ============================================================
# TRANSFORM CRS
# ============================================================

print(
    "\n[2/7] Transformando coordenadas..."
)

crs_wgs84 = CRS.from_epsg(
    4326
)

crs_igh = CRS.from_proj4(
    IGH_PROJ
)

transformer = Transformer.from_crs(
    crs_wgs84,
    crs_igh,
    always_xy=True,
)


x, y = transformer.transform(
    master[
        "lon_centroid"
    ].to_numpy(
        dtype=float
    ),
    master[
        "lat_centroid"
    ].to_numpy(
        dtype=float
    ),
)


master[
    "_soil_x"
] = x

master[
    "_soil_y"
] = y


points_xy = list(
    zip(
        x,
        y,
    )
)


BUFFER_M = 10_000.0

bounds = (
    float(
        np.min(x)
        - BUFFER_M
    ),

    float(
        np.min(y)
        - BUFFER_M
    ),

    float(
        np.max(x)
        + BUFFER_M
    ),

    float(
        np.max(y)
        + BUFFER_M
    ),
)


print(
    "  BBOX IGH:",
    bounds,
)


# ============================================================
# DOWNLOAD + SAMPLE
# ============================================================

print(
    "\n[3/7] Consultando SoilGrids WCS..."
)

features = pd.DataFrame(
    {
        "ID_POLIGONO":
            master[
                "ID_POLIGONO"
            ].to_numpy()
    }
)


provenance = []


for property_name, factor in (
    PROPERTIES.items()
):

    print(
        f"\n  PROPERTY: "
        f"{property_name}"
    )


    try:
        coverage_ids = get_capabilities(
            property_name
        )

    except Exception as exc:

        if property_name in OPTIONAL_PROPERTIES:

            print(
                f"    AVISO: {property_name} "
                f"no disponible vía WCS."
            )

            print(
                f"    Motivo: {exc}"
            )

            print(
                "    Se continuará sin esta "
                "propiedad opcional."
            )

            skipped_properties.append(
                property_name
            )

            continue

        raise


    depth_values = {}


    for depth in DEPTHS:

        expected = (
            f"{property_name}_"
            f"{depth}_mean"
        )


        if expected not in coverage_ids:

            candidates = [
                cid
                for cid
                in coverage_ids
                if depth in cid
            ]

            raise RuntimeError(
                f"No existe coverage esperado "
                f"{expected}.\n"
                f"Candidatos: {candidates}"
            )


        raster_path = (
            RAW_DIR
            / f"{expected}.tif"
        )


        download_coverage(
            property_name,
            expected,
            bounds,
            raster_path,
        )


        raster_hash = (
            sha256_file(
                raster_path
            )
        )


        sampled = sample_raster(
            raster_path,
            points_xy,
            factor,
        )


        depth_values[
            depth
        ] = sampled


        col = (
            f"SOIL_{property_name.upper()}_"
            f"{depth.replace('-', '_').replace('cm', 'CM')}"
        )


        features[
            col
        ] = sampled


        provenance.append(
            {
                "property":
                    property_name,

                "depth":
                    depth,

                "coverage_id":
                    expected,

                "conversion_factor":
                    factor,

                "raster":
                    str(
                        raster_path.relative_to(
                            ROOT
                        )
                    ),

                "sha256":
                    raster_hash,
            }
        )


    # Weighted average 0-30 cm
    weighted = np.zeros(
        len(master),
        dtype=float,
    )

    valid_weight = np.zeros(
        len(master),
        dtype=float,
    )


    for depth, thickness in (
        DEPTHS.items()
    ):

        values = depth_values[
            depth
        ]

        valid = np.isfinite(
            values
        )

        weighted[
            valid
        ] += (
            values[
                valid
            ]
            * thickness
        )

        valid_weight[
            valid
        ] += thickness


    top30 = np.divide(
        weighted,
        valid_weight,
        out=np.full(
            len(master),
            np.nan,
        ),
        where=(
            valid_weight
            > 0
        ),
    )


    features[
        f"SOIL_{property_name.upper()}_0_30CM"
    ] = top30


# ============================================================
# DERIVED AGRONOMIC FEATURES
# ============================================================

print(
    "\n[4/7] Ingeniería agronómica de suelo..."
)


if (
    "SOIL_WV003_0_30CM" in features.columns
    and
    "SOIL_WV1500_0_30CM" in features.columns
):

    features[
        "SOIL_AWC_PROXY_0_30CM"
    ] = (
        features[
            "SOIL_WV003_0_30CM"
        ]
        - features[
            "SOIL_WV1500_0_30CM"
        ]
    )

    print(
        "  AWC proxy disponible."
    )

else:

    print(
        "  AWC proxy omitido: "
        "wv003/wv1500 no disponibles por WCS."
    )


features[
    "SOIL_TEXTURE_SUM_0_30CM"
] = (
    features[
        "SOIL_CLAY_0_30CM"
    ]
    + features[
        "SOIL_SAND_0_30CM"
    ]
    + features[
        "SOIL_SILT_0_30CM"
    ]
)


# ============================================================
# QUALITY CONTROL
# ============================================================

print(
    "\n[5/7] Control de calidad..."
)


soil_cols = [
    c
    for c in features.columns
    if c != "ID_POLIGONO"
]


quality_rows = []


for column in soil_cols:

    values = pd.to_numeric(
        features[
            column
        ],
        errors="coerce",
    )

    quality_rows.append(
        {
            "feature":
                column,

            "missing_n":
                int(
                    values.isna().sum()
                ),

            "missing_pct":
                float(
                    values.isna().mean()
                ),

            "min":
                float(
                    values.min()
                )
                if values.notna().any()
                else None,

            "mean":
                float(
                    values.mean()
                )
                if values.notna().any()
                else None,

            "max":
                float(
                    values.max()
                )
                if values.notna().any()
                else None,

            "std":
                float(
                    values.std()
                )
                if values.notna().any()
                else None,

            "unique":
                int(
                    values.nunique()
                ),
        }
    )


quality = pd.DataFrame(
    quality_rows
)


quality.to_csv(
    OUT_DIR
    / "soilgrids_feature_quality.csv",
    index=False,
)


print(
    quality[
        [
            "feature",
            "missing_n",
            "min",
            "mean",
            "max",
            "unique",
        ]
    ].to_string(
        index=False
    )
)


assert (
    quality[
        "missing_n"
    ].max()
    == 0
), (
    "Existen valores SoilGrids faltantes."
)


texture = features[
    "SOIL_TEXTURE_SUM_0_30CM"
]


print(
    "\n  Texture sum:"
)

print(
    "   min :",
    round(
        float(
            texture.min()
        ),
        2,
    )
)

print(
    "   mean:",
    round(
        float(
            texture.mean()
        ),
        2,
    )
)

print(
    "   max :",
    round(
        float(
            texture.max()
        ),
        2,
    )
)


# ============================================================
# SAVE
# ============================================================

print(
    "\n[6/7] Guardando features..."
)


features.to_csv(
    FEATURE_OUT,
    index=False,
)


with (
    OUT_DIR
    / "soilgrids_provenance.json"
).open(
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        {
            "source":
                "ISRIC SoilGrids 2.0",

            "resolution":
                "250 m",

            "statistic":
                "mean",

            "depths":
                list(
                    DEPTHS.keys()
                ),

            "target_profile":
                "weighted 0-30 cm",

            "target_used":
                False,

            "hidden_target_used":
                False,

            "records":
                provenance,
        },
        f,
        indent=2,
        ensure_ascii=False,
    )


print(
    "\n[7/7] Resultado..."
)

print(
    "  Parcelas:",
    len(
        features
    )
)

print(
    "  Soil features:",
    len(
        soil_cols
    )
)

print(
    "  Output:",
    FEATURE_OUT,
)


print(
    "\n===================================================="
)

print(
    " SOILGRIDS FEATURE EXTRACTION: PASS"
)

print(
    "===================================================="
)

print(
    "Champion modificado       : NO"
)

print(
    "Targets utilizados        : NO"
)

print(
    "Hidden targets utilizados : NO"
)

print(
    "===================================================="
)


