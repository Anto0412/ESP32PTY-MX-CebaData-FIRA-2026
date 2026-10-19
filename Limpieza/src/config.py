import os
from pathlib import Path

# Rutas base del proyecto
BASE_DIR = Path(__file__).resolve().parent.parent  # Directorio Limpieza
PROJECT_ROOT = BASE_DIR.parent                     # Raíz de la carpeta del proyecto
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = PROJECT_ROOT / "DATASET_RETO_AGRO_2026"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
DOCS_DIR = BASE_DIR / "docs"

# Rutas de archivos específicos
SHAPEFILE_PATH = RAW_DATA_DIR / "Parcelas_Reto_AGC_CONJUNTO_70_30" / "Parcelas_Reto_AGC_CONJUNTO.shp"
TARGET_CSV_PATH = RAW_DATA_DIR / "ID_area_rendimiento_70_30_Reto_AgroCebada.csv"
BASICO_CSV_PATH = RAW_DATA_DIR / "Conjunto_datos_BASICO_AgroCebada2026.csv"
PRO_CSV_PATH = RAW_DATA_DIR / "Conjunto_datos_PRO_AgroCebada.csv"
TOPO_DIR = RAW_DATA_DIR / "Reto_AgroCebada_Topografia_INEGI_CEM4"
CHIRPS_DIR = RAW_DATA_DIR / "Reto_AgroCebada_CHIRPS_Precipitacion_2022_2025" / "Precipitacion_mensual"
TEMP_DIR = RAW_DATA_DIR / "Reto_AgroCebada_Temperatura_2022_2025"

# Proyecciones cartográficas
CRS_WGS84 = "EPSG:4326"
CRS_MEXICO_LCC = "EPSG:6372"

# Umbral máximo de nubosidad permitido (porcentaje)
MAX_CLOUD_COVERAGE = 20.0

# Límites biofísicos para filtrado de índices
BIOPHYSICAL_BOUNDS = {
    'NDVI': (-0.05, 0.95),
    'EVI': (-0.05, 1.20),
    'LAI': (0.00, 6.00)
}

# Nombres de columnas objetivo y clave
TARGET_COL = "RENDIMIENTO_T_HA"
SPLIT_COL = "CONJUNTO"
ID_COL = "ID_POLIGONO"

# Rutas de archivos de salida procesados
MASTER_CSV_PATH = PROCESSED_DATA_DIR / "master_features_agrocebada_2025.csv"
MASTER_PARQUET_PATH = PROCESSED_DATA_DIR / "master_features_agrocebada_2025.parquet"
GEOJSON_PATH = PROCESSED_DATA_DIR / "parcelas_metadata.geojson"
QUALITY_REPORT_PATH = PROCESSED_DATA_DIR / "data_quality_report.json"
