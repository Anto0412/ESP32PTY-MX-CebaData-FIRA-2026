"""
Configuración global, constantes y rutas dinámicas del módulo de Modelado IA (AgroCebada).
"""
import os
from pathlib import Path

# Detección dinámica y robusta de la raíz del proyecto
CURRENT_FILE = Path(__file__).resolve()
POSSIBLE_ROOTS = [
    CURRENT_FILE.parent.parent.parent,          # e.g. D:\Proyecto_AgroCebada
    CURRENT_FILE.parent.parent.parent.parent,   # e.g. si estuviera más anidado
    CURRENT_FILE.parent.parent                  # e.g. D:\Proyecto_AgroCebada\Modelado
]

BASE_DIR = None
for root in POSSIBLE_ROOTS:
    if (root / "Limpieza" / "data" / "processed" / "master_features_agrocebada_2025.csv").exists():
        BASE_DIR = root
        break
    if (root / "Proyecto" / "Limpieza" / "data" / "processed" / "master_features_agrocebada_2025.csv").exists():
        BASE_DIR = root / "Proyecto"
        break

if BASE_DIR is None:
    # Fallback predeterminado según convención de arquitectura
    BASE_DIR = CURRENT_FILE.parent.parent.parent

# Directorios de datos procesados (Módulo Limpieza)
LIMPIEZA_DIR = BASE_DIR / "Limpieza"
PROCESSED_DATA_DIR = LIMPIEZA_DIR / "data" / "processed"
MASTER_CSV_PATH = PROCESSED_DATA_DIR / "master_features_agrocebada_2025.csv"
MASTER_PARQUET_PATH = PROCESSED_DATA_DIR / "master_features_agrocebada_2025.parquet"
PARCELAS_GEOJSON_PATH = PROCESSED_DATA_DIR / "parcelas_metadata.geojson"
QUALITY_REPORT_PATH = PROCESSED_DATA_DIR / "data_quality_report.json"

# Directorios de salidas del Módulo Modelado
MODELADO_DIR = CURRENT_FILE.parent.parent
MODELS_SAVED_DIR = MODELADO_DIR / "models"
REPORTS_DIR = MODELADO_DIR / "reports"
PREDICTIONS_DIR = MODELADO_DIR / "predictions"
FINAL_PREDICTIONS_PATH = PREDICTIONS_DIR / "predicciones_59_parcelas.csv"
METRICS_REPORT_PATH = REPORTS_DIR / "metrics_report.json"

# Garantizar la existencia física de las carpetas de salida
for directory in [MODELS_SAVED_DIR, REPORTS_DIR, PREDICTIONS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Parámetros globales de modelado y semillas
SEED = 42
RANDOM_STATE = 42

# Columnas clave e identificadores
TARGET_COL = "RENDIMIENTO_T_HA"
SPLIT_COL = "CONJUNTO"
ID_COL = "ID_POLIGONO"
MUNICIPIO_COL = "Municipio"
ESTADO_COL = "Estado"
AREA_COL = "AREA_HA"
CULTIVO_COL = "Cultivo"

# Etiquetas oficiales del split
TRAIN_LABEL = "ENTRENAMIENTO"
PRED_LABEL = "PREDICCION"

# Parámetros de Validación Cruzada Espacial
N_SPLITS = 5

# Parámetros de Conformal Prediction (MAPIE)
CONFORMAL_ALPHA = 0.10  # Cobertura estadística teórica del 90% (1 - alpha)
CONFIDENCE_LEVEL = 0.90

# Umbrales objetivo de evaluación (Benchmarks de Aceptación)
TARGET_METRICS = {
    "RMSE_MAX": 0.32,
    "MAE_MAX": 0.24,
    "R2_MIN": 0.86,
    "MAPE_MAX": 6.50
}

# Agrupación funcional agrometeorológica de características para explicabilidad SHAP
FEATURE_GROUPS = {
    "HUMEDAD": [
        "CHIRPS_lluvia_presiembra",
        "CHIRPS_lluvia_vegetativo",
        "CHIRPS_lluvia_floracion",
        "CHIRPS_lluvia_llenado",
        "CHIRPS_lluvia_total_ciclo",
        "NDWI_min_agosto",
        "MSI_max_agosto",
        "DSWI4_medio_llenado"
    ],
    "CALOR": [
        "GDD_acumulados_ciclo",
        "GDD_floracion_llenado",
        "Tmax_media_ciclo",
        "Tmin_media_ciclo",
        "Tmax_max_agosto",
        "Amplitud_Termica_Media",
        "VI6T_llenado_agosto"
    ],
    "VIGOR": [
        "NDVI_AUC_total",
        "LAI_max_pico",
        "LAI_std_pico",
        "EVI_fase_llenado",
        "CRC_presiembra",
        "NDTI_presiembra"
    ],
    "TOPOGRAFIA": [
        "Elevacion_msnm",
        "Elevacion_std",
        "Elevacion_min",
        "Elevacion_max",
        "Pendiente_grados",
        "Pendiente_std",
        "Pendiente_min",
        "Pendiente_max"
    ],
    "ESPACIAL": [
        "AREA_HA",
        "lat_centroid",
        "lon_centroid"
    ]
}
