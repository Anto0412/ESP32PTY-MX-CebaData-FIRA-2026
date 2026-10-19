import os
import json
import pandas as pd
import geopandas as gpd

from src.config import (
    MASTER_CSV_PATH, MASTER_PARQUET_PATH, GEOJSON_PATH, QUALITY_REPORT_PATH,
    PROCESSED_DATA_DIR, TARGET_COL, SPLIT_COL, ID_COL
)
from src.data.spatial_utils import load_and_clean_polygons
from src.data.topo_engine import extract_topographic_features
from src.data.climate_engine import extract_climate_features
from src.data.sat_engine import extract_satellite_features

def run_master_geodata_pipeline():
    """
    Ejecuta el pipeline de procesamiento de datos geoespaciales y agrometeorológicos:
    1. Carga y validación de polígonos vectoriales y metadatos objetivo.
    2. Extracción zonal topográfica (INEGI CEM 4.0 120m).
    3. Extracción zonal climática (CHIRPS y CHIRTS-ERA5).
    4. Cálculo de índices satelitales (PlanetScope PRO, Sentinel-2, Landsat).
    5. Ensamblado de la matriz de datos, imputación espacial mediana y control de calidad.
    """
    print("================================================================")
    print("      PIPELINE DE LIMPIEZA Y PROCESAMIENTO AGROCEBADA         ")
    print("================================================================")
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)

    # 1. Carga de polígonos vectoriales y metadatos
    print("\n--- PASO 1: Carga y validación de polígonos vectoriales ---")
    gdf_polygons = load_and_clean_polygons()

    # 2. Extracción topográfica
    print("\n--- PASO 2: Extracción de variables topográficas (INEGI CEM 4.0) ---")
    df_topo = extract_topographic_features(gdf_polygons)

    # 3. Extracción climática
    print("\n--- PASO 3: Extracción de variables climáticas (CHIRPS y CHIRTS) ---")
    df_climate = extract_climate_features(gdf_polygons)

    # 4. Extracción satelital
    print("\n--- PASO 4: Extracción de características satelitales (Planet, Sentinel-2, Landsat) ---")
    poly_ids = gdf_polygons[ID_COL].unique().tolist()
    df_sat = extract_satellite_features(poly_ids)

    # 5. Ensamblado de la matriz de características maestra
    print("\n--- PASO 5: Ensamblado de la matriz maestra de datos ---")
    
    base_cols = [ID_COL, SPLIT_COL, TARGET_COL, 'AREA_HA', 'Estado', 'Municipio', 'lat_centroid', 'lon_centroid']
    if 'Cultivo' in gdf_polygons.columns:
        base_cols.append('Cultivo')

    df_base = pd.DataFrame(gdf_polygons[base_cols])

    master_df = df_base.merge(df_topo, on=ID_COL, how='left')
    master_df = master_df.merge(df_climate, on=ID_COL, how='left')
    master_df = master_df.merge(df_sat, on=ID_COL, how='left')

    exclude_cols = [ID_COL, SPLIT_COL, TARGET_COL, 'Cultivo', 'geometry']
    feature_cols = [c for c in master_df.columns if c not in exclude_cols and c not in ['Estado', 'Municipio']]
    
    nan_counts = master_df[feature_cols].isna().sum()
    cols_with_nans = nan_counts[nan_counts > 0]

    print(f"\nCantidad de características generadas: {len(feature_cols)}")
    if len(cols_with_nans) > 0:
        print(f"Columnas con valores no observados antes de la imputación:\n{cols_with_nans}")
        # Aplicar imputación espacial por mediana de municipio
        for col in cols_with_nans.index:
            master_df[col] = master_df.groupby('Municipio')[col].transform(lambda x: x.fillna(x.median()))
            master_df[col] = master_df[col].fillna(master_df[col].median())
        print("Valores no observados imputados correctamente utilizando la mediana espacial por Municipio.")
    else:
        print("Matriz 100% completa sin valores faltantes.")

    # 6. Auditoría de calidad de datos
    print("\n--- PASO 6: Auditoría y control de calidad de datos ---")
    zero_var_cols = [col for col in feature_cols if master_df[col].nunique() <= 1]
    
    audit_report = {
        "dataset_name": "Matriz Maestra de Características AgroCebada 2025",
        "total_polygons": int(len(master_df)),
        "train_polygons": int((master_df[SPLIT_COL] == 'ENTRENAMIENTO').sum()),
        "prediction_polygons": int((master_df[SPLIT_COL] == 'PREDICCION').sum()),
        "total_feature_columns": int(len(feature_cols)),
        "feature_list": feature_cols,
        "categorical_columns": ["Estado", "Municipio"],
        "missing_values_in_features": int(master_df[feature_cols].isna().sum().sum()),
        "zero_variance_columns": zero_var_cols,
        "state_distribution": master_df['Estado'].value_counts().to_dict(),
        "municipality_distribution": master_df['Municipio'].value_counts().to_dict(),
        "target_stats": {
            "count": int(master_df[TARGET_COL].notna().sum()),
            "mean": float(master_df[TARGET_COL].mean()),
            "std": float(master_df[TARGET_COL].std()),
            "min": float(master_df[TARGET_COL].min()),
            "q25": float(master_df[TARGET_COL].quantile(0.25)),
            "median": float(master_df[TARGET_COL].median()),
            "q75": float(master_df[TARGET_COL].quantile(0.75)),
            "max": float(master_df[TARGET_COL].max())
        }
    }

    # 7. Exportación de archivos maestros
    print("\n--- PASO 7: Exportación de archivos procesados y reportes ---")
    
    master_df.to_csv(MASTER_CSV_PATH, index=False)
    print(f"CSV maestro exportado en: {MASTER_CSV_PATH}")

    master_df.to_parquet(MASTER_PARQUET_PATH, index=False)
    print(f"Parquet maestro exportado en: {MASTER_PARQUET_PATH}")

    gdf_export = gdf_polygons[[ID_COL, 'geometry']].merge(master_df, on=ID_COL)
    gdf_export.to_file(GEOJSON_PATH, driver="GeoJSON")
    print(f"GeoJSON espacial exportado en: {GEOJSON_PATH}")

    with open(QUALITY_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(audit_report, f, indent=2, ensure_ascii=False)
    print(f"Reporte de calidad JSON exportado en: {QUALITY_REPORT_PATH}")

    print("\n================================================================")
    print("      PROCESAMIENTO Y LIMPIEZA COMPLETADOS CON ÉXITO           ")
    print("================================================================")
    return master_df, audit_report

if __name__ == "__main__":
    run_master_geodata_pipeline()
