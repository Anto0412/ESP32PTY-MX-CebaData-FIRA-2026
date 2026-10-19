import os
import geopandas as gpd
import pandas as pd
from src.config import SHAPEFILE_PATH, TARGET_CSV_PATH, CRS_MEXICO_LCC, CRS_WGS84

def load_and_clean_polygons() -> gpd.GeoDataFrame:
    """
    Carga los polígonos vectoriales del Shapefile y cruza los metadatos y la variable objetivo del CSV.
    Valida las geometrías, corrige errores topológicos y calcula los centroides.
    """
    if not os.path.exists(SHAPEFILE_PATH):
        raise FileNotFoundError(f"Archivo Shapefile no encontrado en: {SHAPEFILE_PATH}")
    if not os.path.exists(TARGET_CSV_PATH):
        raise FileNotFoundError(f"Archivo CSV de rendimiento no encontrado en: {TARGET_CSV_PATH}")

    gdf = gpd.read_file(SHAPEFILE_PATH)
    df_csv = pd.read_csv(TARGET_CSV_PATH)

    # Homologar el nombre del identificador de parcela
    if 'ID_POLIGON' in gdf.columns and 'ID_POLIGONO' not in gdf.columns:
        gdf['ID_POLIGONO'] = gdf['ID_POLIGON']

    for col in gdf.columns:
        if 'rea' in col.lower() or 'area' in col.lower():
            gdf.rename(columns={col: 'area_ha_shp'}, inplace=True)
            break

    # Corregir geometrías no válidas
    gdf['geometry'] = gdf['geometry'].buffer(0)

    # Unir con el archivo CSV objetivo
    gdf_merged = gdf.merge(
        df_csv[['ID_POLIGONO', 'AREA_HA', 'RENDIMIENTO_T_HA', 'CONJUNTO']],
        on='ID_POLIGONO',
        suffixes=('_shp', '')
    )

    # Calcular centroides en proyección cónica de Lambert (EPSG:6372) y convertir a WGS84 (EPSG:4326)
    gdf_proj = gdf_merged.to_crs(CRS_MEXICO_LCC)
    centroids_proj = gdf_proj.geometry.centroid
    centroids_wgs84 = centroids_proj.to_crs(CRS_WGS84)

    gdf_merged['lon_centroid'] = centroids_wgs84.x
    gdf_merged['lat_centroid'] = centroids_wgs84.y
    gdf_merged['calculated_area_ha'] = gdf_proj.geometry.area / 10000.0

    print(f"Polígonos cargados correctamente: {len(gdf_merged)}")
    print(f"Parcelas de entrenamiento: {(gdf_merged['CONJUNTO'] == 'ENTRENAMIENTO').sum()} | Parcelas de predicción: {(gdf_merged['CONJUNTO'] == 'PREDICCION').sum()}")

    return gdf_merged
