import os
import geopandas as gpd
import pandas as pd
import numpy as np
import rasterio
from rasterio.mask import mask
from src.config import TOPO_DIR, CRS_MEXICO_LCC

def extract_topographic_features(gdf_polygons: gpd.GeoDataFrame) -> pd.DataFrame:
    """
    Extrae estadísticas zonales topográficas (promedio, desviación estándar, mínimo y máximo)
    de elevación y pendiente para cada parcela usando el Modelo Digital de Elevación INEGI CEM 4.0 120m.
    """
    elev_path = os.path.join(TOPO_DIR, "Elevacion_INEGI_CEM4_120m.tif")
    slope_path = os.path.join(TOPO_DIR, "Pendiente_INEGI_CEM4_120m_grados.tif")

    if not os.path.exists(elev_path) or not os.path.exists(slope_path):
        raise FileNotFoundError(f"Archivos GeoTIFF topográficos no encontrados en: {TOPO_DIR}")

    # Re-proyectar polígonos a EPSG:6372 para alineación exacta con el ráster de INEGI
    gdf_6372 = gdf_polygons.to_crs(CRS_MEXICO_LCC)

    def process_raster(raster_path, prefix):
        records = []
        with rasterio.open(raster_path) as src:
            nodata = src.nodata
            for _, row in gdf_6372.iterrows():
                poly_id = row['ID_POLIGONO']
                geom = [row['geometry']]
                try:
                    out_img, _ = mask(src, geom, crop=True, nodata=nodata)
                    data = out_img[0]
                    valid = data[data != nodata]
                    if len(valid) == 0:
                        centroid = row['geometry'].centroid
                        r, c = src.index(centroid.x, centroid.y)
                        val = src.read(1)[r, c]
                        valid = np.array([val]) if val != nodata else np.array([0.0])
                    
                    records.append({
                        'ID_POLIGONO': poly_id,
                        f'{prefix}_msnm' if prefix == 'Elevacion' else f'{prefix}_grados': float(np.mean(valid)),
                        f'{prefix}_std': float(np.std(valid)) if len(valid) > 1 else 0.0,
                        f'{prefix}_min': float(np.min(valid)),
                        f'{prefix}_max': float(np.max(valid))
                    })
                except Exception:
                    # Muestra por centroide en caso de polígonos fuera de margen
                    centroid = row['geometry'].centroid
                    r, c = src.index(centroid.x, centroid.y)
                    val = src.read(1)[r, c]
                    valid_val = float(val) if val != nodata else 0.0
                    records.append({
                        'ID_POLIGONO': poly_id,
                        f'{prefix}_msnm' if prefix == 'Elevacion' else f'{prefix}_grados': valid_val,
                        f'{prefix}_std': 0.0,
                        f'{prefix}_min': valid_val,
                        f'{prefix}_max': valid_val
                    })
        return pd.DataFrame(records)

    df_elev = process_raster(elev_path, 'Elevacion')
    df_slope = process_raster(slope_path, 'Pendiente')

    df_topo = df_elev.merge(df_slope, on='ID_POLIGONO')
    print(f"Características topográficas extraídas para {len(df_topo)} parcelas.")
    return df_topo
