import os
import geopandas as gpd
import pandas as pd
import numpy as np
import rasterio
from src.config import CHIRPS_DIR, TEMP_DIR

def extract_climate_features(gdf_polygons: gpd.GeoDataFrame) -> pd.DataFrame:
    """
    Extrae datos agrometeorológicos mensuales de precipitación (CHIRPS) y temperatura (CHIRTS Tmax/Tmin)
    para el ciclo 2025 y calcula indicadores agronómicos clave:
    - Acumulados de lluvia por etapa fenológica (Presiembra, Vegetativo, Floración, Llenado y Total).
    - Grados Día Desarrollo (GDD) acumulados en base 0°C.
    - Amplitud térmica e indicadores de estrés calórico.
    """
    lats = gdf_polygons['lat_centroid'].values
    lons = gdf_polygons['lon_centroid'].values
    poly_ids = gdf_polygons['ID_POLIGONO'].values

    climate_data = {pid: {} for pid in poly_ids}

    for month in range(1, 13):
        # 1. Precipitación mensual CHIRPS
        precip_path = os.path.join(CHIRPS_DIR, "2025", f"PREC_2025_{month:02d}.tif")
        if os.path.exists(precip_path):
            with rasterio.open(precip_path) as src:
                samples = list(src.sample(zip(lons, lats)))
                vals = [float(s[0]) if s[0] != src.nodata else np.nan for s in samples]
                for pid, v in zip(poly_ids, vals):
                    climate_data[pid][f'precip_m{month:02d}'] = v

        # 2. Temperatura máxima CHIRTS
        tmax_path = os.path.join(TEMP_DIR, "Tmax", "2025", f"Tmax_2025_{month:02d}.tif")
        if os.path.exists(tmax_path):
            with rasterio.open(tmax_path) as src:
                samples = list(src.sample(zip(lons, lats)))
                vals = [float(s[0]) if s[0] != src.nodata else np.nan for s in samples]
                for pid, v in zip(poly_ids, vals):
                    climate_data[pid][f'tmax_m{month:02d}'] = v

        # 3. Temperatura mínima CHIRTS
        tmin_path = os.path.join(TEMP_DIR, "Tmin", "2025", f"Tmin_2025_{month:02d}.tif")
        if os.path.exists(tmin_path):
            with rasterio.open(tmin_path) as src:
                samples = list(src.sample(zip(lons, lats)))
                vals = [float(s[0]) if s[0] != src.nodata else np.nan for s in samples]
                for pid, v in zip(poly_ids, vals):
                    climate_data[pid][f'tmin_m{month:02d}'] = v

    records = []
    days_in_month = {4: 30, 5: 31, 6: 30, 7: 31, 8: 31, 9: 30, 10: 31}

    for pid in poly_ids:
        d = climate_data[pid]

        # Acumulados de lluvia por etapa biológica del cultivo
        p_presiembra = d.get('precip_m04', 0.0)
        p_veg = d.get('precip_m05', 0.0) + d.get('precip_m06', 0.0)
        p_flor = d.get('precip_m07', 0.0) + d.get('precip_m08', 0.0)
        p_llen = d.get('precip_m09', 0.0) + d.get('precip_m10', 0.0)
        p_total = p_presiembra + p_veg + p_flor + p_llen

        # Grados Día Desarrollo (GDD) acumulados en abril-octubre (base 0°C)
        total_gdd = 0.0
        gdd_flor_llen = 0.0
        tmax_list_cycle = []
        tmin_list_cycle = []
        amp_list_cycle = []

        for m in range(4, 11):
            tx = d.get(f'tmax_m{m:02d}', 25.0)
            tn = d.get(f'tmin_m{m:02d}', 10.0)
            tm = (tx + tn) / 2.0
            gdd_m = max(0.0, tm - 0.0) * days_in_month[m]
            total_gdd += gdd_m
            
            if m in [7, 8, 9]:
                gdd_flor_llen += gdd_m
            
            tmax_list_cycle.append(tx)
            tmin_list_cycle.append(tn)
            amp_list_cycle.append(tx - tn)

        tmax_aug = d.get('tmax_m08', np.nan)

        records.append({
            'ID_POLIGONO': pid,
            'CHIRPS_lluvia_presiembra': p_presiembra,
            'CHIRPS_lluvia_vegetativo': p_veg,
            'CHIRPS_lluvia_floracion': p_flor,
            'CHIRPS_lluvia_llenado': p_llen,
            'CHIRPS_lluvia_total_ciclo': p_total,
            'GDD_acumulados_ciclo': total_gdd,
            'GDD_floracion_llenado': gdd_flor_llen,
            'Tmax_media_ciclo': float(np.mean(tmax_list_cycle)),
            'Tmin_media_ciclo': float(np.mean(tmin_list_cycle)),
            'Tmax_max_agosto': tmax_aug,
            'Amplitud_Termica_Media': float(np.mean(amp_list_cycle))
        })

    df_climate = pd.DataFrame(records)
    print(f"Características climáticas extraídas para {len(df_climate)} parcelas.")
    return df_climate
