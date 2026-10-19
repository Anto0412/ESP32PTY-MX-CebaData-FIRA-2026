import os
import pandas as pd
import numpy as np
from src.config import BASICO_CSV_PATH, PRO_CSV_PATH, MAX_CLOUD_COVERAGE, BIOPHYSICAL_BOUNDS

def extract_satellite_features(poly_ids: list) -> pd.DataFrame:
    """
    Extrae, limpia y calcula variables agrometeorológicas de los conjuntos de datos satelitales 
    PlanetScope (PRO), Sentinel-2 (BÁSICO) y Landsat (BÁSICO) para el ciclo 2025.
    Aplica filtrado de cobertura nubosa (<= 20%) y límites biofísicos de consistencia.
    """
    df_basico = pd.read_csv(BASICO_CSV_PATH)
    df_pro = pd.read_csv(PRO_CSV_PATH)

    df_basico['fecha_captura'] = pd.to_datetime(df_basico['fecha_captura'], format='%d/%m/%Y', errors='coerce')
    df_pro['fecha_captura'] = pd.to_datetime(df_pro['fecha_captura'], format='%d/%m/%Y', errors='coerce')

    df_basico_2025 = df_basico[df_basico['fecha_captura'].dt.year == 2025].copy()
    df_pro_2025 = df_pro[df_pro['fecha_captura'].dt.year == 2025].copy()

    # Filtro de cobertura de nubes (<= 20%)
    s2_clean = df_basico_2025[(df_basico_2025['sensor'] == 'Sentinel-2') & (df_basico_2025['porcentaje_nubosidad'] <= MAX_CLOUD_COVERAGE)].copy()
    ls_clean = df_basico_2025[(df_basico_2025['sensor'] == 'Landsat') & (df_basico_2025['porcentaje_nubosidad'] <= MAX_CLOUD_COVERAGE)].copy()
    planet_clean = df_pro_2025[df_pro_2025['porcentaje_nubosidad'] <= MAX_CLOUD_COVERAGE].copy()

    # Limpieza por rangos biofísicos posibles
    s2_clean = s2_clean[s2_clean['ndvi_promedio'].between(*BIOPHYSICAL_BOUNDS['NDVI']) & 
                        s2_clean['evi_promedio'].between(*BIOPHYSICAL_BOUNDS['EVI'])].copy()
    s2_clean['lai_promedio'] = s2_clean['lai_promedio'].clip(lower=BIOPHYSICAL_BOUNDS['LAI'][0], upper=BIOPHYSICAL_BOUNDS['LAI'][1])

    planet_clean = planet_clean[planet_clean['ndvi_promedio'].between(*BIOPHYSICAL_BOUNDS['NDVI']) & 
                                planet_clean['evi_promedio'].between(*BIOPHYSICAL_BOUNDS['EVI'])].copy()
    planet_clean['lai_promedio'] = planet_clean['lai_promedio'].clip(lower=BIOPHYSICAL_BOUNDS['LAI'][0], upper=BIOPHYSICAL_BOUNDS['LAI'][1])

    # Ventana de pre-siembra para suelos y labranza (15 marzo al 15 mayo)
    s2_presowing = s2_clean[(s2_clean['fecha_captura'] >= '2025-03-15') & (s2_clean['fecha_captura'] <= '2025-05-15')]
    planet_presowing = planet_clean[(planet_clean['fecha_captura'] >= '2025-03-15') & (planet_clean['fecha_captura'] <= '2025-05-15')]

    records = []

    for pid in poly_ids:
        s2_p = s2_clean[s2_clean['ID_POLIGONO'] == pid]
        ls_p = ls_clean[ls_clean['ID_POLIGONO'] == pid]
        planet_p = planet_clean[planet_clean['ID_POLIGONO'] == pid]

        # 1. Área bajo la curva (AUC) de NDVI de mayo a octubre (meses 5 al 10)
        p_ndvi = planet_p[['fecha_captura', 'ndvi_promedio']].rename(columns={'ndvi_promedio': 'ndvi'})
        s2_ndvi = s2_p[['fecha_captura', 'ndvi_promedio']].rename(columns={'ndvi_promedio': 'ndvi'})
        comb_ndvi = pd.concat([p_ndvi, s2_ndvi]).drop_duplicates(subset=['fecha_captura']).sort_values('fecha_captura')
        comb_ndvi_cycle = comb_ndvi[(comb_ndvi['fecha_captura'].dt.month >= 5) & (comb_ndvi['fecha_captura'].dt.month <= 10)]

        if len(comb_ndvi_cycle) > 1:
            doy = comb_ndvi_cycle['fecha_captura'].dt.dayofyear.values
            vals = comb_ndvi_cycle['ndvi'].values
            ndvi_auc = float(np.trapezoid(vals, doy))
        else:
            ndvi_auc = np.nan

        # 2. Máximo y desviación estándar del Área Foliar LAI en pico (agosto-septiembre)
        planet_p_peak = planet_p[(planet_p['fecha_captura'].dt.month >= 8) & (planet_p['fecha_captura'].dt.month <= 9)]
        if len(planet_p_peak) > 0:
            lai_max_pico = float(planet_p_peak['lai_promedio'].max())
            lai_std_pico = float(planet_p_peak['lai_std'].mean()) if 'lai_std' in planet_p_peak.columns else float(planet_p_peak['lai_promedio'].std())
        else:
            s2_p_peak = s2_p[(s2_p['fecha_captura'].dt.month >= 8) & (s2_p['fecha_captura'].dt.month <= 9)]
            lai_max_pico = float(s2_p_peak['lai_promedio'].max()) if len(s2_p_peak) > 0 else np.nan
            lai_std_pico = float(s2_p_peak['lai_std'].mean()) if len(s2_p_peak) > 0 else np.nan

        # 3. EVI en etapa de llenado de grano (septiembre)
        planet_p_sept = planet_p[planet_p['fecha_captura'].dt.month == 9]
        if len(planet_p_sept) > 0:
            evi_llenado = float(planet_p_sept['evi_promedio'].mean())
        else:
            s2_p_sept = s2_p[s2_p['fecha_captura'].dt.month == 9]
            evi_llenado = float(s2_p_sept['evi_promedio'].mean()) if len(s2_p_sept) > 0 else np.nan

        # 4. NDWI mínimo y MSI máximo en agosto (etapa de floración)
        s2_p_aug = s2_p[s2_p['fecha_captura'].dt.month == 8]
        if len(s2_p_aug) > 0:
            ndwi_min_aug = float(s2_p_aug['ndwi_promedio'].min())
            msi_max_aug = float(s2_p_aug['msi_promedio'].max())
        else:
            ndwi_min_aug = np.nan
            msi_max_aug = np.nan

        # 5. DSWI4 en llenado de grano (septiembre-octubre)
        s2_p_fill = s2_p[(s2_p['fecha_captura'].dt.month >= 9) & (s2_p['fecha_captura'].dt.month <= 10)]
        dswi4_llenado = float(s2_p_fill['dswi4_promedio'].mean()) if len(s2_p_fill) > 0 else np.nan

        # 6. Cobertura de rastrojo e índice de labranza en pre-siembra (marzo-mayo)
        s2_p_presow = s2_presowing[s2_presowing['ID_POLIGONO'] == pid]
        if len(s2_p_presow) > 0:
            crc_presow = float(s2_p_presow['crc_promedio'].mean())
            ndti_presow = float(s2_p_presow['ndti_promedio'].mean())
        else:
            crc_presow = np.nan
            ndti_presow = np.nan

        # 7. Canal espectro-térmico Landsat vi6t (julio-septiembre)
        ls_p_fill = ls_p[(ls_p['fecha_captura'].dt.month >= 7) & (ls_p['fecha_captura'].dt.month <= 9)]
        vi6t_fill = float(ls_p_fill['vi6t_promedio'].mean()) if len(ls_p_fill) > 0 else np.nan

        # 8. Índices de sequía y humedad foliar (julio-agosto)
        s2_p_mid = s2_p[(s2_p['fecha_captura'].dt.month >= 7) & (s2_p['fecha_captura'].dt.month <= 8)]
        nddi_mid = float(s2_p_mid['nddi_promedio'].mean()) if len(s2_p_mid) > 0 else np.nan
        enddi_mid = float(s2_p_mid['enddi_promedio'].mean()) if len(s2_p_mid) > 0 else np.nan
        mra_mid = float(s2_p_mid['mra_promedio'].mean()) if len(s2_p_mid) > 0 else np.nan

        # 9. Índices ajustados al suelo en pre-siembra (marzo-mayo)
        planet_p_presow = planet_presowing[planet_presowing['ID_POLIGONO'] == pid]
        savi_presow = float(s2_p_presow['savi_promedio'].mean()) if len(s2_p_presow) > 0 else np.nan
        msavi_presow = float(planet_p_presow['msavi_promedio'].mean()) if len(planet_p_presow) > 0 else np.nan

        # 10. Radiación fotosintética activa absorbida (FAPAR) en pico vegetativo (agosto-septiembre)
        s2_p_peak_all = s2_p[(s2_p['fecha_captura'].dt.month >= 8) & (s2_p['fecha_captura'].dt.month <= 9)]
        fapar_peak = float(s2_p_peak_all['fapar_promedio'].max()) if len(s2_p_peak_all) > 0 else np.nan

        # 11. Senescencia vegetativa NDSVI en llenado (septiembre-octubre)
        ndsvi_llenado = float(s2_p_fill['ndsvi_promedio'].mean()) if len(s2_p_fill) > 0 else np.nan

        records.append({
            'ID_POLIGONO': pid,
            'NDVI_AUC_total': ndvi_auc,
            'LAI_max_pico': lai_max_pico,
            'LAI_std_pico': lai_std_pico,
            'EVI_fase_llenado': evi_llenado,
            'NDWI_min_agosto': ndwi_min_aug,
            'MSI_max_agosto': msi_max_aug,
            'DSWI4_medio_llenado': dswi4_llenado,
            'CRC_presiembra': crc_presow,
            'NDTI_presiembra': ndti_presow,
            'VI6T_llenado_agosto': vi6t_fill,
            'NDDI_medio_ciclo': nddi_mid,
            'ENDDI_medio_ciclo': enddi_mid,
            'SAVI_presiembra': savi_presow,
            'MSAVI_presiembra': msavi_presow,
            'FAPAR_max_pico': fapar_peak,
            'MRA_medio_ciclo': mra_mid,
            'NDSVI_llenado': ndsvi_llenado
        })

    df_sat = pd.DataFrame(records)
    print(f"Características satelitales extraídas para {len(df_sat)} parcelas.")
    return df_sat
