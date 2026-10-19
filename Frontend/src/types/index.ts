export type Conjunto = "ENTRENAMIENTO" | "PREDICCION";

export interface Parcela {
  ID_POLIGONO: string;
  CONJUNTO: Conjunto;
  RENDIMIENTO_T_HA: number | null;
  AREA_HA: number;
  Estado: string;
  Municipio: string;
  lat_centroid: number;
  lon_centroid: number;
  Cultivo: string;
  Elevacion_msnm: number;
  Elevacion_std: number;
  Elevacion_min: number;
  Elevacion_max: number;
  Pendiente_grados: number;
  Pendiente_std: number;
  Pendiente_min: number;
  Pendiente_max: number;
  CHIRPS_lluvia_presiembra: number;
  CHIRPS_lluvia_vegetativo: number;
  CHIRPS_lluvia_floracion: number;
  CHIRPS_lluvia_llenado: number;
  CHIRPS_lluvia_total_ciclo: number;
  GDD_acumulados_ciclo: number;
  GDD_floracion_llenado: number;
  Tmax_media_ciclo: number;
  Tmin_media_ciclo: number;
  Tmax_max_agosto: number;
  Amplitud_Termica_Media: number;
  NDVI_AUC_total: number;
  LAI_max_pico: number;
  LAI_std_pico: number;
  EVI_fase_llenado: number;
  NDWI_min_agosto: number;
  MSI_max_agosto: number;
  DSWI4_medio_llenado: number;
  CRC_presiembra: number;
  NDTI_presiembra: number;
  VI6T_llenado_agosto: number;
  NDDI_medio_ciclo: number;
  ENDDI_medio_ciclo: number;
  SAVI_presiembra: number;
  MSAVI_presiembra: number;
  FAPAR_max_pico: number;
  MRA_medio_ciclo: number;
  NDSVI_llenado: number;
}

export interface PolygonGeometry {
  type: "Polygon";
  coordinates: [number, number, number][][];
}

export interface ParcelaDetalle extends Parcela {
  geometry: PolygonGeometry;
}

export interface FactorContribution {
  feature: string;
  categoria: string;
  contribucion_t_ha: number;
}

export interface PredictionResult {
  ID_POLIGONO: string;
  rendimiento_estimado_t_ha: number;
  unidad: "t/ha";

  lim_inf_90: number | null;
  lim_sup_90: number | null;

  factor_agronomico_principal: string | null;
  categoria_agronomica_principal: string | null;
  valor_factor_principal: number | null;
  contribucion_principal_t_ha: number | null;

  contexto_territorial_shap_t_ha: number | null;

  factores_positivos: FactorContribution[];
  factores_negativos: FactorContribution[];

  interpretacion: string;
}

export interface ModelStatus {
  artefacto_disponible: boolean;
  listo_para_predecir: boolean;
  mensaje: string;
}

export interface HealthStatus {
  status: string;
  servicio: string;
  datos_disponibles: boolean;
  modelo_disponible: boolean;
  modelo_listo: boolean;
  integridad_modelo: boolean;
  listo_para_operar: boolean;
}


