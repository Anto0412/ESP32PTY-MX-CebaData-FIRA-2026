from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

Conjunto = Literal["ENTRENAMIENTO", "PREDICCION"]


class Parcela(BaseModel):
    """38 atributos del Parquet oficial; rendimiento observado, nunca estimado."""
    model_config = ConfigDict(extra="forbid", frozen=True)
    ID_POLIGONO: Annotated[str, Field(pattern=r"^AGC_[0-9]{3}$")]
    CONJUNTO: Conjunto
    RENDIMIENTO_T_HA: FiniteFloat | None
    AREA_HA: FiniteFloat
    Estado: str
    Municipio: str
    lat_centroid: FiniteFloat
    lon_centroid: FiniteFloat
    Cultivo: str
    Elevacion_msnm: FiniteFloat
    Elevacion_std: FiniteFloat
    Elevacion_min: FiniteFloat
    Elevacion_max: FiniteFloat
    Pendiente_grados: FiniteFloat
    Pendiente_std: FiniteFloat
    Pendiente_min: FiniteFloat
    Pendiente_max: FiniteFloat
    CHIRPS_lluvia_presiembra: FiniteFloat
    CHIRPS_lluvia_vegetativo: FiniteFloat
    CHIRPS_lluvia_floracion: FiniteFloat
    CHIRPS_lluvia_llenado: FiniteFloat
    CHIRPS_lluvia_total_ciclo: FiniteFloat
    GDD_acumulados_ciclo: FiniteFloat
    GDD_floracion_llenado: FiniteFloat
    Tmax_media_ciclo: FiniteFloat
    Tmin_media_ciclo: FiniteFloat
    Tmax_max_agosto: FiniteFloat
    Amplitud_Termica_Media: FiniteFloat
    NDVI_AUC_total: FiniteFloat
    LAI_max_pico: FiniteFloat
    LAI_std_pico: FiniteFloat
    EVI_fase_llenado: FiniteFloat
    NDWI_min_agosto: FiniteFloat
    MSI_max_agosto: FiniteFloat
    DSWI4_medio_llenado: FiniteFloat
    CRC_presiembra: FiniteFloat
    NDTI_presiembra: FiniteFloat
    VI6T_llenado_agosto: FiniteFloat
    NDDI_medio_ciclo: FiniteFloat
    ENDDI_medio_ciclo: FiniteFloat
    SAVI_presiembra: FiniteFloat
    MSAVI_presiembra: FiniteFloat
    FAPAR_max_pico: FiniteFloat
    MRA_medio_ciclo: FiniteFloat
    NDSVI_llenado: FiniteFloat


class Polygon(BaseModel):
    type: Literal["Polygon"]
    coordinates: list[list[tuple[FiniteFloat, FiniteFloat, FiniteFloat]]]


class ParcelaDetalle(Parcela):
    geometry: Polygon


class ErrorResponse(BaseModel):
    detail: str
