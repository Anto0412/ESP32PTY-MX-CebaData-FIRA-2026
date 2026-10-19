from typing import Annotated
from fastapi import APIRouter, Depends, Path, Query
from ..schemas.parcela import Conjunto, ErrorResponse, Parcela, ParcelaDetalle
from ..schemas.prediction import Prediction
from ..services.parcela_service import ParcelaService, get_parcela_service
from ..services.model_service import ModelService, get_model_service

router = APIRouter(prefix="/api/v1/parcelas", tags=["Parcelas"],
                   responses={503: {"model": ErrorResponse, "description": "Datos o modelo no disponibles"}})
Identifier = Annotated[str, Path(pattern=r"^AGC_[0-9]{3}$", description="ID_POLIGONO, por ejemplo AGC_001")]
Parcelas = Annotated[ParcelaService, Depends(get_parcela_service)]

@router.get("", response_model=list[Parcela], summary="Listar parcelas reales y filtrar sus atributos")
def list_parcelas(service: Parcelas,
                  Estado: Annotated[str | None, Query(min_length=1, max_length=100)] = None,
                  Municipio: Annotated[str | None, Query(min_length=1, max_length=150)] = None,
                  CONJUNTO: Conjunto | None = None):
    """Filtros exactos, combinados mediante AND. Sin coincidencias devuelve []."""
    return service.list(Estado, Municipio, CONJUNTO)

@router.get("/geojson", summary="Colección GeoJSON con geometrías poligonales de todas las parcelas")
def get_geojson(service: Parcelas):
    """Devuelve el FeatureCollection GeoJSON completo con las 197 geometrías para visualización cartográfica."""
    return service.geojson()

@router.get("/{id}", response_model=ParcelaDetalle, summary="Consultar atributos y geometría de una parcela",
            responses={404: {"model": ErrorResponse, "description": "Parcela inexistente"}})
def get_parcela(id: Identifier, service: Parcelas):
    return service.get(id)

@router.get("/{id}/prediccion", response_model=Prediction, summary="Predecir con el artefacto ML de Froy",
            responses={404: {"model": ErrorResponse, "description": "Parcela inexistente"}})
def predict(id: Identifier, service: Parcelas,
            model: Annotated[ModelService, Depends(get_model_service)]):
    """503 si el modelo no está disponible. Nunca sustituye predicciones con el target observado."""
    return model.predict(service.get(id))
