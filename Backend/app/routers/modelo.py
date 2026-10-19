from typing import Annotated
from fastapi import APIRouter, Depends
from ..schemas.prediction import ModelStatus
from ..services.model_service import ModelService, get_model_service

router = APIRouter(prefix="/api/v1/modelo", tags=["Modelo"])

@router.get("/estado", response_model=ModelStatus, summary="Consultar disponibilidad del artefacto ML")
def model_status(service: Annotated[ModelService, Depends(get_model_service)]):
    """Estado del artefacto cargado al arrancar el proceso. Reiniciar tras instalarlo."""
    return service.status()
