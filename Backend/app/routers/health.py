from typing import Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel


router = APIRouter(
    tags=["Salud"]
)


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    servicio: str = "CebaData API"

    datos_disponibles: bool
    modelo_disponible: bool
    modelo_listo: bool
    integridad_modelo: bool
    listo_para_operar: bool


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Comprobar estado operativo de CebaData",
)
def health(
    request: Request,
) -> HealthResponse:

    repository = getattr(
        request.app.state,
        "repository",
        None,
    )

    model_service = getattr(
        request.app.state,
        "model_service",
        None,
    )

    datos_disponibles = (
        repository is not None
    )

    modelo_disponible = bool(
        model_service
        and model_service.available
    )

    modelo_listo = bool(
        model_service
        and model_service.model is not None
    )

    integridad_modelo = bool(
        model_service
        and model_service.integrity_verified
    )

    listo_para_operar = bool(
        datos_disponibles
        and modelo_listo
        and integridad_modelo
    )

    return HealthResponse(
        datos_disponibles=datos_disponibles,
        modelo_disponible=modelo_disponible,
        modelo_listo=modelo_listo,
        integridad_modelo=integridad_modelo,
        listo_para_operar=listo_para_operar,
    )
