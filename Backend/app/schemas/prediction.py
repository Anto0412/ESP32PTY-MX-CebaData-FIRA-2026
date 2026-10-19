from typing import Literal

from pydantic import BaseModel, Field, FiniteFloat


class ModelStatus(BaseModel):
    artefacto_disponible: bool
    listo_para_predecir: bool
    mensaje: str


class FactorContribution(BaseModel):
    feature: str
    categoria: str
    contribucion_t_ha: FiniteFloat


class Prediction(BaseModel):
    ID_POLIGONO: str

    rendimiento_estimado_t_ha: FiniteFloat
    unidad: Literal["t/ha"] = "t/ha"

    lim_inf_90: FiniteFloat | None = None
    lim_sup_90: FiniteFloat | None = None

    factor_agronomico_principal: str | None = None
    categoria_agronomica_principal: str | None = None
    valor_factor_principal: FiniteFloat | None = None
    contribucion_principal_t_ha: FiniteFloat | None = None

    contexto_territorial_shap_t_ha: FiniteFloat | None = None

    factores_positivos: list[FactorContribution] = Field(
        default_factory=list
    )

    factores_negativos: list[FactorContribution] = Field(
        default_factory=list
    )

    interpretacion: str = (
        "Las contribuciones describen el comportamiento del modelo "
        "y no deben interpretarse como relaciones causales."
    )
