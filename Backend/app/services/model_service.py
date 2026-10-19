"""Servicio de inferencia del modelo final CebaData v2.

Carga una sola vez:
- RandomForest final.
- Orden exacto de las 39 variables.
- Cuantil de incertidumbre conformal.
- Explicaciones agronómicas precomputadas de las 59 parcelas objetivo.

No entrena modelos y no utiliza el rendimiento observado como entrada.
"""

import hashlib
import json
import logging
from pathlib import Path
from threading import Lock

import joblib
import numpy as np
import pandas as pd
from fastapi import Request

from ..schemas.prediction import (
    FactorContribution,
    ModelStatus,
    Prediction,
)


logger = logging.getLogger(__name__)


FINAL_V2_SHA256 = (
    "e50dcc9940bff728a70b212dbf8f85a20c8c2ea2ecf61837e76f21ee2328cd4d"
)


class ModelUnavailable(Exception):
    pass


class ModelService:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.model = None
        self.columns: list[str] = []
        self.lock = Lock()

        self.integrity_verified = False
        self.artifact_sha256: str | None = None

        self.available = self.path.is_file()
        self.message = (
            "El artefacto final CebaData v2 no está disponible."
        )

        self.q90: float | None = None
        self.explanations: dict[str, dict] = {}

        if not self.available:
            return

        try:
            digest = hashlib.sha256()

            with self.path.open("rb") as artifact:
                for chunk in iter(
                    lambda: artifact.read(1024 * 1024),
                    b"",
                ):
                    digest.update(chunk)

            actual_sha256 = digest.hexdigest()

            self.artifact_sha256 = actual_sha256

            if actual_sha256 != FINAL_V2_SHA256:
                raise ValueError(
                    "El SHA-256 del artefacto final no coincide "
                    "con el champion certificado."
                )

            self.integrity_verified = True

            bundle = joblib.load(self.path)

            if not isinstance(bundle, dict):
                raise ValueError(
                    "El artefacto final debe ser un bundle tipo dict."
                )

            model = bundle.get("model")
            columns = bundle.get("feature_names")

            if not callable(
                getattr(model, "predict", None)
            ):
                raise ValueError(
                    "El bundle no contiene un modelo compatible con predict()."
                )

            if not isinstance(columns, list) or not columns:
                raise ValueError(
                    "El bundle no contiene feature_names válidas."
                )

            if (
                len(columns) != 39
                or len(columns) != len(set(columns))
                or any(
                    not isinstance(column, str)
                    for column in columns
                )
            ):
                raise ValueError(
                    "El contrato de entrada debe contener exactamente "
                    "39 variables únicas."
                )

            forbidden = {
                "ID_POLIGONO",
                "CONJUNTO",
                "RENDIMIENTO_T_HA",
                "Cultivo",
                "Estado",
                "Municipio",
            }

            if forbidden & set(columns):
                raise ValueError(
                    "El modelo contiene metadatos o target "
                    "como variables predictoras."
                )

            model_columns = list(
                getattr(
                    model,
                    "feature_names_in_",
                    [],
                )
            )

            if model_columns and model_columns != columns:
                raise ValueError(
                    "El orden de feature_names no coincide "
                    "con feature_names_in_ del modelo."
                )

            self.model = model
            self.columns = columns

            modelado_dir = self.path.parents[2]

            self._load_uncertainty(
                modelado_dir
            )

            self._load_explanations(
                modelado_dir
            )

            components = [
                "RandomForest final cargado",
                f"{len(self.columns)} variables",
            ]

            if self.q90 is not None:
                components.append(
                    "incertidumbre 90% disponible"
                )
            else:
                components.append(
                    "sin intervalo de incertidumbre"
                )

            if self.explanations:
                components.append(
                    f"{len(self.explanations)} explicaciones agronómicas"
                )
            else:
                components.append(
                    "sin explicaciones precomputadas"
                )

            self.message = ". ".join(components) + "."

        except Exception:
            logger.exception(
                "No se pudo cargar el artefacto final CebaData v2"
            )

            self.model = None
            self.columns = []
            self.q90 = None
            self.explanations = {}

            self.message = (
                "El artefacto final existe pero no pudo cargarse "
                "con el contrato CebaData v2."
            )

    def _load_uncertainty(
        self,
        modelado_dir: Path,
    ) -> None:

        report_path = (
            modelado_dir
            / "reports"
            / "evaluation_v2"
            / "conformal_uncertainty_report.json"
        )

        if not report_path.is_file():
            logger.warning(
                "No se encontró el reporte de incertidumbre: %s",
                report_path,
            )
            return

        try:
            payload = json.loads(
                report_path.read_text(
                    encoding="utf-8"
                )
            )

            q90 = float(
                payload[
                    "q90_absolute_error_t_ha"
                ]
            )

            if not np.isfinite(q90) or q90 <= 0:
                raise ValueError(
                    "q90 inválido"
                )

            self.q90 = q90

        except Exception:
            logger.exception(
                "No se pudo cargar q90 desde %s",
                report_path,
            )

            self.q90 = None

    def _load_explanations(
        self,
        modelado_dir: Path,
    ) -> None:

        explanation_path = (
            modelado_dir
            / "predictions"
            / "final_v2"
            / "predicciones_59_rf_v2_explicacion_productor.csv"
        )

        if not explanation_path.is_file():
            logger.warning(
                "No se encontró el archivo de explicaciones: %s",
                explanation_path,
            )
            return

        try:
            frame = pd.read_csv(
                explanation_path
            )

            if len(frame) != 59:
                raise ValueError(
                    "Se esperaban 59 explicaciones."
                )

            if (
                "ID_POLIGONO" not in frame.columns
                or not frame[
                    "ID_POLIGONO"
                ].is_unique
            ):
                raise ValueError(
                    "IDs inválidos o duplicados "
                    "en explicaciones."
                )

            self.explanations = {
                str(row["ID_POLIGONO"]): row
                for row in frame.to_dict(
                    orient="records"
                )
            }

        except Exception:
            logger.exception(
                "No se pudieron cargar las explicaciones desde %s",
                explanation_path,
            )

            self.explanations = {}

    @staticmethod
    def _optional_float(
        value,
    ) -> float | None:

        if value is None:
            return None

        try:
            value = float(value)
        except (
            TypeError,
            ValueError,
        ):
            return None

        if not np.isfinite(value):
            return None

        return value

    @staticmethod
    def _optional_text(
        value,
    ) -> str | None:

        if value is None:
            return None

        try:
            if pd.isna(value):
                return None
        except Exception:
            pass

        text = str(value).strip()

        return text or None

    def _factor_list(
        self,
        row: dict | None,
        prefix: str,
    ) -> list[FactorContribution]:

        if not row:
            return []

        factors = []

        for rank in range(
            1,
            4,
        ):
            feature = self._optional_text(
                row.get(
                    f"{prefix}_{rank}_FEATURE"
                )
            )

            category = self._optional_text(
                row.get(
                    f"{prefix}_{rank}_CATEGORY"
                )
            )

            contribution = (
                self._optional_float(
                    row.get(
                        f"{prefix}_{rank}_SHAP"
                    )
                )
            )

            if (
                feature is None
                or category is None
                or contribution is None
            ):
                continue

            factors.append(
                FactorContribution(
                    feature=feature,
                    categoria=category,
                    contribucion_t_ha=round(
                        contribution,
                        4,
                    ),
                )
            )

        return factors

    def status(
        self,
    ) -> ModelStatus:

        return ModelStatus(
            artefacto_disponible=self.available,
            listo_para_predecir=(
                self.model is not None
            ),
            mensaje=self.message,
        )

    def predict(
        self,
        parcela,
    ) -> Prediction:

        if self.model is None:
            raise ModelUnavailable(
                self.message
            )

        record = parcela.model_dump(
            exclude={
                "geometry",
            }
        )

        missing = [
            column
            for column in self.columns
            if column not in record
        ]

        if missing:
            raise ModelUnavailable(
                "Faltan variables requeridas por el modelo: "
                + ", ".join(missing)
            )

        try:
            frame = pd.DataFrame(
                [
                    {
                        column: record[
                            column
                        ]
                        for column in self.columns
                    }
                ],
                columns=self.columns,
            ).astype(float)

            values = frame.to_numpy(
                dtype=float
            )

            if not np.isfinite(
                values
            ).all():
                raise ValueError(
                    "La entrada contiene valores no finitos."
                )

            with self.lock:
                result = np.asarray(
                    self.model.predict(
                        frame
                    ),
                    dtype=float,
                )

            if (
                result.size != 1
                or not np.isfinite(
                    result
                ).all()
            ):
                raise ValueError(
                    "La salida del modelo debe contener "
                    "un único rendimiento finito."
                )

            prediction = float(
                result.reshape(-1)[0]
            )

            lower = None
            upper = None

            if self.q90 is not None:
                lower = (
                    prediction
                    - self.q90
                )

                upper = (
                    prediction
                    + self.q90
                )

            explanation = (
                self.explanations.get(
                    parcela.ID_POLIGONO
                )
            )

            return Prediction(
                ID_POLIGONO=(
                    parcela.ID_POLIGONO
                ),

                rendimiento_estimado_t_ha=round(
                    prediction,
                    4,
                ),

                lim_inf_90=(
                    round(
                        lower,
                        4,
                    )
                    if lower is not None
                    else None
                ),

                lim_sup_90=(
                    round(
                        upper,
                        4,
                    )
                    if upper is not None
                    else None
                ),

                factor_agronomico_principal=(
                    self._optional_text(
                        explanation.get(
                            "FACTOR_AGRONOMICO_PRINCIPAL"
                        )
                    )
                    if explanation
                    else None
                ),

                categoria_agronomica_principal=(
                    self._optional_text(
                        explanation.get(
                            "CATEGORIA_AGRONOMICA_PRINCIPAL"
                        )
                    )
                    if explanation
                    else None
                ),

                valor_factor_principal=(
                    self._optional_float(
                        explanation.get(
                            "VALOR_FACTOR_PRINCIPAL"
                        )
                    )
                    if explanation
                    else None
                ),

                contribucion_principal_t_ha=(
                    round(
                        self._optional_float(
                            explanation.get(
                                "CONTRIBUCION_PRINCIPAL_T_HA"
                            )
                        ),
                        4,
                    )
                    if (
                        explanation
                        and self._optional_float(
                            explanation.get(
                                "CONTRIBUCION_PRINCIPAL_T_HA"
                            )
                        )
                        is not None
                    )
                    else None
                ),

                contexto_territorial_shap_t_ha=(
                    round(
                        self._optional_float(
                            explanation.get(
                                "CONTEXTO_TERRITORIAL_SHAP"
                            )
                        ),
                        4,
                    )
                    if (
                        explanation
                        and self._optional_float(
                            explanation.get(
                                "CONTEXTO_TERRITORIAL_SHAP"
                            )
                        )
                        is not None
                    )
                    else None
                ),

                factores_positivos=(
                    self._factor_list(
                        explanation,
                        "POSITIVO",
                    )
                ),

                factores_negativos=(
                    self._factor_list(
                        explanation,
                        "NEGATIVO",
                    )
                ),
            )

        except ModelUnavailable:
            raise

        except Exception as exc:
            logger.exception(
                "Fallo de inferencia ML para %s",
                parcela.ID_POLIGONO,
            )

            raise ModelUnavailable(
                "El modelo final no pudo realizar "
                "la inferencia con los datos de la parcela."
            ) from exc


def get_model_service(
    request: Request,
) -> ModelService:

    return (
        request.app.state.model_service
    )


