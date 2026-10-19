"""
Cuantificación de Incertidumbre y Calibración Conformal para AgroCebada.
Implementa predicción conformal al 90% de certeza (alpha = 0.10) utilizando MAPIE
con compatibilidad para validación espacial y calibración out-of-fold.
"""
from typing import Tuple, Dict, Any, Optional
import numpy as np
import pandas as pd
import joblib

try:
    from mapie.regression import SplitConformalRegressor, CrossConformalRegressor
    MAPIE_AVAILABLE = True
except ImportError:
    MAPIE_AVAILABLE = False

from src.config import CONFORMAL_ALPHA, CONFIDENCE_LEVEL, MODELS_SAVED_DIR


class ConformalYieldCalibrator:
    """
    Calibrador de predicción conformal para estimaciones de rendimiento (t/ha).
    Garantiza una cobertura estadística teórica no paramétrica del 90% (1 - alpha),
    calculando límites inferior y superior biológicamente consistentes.
    """

    def __init__(
        self,
        estimator: Any,
        alpha: float = CONFORMAL_ALPHA,
        method: str = "spatial_oof"
    ):
        """
        Args:
            estimator: Modelo base o ensamble apilado entrenado.
            alpha: Nivel de significancia (default 0.10 para 90% de confianza).
            method: Estrategia de calibración ('spatial_oof', 'mapie_split', 'mapie_cross').
        """
        self.estimator = estimator
        self.alpha = float(alpha)
        self.confidence_level = 1.0 - self.alpha
        self.method = method

        self.conformal_quantile_: Optional[float] = None
        self.mapie_regressor_: Optional[Any] = None
        self.calibration_scores_: Optional[np.ndarray] = None
        self.is_calibrated: bool = False

    def calibrate(
        self,
        X_calib: pd.DataFrame,
        y_calib: pd.Series,
        oof_preds: Optional[np.ndarray] = None
    ) -> "ConformalYieldCalibrator":
        """
        Calibra los no-conformity scores a partir de datos fuera de pliegue (OOF)
        o mediante el algoritmo SplitConformalRegressor de MAPIE.
        """
        y_arr = np.asarray(y_calib, dtype=float)
        n_samples = len(y_arr)

        if self.method == "spatial_oof" and oof_preds is not None:
            # Calibración conformal basada en residuos espaciales fuera de muestra
            scores = np.abs(y_arr - np.asarray(oof_preds, dtype=float))
            self.calibration_scores_ = scores
            
            # Corrección de muestra finita para nivel (1 - alpha)
            p = min(1.0, np.ceil((n_samples + 1) * self.confidence_level) / n_samples)
            self.conformal_quantile_ = float(np.quantile(scores, p))
            self.is_calibrated = True

        else:
            # Calibración mediante el motor oficial de MAPIE
            if MAPIE_AVAILABLE:
                self.mapie_regressor_ = SplitConformalRegressor(
                    estimator=self.estimator,
                    confidence_level=self.confidence_level,
                    prefit=True
                )
                self.mapie_regressor_.conformalize(X_calib, y_arr)
                
                # Calcular cuantil empírico a partir de predicciones
                preds, intervals = self.mapie_regressor_.predict_interval(X_calib)
                half_widths = (intervals[:, 1, 0] - intervals[:, 0, 0]) / 2.0
                self.conformal_quantile_ = float(np.median(half_widths))
                self.is_calibrated = True
            else:
                # Fallback analítico de residuos absolutos
                preds = self.estimator.predict(X_calib)
                scores = np.abs(y_arr - preds)
                self.calibration_scores_ = scores
                p = min(1.0, np.ceil((n_samples + 1) * self.confidence_level) / n_samples)
                self.conformal_quantile_ = float(np.quantile(scores, p))
                self.is_calibrated = True

        return self

    def predict_with_intervals(
        self,
        X: pd.DataFrame,
        min_yield_bound: float = 0.0
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Genera predicciones puntuales e intervalos de predicción al 90%.
        
        Returns:
            Tuple con:
            - y_pred: Predicción puntual (t/ha).
            - lim_inf: Límite inferior al 90% (t/ha), truncado en min_yield_bound.
            - lim_sup: Límite superior al 90% (t/ha).
            - interval_width: Amplitud del intervalo (t/ha).
        """
        if not self.is_calibrated:
            raise RuntimeError("El calibrador conformal no ha sido ajustado.")

        if self.mapie_regressor_ is not None and self.method.startswith("mapie"):
            _, intervals = self.mapie_regressor_.predict_interval(X)
            y_pred = self.estimator.predict(X)
            lim_inf = np.clip(intervals[:, 0, 0], min_yield_bound, None)
            lim_sup = intervals[:, 1, 0]
        else:
            y_pred = self.estimator.predict(X)
            q = self.conformal_quantile_
            lim_inf = np.clip(y_pred - q, min_yield_bound, None)
            lim_sup = y_pred + q

        interval_width = lim_sup - lim_inf
        return (
            np.asarray(y_pred, dtype=float),
            np.asarray(lim_inf, dtype=float),
            np.asarray(lim_sup, dtype=float),
            np.asarray(interval_width, dtype=float)
        )

    def evaluate_coverage(self, X: pd.DataFrame, y_true: pd.Series) -> Dict[str, float]:
        """
        Evalúa empíricamente la tasa de cobertura y la dispersión de los intervalos.
        """
        y_arr = np.asarray(y_true, dtype=float)
        y_pred, lim_inf, lim_sup, width = self.predict_with_intervals(X)

        inside = (y_arr >= lim_inf) & (y_arr <= lim_sup)
        coverage_rate = float(np.mean(inside) * 100.0)
        mean_width = float(np.mean(width))
        median_width = float(np.median(width))

        return {
            "confidence_level_nominal": round(self.confidence_level * 100.0, 1),
            "empirical_coverage_percentage": round(coverage_rate, 2),
            "mean_interval_width_t_ha": round(mean_width, 4),
            "median_interval_width_t_ha": round(median_width, 4),
            "conformal_quantile_t_ha": round(self.conformal_quantile_, 4) if self.conformal_quantile_ else 0.0
        }

    def save(self, filepath: Optional[str] = None) -> str:
        """
        Serializa el calibrador conformal entrenado.
        """
        if filepath is None:
            filepath = MODELS_SAVED_DIR / "conformal_calibrator.joblib"
        joblib.dump(self, filepath)
        return str(filepath)

    @classmethod
    def load(cls, filepath: Optional[str] = None) -> "ConformalYieldCalibrator":
        """
        Carga un calibrador conformal serializado.
        """
        if filepath is None:
            filepath = MODELS_SAVED_DIR / "conformal_calibrator.joblib"
        return joblib.load(filepath)


# Alias para interoperabilidad y compatibilidad de arquitectura
MapieRegressor = ConformalYieldCalibrator
