"""
Validación Cruzada Espacial por Bloques (Spatial-Group K-Fold) para AgroCebada.
Agrupa por 'Municipio' para evitar la autocorrelación y fuga de datos geográficos.
"""
from typing import Generator, List, Tuple, Dict, Any
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from src.config import N_SPLITS, MUNICIPIO_COL, TARGET_COL


class SpatialGroupKFold:
    """
    Generador de particiones de Validación Cruzada Espacial.
    Garantiza que todas las parcelas pertenecientes a un mismo Municipio
    se encuentren estrictamente dentro del conjunto de entrenamiento
    o del de validación en cada fold, neutralizando la fuga espacial por contigüidad.
    """

    def __init__(self, n_splits: int = N_SPLITS):
        self.n_splits = n_splits
        self.gkf = GroupKFold(n_splits=self.n_splits)

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits

    def split(
        self,
        X: pd.DataFrame,
        y: pd.Series = None,
        groups: pd.Series = None
    ) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
        """
        Genera índices de entrenamiento y validación por bloques espaciales.
        Si no se proporcionan grupos, aplica K-Fold regular como alternativa.
        """
        if groups is None:
            if isinstance(X, pd.DataFrame) and MUNICIPIO_COL in X.columns:
                groups = X[MUNICIPIO_COL].values
                return self.gkf.split(X, y, groups)
            else:
                from sklearn.model_selection import KFold
                kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=42)
                return kf.split(X, y)
        
        return self.gkf.split(X, y, groups)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Calcula el conjunto estándar de métricas de desempeño agrometeorológico:
    RMSE, MAE, R², MAPE y Error Máximo.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    # Prevenir divisiones por cero en MAPE
    safe_y_true = np.where(y_true == 0, 1e-6, y_true)
    
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / safe_y_true)) * 100.0)
    max_err = float(np.max(np.abs(y_true - y_pred)))

    return {
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "r2": round(r2, 4),
        "mape": round(mape, 2),
        "max_error": round(max_err, 4)
    }


def evaluate_spatial_cv(
    model,
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    cv: SpatialGroupKFold = None
) -> Tuple[Dict[str, Any], np.ndarray]:
    """
    Ejecuta la evaluación cruzada espacial completa de un estimador,
    registrando las métricas por cada pliegue y produciendo el vector
    de predicciones fuera de pliegue (out-of-fold).
    """
    if cv is None:
        cv = SpatialGroupKFold(n_splits=N_SPLITS)

    oof_preds = np.zeros(len(y), dtype=float)
    fold_metrics = []
    fold_details = []

    for fold, (train_idx, val_idx) in enumerate(cv.split(X, y, groups)):
        X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
        X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]

        val_municipalities = groups.iloc[val_idx].unique().tolist()
        
        # Clonar y ajustar modelo en entrenamiento del fold
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)
        oof_preds[val_idx] = y_pred

        metrics = compute_metrics(y_val.values, y_pred)
        metrics["fold"] = fold + 1
        metrics["n_val"] = len(val_idx)
        metrics["val_municipalities"] = val_municipalities
        fold_metrics.append(metrics)

        fold_details.append({
            "fold": fold + 1,
            "train_samples": len(train_idx),
            "val_samples": len(val_idx),
            "val_municipalities": val_municipalities,
            "rmse": metrics["rmse"],
            "mae": metrics["mae"],
            "r2": metrics["r2"],
            "mape": metrics["mape"]
        })

    # Métricas consolidadas sobre el vector global OOF
    overall_oof_metrics = compute_metrics(y.values, oof_preds)
    
    cv_summary = {
        "overall_oof_metrics": overall_oof_metrics,
        "fold_details": fold_details,
        "mean_fold_rmse": round(float(np.mean([m["rmse"] for m in fold_metrics])), 4),
        "mean_fold_mae": round(float(np.mean([m["mae"] for m in fold_metrics])), 4),
        "mean_fold_r2": round(float(np.mean([m["r2"] for m in fold_metrics])), 4),
        "mean_fold_mape": round(float(np.mean([m["mape"] for m in fold_metrics])), 2)
    }

    return cv_summary, oof_preds
