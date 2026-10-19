"""
Ensamble Apilado en Dos Niveles (Stacking Regressor) para AgroCebada.
Nivel 0: LightGBM, CatBoost y XGBoost.
Nivel 1: BayesianRidge como meta-regresor probabilístico.
Optimización de hiperparámetros con Optuna bajo validación cruzada espacial.
"""
from typing import Dict, Any, Tuple, Optional, List
import copy
import logging
import numpy as np
import pandas as pd
import joblib
import optuna

from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from xgboost import XGBRegressor
from sklearn.linear_model import BayesianRidge
from sklearn.base import BaseEstimator, RegressorMixin

from src.config import SEED, RANDOM_STATE, MODELS_SAVED_DIR
from src.validation.spatial_cv import SpatialGroupKFold, compute_metrics

logger = logging.getLogger(__name__)


class StackingEnsemble(BaseEstimator, RegressorMixin):
    """
    Ensamble apilado jerárquico de 2 niveles:
    - Nivel 0 (Modelos Base Especializados):
      * LightGBMRegressor: Relaciones no lineales y particiones asimétricas.
      * CatBoostRegressor: Robustez ante variables geográficas y regularización.
      * XGBoostRegressor: Optimización de gradiente de segundo orden con penalizaciones L1/L2.
    - Nivel 1 (Meta-Modelo Probabilístico):
      * BayesianRidge: Ajusta pesos óptimos sobre predicciones fuera de pliegue (OOF)
        manteniendo regularización bayesiana frente a multicolinealidad.
    """

    def __init__(
        self,
        lgb_params: Optional[Dict[str, Any]] = None,
        cat_params: Optional[Dict[str, Any]] = None,
        xgb_params: Optional[Dict[str, Any]] = None,
        meta_params: Optional[Dict[str, Any]] = None,
        cv: Optional[SpatialGroupKFold] = None
    ):
        self.lgb_params = lgb_params or self._default_lgb_params()
        self.cat_params = cat_params or self._default_cat_params()
        self.xgb_params = xgb_params or self._default_xgb_params()
        self.meta_params = meta_params or self._default_meta_params()
        self.cv = cv or SpatialGroupKFold()

        self.base_models: Dict[str, Any] = {}
        self.meta_model: Optional[BayesianRidge] = None
        self.feature_names_: List[str] = []
        self.oof_predictions_: Optional[pd.DataFrame] = None
        self.meta_coefficients_: Optional[np.ndarray] = None
        self.meta_intercept_: Optional[float] = None
        self.is_fitted: bool = False

    @staticmethod
    def _default_lgb_params() -> Dict[str, Any]:
        return {
            "n_estimators": 250,
            "learning_rate": 0.05,
            "num_leaves": 24,
            "max_depth": 5,
            "min_child_samples": 8,
            "subsample": 0.85,
            "colsample_bytree": 0.80,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "random_state": RANDOM_STATE,
            "verbose": -1,
            "n_jobs": -1
        }

    @staticmethod
    def _default_cat_params() -> Dict[str, Any]:
        return {
            "iterations": 400,
            "learning_rate": 0.05,
            "depth": 5,
            "l2_leaf_reg": 3.0,
            "random_seed": RANDOM_STATE,
            "verbose": 0,
            "thread_count": -1
        }

    @staticmethod
    def _default_xgb_params() -> Dict[str, Any]:
        return {
            "n_estimators": 250,
            "learning_rate": 0.05,
            "max_depth": 4,
            "subsample": 0.85,
            "colsample_bytree": 0.80,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "random_state": RANDOM_STATE,
            "verbosity": 0,
            "n_jobs": -1
        }

    @staticmethod
    def _default_meta_params() -> Dict[str, Any]:
        return {
            "max_iter": 500,
            "tol": 1e-4,
            "alpha_1": 1e-6,
            "alpha_2": 1e-6,
            "lambda_1": 1e-6,
            "lambda_2": 1e-6
        }

    def fit(self, X: pd.DataFrame, y: pd.Series, groups: pd.Series = None) -> "StackingEnsemble":
        """
        Entrena el ensamble completo utilizando predicciones OOF (Out-Of-Fold)
        espaciales para el Nivel 1, y reentrena los modelos del Nivel 0 sobre todo el dataset.
        """
        self.feature_names_ = list(X.columns)
        y_arr = np.asarray(y, dtype=float)
        n_samples = len(X)

        # 1. Generación de predicciones Out-Of-Fold (OOF) para el Nivel 1
        oof_lgb = np.zeros(n_samples, dtype=float)
        oof_cat = np.zeros(n_samples, dtype=float)
        oof_xgb = np.zeros(n_samples, dtype=float)

        for train_idx, val_idx in self.cv.split(X, y, groups):
            X_tr, y_tr = X.iloc[train_idx], y_arr[train_idx]
            X_va = X.iloc[val_idx]

            fold_lgb = LGBMRegressor(**self.lgb_params)
            fold_lgb.fit(X_tr, y_tr)
            oof_lgb[val_idx] = fold_lgb.predict(X_va)

            fold_cat = CatBoostRegressor(**self.cat_params)
            fold_cat.fit(X_tr, y_tr)
            oof_cat[val_idx] = fold_cat.predict(X_va)

            fold_xgb = XGBRegressor(**self.xgb_params)
            fold_xgb.fit(X_tr, y_tr)
            oof_xgb[val_idx] = fold_xgb.predict(X_va)

        self.oof_predictions_ = pd.DataFrame({
            "pred_lgb": oof_lgb,
            "pred_cat": oof_cat,
            "pred_xgb": oof_xgb,
            "y_true": y_arr
        })

        # 2. Ajuste de los modelos base de Nivel 0 sobre todo el conjunto de entrenamiento
        self.base_models["lightgbm"] = LGBMRegressor(**self.lgb_params).fit(X, y_arr)
        self.base_models["catboost"] = CatBoostRegressor(**self.cat_params).fit(X, y_arr)
        self.base_models["xgboost"] = XGBRegressor(**self.xgb_params).fit(X, y_arr)

        # 3. Predicciones de Nivel 0 y ajuste del Meta-Modelo (Nivel 1: BayesianRidge)
        base_train_preds = self.predict_base_models(X)
        meta_X_train = np.column_stack([
            base_train_preds["lightgbm"],
            base_train_preds["catboost"],
            base_train_preds["xgboost"]
        ])

        self.meta_model = BayesianRidge(**self.meta_params)
        self.meta_model.fit(meta_X_train, y_arr)

        self.meta_coefficients_ = self.meta_model.coef_
        self.meta_intercept_ = float(self.meta_model.intercept_)

        self.is_fitted = True
        return self

    def predict_base_models(self, X: pd.DataFrame) -> Dict[str, np.ndarray]:
        """
        Retorna las predicciones independientes de cada modelo de Nivel 0.
        """
        if not self.base_models or "lightgbm" not in self.base_models:
            raise RuntimeError("Los modelos base de Nivel 0 no han sido entrenados.")
        
        return {
            "lightgbm": self.base_models["lightgbm"].predict(X),
            "catboost": self.base_models["catboost"].predict(X),
            "xgboost": self.base_models["xgboost"].predict(X)
        }

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Genera la predicción final apilada del rendimiento (t/ha).
        """
        if not self.is_fitted:
            raise RuntimeError("El estimador StackingEnsemble no ha sido entrenado.")

        base_preds = self.predict_base_models(X)
        meta_X = np.column_stack([
            base_preds["lightgbm"],
            base_preds["catboost"],
            base_preds["xgboost"]
        ])
        
        preds = self.meta_model.predict(meta_X)
        return np.asarray(preds, dtype=float)

    def save(self, filepath: Optional[str] = None) -> str:
        """
        Serializa el ensamble entrenado mediante joblib.
        """
        if filepath is None:
            filepath = MODELS_SAVED_DIR / "stacking_ensemble.joblib"
        joblib.dump(self, filepath)
        return str(filepath)

    @classmethod
    def load(cls, filepath: Optional[str] = None) -> "StackingEnsemble":
        """
        Carga un ensamble previamente serializado.
        """
        if filepath is None:
            filepath = MODELS_SAVED_DIR / "stacking_ensemble.joblib"
        return joblib.load(filepath)


def tune_stacking_ensemble(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    n_trials: int = 20,
    timeout: int = 180
) -> Tuple[Dict[str, Any], float]:
    """
    Optimización bayesiana de hiperparámetros para los modelos de Nivel 0
    mediante Optuna, minimizando el RMSE en Validación Cruzada Espacial.
    """
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial: optuna.Trial) -> float:
        lgb_p = {
            "n_estimators": trial.suggest_int("lgb_n_estimators", 150, 350, step=50),
            "learning_rate": trial.suggest_float("lgb_lr", 0.02, 0.10, log=True),
            "num_leaves": trial.suggest_int("lgb_num_leaves", 15, 40),
            "max_depth": trial.suggest_int("lgb_max_depth", 3, 7),
            "min_child_samples": trial.suggest_int("lgb_min_child", 5, 20),
            "subsample": trial.suggest_float("lgb_subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("lgb_colsample", 0.7, 1.0),
            "reg_alpha": trial.suggest_float("lgb_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("lgb_lambda", 1e-3, 10.0, log=True),
            "random_state": RANDOM_STATE,
            "verbose": -1,
            "n_jobs": -1
        }

        cat_p = {
            "iterations": trial.suggest_int("cat_iterations", 200, 500, step=50),
            "learning_rate": trial.suggest_float("cat_lr", 0.02, 0.10, log=True),
            "depth": trial.suggest_int("cat_depth", 4, 7),
            "l2_leaf_reg": trial.suggest_float("cat_l2", 1.0, 10.0),
            "random_seed": RANDOM_STATE,
            "verbose": 0,
            "thread_count": -1
        }

        xgb_p = {
            "n_estimators": trial.suggest_int("xgb_n_estimators", 150, 350, step=50),
            "learning_rate": trial.suggest_float("xgb_lr", 0.02, 0.10, log=True),
            "max_depth": trial.suggest_int("xgb_max_depth", 3, 6),
            "subsample": trial.suggest_float("xgb_subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("xgb_colsample", 0.7, 1.0),
            "reg_alpha": trial.suggest_float("xgb_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("xgb_lambda", 1e-3, 10.0, log=True),
            "random_state": RANDOM_STATE,
            "verbosity": 0,
            "n_jobs": -1
        }

        model = StackingEnsemble(
            lgb_params=lgb_p,
            cat_params=cat_p,
            xgb_params=xgb_p
        )
        
        # Evaluar OOF RMSE
        model.fit(X, y, groups=groups)
        oof = model.oof_predictions_
        meta_oof_pred = model.meta_model.predict(
            np.column_stack([oof["pred_lgb"], oof["pred_cat"], oof["pred_xgb"]])
        )
        rmse = float(np.sqrt(np.mean((oof["y_true"] - meta_oof_pred) ** 2)))
        return rmse

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE)
    )
    study.optimize(objective, n_trials=n_trials, timeout=timeout)

    best_trial = study.best_trial
    best_params = best_trial.params

    # Reestructurar parámetros óptimos
    optimized_lgb = {
        "n_estimators": best_params["lgb_n_estimators"],
        "learning_rate": best_params["lgb_lr"],
        "num_leaves": best_params["lgb_num_leaves"],
        "max_depth": best_params["lgb_max_depth"],
        "min_child_samples": best_params["lgb_min_child"],
        "subsample": best_params["lgb_subsample"],
        "colsample_bytree": best_params["lgb_colsample"],
        "reg_alpha": best_params["lgb_alpha"],
        "reg_lambda": best_params["lgb_lambda"],
        "random_state": RANDOM_STATE,
        "verbose": -1,
        "n_jobs": -1
    }

    optimized_cat = {
        "iterations": best_params["cat_iterations"],
        "learning_rate": best_params["cat_lr"],
        "depth": best_params["cat_depth"],
        "l2_leaf_reg": best_params["cat_l2"],
        "random_seed": RANDOM_STATE,
        "verbose": 0,
        "thread_count": -1
    }

    optimized_xgb = {
        "n_estimators": best_params["xgb_n_estimators"],
        "learning_rate": best_params["xgb_lr"],
        "max_depth": best_params["xgb_max_depth"],
        "subsample": best_params["xgb_subsample"],
        "colsample_bytree": best_params["xgb_colsample"],
        "reg_alpha": best_params["xgb_alpha"],
        "reg_lambda": best_params["xgb_lambda"],
        "random_state": RANDOM_STATE,
        "verbosity": 0,
        "n_jobs": -1
    }

    best_configs = {
        "lgb_params": optimized_lgb,
        "cat_params": optimized_cat,
        "xgb_params": optimized_xgb,
        "best_cv_rmse": round(best_trial.value, 4)
    }

    return best_configs, best_trial.value
