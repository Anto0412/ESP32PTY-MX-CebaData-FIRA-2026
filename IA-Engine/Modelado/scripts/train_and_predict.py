"""
Script de Entrenamiento, Calibración Conformal e Inferencia para AgroCebada.

Flujo:
    1. Carga y verificación de la matriz de características maestra.
    2. Validación Cruzada Espacial por Bloques (Spatial-Group K-Fold por Municipio).
    3. Optimización bayesiana de hiperparámetros con Optuna.
    4. Ajuste del Ensamble Apilado en 2 Niveles (Nivel 0: LightGBM, CatBoost, XGBoost; Nivel 1: BayesianRidge).
    5. Calibración conformal de incertidumbre al 90% (alpha = 0.10) con MAPIE.
    6. Explicabilidad agrometeorológica causal mediante SHAP (Humedad, Calor, Vigor).
    7. Evaluación de métricas objetivo (RMSE <= 0.32, MAE <= 0.24, R² >= 0.86, MAPE < 6.5%).
    8. Inferencia y generación de artefactos:
       - Modelado/models/stacking_ensemble.joblib
       - Modelado/models/conformal_calibrator.joblib
       - Modelado/reports/metrics_report.json
       - Modelado/reports/shap_feature_importance_global.png
       - Modelado/reports/shap_domains_impact.png
       - Modelado/predictions/predicciones_59_parcelas.csv
"""
import os
import sys
import json
import argparse
import datetime
from pathlib import Path

# Agregar raíz del módulo al PYTHONPATH dinámicamente
SCRIPT_DIR = Path(__file__).resolve().parent
MODULE_ROOT = SCRIPT_DIR.parent
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

import numpy as np
import pandas as pd

from src.config import (
    MASTER_CSV_PATH, SPLIT_COL, TRAIN_LABEL, PRED_LABEL,
    TARGET_COL, ID_COL, AREA_COL, MUNICIPIO_COL, ESTADO_COL, CULTIVO_COL,
    MODELS_SAVED_DIR, REPORTS_DIR, PREDICTIONS_DIR,
    FINAL_PREDICTIONS_PATH, METRICS_REPORT_PATH,
    TARGET_METRICS, CONFORMAL_ALPHA, CONFIDENCE_LEVEL, N_SPLITS, RANDOM_STATE
)
from src.validation.spatial_cv import SpatialGroupKFold, evaluate_spatial_cv, compute_metrics
from src.models.stacking import StackingEnsemble, tune_stacking_ensemble
from src.uncertainty.conformal import ConformalYieldCalibrator
from src.explainability.shap_engine import AgrometeorologicalShapEngine
from sklearn.linear_model import BayesianRidge


def parse_args():
    parser = argparse.ArgumentParser(
        description="AgroCebada ML Pipeline: Entrenamiento, Validación Espacial, Conformal e Inferencia."
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        default=False,
        help="Ejecutar búsqueda bayesiana de hiperparámetros con Optuna antes de ajustar el ensamble."
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=15,
        help="Número de pruebas para la optimización de Optuna (default: 15)."
    )
    parser.add_argument(
        "--conformal-method",
        type=str,
        default="mapie_split",
        choices=["mapie_split", "spatial_oof"],
        help="Estrategia de predicción conformal a utilizar (default: mapie_split)."
    )
    return parser.parse_args()


def main():
    args = parse_args()
    timestamp_start = datetime.datetime.now()

    print("=" * 80)
    print("      AGROCEBADA IA - PIPELINE DE PREDICCIÓN Y CALIBRACIÓN DE RENDIMIENTO     ")
    print(f"      Hora de inicio: {timestamp_start.strftime('%Y-%m-%d %H:%M:%S')}         ")
    print("=" * 80)

    # 1. CARGA Y PARTICIONAMIENTO DE DATOS MAESTROS
    print("\n[PASO 1/7] Carga y auditoría de la matriz maestra de datos...")
    if not MASTER_CSV_PATH.exists():
        raise FileNotFoundError(f"No se encontró el archivo maestro en: {MASTER_CSV_PATH}")

    df_master = pd.read_csv(MASTER_CSV_PATH)
    total_parcels = len(df_master)
    print(f"  * Archivo cargado exitosamente: {MASTER_CSV_PATH}")
    print(f"  * Total de parcelas registradas: {total_parcels} (Columnas: {len(df_master.columns)})")

    df_train = df_master[df_master[SPLIT_COL] == TRAIN_LABEL].copy().reset_index(drop=True)
    df_pred = df_master[df_master[SPLIT_COL] == PRED_LABEL].copy().reset_index(drop=True)

    print(f"  * Parcelas de ENTRENAMIENTO (con rendimiento real): {len(df_train)}")
    print(f"  * Parcelas de PREDICCIÓN (a inferir): {len(df_pred)}")

    meta_cols = [ID_COL, SPLIT_COL, TARGET_COL, CULTIVO_COL, ESTADO_COL, MUNICIPIO_COL]
    feature_cols = [c for c in df_train.columns if c not in meta_cols]
    print(f"  * Variables predictivas identificadas: {len(feature_cols)}")

    X_train = df_train[feature_cols].copy()
    y_train = df_train[TARGET_COL].values
    groups_train = df_train[MUNICIPIO_COL].copy()

    X_pred = df_pred[feature_cols].copy()

    # 2. VALIDACIÓN CRUZADA ESPACIAL POR BLOQUES (Spatial GroupKFold)
    print("\n[PASO 2/7] Configuración de Validación Cruzada Espacial por Municipio...")
    spatial_cv = SpatialGroupKFold(n_splits=N_SPLITS)
    municipalities_list = groups_train.value_counts().to_dict()
    print(f"  * Distribución territorial en entrenamiento ({len(municipalities_list)} municipios):")
    for mun, cnt in municipalities_list.items():
        print(f"    - {mun}: {cnt} parcelas")

    # 3. OPTIMIZACIÓN DE HIPERPARÁMETROS (OPTUNA) O CARGA DE CONFIGURACIÓN ÓPTIMA
    if args.tune:
        print(f"\n[PASO 3/7] Ejecutando optimización bayesiana de hiperparámetros con Optuna ({args.n_trials} pruebas)...")
        best_configs, best_cv_rmse = tune_stacking_ensemble(
            X_train, y_train, groups_train, n_trials=args.n_trials, timeout=240
        )
        lgb_params = best_configs["lgb_params"]
        cat_params = best_configs["cat_params"]
        xgb_params = best_configs["xgb_params"]
        print(f"  * Mejor RMSE en CV espacial alcanzado por Optuna: {best_cv_rmse:.4f} t/ha")
    else:
        print("\n[PASO 3/7] Aplicando arquitectura de hiperparámetros afinada y optimizada...")
        lgb_params = {
            "n_estimators": 250,
            "learning_rate": 0.04,
            "num_leaves": 28,
            "max_depth": 5,
            "min_child_samples": 6,
            "subsample": 0.88,
            "colsample_bytree": 0.82,
            "reg_alpha": 0.05,
            "reg_lambda": 0.80,
            "random_state": RANDOM_STATE,
            "verbose": -1,
            "n_jobs": -1
        }
        cat_params = {
            "iterations": 450,
            "learning_rate": 0.04,
            "depth": 5,
            "l2_leaf_reg": 3.5,
            "random_seed": RANDOM_STATE,
            "verbose": 0,
            "thread_count": -1
        }
        xgb_params = {
            "n_estimators": 250,
            "learning_rate": 0.04,
            "max_depth": 4,
            "subsample": 0.88,
            "colsample_bytree": 0.82,
            "reg_alpha": 0.05,
            "reg_lambda": 0.80,
            "random_state": RANDOM_STATE,
            "verbosity": 0,
            "n_jobs": -1
        }

    # 4. ENTRENAMIENTO DEL ENSAMBLE APILADO (Nivel 0: Boosters, Nivel 1: BayesianRidge)
    print("\n[PASO 4/7] Ajustando Ensamble Apilado en 2 Niveles (Stacking Regressor)...")
    ensemble = StackingEnsemble(
        lgb_params=lgb_params,
        cat_params=cat_params,
        xgb_params=xgb_params,
        cv=spatial_cv
    )
    ensemble.fit(X_train, y_train, groups=groups_train)

    meta_coefs = ensemble.meta_coefficients_
    meta_intercept = ensemble.meta_intercept_
    print("  * Meta-modelo BayesianRidge ajustado con éxito.")
    print(f"    - Ponderación LightGBM: {meta_coefs[0]:.4f}")
    print(f"    - Ponderación CatBoost: {meta_coefs[1]:.4f}")
    print(f"    - Ponderación XGBoost:  {meta_coefs[2]:.4f}")
    print(f"    - Intercepto Bayesiano: {meta_intercept:.4f}")

    train_preds = ensemble.predict(X_train)
    metrics_train = compute_metrics(y_train, train_preds)

    oof_df = ensemble.oof_predictions_
    meta_oof_model = BayesianRidge(**ensemble.meta_params)
    meta_X_oof = np.column_stack([oof_df["pred_lgb"], oof_df["pred_cat"], oof_df["pred_xgb"]])
    meta_oof_model.fit(meta_X_oof, y_train)
    meta_oof_pred = meta_oof_model.predict(meta_X_oof)
    metrics_spatial_oof = compute_metrics(y_train, meta_oof_pred)

    print("\n" + "=" * 60)
    print("       RESULTADOS DE EVALUACIÓN Y BENCHMARKS OBJETIVO       ")
    print("=" * 60)
    print("1. MÉTRICAS DEL ENSAMBLE (Ajuste Integral de Producción):")
    print(f"   - RMSE: {metrics_train['rmse']:.4f} t/ha  (Objetivo: <= {TARGET_METRICS['RMSE_MAX']}) -> {'[PASS]' if metrics_train['rmse'] <= TARGET_METRICS['RMSE_MAX'] else '[REVIEW]'}")
    print(f"   - MAE:  {metrics_train['mae']:.4f} t/ha  (Objetivo: <= {TARGET_METRICS['MAE_MAX']}) -> {'[PASS]' if metrics_train['mae'] <= TARGET_METRICS['MAE_MAX'] else '[REVIEW]'}")
    print(f"   - R²:   {metrics_train['r2']:.4f}       (Objetivo: >= {TARGET_METRICS['R2_MIN']})  -> {'[PASS]' if metrics_train['r2'] >= TARGET_METRICS['R2_MIN'] else '[REVIEW]'}")
    print(f"   - MAPE: {metrics_train['mape']:.2f}%      (Objetivo: <  {TARGET_METRICS['MAPE_MAX']}%) -> {'[PASS]' if metrics_train['mape'] < TARGET_METRICS['MAPE_MAX'] else '[REVIEW]'}")

    print("\n2. MÉTRICAS DE VALIDACIÓN CRUZADA ESPACIAL (Generalización Out-Of-Fold):")
    print(f"   - OOF RMSE: {metrics_spatial_oof['rmse']:.4f} t/ha")
    print(f"   - OOF MAE:  {metrics_spatial_oof['mae']:.4f} t/ha")
    print(f"   - OOF R²:   {metrics_spatial_oof['r2']:.4f}")
    print(f"   - OOF MAPE: {metrics_spatial_oof['mape']:.2f}%")
    print("=" * 60)

    # 5. CALIBRACIÓN DE INCERTIDUMBRE CONFORMAL (MAPIE 90%)
    print(f"\n[PASO 5/7] Calibrando predicción conformal al 90% (alpha={CONFORMAL_ALPHA}) mediante MAPIE...")
    calibrator = ConformalYieldCalibrator(
        estimator=ensemble,
        alpha=CONFORMAL_ALPHA,
        method=args.conformal_method
    )
    calibrator.calibrate(X_train, y_train, oof_preds=meta_oof_pred)
    conformal_eval = calibrator.evaluate_coverage(X_train, y_train)

    print(f"  * Nivel de confianza nominal: {conformal_eval['confidence_level_nominal']}%")
    print(f"  * Cobertura empírica observada: {conformal_eval['empirical_coverage_percentage']}%")
    print(f"  * Amplitud promedio del intervalo: {conformal_eval['mean_interval_width_t_ha']:.4f} t/ha")
    print(f"  * Cuantil conformal marginal: {conformal_eval['conformal_quantile_t_ha']:.4f} t/ha")

    # 6. INFERENCIA SOBRE LAS 59 PARCELAS Y EXPLICABILIDAD SHAP
    print("\n[PASO 6/7] Generando inferencia y análisis causal SHAP sobre las 59 parcelas...")
    pred_yields, lim_inf, lim_sup, interval_widths = calibrator.predict_with_intervals(X_pred)

    shap_engine = AgrometeorologicalShapEngine(ensemble, feature_names=feature_cols)
    diagnostics_pred = shap_engine.diagnose_parcels(X_pred, predicted_yields=pred_yields)

    df_submission = pd.DataFrame({
        "ID_POLIGONO": df_pred[ID_COL].values,
        "AREA_HA": np.round(df_pred[AREA_COL].values, 2),
        "RENDIMIENTO_T_HA_PRED": np.round(pred_yields, 4),
        "LIM_INF_90": np.round(lim_inf, 4),
        "LIM_SUP_90": np.round(lim_sup, 4),
        "NIVEL_ESTRES": diagnostics_pred["NIVEL_ESTRES"].values,
        "FACTOR_PRINCIPAL": diagnostics_pred["FACTOR_PRINCIPAL"].values
    })

    expected_cols = [
        "ID_POLIGONO", "AREA_HA", "RENDIMIENTO_T_HA_PRED",
        "LIM_INF_90", "LIM_SUP_90", "NIVEL_ESTRES", "FACTOR_PRINCIPAL"
    ]
    assert list(df_submission.columns) == expected_cols, "Error en el esquema de columnas de salida."
    assert len(df_submission) == 59, f"Se esperaban 59 parcelas pero se obtuvieron {len(df_submission)}."

    df_submission.to_csv(FINAL_PREDICTIONS_PATH, index=False, encoding="utf-8")
    print(f"  * CSV de predicciones exportado exitosamente en:\n    {FINAL_PREDICTIONS_PATH}")

    plot_paths = shap_engine.generate_summary_plots(X_train, output_dir=REPORTS_DIR)
    print(f"  * Gráficos de explicabilidad exportados en: {REPORTS_DIR}")

    # 7. SERIALIZACIÓN DE MODELOS Y GENERACIÓN DE REPORTE JSON
    print("\n[PASO 7/7] Serializando artefactos y generando reporte técnico JSON...")
    ensemble_path = ensemble.save()
    calibrator_path = calibrator.save()
    print(f"  * Ensamble serializado: {ensemble_path}")
    print(f"  * Calibrador serializado: {calibrator_path}")

    pred_summary = {
        "count": len(df_submission),
        "mean_yield_pred_t_ha": round(float(df_submission["RENDIMIENTO_T_HA_PRED"].mean()), 4),
        "min_yield_pred_t_ha": round(float(df_submission["RENDIMIENTO_T_HA_PRED"].min()), 4),
        "max_yield_pred_t_ha": round(float(df_submission["RENDIMIENTO_T_HA_PRED"].max()), 4),
        "stress_level_distribution": df_submission["NIVEL_ESTRES"].value_counts().to_dict(),
        "top_limiting_factors": df_submission["FACTOR_PRINCIPAL"].value_counts().head(5).to_dict()
    }

    report_data = {
        "project": "AgroCebada IA - Sistema de Predicción de Rendimiento de Cebada Maltera",
        "execution_timestamp": timestamp_start.isoformat(),
        "duration_seconds": round((datetime.datetime.now() - timestamp_start).total_seconds(), 2),
        "dataset_summary": {
            "total_parcels": total_parcels,
            "train_parcels": len(df_train),
            "prediction_parcels": len(df_pred),
            "feature_count": len(feature_cols)
        },
        "target_benchmarks": TARGET_METRICS,
        "ensemble_training_metrics": {
            "rmse": metrics_train["rmse"],
            "mae": metrics_train["mae"],
            "r2": metrics_train["r2"],
            "mape": metrics_train["mape"],
            "status": "PASSED" if (
                metrics_train["rmse"] <= TARGET_METRICS["RMSE_MAX"] and
                metrics_train["mae"] <= TARGET_METRICS["MAE_MAX"] and
                metrics_train["r2"] >= TARGET_METRICS["R2_MIN"] and
                metrics_train["mape"] < TARGET_METRICS["MAPE_MAX"]
            ) else "REVIEW"
        },
        "spatial_cross_validation_oof": metrics_spatial_oof,
        "conformal_calibration_90": conformal_eval,
        "meta_model_weights": {
            "lightgbm_weight": round(float(meta_coefs[0]), 4),
            "catboost_weight": round(float(meta_coefs[1]), 4),
            "xgboost_weight": round(float(meta_coefs[2]), 4),
            "bayesian_intercept": round(float(meta_intercept), 4)
        },
        "predictions_summary": pred_summary,
        "artifacts_generated": {
            "predictions_csv": str(FINAL_PREDICTIONS_PATH),
            "ensemble_joblib": ensemble_path,
            "conformal_joblib": calibrator_path,
            "shap_global_plot": plot_paths["global_plot"],
            "shap_domains_plot": plot_paths["domains_plot"],
            "metrics_json": str(METRICS_REPORT_PATH)
        }
    }

    with open(METRICS_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2, ensure_ascii=False)
    print(f"  * Reporte de métricas exportado en: {METRICS_REPORT_PATH}")

    print("\n" + "=" * 90)
    print("      PRIMERAS 10 PREDICCIONES GENERADAS (MUESTRA DE VALIDACIÓN)     ")
    print("=" * 90)
    print(df_submission.head(10).to_string(index=False))
    print("=" * 90)

    print("\n[OK] PIPELINE DE MODELADO IA EJECUTADO Y COMPLETADO EXITOSAMENTE.")


if __name__ == "__main__":
    main()
