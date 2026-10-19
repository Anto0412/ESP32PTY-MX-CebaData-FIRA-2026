"""
Motor de Explicabilidad Agrometeorológica Causal mediante SHAP para AgroCebada.
Atribución exacta en toneladas por hectárea (t/ha) para el ensamble apilado,
desglosando factores de Humedad, Calor, Vigor y Topografía.
"""
from typing import Dict, Any, Tuple, List, Optional
import os
from pathlib import Path
import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import FEATURE_GROUPS, REPORTS_DIR


# Diccionario agronómico para nombres interpretables de factores limitantes
AGRONOMIC_FACTOR_NAMES = {
    "CHIRPS_lluvia_vegetativo": "Déficit Hídrico en Etapa Vegetativa",
    "Amplitud_Termica_Media": "Estrés por Amplitud Térmica Excesiva",
    "CHIRPS_lluvia_presiembra": "Baja Humedad en Presiembra",
    "CHIRPS_lluvia_total_ciclo": "Déficit de Lluvia Total del Ciclo",
    "CHIRPS_lluvia_floracion": "Restricción Hídrica en Floración",
    "CHIRPS_lluvia_llenado": "Déficit Pluvial en Llenado de Grano",
    "Tmax_media_ciclo": "Estrés Térmico por Temperatura Máxima",
    "Tmin_media_ciclo": "Bajas Temperaturas Nocturnas",
    "Tmax_max_agosto": "Golpe de Calor en Agosto",
    "GDD_acumulados_ciclo": "Balance Térmico Fenológico (GDD)",
    "GDD_floracion_llenado": "Acumulación Térmica en Llenado",
    "VI6T_llenado_agosto": "Estrés Térmico Satelital (VI6T)",
    "NDVI_AUC_total": "Bajo Vigor Vegetativo Acumulado (NDVI)",
    "LAI_max_pico": "Limitación en Índice de Área Foliar (LAI)",
    "LAI_std_pico": "Heterogeneidad en Canopia Foliar",
    "EVI_fase_llenado": "Senescencia Prematura / Bajo EVI",
    "NDWI_min_agosto": "Estrés Hídrico Foliar (NDWI)",
    "MSI_max_agosto": "Estrés por Humedad del Canopeo (MSI)",
    "DSWI4_medio_llenado": "Déficit de Humedad en Suelo y Follaje",
    "CRC_presiembra": "Baja Cobertura de Rastrojo Presiembra",
    "NDTI_presiembra": "Bajo Índice de Labranza y Rastrojo",
    "Elevacion_msnm": "Altitud Elevada / Condiciones de Altiplano",
    "Elevacion_min": "Cota Mínima de Elevación",
    "Elevacion_max": "Cota Máxima de Elevación",
    "Pendiente_grados": "Inclinación Excesiva del Terreno",
    "Pendiente_min": "Pendiente Mínima del Terreno",
    "Pendiente_max": "Pendiente Máxima del Terreno",
    "Elevacion_std": "Microrelieve Irregular",
    "Pendiente_std": "Variabilidad Topográfica de la Parcela",
    "AREA_HA": "Efecto de Escala de Parcela",
    "lat_centroid": "Gradiente Geográfico Latitudinal",
    "lon_centroid": "Gradiente Geográfico Longitudinal"
}


class AgrometeorologicalShapEngine:
    """
    Motor de explicabilidad causal y auditoría biofísica para el ensamble AgroCebada.
    """

    def __init__(self, ensemble_model: Any, feature_names: List[str]):
        self.ensemble = ensemble_model
        self.feature_names = feature_names

        # Instanciar explicadores TreeExplainer para cada modelo base
        self.explainer_lgb = shap.TreeExplainer(self.ensemble.base_models["lightgbm"])
        self.explainer_cat = shap.TreeExplainer(self.ensemble.base_models["catboost"])
        self.explainer_xgb = shap.TreeExplainer(self.ensemble.base_models["xgboost"])

    def compute_ensemble_shap(self, X: pd.DataFrame) -> Tuple[np.ndarray, float]:
        """
        Calcula la matriz de valores SHAP linealmente ponderada por el meta-modelo BayesianRidge.
        Preserva aditividad: sum(SHAP) + base_value = pred_ens.
        """
        X_df = X[self.feature_names]
        
        sv_lgb = self.explainer_lgb.shap_values(X_df)
        sv_cat = self.explainer_cat.shap_values(X_df)
        sv_xgb = self.explainer_xgb.shap_values(X_df)

        w_lgb, w_cat, w_xgb = self.ensemble.meta_coefficients_
        intercept = self.ensemble.meta_intercept_

        # Ponderación aditiva lineal exacta
        ensemble_shap = (w_lgb * sv_lgb) + (w_cat * sv_cat) + (w_xgb * sv_xgb)

        # Base value acumulado del ensamble
        ev_lgb = float(self.explainer_lgb.expected_value)
        ev_cat = float(self.explainer_cat.expected_value)
        ev_xgb = float(self.explainer_xgb.expected_value)
        ensemble_base_val = intercept + (w_lgb * ev_lgb) + (w_cat * ev_cat) + (w_xgb * ev_xgb)

        return ensemble_shap, float(ensemble_base_val)

    def decompose_domains(self, ensemble_shap: np.ndarray) -> pd.DataFrame:
        """
        Agrupa las contribuciones SHAP (t/ha) por dominios biofísicos:
        Humedad, Calor, Vigor, Topografía y Espacial.
        """
        n_samples = ensemble_shap.shape[0]
        domain_df = pd.DataFrame(index=range(n_samples))

        for domain, cols in FEATURE_GROUPS.items():
            valid_indices = [
                self.feature_names.index(c) for c in cols if c in self.feature_names
            ]
            if valid_indices:
                domain_df[f"impacto_{domain.lower()}_t_ha"] = ensemble_shap[:, valid_indices].sum(axis=1)
            else:
                domain_df[f"impacto_{domain.lower()}_t_ha"] = 0.0

        return domain_df

    def diagnose_parcels(
        self,
        X: pd.DataFrame,
        predicted_yields: np.ndarray
    ) -> pd.DataFrame:
        """
        Determina para cada parcela su NIVEL_ESTRES y su FACTOR_PRINCIPAL limitante.
        """
        X_df = X[self.feature_names]
        shap_vals, base_val = self.compute_ensemble_shap(X_df)
        domains_df = self.decompose_domains(shap_vals)

        n_samples = len(X)
        stress_levels = []
        main_factors = []

        for i in range(n_samples):
            pred_y = predicted_yields[i]
            
            # 1. Determinación de NIVEL_ESTRES según semaforización agronómica:
            # Verde: > 4.2 t/ha (Bajo estrés)
            # Amarillo: 3.2 a 4.2 t/ha (Estrés Medio)
            # Rojo: < 3.2 t/ha (Estrés Alto)
            if pred_y >= 4.20:
                stress = "Bajo"
            elif pred_y >= 3.20:
                stress = "Medio"
            else:
                stress = "Alto"
            stress_levels.append(stress)

            # 2. Identificación del FACTOR_PRINCIPAL:
            # Variable individual con la mayor contribución negativa (factor más limitante)
            sample_shap = shap_vals[i]
            min_feat_idx = int(np.argmin(sample_shap))
            min_feat_name = self.feature_names[min_feat_idx]
            min_shap_val = sample_shap[min_feat_idx]

            if min_shap_val < 0.0:
                factor_desc = AGRONOMIC_FACTOR_NAMES.get(min_feat_name, min_feat_name)
            else:
                # Si ningún factor fue negativo, indicar factor óptimo dominante
                max_feat_idx = int(np.argmax(sample_shap))
                max_feat_name = self.feature_names[max_feat_idx]
                factor_desc = f"Óptimo ({AGRONOMIC_FACTOR_NAMES.get(max_feat_name, max_feat_name)})"
            
            main_factors.append(factor_desc)

        diagnostics_df = pd.DataFrame({
            "NIVEL_ESTRES": stress_levels,
            "FACTOR_PRINCIPAL": main_factors
        })

        # Concatenar desgloses de dominio
        full_diagnostics = pd.concat([diagnostics_df, domains_df], axis=1)
        return full_diagnostics

    def generate_summary_plots(
        self,
        X: pd.DataFrame,
        output_dir: Optional[Path] = None
    ) -> Dict[str, str]:
        """
        Genera y exporta gráficos de explicabilidad SHAP en formato PNG:
        1. Importancia global de variables en toneladas/ha.
        2. Importancia acumulada por macro-dominios agrometeorológicos.
        """
        if output_dir is None:
            output_dir = REPORTS_DIR

        output_dir.mkdir(parents=True, exist_ok=True)
        X_df = X[self.feature_names]
        shap_vals, _ = self.compute_ensemble_shap(X_df)

        # 1. Gráfico de Barras: Importancia Global de Variables (|SHAP| medio)
        mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
        sorted_idx = np.argsort(mean_abs_shap)[::-1][:15]  # Top 15 variables

        top_feats = [self.feature_names[i] for i in sorted_idx]
        top_labels = [AGRONOMIC_FACTOR_NAMES.get(f, f) for f in top_feats]
        top_vals = [mean_abs_shap[i] for i in sorted_idx]

        plt.figure(figsize=(10, 6), dpi=300)
        plt.barh(range(len(top_vals)), top_vals[::-1], color="#2b5c8f", edgecolor="#1a365d")
        plt.yticks(range(len(top_vals)), top_labels[::-1], fontsize=9)
        plt.xlabel("Impacto Promedio Absoluto en Rendimiento |SHAP| (t/ha)", fontsize=10, fontweight="bold")
        plt.title("Top 15 Factores Agrometeorológicos Clave - Modelo AgroCebada 2025", fontsize=11, fontweight="bold")
        plt.grid(axis="x", linestyle="--", alpha=0.6)
        plt.tight_layout()

        global_plot_path = output_dir / "shap_feature_importance_global.png"
        plt.savefig(global_plot_path)
        plt.close()

        # 2. Gráfico de Macro-Dominios Agrometeorológicos
        domain_impacts = {}
        for domain, cols in FEATURE_GROUPS.items():
            valid_idx = [self.feature_names.index(c) for c in cols if c in self.feature_names]
            if valid_idx:
                domain_impacts[domain] = float(np.mean(np.abs(shap_vals[:, valid_idx].sum(axis=1))))

        domain_names = list(domain_impacts.keys())
        domain_vals = list(domain_impacts.values())

        plt.figure(figsize=(8, 4.5), dpi=300)
        colors = ["#3182ce", "#dd6b20", "#38a169", "#718096", "#805ad5"]
        plt.bar(domain_names, domain_vals, color=colors[:len(domain_names)], edgecolor="#2d3748")
        plt.ylabel("Impacto Medio Absoluto |SHAP| (t/ha)", fontsize=10, fontweight="bold")
        plt.title("Contribución de Macro-Dominios en el Rendimiento de Cebada", fontsize=11, fontweight="bold")
        plt.grid(axis="y", linestyle="--", alpha=0.6)
        for i, v in enumerate(domain_vals):
            plt.text(i, v + 0.01, f"{v:.3f} t/ha", ha="center", fontsize=9, fontweight="bold")
        plt.tight_layout()

        domains_plot_path = output_dir / "shap_domains_impact.png"
        plt.savefig(domains_plot_path)
        plt.close()

        return {
            "global_plot": str(global_plot_path),
            "domains_plot": str(domains_plot_path)
        }
