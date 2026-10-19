# Modelo predictivo

## Artefacto oficial

Modelo: `final_v2`

Archivo:

`IA-Engine/Modelado/models/final_v2/random_forest_agrocebada_v2.joblib`

SHA-256:

`e50dcc9940bff728a70b212dbf8f85a20c8c2ea2ecf61837e76f21ee2328cd4d`

## Algoritmo

Random Forest Regressor.

Configuración principal:

- `n_estimators = 500`
- `max_features = 0.5`
- `min_samples_leaf = 2`
- `max_depth = None`
- `random_state = 42`

## Dataset

- 197 parcelas totales
- 138 parcelas observadas para entrenamiento
- 59 parcelas reservadas para evaluación
- 39 variables finales

## Evaluación Nested CV

- RMSE: 0.5132 t/ha
- MAE: 0.3656 t/ha
- R²: 0.6337

## Evaluación Repeated OOF

- RMSE: 0.5130 t/ha
- MAE: 0.3679 t/ha
- R²: 0.6342

## Baseline Dummy

- RMSE: 0.8496 t/ha
- MAE: 0.7497 t/ha

Reducción aproximada de RMSE frente al baseline: `39.62 %`.

## Validación espacial

GroupKFold por municipio:

- RMSE: ~0.6753 t/ha
- MAE: ~0.4765 t/ha
- R²: ~0.3660

## Incertidumbre

Calibración conformal interna:

- q90: 0.7826 t/ha
- ancho total aproximado: 1.5652 t/ha
- cobertura interna observada: 90.94 %

La cobertura corresponde a validación interna y no representa una garantía futura.

## Explicabilidad

Se utilizó SHAP para estudiar las contribuciones estadísticas de las variables.

Las importancias SHAP no deben interpretarse como relaciones causales.

## Certificación

```powershell
.\.venv\Scripts\python.exe IA-Engine\Modelado\scripts\certify_final_v2.py
```

Resultado esperado: `AGROCEBADA FINAL_V2 CERTIFICATION: PASS`.
