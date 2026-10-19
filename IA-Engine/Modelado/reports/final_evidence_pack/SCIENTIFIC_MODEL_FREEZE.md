# AgroCebada 2026 — Scientific Model Freeze

## Modelo seleccionado

`final_v2`

Estado: **FROZEN**

Selección de modelos: **CLOSED**

SHA-256:

`e50dcc9940bff728a70b212dbf8f85a20c8c2ea2ecf61837e76f21ee2328cd4d`

## Integridad

El champion contiene:

- 138 parcelas etiquetadas de entrenamiento.
- 59 parcelas de predicción.
- 39 variables predictoras.
- Random Forest de 500 árboles.

La diferencia máxima al reproducir el snapshot RAW fue
`4.92063634283e-09 t/ha`.

La tolerancia numérica establecida fue
`1.0e-08 t/ha`.

La diferencia máxima respecto al CSV de entrega fue
`4.99603174644e-05 t/ha`, compatible con el
redondeo de cuatro decimales.

## Challengers

Temporal:
`NO_TEMPORAL_CHALLENGER_PASSED`

Suelo:
`NO_SOIL_CHALLENGER_PASSED`

Estructura espacial residual:
`NO_ACTIONABLE_SPATIAL_RESIDUAL_SIGNAL`

## Decisión

Se conserva `final_v2`.

Ningún challenger demostró una mejora suficientemente
grande, estable y robusta para justificar reemplazarlo.

Los targets ocultos de las 59 parcelas no fueron utilizados
para selección ni promoción del modelo.
