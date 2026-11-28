# CebaData

**Equipo:** ESP32PTY-MX  
**Competencia:** Reto AgroCebada FIRA 2026  
**Institución:** Universidad Popular Autónoma del Estado de Puebla (UPAEP)

CebaData es una solución tecnológica para la estimación del rendimiento de parcelas de cebada mediante información geoespacial, climática, satelital, topográfica y características de parcela.

La solución integra un modelo predictivo de aprendizaje automático, una API REST con FastAPI y una interfaz web interactiva desarrollada con React.

## Aplicación pública

https://cebadata.ahstudio.space/

## Integrantes

- Froylan Méndez García
- Luis R. García Cedeño
- Anthony E. Ruiz Villarreal

## Arquitectura

```text
Usuario
  |
  v
Frontend React + TypeScript + Vite + Leaflet
  |
  v
API REST FastAPI
  |
  +--> Datos procesados de parcelas
  |
  +--> Servicio de inferencia
          |
          v
     Random Forest final_v2
```

## Modelo final

El modelo oficial utilizado por CebaData es `final_v2`, basado en Random Forest.

- 500 árboles
- 39 variables predictoras
- 138 parcelas de entrenamiento
- 59 parcelas reservadas para evaluación
- `max_features = 0.5`
- `min_samples_leaf = 2`
- `random_state = 42`

Artefacto:

`IA-Engine/Modelado/models/final_v2/random_forest_agrocebada_v2.joblib`

SHA-256:

`e50dcc9940bff728a70b212dbf8f85a20c8c2ea2ecf61837e76f21ee2328cd4d`

## Resultados de validación

| Evaluación | RMSE (t/ha) | MAE (t/ha) | R² |
|---|---:|---:|---:|
| Nested CV | 0.5132 | 0.3656 | 0.6337 |
| Repeated OOF | 0.5130 | 0.3679 | 0.6342 |
| Espacial por municipio | ~0.6753 | ~0.4765 | ~0.3660 |

El RMSE interno disminuyó aproximadamente 39.62 % frente al baseline Dummy.

Estas métricas corresponden a validaciones internas y no constituyen una garantía de rendimiento sobre observaciones futuras o fuera de distribución.

## Tecnologías

- Python
- FastAPI
- scikit-learn
- pandas
- NumPy
- React
- TypeScript
- Vite
- Leaflet
- Nginx
- Docker

## Instalación rápida

Backend:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r Backend\requirements.txt
.\.venv\Scripts\python.exe run_backend.py
```

Frontend:

```powershell
cd Frontend
npm ci
npm run dev
```

En PowerShell con ejecución de scripts restringida puede utilizarse directamente `npm.cmd`.

## Pruebas

```powershell
.\.venv\Scripts\python.exe -m pytest Backend\tests -q
```

Estado validado antes de la entrega: `27 passed`.

Certificación del modelo:

```powershell
.\.venv\Scripts\python.exe IA-Engine\Modelado\scripts\certify_final_v2.py
```

Resultado esperado: `AGROCEBADA FINAL_V2 CERTIFICATION: PASS`.

## Datos del reto

Este repositorio no redistribuye los archivos originales ni los datasets derivados del Reto AgroCebada. El código fuente de procesamiento y modelado sí se incluye.

Para una reproducción completa con datos locales, consulte `docs/INSTALACION.md`.

## Documentación

- [Engineering portfolio case study / Caso de estudio profesional](docs/PORTFOLIO.md)

- `docs/INSTALACION.md`
- `docs/EJECUCION.md`
- `docs/ARQUITECTURA.md`
- `docs/MODELO.md`
- `docs/ESTRUCTURA_PROYECTO.md`

## Propósito

Repositorio técnico de CebaData, propuesta desarrollada por ESP32PTY-MX para el Reto AgroCebada FIRA 2026.
