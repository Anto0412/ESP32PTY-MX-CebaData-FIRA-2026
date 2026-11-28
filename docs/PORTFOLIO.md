# CebaData | Engineering portfolio case study

[Español](#español) · [Live application](https://cebadata.ahstudio.space/) · [Project documentation](../README.md)

## Project at a glance

CebaData is a collaborative academic project by ESP32PTY-MX for the Reto AgroCebada FIRA 2026 at UPAEP, Mexico. It estimates barley yield using geospatial, climatic, satellite, topographic and field data.

**Anthony Ruiz's contribution:** backend development and container-based deployment, as described in his portfolio. Model performance and project outcomes are team results, not individual achievements.

### Architecture

```mermaid
flowchart LR
    U[Browser] --> F[React / TypeScript / Leaflet]
    F -->|REST| B[FastAPI backend]
    B --> D[Processed parcel data]
    B --> M[Model service]
    M --> R[Random Forest final_v2]
```

**Stack:** Python, FastAPI, scikit-learn, pandas, NumPy, React, TypeScript, Vite, Leaflet, Nginx, Docker.

### Deployment and verification

The repository documents Docker Compose as an execution option:

```sh
docker compose up --build
```

Local frontend: http://localhost:3000 · API: http://localhost:8000 · Health check: http://localhost:8000/health

See [installation](INSTALACION.md), [execution](EJECUCION.md) and [architecture](ARQUITECTURA.md) for requirements and details.

| Documented validation | Result |
|---|---|
| Backend tests before delivery | 27 passed |
| Nested cross-validation RMSE | 0.5132 t/ha |
| Nested cross-validation R² | 0.6337 |
| Spatial validation RMSE | Approx. 0.6753 t/ha |

These are historical team-reported validation results, not newly executed tests or a guarantee of future performance.

### Relevance to security operations

Experience with containerized workloads, service boundaries, API input validation, health checks and configuration management provides a useful foundation for infrastructure monitoring and defensive security. This case study does not claim a security audit, penetration test or verified production hardening.

Original and derived competition datasets are not redistributed. Local reproduction requires the authorized data described in the installation documentation.

## Español

CebaData es una solución académica colaborativa para estimar el rendimiento de cebada. El aporte de Anthony Ruiz se centra en el desarrollo backend y el despliegue mediante Docker. Los resultados del modelo y las pruebas son resultados colectivos del equipo.

El proyecto demuestra experiencia en integración de servicios, contenerización, validación de API y documentación de ejecución. No constituye una auditoría de seguridad ni una certificación de endurecimiento de infraestructura.

**Créditos:** equipo ESP32PTY-MX. Consulte el [README original](../README.md) para integrantes, métricas completas y documentación técnica.
