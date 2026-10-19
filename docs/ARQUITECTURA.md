# Arquitectura de CebaData

CebaData utiliza una arquitectura cliente-servidor desacoplada.

## Flujo principal

```text
Navegador
   |
   v
Frontend React / TypeScript
   |
   | REST
   v
FastAPI Backend
   |
   +--> ParcelaRepository
   |        |
   |        v
   |    Datos procesados
   |
   +--> ModelService
            |
            v
      Random Forest final_v2
```

## Frontend

Tecnologías principales:

- React
- TypeScript
- Vite
- Leaflet
- Tailwind CSS

## Backend

FastAPI proporciona la API REST, validación de entradas, health checks y acceso controlado al artefacto de aprendizaje automático.

## Modelo

El servicio carga:

`IA-Engine/Modelado/models/final_v2/random_forest_agrocebada_v2.joblib`

## Producción

Aplicación pública:

https://cebadata.ahstudio.space/
