# Ejecución de CebaData

## Backend

Desde la raíz:

```powershell
.\.venv\Scripts\python.exe run_backend.py
```

Opcionalmente:

```powershell
.\.venv\Scripts\python.exe run_backend.py --host 127.0.0.1 --port 8000
```

Modo desarrollo:

```powershell
.\.venv\Scripts\python.exe run_backend.py --reload
```

## Endpoints principales

- API: `http://127.0.0.1:8000`
- Swagger: `http://127.0.0.1:8000/docs`
- Health: `http://127.0.0.1:8000/health`
- Parcelas: `/api/v1/parcelas`
- Estado del modelo: `/api/v1/modelo/estado`
- Predicción: `/api/v1/parcelas/{ID_POLIGONO}/prediccion`

## Frontend

```powershell
cd Frontend
npm ci
npm run dev
```

## Docker Compose

```powershell
docker compose up --build
```

Servicios esperados:

- Frontend: `http://localhost:3000`
- Backend: `http://localhost:8000`
- Swagger: `http://localhost:8000/docs`

Para detener:

```powershell
docker compose down
```

## Verificación runtime

Con el backend activo:

```powershell
.\.venv\Scripts\python.exe Backend\scripts\verify_runtime.py
```

La validación previa a la entrega comprobó correctamente `/health`, `/docs`, `/openapi.json`, consultas de parcelas, estado del modelo, predicción y respuestas 404/422 esperadas.
