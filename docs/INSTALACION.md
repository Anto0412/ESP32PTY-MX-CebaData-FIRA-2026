# Instalación de CebaData

## Requisitos

- Python 3.13 o superior
- Node.js 22 o compatible
- npm
- Git
- Docker y Docker Compose, opcionales

El backend también fue validado satisfactoriamente con Python 3.14.

## Backend

Desde la raíz del proyecto:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r Backend\requirements.txt
```

No es obligatorio ejecutar `Activate.ps1`. Esto facilita el uso en sistemas Windows con políticas de ejecución restrictivas.

## Configuración

La configuración predeterminada del backend apunta al modelo final:

`IA-Engine/Modelado/models/final_v2/random_forest_agrocebada_v2.joblib`

Opcionalmente puede copiar:

```powershell
Copy-Item Backend\.env.example Backend\.env
```

Los archivos `.env` reales están excluidos del repositorio.

## Datos

Los datasets originales y derivados del reto no se redistribuyen en este repositorio.

Para ejecutar localmente la API con todas las parcelas deben colocarse los archivos procesados correspondientes bajo:

`Limpieza/data/processed/`

## Frontend

```powershell
cd Frontend
npm ci
npm run build
```

Para desarrollo:

```powershell
npm run dev
```

Si PowerShell bloquea `npm.ps1`, utilice:

```powershell
& "C:\Program Files\nodejs\npm.cmd" ci
& "C:\Program Files\nodejs\npm.cmd" run build
```
