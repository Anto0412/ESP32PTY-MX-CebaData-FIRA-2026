"""
Punto de entrada directo y multiplataforma para ejecutar el backend de CebaData.
Compatible con Windows, Linux y macOS sin requerir Docker.

Uso:
    python run_backend.py
    python run_backend.py --host 127.0.0.1 --port 8000
    python run_backend.py --reload
"""
import argparse
import sys
from pathlib import Path

# =========================================================================
# CONFIGURACIÓN DE RUTAS (sys.path)
# =========================================================================
PROJECT_ROOT = Path(__file__).resolve().parent

RUTAS_DEPENDENCIAS = [
    PROJECT_ROOT,
    PROJECT_ROOT / "IA-Engine",
    PROJECT_ROOT / "IA-Engine" / "Modelado",
]

for ruta in RUTAS_DEPENDENCIAS:
    if ruta.exists() and str(ruta) not in sys.path:
        sys.path.insert(0, str(ruta))


def main():
    parser = argparse.ArgumentParser(description="Servidor Backend CebaData")
    parser.add_argument("--host", default="0.0.0.0", help="Host de enlace (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="Puerto HTTP (default: 8000)")
    parser.add_argument("--reload", action="store_true", help="Recarga automática ante cambios de código")
    args = parser.parse_args()

    try:
        import uvicorn
    except ImportError:
        print("[ERROR] uvicorn no está instalado en este entorno Python.", file=sys.stderr)
        print("Instale las dependencias con:", file=sys.stderr)
        print("    pip install -r Backend/requirements.txt", file=sys.stderr)
        sys.exit(1)

    from Backend.app.config import get_local_ip

    detected_ip = get_local_ip()
    print("=" * 60)
    print("           CEBADATA - SERVIDOR BACKEND REST")
    print("=" * 60)
    print(f"Local:      http://127.0.0.1:{args.port}")
    print(f"Red LAN:    http://{detected_ip}:{args.port}")
    print(f"Swagger:    http://{detected_ip}:{args.port}/docs")
    print(f"Health:     http://{detected_ip}:{args.port}/health")
    print("=" * 60)

    uvicorn.run("Backend.app.main:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()