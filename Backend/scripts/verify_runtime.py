"""Verificaciones HTTP en vivo del backend AgroCebada.

No modifica datos ni artefactos.
Requiere que el servidor FastAPI ya esté ejecutándose.
"""

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from Backend.app.config import get_local_ip


local_ip = get_local_ip()

base = (
    sys.argv[1].rstrip("/")
    if len(sys.argv) > 1
    else f"http://{local_ip}:8000"
)

print(f"Verificando endpoints en: {base}")


checks = [
    ("/health", 200),
    ("/docs", 200),
    ("/openapi.json", 200),
    ("/api/v1/parcelas", 200),
    ("/api/v1/parcelas/AGC_001", 200),
    ("/api/v1/modelo/estado", 200),
    ("/api/v1/parcelas/AGC_174/prediccion", 200),
    ("/api/v1/parcelas/AGC_999", 404),
    ("/api/v1/parcelas?CONJUNTO=INVALIDO", 422),
]


for path, expected in checks:
    try:
        with urllib.request.urlopen(
            base + path,
            timeout=10,
        ) as response:
            status = response.status
            body = response.read()

    except urllib.error.HTTPError as error:
        status = error.code
        body = error.read()

    assert status == expected, (
        path,
        status,
        body,
    )

    if path == "/health":
        payload = json.loads(body)
        assert payload["status"] == "ok"
        assert payload["datos_disponibles"] is True

    elif path == "/api/v1/parcelas":
        payload = json.loads(body)
        assert len(payload) == 197

    elif path == "/docs":
        assert b"swagger-ui" in body

    elif path == "/api/v1/modelo/estado":
        payload = json.loads(body)
        assert payload["artefacto_disponible"] is True
        assert payload["listo_para_predecir"] is True

    elif path == "/api/v1/parcelas/AGC_174/prediccion":
        payload = json.loads(body)

        assert payload["ID_POLIGONO"] == "AGC_174"

        assert (
            abs(
                payload["rendimiento_estimado_t_ha"]
                - 4.0946
            )
            <= 0.0001
        )

        assert (
            abs(
                payload["lim_inf_90"]
                - 3.3120
            )
            <= 0.0001
        )

        assert (
            abs(
                payload["lim_sup_90"]
                - 4.8772
            )
            <= 0.0001
        )

    print(
        f"PASS {path}: HTTP {status}"
    )


print("Verificación runtime completada correctamente.")
