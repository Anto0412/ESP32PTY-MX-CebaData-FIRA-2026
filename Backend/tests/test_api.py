from collections import Counter
from pathlib import Path
from unittest.mock import patch
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from Backend.app.config import PROJECT_ROOT, Settings
from Backend.app.main import create_app

@pytest.fixture(scope="module")
def client(tmp_path_factory):
    missing = tmp_path_factory.mktemp("ml") / "model_pipeline.joblib"
    with TestClient(create_app(Settings(model_path=missing))) as client:
        yield client

def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["datos_disponibles"] is True

def test_real_parcelas(client):
    response = client.get("/api/v1/parcelas")
    assert response.status_code == 200
    rows = response.json()
    assert len(rows) == 197
    assert Counter(p["CONJUNTO"] for p in rows) == {"ENTRENAMIENTO": 138, "PREDICCION": 59}
    assert len({p["ID_POLIGONO"] for p in rows}) == 197
    assert all((p["RENDIMIENTO_T_HA"] is None) == (p["CONJUNTO"] == "PREDICCION") for p in rows)

def test_filters(client):
    rows = client.get("/api/v1/parcelas", params={"Estado": "Puebla", "Municipio": "Chignahuapan", "CONJUNTO": "ENTRENAMIENTO"}).json()
    assert rows
    assert all(p["Estado"] == "Puebla" and p["Municipio"] == "Chignahuapan" and p["CONJUNTO"] == "ENTRENAMIENTO" for p in rows)
    assert client.get("/api/v1/parcelas", params={"Estado": "Hidalgo", "Municipio": "Chignahuapan"}).json() == []

def test_detail(client):
    response = client.get("/api/v1/parcelas/AGC_001")
    assert response.status_code == 200
    row = response.json()
    assert row["ID_POLIGONO"] == "AGC_001"
    assert row["geometry"]["type"] == "Polygon"
    assert row["geometry"]["coordinates"]
    assert row["Cultivo"] == "Cebada"

@pytest.mark.parametrize("suffix", ["", "/prediccion"])
def test_missing_parcela(client, suffix):
    assert client.get("/api/v1/parcelas/AGC_999" + suffix).status_code == 404

@pytest.mark.parametrize("query", [{"CONJUNTO": "INVALIDO"}, {"Estado": ""}, {"Estado": "Atlantis"}, {"Municipio": "Desconocido"}])
def test_invalid_filters(client, query):
    assert client.get("/api/v1/parcelas", params=query).status_code == 422

@pytest.mark.parametrize("identifier", ["1", "AGC_1", "INVALIDO"])
def test_invalid_id(client, identifier):
    assert client.get("/api/v1/parcelas/" + identifier).status_code == 422

def test_missing_model(client):
    state = client.get("/api/v1/modelo/estado")
    assert state.status_code == 200
    assert state.json()["artefacto_disponible"] is False
    assert state.json()["listo_para_predecir"] is False
    response = client.get("/api/v1/parcelas/AGC_001/prediccion")
    assert response.status_code == 503
    assert "no está disponible" in response.json()["detail"]

def test_no_per_request_disk_reads(tmp_path):
    parquet = PROJECT_ROOT / "Limpieza/data/processed/master_features_agrocebada_2025.parquet"
    geo = PROJECT_ROOT / "Limpieza/data/processed/parcelas_metadata.geojson"
    original_read = Path.read_text
    reads = []
    def track_read(path, *args, **kwargs):
        reads.append(path)
        return original_read(path, *args, **kwargs)
    with patch("pandas.read_parquet", wraps=pd.read_parquet) as read_parquet, patch.object(Path, "read_text", track_read):
        with TestClient(create_app(Settings(model_path=tmp_path / "missing.joblib"))) as local:
            for _ in range(3):
                assert local.get("/api/v1/parcelas").status_code == 200
                assert local.get("/api/v1/parcelas/AGC_001").status_code == 200
        read_parquet.assert_called_once_with(parquet)
        assert reads.count(geo) == 1

def test_missing_data_does_not_kill_health(tmp_path):
    with TestClient(create_app(Settings(data_dir=tmp_path, model_path=tmp_path / "missing.joblib"))) as local:
        assert local.get("/health").status_code == 200
        assert local.get("/health").json()["datos_disponibles"] is False
        assert local.get("/api/v1/parcelas").status_code == 503
        assert local.get("/api/v1/modelo/estado").status_code == 200

def test_broken_artifact(tmp_path):
    path = tmp_path / "broken.joblib"
    path.write_bytes(b"not a model")
    with TestClient(create_app(Settings(model_path=path))) as local:
        state = local.get("/api/v1/modelo/estado").json()
        assert state["artefacto_disponible"] is True
        assert state["listo_para_predecir"] is False
        assert local.get("/api/v1/parcelas/AGC_001/prediccion").status_code == 503
        assert local.get("/api/v1/parcelas").status_code == 200

def test_swagger(client):
    assert client.get("/docs").status_code == 200
    schema = client.get("/openapi.json").json()
    assert "/api/v1/parcelas/{id}/prediccion" in schema["paths"]
    assert "geometry" in schema["components"]["schemas"]["ParcelaDetalle"]["properties"]

def test_cors(client):
    response = client.options("/api/v1/parcelas", headers={"Origin": "http://localhost:8501", "Access-Control-Request-Method": "GET"})
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:8501"

    # Verificación explícita de IP de red local (192.168.100.6)
    res_lan = client.options("/api/v1/parcelas", headers={"Origin": "http://192.168.100.6:5173", "Access-Control-Request-Method": "GET"})
    assert res_lan.status_code == 200
    assert res_lan.headers["access-control-allow-origin"] == "http://192.168.100.6:5173"

    response = client.get("/health", headers={"Origin": "https://untrusted.example"})
    assert "access-control-allow-origin" not in response.headers
    with pytest.raises(ValidationError):
        Settings(cors_origins=("*",))

def test_paths_are_not_cwd_dependent(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    settings = Settings(data_dir="Limpieza/data/processed")
    assert settings.data_dir == PROJECT_ROOT / "Limpieza/data/processed"

def test_geometry_preserves_real_coordinates(client):
    import json
    geo = json.loads((PROJECT_ROOT / "Limpieza/data/processed/parcelas_metadata.geojson").read_text(encoding="utf-8"))
    feature = next(f for f in geo["features"] if f["properties"]["ID_POLIGONO"] == "AGC_001")
    assert client.get("/api/v1/parcelas/AGC_001").json()["geometry"] == feature["geometry"]


def test_final_v2_real_inference():
    """Valida el artefacto final real y su contrato de predicción."""
    settings = Settings(
        model_path=PROJECT_ROOT
        / "IA-Engine/Modelado/models/final_v2/random_forest_agrocebada_v2.joblib"
    )

    with TestClient(create_app(settings)) as local:
        state = local.get("/api/v1/modelo/estado")
        assert state.status_code == 200
        assert state.json()["artefacto_disponible"] is True
        assert state.json()["listo_para_predecir"] is True

        response = local.get("/api/v1/parcelas/AGC_174/prediccion")
        assert response.status_code == 200

        prediction = response.json()

        assert prediction["ID_POLIGONO"] == "AGC_174"
        assert prediction["rendimiento_estimado_t_ha"] == pytest.approx(4.0946, abs=1e-4)
        assert prediction["lim_inf_90"] == pytest.approx(3.3120, abs=1e-4)
        assert prediction["lim_sup_90"] == pytest.approx(4.8772, abs=1e-4)

        assert prediction["factor_agronomico_principal"] == "CHIRPS_lluvia_presiembra"
        assert prediction["categoria_agronomica_principal"] == "Clima"
        assert prediction["contexto_territorial_shap_t_ha"] == pytest.approx(0.3037, abs=1e-4)

        assert prediction["factores_positivos"]
        assert prediction["factores_negativos"]

        assert "causales" in prediction["interpretacion"]


def test_tampered_model_is_rejected_before_deserialization(
    tmp_path,
):
    """Un artefacto con SHA-256 no autorizado nunca debe deserializarse."""

    tampered = (
        tmp_path
        / "random_forest_agrocebada_v2.joblib"
    )

    tampered.write_bytes(
        b"AGROCEBADA_TAMPERED_ARTIFACT"
    )

    with patch(
        "Backend.app.services.model_service.joblib.load"
    ) as mocked_load:

        with TestClient(
            create_app(
                Settings(
                    model_path=tampered
                )
            )
        ) as local:

            model_state = local.get(
                "/api/v1/modelo/estado"
            )

            assert (
                model_state.status_code
                == 200
            )

            state = model_state.json()

            assert (
                state[
                    "artefacto_disponible"
                ]
                is True
            )

            assert (
                state[
                    "listo_para_predecir"
                ]
                is False
            )


            health_response = local.get(
                "/health"
            )

            assert (
                health_response.status_code
                == 200
            )

            health = (
                health_response.json()
            )

            assert (
                health[
                    "modelo_disponible"
                ]
                is True
            )

            assert (
                health[
                    "modelo_listo"
                ]
                is False
            )

            assert (
                health[
                    "integridad_modelo"
                ]
                is False
            )

            assert (
                health[
                    "listo_para_operar"
                ]
                is False
            )


            inference = local.get(
                "/api/v1/parcelas/"
                "AGC_001/prediccion"
            )

            assert (
                inference.status_code
                == 503
            )


        mocked_load.assert_not_called()


def test_security_headers(client):
    response = client.get("/health")

    assert response.status_code == 200

    assert (
        response.headers["x-content-type-options"]
        == "nosniff"
    )

    assert (
        response.headers["x-frame-options"]
        == "DENY"
    )

    assert (
        response.headers["referrer-policy"]
        == "no-referrer"
    )

    assert (
        response.headers["permissions-policy"]
        == "camera=(), microphone=(), geolocation=()"
    )

    assert (
        response.headers["cache-control"]
        == "no-store"
    )


def test_untrusted_cors_preflight_is_rejected(
    client,
):
    response = client.options(
        "/api/v1/parcelas",
        headers={
            "Origin":
                "https://untrusted.example",

            "Access-Control-Request-Method":
                "GET",
        },
    )

    assert response.status_code == 400

    assert (
        "access-control-allow-origin"
        not in response.headers
    )


def test_unapproved_cors_header_is_rejected(
    client,
):
    response = client.options(
        "/api/v1/parcelas",
        headers={
            "Origin":
                "http://localhost:5173",

            "Access-Control-Request-Method":
                "GET",

            "Access-Control-Request-Headers":
                "X-AgroCebada-Evil",
        },
    )

    assert response.status_code == 400


def test_model_unavailable_does_not_leak_internal_details(
    client,
):
    response = client.get(
        "/api/v1/parcelas/AGC_001/prediccion"
    )

    assert response.status_code == 503

    detail = response.json()["detail"]

    assert detail == (
        "El modelo de predicción no está "
        "disponible temporalmente."
    )

    assert ".joblib" not in detail
    assert "\\" not in detail
