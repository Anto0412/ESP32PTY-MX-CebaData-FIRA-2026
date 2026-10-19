"""Configuration paths are anchored to the project, never the process cwd."""
import json
import os
import socket
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, field_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def get_local_ip() -> str:
    """Detecta la IP local activa en la red LAN (ej. 192.168.100.6)."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.settimeout(0.5)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        if ip and not ip.startswith("127."):
            return ip
    except Exception:
        pass

    try:
        hostname = socket.gethostname()
        for ip in socket.gethostbyname_ex(hostname)[2]:
            if not ip.startswith("127.") and not ip.startswith("169.254."):
                return ip
    except Exception:
        pass

    return "192.168.100.6"


def get_all_local_ips() -> set[str]:
    """Retorna conjunto de IPs locales relevantes (localhost, LAN detectada, 192.168.100.6)."""
    ips = {"127.0.0.1", "localhost", "192.168.100.6"}
    primary = get_local_ip()
    if primary:
        ips.add(primary)
    try:
        hostname = socket.gethostname()
        for ip in socket.gethostbyname_ex(hostname)[2]:
            if not ip.startswith("169.254."):
                ips.add(ip)
    except Exception:
        pass
    return ips


def build_default_cors_origins() -> tuple[str, ...]:
    """Genera lista completa de orígenes CORS permitidos para hosts locales y puertos frontend."""
    ports = ("5173", "3000", "8000", "8501")
    origins: set[str] = set()

    for host in get_all_local_ips():
        origins.add(f"http://{host}")
        origins.add(f"https://{host}")
        for port in ports:
            origins.add(f"http://{host}:{port}")
            origins.add(f"https://{host}:{port}")

    return tuple(sorted(origins))


DEFAULT_CORS_ORIGINS = build_default_cors_origins()


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True)
    data_dir: Path = PROJECT_ROOT / "Limpieza/data/processed"
    model_path: Path = PROJECT_ROOT / "IA-Engine/Modelado/models/final_v2/random_forest_agrocebada_v2.joblib"
    cors_origins: tuple[str, ...] = DEFAULT_CORS_ORIGINS

    @field_validator("data_dir", "model_path", mode="before")
    @classmethod
    def absolute_path(cls, value):
        path = Path(value).expanduser()
        return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()

    @field_validator("cors_origins")
    @classmethod
    def explicit_origins(cls, origins):
        for origin in origins:
            parsed = urlsplit(origin)
            if (parsed.scheme not in {"http", "https"} or not parsed.hostname
                    or parsed.path or parsed.query or parsed.fragment
                    or parsed.username or parsed.password or "*" in origin):
                raise ValueError("CORS requiere orígenes HTTP(S) explícitos, sin rutas ni comodines")
        return origins

    @classmethod
    def from_env(cls):
        values = {**dotenv_values(PROJECT_ROOT / "Backend/.env"), **os.environ}
        options = {}
        for env, field in (("AGRO_DATA_DIR", "data_dir"), ("AGRO_MODEL_PATH", "model_path")):
            if values.get(env):
                options[field] = values[env]
        if "AGRO_CORS_ORIGINS" in values:
            raw = json.loads(values["AGRO_CORS_ORIGINS"])
            options["cors_origins"] = tuple(sorted(set(raw) | set(DEFAULT_CORS_ORIGINS)))
        return cls(**options)

