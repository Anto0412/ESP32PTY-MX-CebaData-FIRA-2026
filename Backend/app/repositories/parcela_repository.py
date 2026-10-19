"""Read-only snapshot loaded once by application lifespan."""
import json
from pathlib import Path

import pandas as pd
from pydantic import TypeAdapter

from ..schemas.parcela import Parcela, ParcelaDetalle, Polygon


class DataUnavailable(Exception):
    pass


class ParcelaRepository:
    def __init__(self, data_dir: Path):
        frame = pd.read_parquet(data_dir / "master_features_agrocebada_2025.parquet")
        expected = set(Parcela.model_fields)
        if set(frame.columns) != expected:
            raise ValueError("Las columnas del Parquet no coinciden con el contrato inspeccionado")
        # Preserve float64 precision; convert only missing cells to JSON-compatible None.
        records = frame.astype(object).where(frame.notna(), None).to_dict(orient="records")
        parcels = TypeAdapter(list[Parcela]).validate_python(records)
        if not parcels or len({p.ID_POLIGONO for p in parcels}) != len(parcels):
            raise ValueError("Dataset vacío o IDs duplicados")
        for parcela in parcels:
            has_target = parcela.RENDIMIENTO_T_HA is not None
            if has_target != (parcela.CONJUNTO == "ENTRENAMIENTO"):
                raise ValueError("Partición y disponibilidad del rendimiento inconsistentes")
        geo = json.loads((data_dir / "parcelas_metadata.geojson").read_text(encoding="utf-8"))
        if geo.get("type") != "FeatureCollection":
            raise ValueError("Se esperaba una FeatureCollection")
        crs = geo.get("crs", {}).get("properties", {}).get("name")
        if crs not in (None, "urn:ogc:def:crs:OGC:1.3:CRS84", "urn:ogc:def:crs:EPSG::4326"):
            raise ValueError("Se requieren coordenadas geográficas WGS84")
        geometries = {}
        geo_properties = {}
        for feature in geo["features"]:
            if feature.get("type") != "Feature":
                raise ValueError("Elemento GeoJSON inválido")
            attributes = Parcela.model_validate(feature["properties"])
            identifier = attributes.ID_POLIGONO
            if identifier in geometries:
                raise ValueError("ID duplicado en GeoJSON")
            geometry = Polygon.model_validate(feature["geometry"])
            if not geometry.coordinates:
                raise ValueError("Polígono vacío")
            for ring in geometry.coordinates:
                if len(ring) < 4 or ring[0] != ring[-1]:
                    raise ValueError("Anillo de polígono inválido")
                if any(not (-180 <= lon <= 180 and -90 <= lat <= 90) for lon, lat, _ in ring):
                    raise ValueError("Coordenadas fuera de WGS84")
            geometries[identifier] = geometry
            geo_properties[identifier] = attributes
        if set(geometries) != {p.ID_POLIGONO for p in parcels}:
            raise ValueError("IDs diferentes entre Parquet y GeoJSON")
        # Parquet is authoritative for attributes. Check partition/location consistency.
        for p in parcels:
            other = geo_properties[p.ID_POLIGONO]
            if (p.CONJUNTO, p.Estado, p.Municipio) != (other.CONJUNTO, other.Estado, other.Municipio):
                raise ValueError("Metadatos incompatibles entre Parquet y GeoJSON")
        self._parcels = {p.ID_POLIGONO: p for p in sorted(parcels, key=lambda p: p.ID_POLIGONO)}
        self._geometries = geometries
        self._raw_geojson = geo
        self.estados = frozenset(p.Estado for p in parcels)
        self.municipios = frozenset(p.Municipio for p in parcels)

    def geojson(self):
        return self._raw_geojson

    def list(self, estado=None, municipio=None, conjunto=None):
        return [p for p in self._parcels.values()
                if (estado is None or p.Estado == estado)
                and (municipio is None or p.Municipio == municipio)
                and (conjunto is None or p.CONJUNTO == conjunto)]

    def get(self, identifier):
        parcela = self._parcels.get(identifier)
        if parcela is None:
            return None
        return ParcelaDetalle(**parcela.model_dump(), geometry=self._geometries[identifier].model_copy(deep=True))
