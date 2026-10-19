"""Read-only inspection. Run from the project root: python Backend/scripts/inspect_data.py."""
import json
import math
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

root = Path(__file__).resolve().parents[2]
data = root / "Limpieza/data/processed"
frame = pd.read_parquet(data / "master_features_agrocebada_2025.parquet")
geo = json.loads((data / "parcelas_metadata.geojson").read_text(encoding="utf-8"))
positions = [point for feature in geo["features"] for ring in feature["geometry"]["coordinates"] for point in ring]
by_id = {f["properties"]["ID_POLIGONO"]: f for f in geo["features"]}
mismatches = []
for row in frame.to_dict(orient="records"):
    attributes = by_id[row["ID_POLIGONO"]]["properties"]
    for name, value in row.items():
        other = attributes.get(name)
        equal = (other is None) if pd.isna(value) else (
            math.isclose(value, other, rel_tol=1e-12, abs_tol=1e-12)
            if isinstance(value, float) and isinstance(other, (int, float)) else value == other)
        if not equal:
            mismatches.append({"id": row["ID_POLIGONO"], "column": name})
report = {
    "files": sorted(p.name for p in data.iterdir() if p.is_file()),
    "shape": list(frame.shape),
    "columns": {field.name: str(field.type) for field in pq.read_schema(data / "master_features_agrocebada_2025.parquet")},
    "nulls": {k: int(v) for k, v in frame.isna().sum().items()},
    "duplicates": int(frame.ID_POLIGONO.duplicated().sum()),
    "partitions": {str(name): {"rows": len(group), "observed_targets": int(group.RENDIMIENTO_T_HA.notna().sum())}
                   for name, group in frame.groupby("CONJUNTO")},
    "geojson": {"type": geo["type"], "crs": geo.get("crs"), "features": len(geo["features"]),
                "geometry_types": sorted({f["geometry"]["type"] for f in geo["features"]}),
                "position_dimensions": sorted({len(p) for p in positions}),
                "z_values": sorted({p[2] for p in positions}),
                "matching_ids": set(frame.ID_POLIGONO) == set(by_id),
                "attribute_mismatches": mismatches},
}
print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
