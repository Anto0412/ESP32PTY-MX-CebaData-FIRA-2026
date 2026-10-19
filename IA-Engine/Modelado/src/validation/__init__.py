"""
Validación cruzada espacial para prevención de fuga de datos geográficos.
"""
from src.validation.spatial_cv import SpatialGroupKFold, evaluate_spatial_cv

__all__ = ["SpatialGroupKFold", "evaluate_spatial_cv"]
