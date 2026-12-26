"""DOTA v1.0 oriented bounding-box learning workflow."""
from .annotations import CLASSES, CLASS_TO_ID, Annotation, parse_dota
__all__ = ["CLASSES", "CLASS_TO_ID", "Annotation", "parse_dota"]
