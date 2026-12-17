"""objmatch: find a 3D object model in a video and estimate its 6-DoF pose per frame,
and register 3D reconstructions to each other."""
from .matcher import MatchResult, ObjectMatcher
from .model import ObjectModel, build_model

__all__ = ["MatchResult", "ObjectMatcher", "ObjectModel", "build_model"]
__version__ = "1.0.0"
