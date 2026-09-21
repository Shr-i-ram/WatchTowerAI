"""
Spatial Estimation Module — UniDepth V2 based distance and size estimation.

Provides metric depth estimation for detected people and objects,
yielding estimated distance from camera and approximate visible physical dimensions.
"""

from .depth_estimator import UniDepthEstimator
from .size_calculator import SpatialCalculator
from .visualization import draw_spatial_info

__all__ = ["UniDepthEstimator", "SpatialCalculator", "draw_spatial_info"]
