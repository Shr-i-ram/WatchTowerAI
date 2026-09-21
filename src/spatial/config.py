"""
Spatial estimation configuration.

All configurable parameters for UniDepth V2-based distance and size estimation
are centralized here.
"""

# UniDepth V2 model identifier (HuggingFace)
UNIDEPTH_MODEL = "lpiccinelli/unidepth-v2-vits14"

# How often to run spatial inference (every N frames)
# Higher = less GPU load but less responsive distance estimates
SPATIAL_INFERENCE_INTERVAL = 12

# Whether to run spatial estimation on YOLOE objects
SPATIAL_FOR_OBJECTS = True

# Whether to run spatial estimation on tracked people
SPATIAL_FOR_PERSONS = True
