"""AICrops research package.

Core modules deliberately avoid optional Earth Engine, geospatial, and deep-learning
imports so configuration and validation are usable in a minimal CPU environment.
"""

from .config import ConfigurationError, ProjectConfig, load_config

__all__ = ["ConfigurationError", "ProjectConfig", "load_config"]
