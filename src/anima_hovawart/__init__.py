"""ANIMA HOVAWART — Wave 10 WARDOG Module.

Paper: SafeLand: Safe Autonomous Landing with Bayesian Semantic Mapping
ArXiv: 2603.17430
"""
from .version import __version__
from .config import load_config
from .pipeline import SafeLandPipeline
