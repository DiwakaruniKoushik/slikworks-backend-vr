# app/evaluator/data_loaders/__init__.py

"""
Data loaders by analysis type.

Each loader fetches the analysis's MongoDB collections and assembles
row-shaped payloads keyed by scope. The loader is the only place that
knows the storage shape — once data leaves a loader it's plain dicts
that prompt builders and staleness comparisons consume.

The evaluator service picks one based on `review.analysis_type`
(see app/evaluator/service.py::_get_loader).
"""

from .hara import HaraDataLoader, HaraNotFoundError
from .fmea import FmeaDataLoader, FmeaNotFoundError

__all__ = [
    "HaraDataLoader",
    "HaraNotFoundError",
    "FmeaDataLoader",
    "FmeaNotFoundError",
]