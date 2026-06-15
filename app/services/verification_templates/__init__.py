"""
Verification template registry.

Each entry maps a (standard, analysis_type) tuple to a function that returns
the built-in criteria + questions for that combination. Adding a new analysis
is one line in `_REGISTRY` plus a new template module.

Example future additions:
    from .iso26262 import fmea as iso26262_fmea
    _REGISTRY[("iso26262", "fmea")] = iso26262_fmea.get_criteria

    from .iso21448 import hara as iso21448_hara
    _REGISTRY[("iso21448", "hara")] = iso21448_hara.get_criteria
"""

from typing import Callable, Dict, Tuple, List
from app.models.verification_review import TemplateCriterion
from .iso26262 import hara as iso26262_hara


# (standard, analysis_type) → function returning the built-in criteria
_REGISTRY: Dict[Tuple[str, str], Callable[[], List[TemplateCriterion]]] = {
    ("iso26262", "hara"): iso26262_hara.get_criteria,
}


class TemplateNotFoundError(Exception):
    """Raised when no template exists for the requested (standard, analysis_type)."""
    pass


def get_template(standard: str, analysis_type: str) -> List[TemplateCriterion]:
    """
    Returns the built-in criteria for the given (standard, analysis_type).
    Raises TemplateNotFoundError if no template is registered.
    """
    key = (standard, analysis_type)
    if key not in _REGISTRY:
        raise TemplateNotFoundError(
            f"No verification template registered for standard={standard!r}, "
            f"analysis_type={analysis_type!r}"
        )
    return _REGISTRY[key]()


def list_supported() -> List[Tuple[str, str]]:
    """Returns all currently supported (standard, analysis_type) pairs."""
    return list(_REGISTRY.keys())