# app/services/verification_templates/__init__.py

"""
Verification template registry.

Each entry maps a (standard, analysis_type) tuple to a function that returns
the built-in criteria + questions for that combination. Adding a new analysis
is one line in `_REGISTRY` plus a new template module.

Per-analysis parameters
-----------------------
Some analyses need extra context to choose the right criteria. FMEA, for
example, has three variants (System / HW / SW) with different judgement
bullets per ISO 26262 question; the FMEA template builder takes a
`fmea_type` argument and the service layer resolves it from the FMEA
document at review-create time.

To support this without breaking analyses that take no extra args (HARA),
the registry callable signature is variadic — `Callable[..., List[...]]` —
and `get_template` forwards **kwargs to the registered function. HARA's
`get_criteria()` ignores kwargs (it has none to ignore); FMEA's
`get_criteria(fmea_type)` consumes the kwarg it needs.

Example future additions:
    from .iso21448 import hara as iso21448_hara
    _REGISTRY[("iso21448", "hara")] = iso21448_hara.get_criteria

    from .iso12100 import hazop as iso12100_hazop
    _REGISTRY[("iso12100", "hazop")] = iso12100_hazop.get_criteria
"""

from typing import Any, Callable, Dict, List, Tuple

from app.models.verification_review import TemplateCriterion
from .iso26262.hara import hara as iso26262_hara
from .iso26262.fmea import fmea as iso26262_fmea


# (standard, analysis_type) → function returning the built-in criteria.
#
# The callable signature is intentionally permissive (`Callable[..., ...]`)
# because individual templates may need extra parameters (e.g. fmea_type for
# FMEA). `get_template` forwards **kwargs to the registered function; each
# template ignores or consumes them as appropriate.
_REGISTRY: Dict[Tuple[str, str], Callable[..., List[TemplateCriterion]]] = {
    ("iso26262", "hara"): iso26262_hara.get_criteria,
    ("iso26262", "fmea"): iso26262_fmea.get_criteria,
}


class TemplateNotFoundError(Exception):
    """Raised when no template exists for the requested (standard, analysis_type)."""
    pass


def get_template(
    standard: str,
    analysis_type: str,
    **kwargs: Any,
) -> List[TemplateCriterion]:
    """
    Returns the built-in criteria for the given (standard, analysis_type).

    Extra kwargs are forwarded to the registered template function. Callers
    must pass any per-analysis parameters the template requires:
        - HARA: no extra kwargs needed
        - FMEA: requires `fmea_type` ("system" | "hw" | "sw")

    Raises TemplateNotFoundError if no template is registered for the
    (standard, analysis_type) pair. Raises ValueError (from the template
    itself) if a required kwarg is missing or invalid.
    """
    key = (standard, analysis_type)
    if key not in _REGISTRY:
        raise TemplateNotFoundError(
            f"No verification template registered for standard={standard!r}, "
            f"analysis_type={analysis_type!r}"
        )
    return _REGISTRY[key](**kwargs)


def list_supported() -> List[Tuple[str, str]]:
    """Returns all currently supported (standard, analysis_type) pairs."""
    return list(_REGISTRY.keys())