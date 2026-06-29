"""
FMEA-scope prompt builders.

Modules:
    whole_document  — one verdict per FMEA (F-1.1, F-1.6, F-1.7, F-2.3,
                      F-4.x, F-5.x)
    per_row         — one verdict per detection control row (F-1.3, F-2.2,
                      F-3.1, F-3.2, F-3.6)

Per-component builder lives in fmea_deterministic_checks (F-2.1 is
deterministic, no LLM call), so no per_component prompt module exists.
"""

from . import whole_document, per_row

__all__ = ["whole_document", "per_row"]