# app/evaluator/data_loaders/fmea.py

"""
Data loader — fetches FMEA documents from `fmea_db.analyses` and assembles
the row-shaped payloads for whole_document, per_row, and per_component scopes.

Storage shape (confirmed from fmea-backend/app/models/fmea.py + analysis_repo.py)
---------------------------------------------------------------------------
The `fmea_db.analyses` collection holds one document per FMEA. Key fields:

    _id              ObjectId
    projectId        ObjectId          (NOT a string — repo uses ObjectId())
    name             str
    fmeaType         "system"|"hw"|"sw"  (legacy docs may lack this — default to "system")
    status           "draft"|"in_progress"|"in_review"|"completed"
    template         { id, name, columns: [...] }    or None
    architecture     { diagram?, components: [...] } or None
    effects          { systemEffects: [...], safetyMeasures: [...] } or None
    formSheet        { generated, components: [...], generatedAt?, ...hashes }
    assumptions      [ { assumptionId, description, createdAt } ]
    metrics          dict or None
    formSheetGeneratedAt  datetime or None
    createdAt        datetime
    updatedAt        datetime
    version          int

    # Verify-pipeline state (irrelevant to verification review, ignored here)
    lastVerifiedAt, lastVerifiedBy, lastVerifyResult, needsReverification

Form sheet nesting (all camelCase):

    formSheet.components[]
        id, componentId, componentName, componentType, componentTypeId
        failureModes[]
            id, failureMode (text), name, failureModeDescription
            effects[]
                id, systemEffectId, severity, severityRationale
                causes[]
                    id, description, name, occurrence, designPreventionControl
                    detectionControls[]
                        id, rowNumber, name, safetyMeasureIds[],
                        detectability, detectabilityRationale,
                        rpn, actionPriority, status, recommendedAction,
                        comments[], customData,
                        changeLog[], changeLogReviewedAt

What the loader emits (vs. what's stored)
-----------------------------------------
The LLM prompt for ISO 26262 FMEA questions cares about:
    - Document metadata + assumptions     (for F-1.x, F-4.x, F-5.x)
    - Architecture components             (for F-2.1, F-2.4 element interactions)
    - System effects + safety measures    (for F-1.3, F-2.2 mitigation)
    - Form sheet rows (slim projection)   (for F-1.2, F-2.x, F-3.x)
    - Aggregate counts                    (for quick reasoning)

The loader DOES NOT include:
    - Architecture diagram image data (described as boolean: hasDiagram)
    - Per-DC comments, changeLog, changeLogReviewedAt (audit trail; not
      LLM-visible content)
    - customData (template-custom columns; not part of ISO §8.4 questions)
    - Verify-pipeline state (lastVerifiedAt etc.)

Content hash for staleness
--------------------------
load_whole_document_row() computes a content_hash over the LLM-visible
payload with timestamp + audit fields stripped, same pattern as HARA's
loader. See app/evaluator/content_hash.py for the canonical hash function
(used unchanged for FMEA — it strips the same key set).

Peer rows for F-3.6 (chunk E)
-----------------------------
load_per_row_rows() attaches a `peers` dict to each row carrying three
indexes: by_system_effect, by_cause, by_safety_measures. These drive the
F-3.6 rating-consistency LLM prompt; other per-row questions ignore the
field. Peer projections carry only the dimension being compared (severity,
occurrence, or detectability + rationale) to keep prompt size focused.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from bson import ObjectId
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.evaluator.content_hash import compute_whole_document_content_hash


# ── Collection ────────────────────────────────────────────────────────────────

# Same collection name used by the FMEA backend's AnalysisRepository.
# Both backends share fmea_db; the FMEA backend writes here, the VR
# backend reads here.
COL_FMEA = "analyses"


# ── Errors ────────────────────────────────────────────────────────────────────

class FmeaNotFoundError(Exception):
    """Raised when the FMEA document for the given fmea_id can't be found."""
    pass


# ── Loader ────────────────────────────────────────────────────────────────────

class FmeaDataLoader:
    """
    Loads an FMEA document and projects it into LLM-visible row payloads.
    One instance per evaluation pass — caches the FMEA doc read so multiple
    verification questions during the same bulk eval share one DB read.

    Public interface
    ----------------
    load_whole_document_row() → dict
        Single row for whole-FMEA verdicts. Slim projection of metadata,
        architecture, effects, safety measures, assumptions, and a flat
        list of form-sheet rows. Carries content_hash for staleness.

    load_per_row_rows() → list[dict]
        One row per detection control in the form sheet. Each row is the
        full chain (Component → FM → Effect → Cause → DC) flattened into
        a single dict. Used by F-1.2, F-1.3, F-2.2, F-2.4, F-3.x.
        Each row carries `snapshot` for staleness diffing AND `peers` for
        F-3.6 rating-consistency comparison (chunk E).

    load_per_component_rows() → list[dict]
        One row per architecture component, with failure_mode summary.
        Used by F-2.1 (every component must have ≥1 failure mode).
        Each row carries `snapshot` for staleness diffing.
    """

    def __init__(self, db: AsyncIOMotorDatabase, fmea_id: str):
        self.db = db
        self.fmea_id = fmea_id

        # Cached reads
        self._fmea: Optional[Dict[str, Any]] = None

    # ── Primary fetcher (cached) ──────────────────────────────────────────────

    async def get_fmea(self) -> Dict[str, Any]:
        """
        Fetch the FMEA document by _id. Raises FmeaNotFoundError if the
        id is invalid or no document exists.
        """
        if self._fmea is not None:
            return self._fmea
        if not ObjectId.is_valid(self.fmea_id):
            raise FmeaNotFoundError(f"Invalid FMEA id: {self.fmea_id}")
        doc = await self.db[COL_FMEA].find_one({"_id": ObjectId(self.fmea_id)})
        if not doc:
            raise FmeaNotFoundError(f"FMEA not found: {self.fmea_id}")
        self._fmea = doc
        return doc

    # ── Row builders ─────────────────────────────────────────────────────────

    async def load_whole_document_row(self) -> Dict[str, Any]:
        """
        One synthetic row for the whole FMEA.

        Returns a dict carrying the LLM-visible payload for evaluating the
        whole_document FMEA verification questions, plus a content_hash for
        staleness detection. See module docstring for the full payload
        contract.
        """
        fmea = await self.get_fmea()

        # ── Document metadata (for F-4, F-5) ─────────────────────────────────
        # Legacy FMEAs (created before the fmeaType field existed) get
        # "system" here as the safety net — matches the FMEA backend's own
        # read-side default in AnalysisOut.
        fmea_type = fmea.get("fmeaType") or "system"

        # ── Template snapshot ────────────────────────────────────────────────
        # The FMEA snapshots its template at creation. We surface just the
        # name so F-5.1 (title) and F-4.x (document quality) questions can
        # reason about scope. Columns are not LLM-visible (they're a
        # frontend rendering concern).
        template = fmea.get("template") or {}
        template_name = template.get("name") if template else None

        # ── Architecture (for F-2.1, F-2.4) ──────────────────────────────────
        architecture = fmea.get("architecture") or {}
        arch_components_raw = architecture.get("components") or []
        arch_components = [_shape_arch_component(c) for c in arch_components_raw]
        has_diagram = bool((architecture.get("diagram") or {}).get("imageData"))

        # ── Effects (for F-1.3, F-2.2, F-2.4) ────────────────────────────────
        effects = fmea.get("effects") or {}
        system_effects = [
            _shape_system_effect(se)
            for se in (effects.get("systemEffects") or [])
        ]
        safety_measures = [
            _shape_safety_measure(sm)
            for sm in (effects.get("safetyMeasures") or [])
        ]

        # ── Assumptions (for context across many questions) ──────────────────
        assumptions = [
            _shape_assumption(a)
            for a in (fmea.get("assumptions") or [])
        ]

        # ── Form sheet (slim row projection for F-1.2, F-2.x, F-3.x) ─────────
        form_sheet = fmea.get("formSheet") or {}
        rows, fs_counts = _flatten_form_sheet(form_sheet)

        # ── Aggregate counts (for quick reasoning across all questions) ──────
        counts = {
            "architectureComponents": len(arch_components),
            "systemEffects":          len(system_effects),
            "safetyMeasures":         len(safety_measures),
            "assumptions":            len(assumptions),
            **fs_counts,
        }

        row = {
            # Identifiers / metadata
            "row_key_id":    None,                          # whole_document key
            "fmea_name":     fmea.get("name") or "",
            "fmea_type":     fmea_type,
            "status":        fmea.get("status") or "draft",
            "template_name": template_name,

            # Document metadata (for F-4 / F-5)
            "project_id":    str(fmea["projectId"]) if fmea.get("projectId") else None,
            "created_by":    fmea.get("createdBy"),
            "updated_by":    fmea.get("updatedBy"),
            "created_at":    fmea.get("createdAt"),
            "updated_at":    fmea.get("updatedAt"),
            "version":       fmea.get("version"),
            "form_sheet_generated_at": fmea.get("formSheetGeneratedAt"),
            "form_sheet_generated":    bool(form_sheet.get("generated")),
            "has_architecture_diagram": has_diagram,

            # Counts (every question reads these)
            "counts": counts,

            # Context (every question may consult)
            "assumptions":             assumptions,

            # Architecture (F-2.1, F-2.4)
            "architecture_components": arch_components,

            # Effects + safety measures (F-1.3, F-2.2, F-2.4)
            "system_effects":          system_effects,
            "safety_measures":         safety_measures,

            # Form sheet rows (F-1.2, F-2.x, F-3.x)
            "form_sheet_rows":         rows,

            # Staleness anchors. The whole_document snapshot dict is empty
            # because content_hash supersedes per-field comparison for this
            # scope. fmea_updated_at is the document-level timestamp the
            # evaluator passes through to result_service.upsert_result; the
            # service uses it as document_updated_at on the stored row.
            #
            # Field name kept generic — service.py's _load_rows_for_scope
            # falls back to `document_updated_at` if `hara_updated_at` is
            # absent. We emit both keys for clarity at the call site.
            "snapshot":            {},
            "hara_updated_at":     fmea.get("updatedAt"),    # legacy field name service.py reads first
            "document_updated_at": fmea.get("updatedAt"),    # explicit alias for clarity
        }

        # Compute the content hash AFTER assembly. The hash function strips
        # timestamp + audit fields (created_at, updated_at, created_by,
        # updated_by, project_id, hara_updated_at, content_hash) so routine
        # FMEA writes that don't change LLM-visible content don't flip the
        # hash. Note: content_hash.py's strip set also drops "hara_updated_at"
        # by name, so emitting both keys here doesn't hurt — the hash is
        # computed only over the meaningful content.
        row["content_hash"] = compute_whole_document_content_hash(row)
        return row

    async def load_per_row_rows(self) -> List[Dict[str, Any]]:
        """
        One row per detection control in the form sheet.

        Per-DC is the natural unit of FMEA analysis — every severity /
        occurrence / detectability / RPN / action_priority lives at this
        grain. Per-row rows let F-3.x quantitative questions reason about
        each row's ratings independently while still carrying the full
        Component → FM → Effect → Cause → DC chain as context.

        Row identification:
        - `row_key_id` = detection_control_id (UUID, globally unique
          within an FMEA per the form-sheet generator's uuid4 assignment)
        - `row_number` (1, 2, 3…) is also included for human display in
          the UI, but the row_key is built from the stable UUID rather
          than the position-sensitive row_number.

        Snapshot fields (used by staleness diffing):
        - componentName, failureMode, systemEffectId
        - severity, severityRationale
        - causeId, occurrence, designPreventionControl
        - safetyMeasureIds, detectability, detectabilityRationale
        - rpn, actionPriority
        Any of these changing on the live FMEA will mark the row stale.
        Audit fields (status, recommendedAction, comments) are NOT in
        the snapshot — they change frequently without affecting the
        LLM's verdict.

        Peers (chunk E):
        Each row also carries a `peers` dict with three projections:
        - by_system_effect: rows sharing this row's system_effect_id
          (drives F-3.6 severity-consistency comparison)
        - by_cause: rows sharing this row's cause_id
          (drives F-3.6 occurrence-consistency comparison)
        - by_safety_measures: rows sharing this row's safety_measure_ids
          set, order-insensitive
          (drives F-3.6 detectability-consistency comparison)
        Each peer entry carries ONLY the dimension being compared, not
        the full chain — keeps F-3.6 prompts focused.

        Returns an empty list if the form sheet hasn't been generated yet
        or has no detection controls.
        """
        fmea = await self.get_fmea()
        form_sheet = fmea.get("formSheet") or {}
        components = form_sheet.get("components") or []

        # Resolve system effect names so the row carries human-readable
        # context for the LLM rather than just UUIDs. Same for safety
        # measures.
        effects_block = fmea.get("effects") or {}
        system_effect_name_by_id = {
            se.get("id"): (se.get("title") or se.get("description") or "")
            for se in (effects_block.get("systemEffects") or [])
            if se.get("id")
        }
        safety_measure_name_by_id = {
            sm.get("id"): (sm.get("title") or sm.get("description") or "")
            for sm in (effects_block.get("safetyMeasures") or [])
            if sm.get("id")
        }

        rows: List[Dict[str, Any]] = []

        for comp in components:
            comp_id   = comp.get("id")
            comp_name = comp.get("componentName") or ""
            comp_type = comp.get("componentType") or ""

            for fm in (comp.get("failureModes") or []):
                fm_id   = fm.get("id")
                fm_text = fm.get("failureMode") or fm.get("name") or ""
                fm_desc = fm.get("failureModeDescription") or ""

                for eff in (fm.get("effects") or []):
                    eff_id             = eff.get("id")
                    system_effect_id   = eff.get("systemEffectId")
                    system_effect_name = system_effect_name_by_id.get(system_effect_id, "")
                    severity           = eff.get("severity")
                    severity_rationale = eff.get("severityRationale") or ""

                    for cause in (eff.get("causes") or []):
                        cause_id   = cause.get("id")
                        cause_desc = cause.get("description") or cause.get("name") or ""
                        occurrence = cause.get("occurrence")
                        dpc        = cause.get("designPreventionControl") or ""

                        for dc in (cause.get("detectionControls") or []):
                            dc_id   = dc.get("id")
                            if not dc_id:
                                # Defensive — every DC should have a UUID
                                # from the form-sheet generator. Skip
                                # malformed entries rather than crashing.
                                continue

                            sm_ids = list(dc.get("safetyMeasureIds") or [])
                            sm_names = [
                                safety_measure_name_by_id.get(sm_id, "")
                                for sm_id in sm_ids
                            ]

                            rows.append({
                                # Row key construction
                                "row_key_id":           dc_id,           # used by per_row_key()
                                "row_number":           dc.get("rowNumber"),

                                # FMEA-level context (chunk D: needed by F-3.1
                                # fmea_type guard in the prompt builder)
                                "fmea_type":            fmea.get("fmeaType") or "system",

                                # Identifiers (preserved for references[] in LLM output)
                                "component_id":         comp_id,
                                "failure_mode_id":      fm_id,
                                "effect_id":            eff_id,
                                "cause_id":             cause_id,
                                "detection_control_id": dc_id,

                                # Component
                                "component_name":       comp_name,
                                "component_type":       comp_type,

                                # Failure mode
                                "failure_mode":              fm_text,
                                "failure_mode_description":  fm_desc,

                                # Effect (severity comes from here)
                                "system_effect_id":     system_effect_id,
                                "system_effect_name":   system_effect_name,
                                "severity":             severity,
                                "severity_rationale":   severity_rationale,

                                # Cause (occurrence comes from here; DPC
                                # serves as the occurrence rationale per
                                # F-3.5 design decision — Cause has no
                                # explicit occurrence_rationale field)
                                "cause_description":         cause_desc,
                                "occurrence":                occurrence,
                                "design_prevention_control": dpc,

                                # Detection control (detectability comes from here)
                                "detection_control_name":    dc.get("name") or "",
                                "safety_measure_ids":        sm_ids,
                                "safety_measure_names":      sm_names,
                                "has_safety_measures":       len(sm_ids) > 0,
                                "detectability":             dc.get("detectability"),
                                "detectability_rationale":   dc.get("detectabilityRationale") or "",
                                "rpn":                       dc.get("rpn"),
                                "action_priority":           dc.get("actionPriority"),

                                # Audit (not snapshotted, but available to the
                                # LLM for context if relevant)
                                "status":              dc.get("status"),
                                "recommended_action":  dc.get("recommendedAction") or "",

                                # Snapshot — fields that flip staleness if they
                                # change. Mirrors what the LLM verdict depends on.
                                "snapshot": {
                                    "componentName":           comp_name,
                                    "failureMode":             fm_text,
                                    "systemEffectId":          system_effect_id,
                                    "severity":                severity,
                                    "severityRationale":       severity_rationale,
                                    "causeId":                 cause_id,
                                    "occurrence":              occurrence,
                                    "designPreventionControl": dpc,
                                    "safetyMeasureIds":        sm_ids,
                                    "detectability":           dc.get("detectability"),
                                    "detectabilityRationale":  dc.get("detectabilityRationale") or "",
                                    "rpn":                     dc.get("rpn"),
                                    "actionPriority":          dc.get("actionPriority"),
                                },
                            })

        # Sort by row_number (when present) so the evaluator processes rows
        # in the natural reading order of the form sheet. None rowNumbers
        # sort to the end.
        rows.sort(key=lambda r: (r.get("row_number") is None, r.get("row_number") or 0))

        # ── Peer computation for F-3.6 (rating consistency) ─────────────────
        #
        # Each row gets a `peers` dict with three lists — other rows that
        # share its system_effect_id, cause_id, or safety_measure_ids set.
        # F-3.6's prompt builder compares the current row's ratings against
        # these peers to detect inconsistencies. Other LLM per-row questions
        # carry the peer data but ignore it (a few extra bytes per row at
        # serialization time; no compute cost).
        #
        # Equality rules:
        #   - system_effect_id, cause_id: scalar id equality. Rows with
        #     null/empty id values are not peers (we don't pair null with null).
        #   - safety_measure_ids: order-insensitive set equality. Two rows
        #     with the same set of SM ids (in any order) are peers, INCLUDING
        #     two rows with empty sets — both signal "no safety measures",
        #     which is itself a meaningful equivalence class.
        _attach_peers_for_consistency(rows)

        return rows

    async def load_per_component_rows(self) -> List[Dict[str, Any]]:
        """
        One row per architecture component.

        Used by F-2.1 ("every component has ≥1 failure mode"). The row
        carries enough info for the deterministic check + a human-readable
        rationale: the component's identity, the count of failure modes
        attached to it in the form sheet, and the failure mode names for
        the rationale.

        Why this is a separate scope rather than per_row aggregation:
            - Granularity matches the question (one verdict per component)
            - The check is deterministic (presence of failure modes) and
              doesn't need the full DC-level chain
            - A component with no failure modes produces ZERO per_row
              rows, so per_row aggregation can't detect them. per_component
              iterates `architecture.components` directly.

        Row identification:
        - `row_key_id` = component_id (UUID from architecture.components[].id)

        Snapshot fields:
        - componentName, componentType
        - failureModesCount

        Returns one row per component in `architecture.components`. Empty
        list if architecture has not been configured.
        """
        fmea = await self.get_fmea()
        architecture = fmea.get("architecture") or {}
        arch_components = architecture.get("components") or []

        # Build a quick lookup: component_id → list of failure mode names
        # from the form sheet. Components that have no form-sheet entry
        # (e.g. added to architecture after form sheet was last generated)
        # will show 0 failure modes — exactly the case F-2.1 is designed
        # to catch.
        form_sheet = fmea.get("formSheet") or {}
        fs_components = form_sheet.get("components") or []
        failure_modes_by_comp: Dict[str, List[str]] = {}
        for fs_comp in fs_components:
            comp_id = fs_comp.get("componentId")
            if not comp_id:
                continue
            fm_names: List[str] = []
            for fm in (fs_comp.get("failureModes") or []):
                fm_text = fm.get("failureMode") or fm.get("name") or ""
                if fm_text:
                    fm_names.append(fm_text)
            failure_modes_by_comp[comp_id] = fm_names

        rows: List[Dict[str, Any]] = []
        for comp in arch_components:
            comp_id = comp.get("id")
            if not comp_id:
                continue

            comp_name = comp.get("componentName") or ""
            comp_type = comp.get("componentType") or ""

            fm_names  = failure_modes_by_comp.get(comp_id, [])
            fm_count  = len(fm_names)

            rows.append({
                # Row key construction
                "row_key_id":     comp_id,                 # used by component_key()

                # Identifiers
                "component_id":   comp_id,

                # Component fields
                "component_name": comp_name,
                "component_type": comp_type,
                "function_name":  comp.get("functionName"),

                # Failure mode summary (the only thing F-2.1 needs)
                "failure_modes_count": fm_count,
                "failure_mode_names":  fm_names,
                "has_failure_modes":   fm_count > 0,

                # Snapshot — flips staleness when the component is renamed,
                # retyped, or its FM count changes.
                "snapshot": {
                    "componentName":     comp_name,
                    "componentType":     comp_type,
                    "failureModesCount": fm_count,
                },
            })

        # Sort by component_name for stable display order
        rows.sort(key=lambda r: r.get("component_name") or "")
        return rows


# ── Shaping helpers (flatten Mongo docs → LLM-visible projections) ────────────

def _shape_arch_component(c: Dict[str, Any]) -> Dict[str, Any]:
    """
    Slim architecture component projection.

    Includes only fields the LLM needs to reason about element interactions
    and the item being analysed. Drops `componentTypeId` (internal FK),
    `hasWarning` (UI state), and the raw signal dict shapes (we surface
    just the signal names).
    """
    return {
        "id":                c.get("id"),
        "name":              c.get("componentName") or "",
        "type":              c.get("componentType") or "",
        "function_name":     c.get("functionName"),
        "malfunction_types": list(c.get("malfunctionTypes") or []),
        "inputs":            [s.get("name") for s in (c.get("inputs") or []) if s.get("name")],
        "outputs":           [s.get("name") for s in (c.get("outputs") or []) if s.get("name")],
    }


def _shape_system_effect(se: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id":          se.get("id"),
        "title":       se.get("title") or "",
        "description": se.get("description") or "",
    }


def _shape_safety_measure(sm: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id":          sm.get("id"),
        "title":       sm.get("title") or "",
        "description": sm.get("description") or "",
    }


def _shape_assumption(a: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "assumption_id": a.get("assumptionId") or "",
        "description":   a.get("description") or "",
    }


def _flatten_form_sheet(
    form_sheet: Dict[str, Any],
) -> tuple[List[Dict[str, Any]], Dict[str, int]]:
    """
    Flatten the nested form sheet (Component → FailureMode → Effect →
    Cause → DetectionControl) into a list of slim row dicts, one per
    detection control.

    Why per-DC rows: the DC is the natural unit of FMEA analysis — every
    severity / occurrence / detectability / RPN lives at this grain.
    Per-DC rows let F-3.x quantitative questions cross-reference values
    without re-traversing the nested structure.

    Returns:
        (rows, counts) where counts has:
            formSheetComponents          — top-level component count
            failureModes                 — total failure modes
            effects                      — total effects (sum across FMs)
            causes                       — total causes
            detectionControls            — total DCs (== len(rows))
            detectionControlsWithSafetyMeasures  — DCs that have ≥1 SM ref
            highestRpn                   — max RPN across all DCs (None if no DCs)
            criticalDetectionControls    — count of DCs with rpn > 200
    """
    components = form_sheet.get("components") or []

    rows: List[Dict[str, Any]] = []
    n_components = len(components)
    n_failure_modes = 0
    n_effects = 0
    n_causes = 0
    n_dcs_with_sm = 0
    rpn_values: List[int] = []
    n_critical = 0

    for comp in components:
        comp_name = comp.get("componentName") or ""
        comp_type = comp.get("componentType") or ""
        comp_id = comp.get("id")

        failure_modes = comp.get("failureModes") or []
        n_failure_modes += len(failure_modes)

        for fm in failure_modes:
            fm_text = fm.get("failureMode") or fm.get("name") or ""
            fm_desc = fm.get("failureModeDescription") or ""
            fm_id = fm.get("id")

            eff_list = fm.get("effects") or []
            n_effects += len(eff_list)

            for eff in eff_list:
                eff_id = eff.get("id")
                system_effect_id = eff.get("systemEffectId")
                severity = eff.get("severity")
                severity_rationale = eff.get("severityRationale") or ""

                causes = eff.get("causes") or []
                n_causes += len(causes)

                for cause in causes:
                    cause_id = cause.get("id")
                    cause_desc = cause.get("description") or cause.get("name") or ""
                    occurrence = cause.get("occurrence")
                    dpc = cause.get("designPreventionControl") or ""

                    dcs = cause.get("detectionControls") or []

                    for dc in dcs:
                        sm_ids = list(dc.get("safetyMeasureIds") or [])
                        has_sm = len(sm_ids) > 0
                        if has_sm:
                            n_dcs_with_sm += 1

                        rpn = dc.get("rpn")
                        if isinstance(rpn, (int, float)):
                            rpn_values.append(int(rpn))
                            if rpn > 200:
                                n_critical += 1

                        rows.append({
                            # Identifiers — keep IDs so the LLM can cite them
                            # via the references array (component, failure_mode,
                            # effect, cause, detection_control entity types).
                            "component_id":          comp_id,
                            "failure_mode_id":       fm_id,
                            "effect_id":             eff_id,
                            "cause_id":              cause_id,
                            "detection_control_id":  dc.get("id"),
                            "row_number":            dc.get("rowNumber"),

                            # Component
                            "component_name":        comp_name,
                            "component_type":        comp_type,

                            # Failure mode
                            "failure_mode":          fm_text,
                            "failure_mode_description": fm_desc,

                            # Effect
                            "system_effect_id":      system_effect_id,
                            "severity":              severity,
                            "severity_rationale":    severity_rationale,

                            # Cause
                            "cause_description":         cause_desc,
                            "occurrence":                occurrence,
                            "design_prevention_control": dpc,

                            # Detection control
                            "detection_control_name":    dc.get("name") or "",
                            "safety_measure_ids":        sm_ids,
                            "has_safety_measures":       has_sm,
                            "detectability":             dc.get("detectability"),
                            "detectability_rationale":   dc.get("detectabilityRationale") or "",
                            "rpn":                       rpn,
                            "action_priority":           dc.get("actionPriority"),
                            "status":                    dc.get("status"),
                            "recommended_action":        dc.get("recommendedAction") or "",
                        })

    counts = {
        "formSheetComponents":                  n_components,
        "failureModes":                         n_failure_modes,
        "effects":                              n_effects,
        "causes":                               n_causes,
        "detectionControls":                    len(rows),
        "detectionControlsWithSafetyMeasures":  n_dcs_with_sm,
        "detectionControlsWithoutSafetyMeasures": len(rows) - n_dcs_with_sm,
        "highestRpn":                           max(rpn_values) if rpn_values else None,
        "criticalDetectionControls":            n_critical,
    }

    return rows, counts


# ── Peer computation for F-3.6 (rating consistency) ──────────────────────────

def _attach_peers_for_consistency(rows: List[Dict[str, Any]]) -> None:
    """
    Mutate each row in `rows` to add a `peers` dict with the rows it
    should be compared against for F-3.6 rating consistency.

    Three peer dimensions:
      - by_system_effect: rows with the same system_effect_id
                          (drives severity comparison)
      - by_cause:         rows with the same cause_id
                          (drives occurrence comparison)
      - by_safety_measures: rows with the same set of safety_measure_ids
                          (drives detectability comparison)

    Each row is excluded from its own peer lists (a row isn't its own peer).
    Each peer entry carries ONLY the fields relevant to the comparison
    dimension — system_effect peers carry severity, cause peers carry
    occurrence, safety_measure peers carry detectability. This keeps the
    F-3.6 prompt focused and avoids ballooning token usage.

    No-peer rows (rows whose system_effect_id, cause_id, or
    safety_measure_ids are unique in the FMEA) get empty lists in the
    corresponding peer dimension — the prompt builder treats empty peer
    lists as "no peers to compare against, this dimension passes."
    """
    # Build three indexes from row identity → list of row references.
    # We index by row's identifying field then filter `self` out at
    # attachment time.
    by_se: Dict[str, List[Dict[str, Any]]]    = {}
    by_cause: Dict[str, List[Dict[str, Any]]] = {}
    # Safety measures: key by a tuple of sorted ids (or the empty tuple).
    by_sm: Dict[tuple, List[Dict[str, Any]]]  = {}

    for r in rows:
        se_id = r.get("system_effect_id")
        if se_id:
            by_se.setdefault(se_id, []).append(r)

        cause_id = r.get("cause_id")
        if cause_id:
            by_cause.setdefault(cause_id, []).append(r)

        # Empty list → empty tuple; non-empty → sorted tuple for set equality
        sm_key = tuple(sorted(r.get("safety_measure_ids") or []))
        by_sm.setdefault(sm_key, []).append(r)

    # Attach per-row peer lists. We project peers down to minimal shape
    # per dimension to keep prompt size focused.
    for r in rows:
        own_dc_id = r.get("detection_control_id")

        # by_system_effect → severity comparison
        se_id = r.get("system_effect_id")
        se_peers_raw = by_se.get(se_id, []) if se_id else []
        se_peers = [
            _project_for_severity(p)
            for p in se_peers_raw
            if p.get("detection_control_id") != own_dc_id
        ]

        # by_cause → occurrence comparison
        cause_id = r.get("cause_id")
        cause_peers_raw = by_cause.get(cause_id, []) if cause_id else []
        cause_peers = [
            _project_for_occurrence(p)
            for p in cause_peers_raw
            if p.get("detection_control_id") != own_dc_id
        ]

        # by_safety_measures → detectability comparison
        sm_key = tuple(sorted(r.get("safety_measure_ids") or []))
        sm_peers_raw = by_sm.get(sm_key, [])
        sm_peers = [
            _project_for_detectability(p)
            for p in sm_peers_raw
            if p.get("detection_control_id") != own_dc_id
        ]

        r["peers"] = {
            "by_system_effect":   se_peers,
            "by_cause":           cause_peers,
            "by_safety_measures": sm_peers,
        }


def _project_for_severity(r: Dict[str, Any]) -> Dict[str, Any]:
    """Peer projection for severity-dimension comparison."""
    return {
        "row_number":         r.get("row_number"),
        "detection_control_id": r.get("detection_control_id"),
        "component_name":     r.get("component_name") or "",
        "failure_mode":       r.get("failure_mode") or "",
        "severity":           r.get("severity"),
        "severity_rationale": r.get("severity_rationale") or "",
    }


def _project_for_occurrence(r: Dict[str, Any]) -> Dict[str, Any]:
    """Peer projection for occurrence-dimension comparison."""
    return {
        "row_number":                r.get("row_number"),
        "detection_control_id":      r.get("detection_control_id"),
        "component_name":            r.get("component_name") or "",
        "failure_mode":              r.get("failure_mode") or "",
        "occurrence":                r.get("occurrence"),
        "design_prevention_control": r.get("design_prevention_control") or "",
    }


def _project_for_detectability(r: Dict[str, Any]) -> Dict[str, Any]:
    """Peer projection for detectability-dimension comparison."""
    return {
        "row_number":              r.get("row_number"),
        "detection_control_id":    r.get("detection_control_id"),
        "component_name":          r.get("component_name") or "",
        "failure_mode":            r.get("failure_mode") or "",
        "detectability":           r.get("detectability"),
        "detectability_rationale": r.get("detectability_rationale") or "",
    }