# app/evaluator/data_loader.py

"""
Data loader — fetches HARA entities from `fmea_db` and assembles row-shaped
payloads for each scope.

The loader returns plain dicts (no Pydantic) because prompt builders need
flexibility to shape the payload as they see fit. Each row carries
everything the prompt needs plus the snapshot fields used for staleness.

Schema confirmed against actual database documents:
- `hara_studies._id` is an ObjectId; child collections reference it as
  `hara_study_id` (string).
- `hara_hazards.hazard_id` is human-readable ("H001"); `_id` is a Mongo
  ObjectId. Every hazard carries `source_hazop_study_id` linking it
  to the HAZOP it was derived from.
- `hara_operating_scenarios.operating_scenario_id` is human-readable
  ("OS1"); `_id` is a Mongo ObjectId.
- `hara_risk_assessments.hazard_id` is human-readable.
- `hara_risk_assessments.scenario_id` is the SCENARIO'S Mongo ObjectId
  (NOT "OS1"). We resolve through the scenarios map.
- Safety goals are NOT a separate collection; they're inlined on every
  risk assessment as `safety_goal_id`, `safety_goal`, `safe_state`.
  We dedup by `safety_goal_id` to build the safety-goal list.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from bson import ObjectId
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.evaluator.content_hash import compute_whole_document_content_hash


# ── Collection names (confirmed from existing HARA backend code) ──────────────

COL_HARA            = "hara_studies"
COL_HAZARDS         = "hara_hazards"
COL_SCENARIOS       = "hara_operating_scenarios"
COL_MAPPINGS        = "hara_mappings"
COL_ASSESSMENTS     = "hara_risk_assessments"
COL_VEHICLE_INFO    = "hara_vehicle_info"


# ── Errors ────────────────────────────────────────────────────────────────────

class HaraNotFoundError(Exception):
    pass


# ── Loader ────────────────────────────────────────────────────────────────────

class HaraDataLoader:
    """
    Loads HARA entities by scope. One instance per evaluation pass — caches
    its reads internally so the same collection is only hit once per pass.
    """

    def __init__(self, db: AsyncIOMotorDatabase, hara_id: str):
        self.db = db
        self.hara_id = hara_id

        # Cached reads
        self._hara: Optional[Dict[str, Any]] = None
        self._hazards: Optional[List[Dict[str, Any]]] = None
        self._scenarios: Optional[List[Dict[str, Any]]] = None
        self._scenario_by_oid: Optional[Dict[str, Dict[str, Any]]] = None
        self._mappings: Optional[List[Dict[str, Any]]] = None
        self._assessments: Optional[List[Dict[str, Any]]] = None
        self._vehicle_info: Optional[Dict[str, Any]] = None

    # ── Primary fetchers (idempotent, cached) ────────────────────────────────

    async def get_hara(self) -> Dict[str, Any]:
        if self._hara is not None:
            return self._hara
        if not ObjectId.is_valid(self.hara_id):
            raise HaraNotFoundError(f"Invalid HARA id: {self.hara_id}")
        doc = await self.db[COL_HARA].find_one({"_id": ObjectId(self.hara_id)})
        if not doc:
            raise HaraNotFoundError(f"HARA not found: {self.hara_id}")
        self._hara = doc
        return doc

    async def get_hazards(self) -> List[Dict[str, Any]]:
        if self._hazards is not None:
            return self._hazards
        cursor = self.db[COL_HAZARDS].find({"hara_study_id": self.hara_id})
        docs = await cursor.to_list(length=None)
        # Sort by hazard_id ascending (H001, H002, ...)
        docs.sort(key=lambda d: d.get("hazard_id", ""))
        self._hazards = docs
        return docs

    async def get_scenarios(self) -> List[Dict[str, Any]]:
        if self._scenarios is not None:
            return self._scenarios
        cursor = self.db[COL_SCENARIOS].find({"hara_study_id": self.hara_id})
        docs = await cursor.to_list(length=None)
        docs.sort(key=lambda d: d.get("operating_scenario_id", ""))
        self._scenarios = docs
        return docs

    async def get_scenario_by_oid(self) -> Dict[str, Dict[str, Any]]:
        """
        Return scenarios keyed by their Mongo `_id` (stringified). Used to
        resolve `hara_risk_assessments.scenario_id` (an ObjectId-as-string)
        to a scenario document.
        """
        if self._scenario_by_oid is not None:
            return self._scenario_by_oid
        scenarios = await self.get_scenarios()
        self._scenario_by_oid = {str(s["_id"]): s for s in scenarios}
        return self._scenario_by_oid

    async def get_mappings(self) -> List[Dict[str, Any]]:
        if self._mappings is not None:
            return self._mappings
        cursor = self.db[COL_MAPPINGS].find({"hara_study_id": self.hara_id})
        docs = await cursor.to_list(length=None)
        self._mappings = docs
        return docs

    async def get_assessments(self) -> List[Dict[str, Any]]:
        if self._assessments is not None:
            return self._assessments
        cursor = self.db[COL_ASSESSMENTS].find({"hara_study_id": self.hara_id})
        docs = await cursor.to_list(length=None)
        self._assessments = docs
        return docs

    async def get_vehicle_info(self) -> Optional[Dict[str, Any]]:
        if self._vehicle_info is not None:
            return self._vehicle_info
        doc = await self.db[COL_VEHICLE_INFO].find_one({"hara_study_id": self.hara_id})
        self._vehicle_info = doc
        return doc

    # ── Row builders (one per scope) ─────────────────────────────────────────

    async def load_per_hazard_rows(self) -> List[Dict[str, Any]]:
        """
        One row per hazard. Each row carries hazard fields + the list of
        scenarios linked to it via hara_mappings, so the prompt can describe
        the full context.

        Note: `hara_mappings.operating_scenario_ids` contains Mongo ObjectIds
        of scenarios (as strings), so we resolve through scenario_by_oid.
        """
        hazards = await self.get_hazards()
        mappings = await self.get_mappings()
        scenario_by_oid = await self.get_scenario_by_oid()

        # Build hazard_id -> list of scenario docs from mappings
        mapping_by_hazard: Dict[str, List[Dict[str, Any]]] = {}
        for m in mappings:
            hzid = m.get("hazard_id")
            if not hzid:
                continue
            linked_scenarios: List[Dict[str, Any]] = []
            for soid in (m.get("operating_scenario_ids") or []):
                scen = scenario_by_oid.get(soid)
                if scen:
                    linked_scenarios.append(scen)
            mapping_by_hazard[hzid] = linked_scenarios

        rows: List[Dict[str, Any]] = []
        for h in hazards:
            hzid = h.get("hazard_id")
            if not hzid:
                continue
            linked = mapping_by_hazard.get(hzid, [])
            rows.append({
                "row_key_id":   hzid,                                         # used to build "hazard:H001"
                "hazard_id":    hzid,
                "name":         h.get("name") or "",
                "description":  h.get("description") or "",
                # HAZOP-derivation source — every SLIKWORKS hazard carries this.
                # Important context for 7.4.2.2.2 (vehicle-level definition) and
                # the whole-document HAZOP-systematicity check.
                "upload_method":          h.get("upload_method"),
                "source_hazop_study_id":  h.get("source_hazop_study_id"),
                "function_guideword_links": h.get("function_guideword_links") or [],
                "linked_scenarios": [
                    {
                        "operating_scenario_id": s.get("operating_scenario_id"),
                        "type":                  s.get("type"),
                        "scenario":              s.get("scenario"),
                        "exposure":              s.get("exposure"),
                    }
                    for s in linked
                ],
                # Snapshot — fields the verification template declared on this scope.
                # Persisted on the row result so we can detect staleness later.
                "snapshot": {
                    "name":        h.get("name"),
                    "description": h.get("description"),
                },
            })
        return rows

    async def load_per_scenario_rows(self) -> List[Dict[str, Any]]:
        scenarios = await self.get_scenarios()
        rows: List[Dict[str, Any]] = []
        for s in scenarios:
            os_id = s.get("operating_scenario_id")
            if not os_id:
                continue
            rows.append({
                "row_key_id":           os_id,
                "operating_scenario_id": os_id,
                "type":                 s.get("type") or "",
                "scenario":             s.get("scenario") or "",
                "operating_mode":       s.get("operating_mode") or "",
                "exposure":             s.get("exposure"),
                "exposure_rationale":   s.get("exposure_rationale") or "",
                "correct_use":          s.get("correct_use") or "",
                "incorrect_use":        s.get("incorrect_use") or "",
                "snapshot": {
                    "name":                  s.get("name") or s.get("operating_scenario_id"),
                    "description":           s.get("scenario"),
                    "operatingMode":         s.get("operating_mode"),
                    "exposure":              s.get("exposure"),
                    "exposureRationale":     s.get("exposure_rationale"),
                    "correctUse":            s.get("correct_use"),
                    "incorrectUse":          s.get("incorrect_use"),
                },
            })
        return rows

    async def load_per_risk_assessment_rows(self) -> List[Dict[str, Any]]:
        """
        One row per risk assessment. Each row joins:
            - the assessment fields
            - the hazard (via assessment.hazard_id → hara_hazards.hazard_id)
            - the scenario (via assessment.scenario_id (ObjectId) →
              hara_operating_scenarios._id)

        Skips assessments whose hazard or scenario can't be resolved
        (orphaned rows; they get cleaned up by the HARA backend).
        """
        assessments = await self.get_assessments()
        hazards = await self.get_hazards()
        scenario_by_oid = await self.get_scenario_by_oid()

        hazard_by_id = {h.get("hazard_id"): h for h in hazards if h.get("hazard_id")}

        rows: List[Dict[str, Any]] = []
        for a in assessments:
            hzid = a.get("hazard_id")
            soid = a.get("scenario_id")  # Mongo ObjectId as string
            haz  = hazard_by_id.get(hzid)
            scen = scenario_by_oid.get(soid)
            if not haz or not scen:
                continue  # orphan

            os_id = scen.get("operating_scenario_id")
            if not os_id:
                continue

            rows.append({
                "row_key_id_a":  hzid,                          # for "assessment:H001:OS1"
                "row_key_id_b":  os_id,
                "hazard_id":     hzid,
                "operating_scenario_id": os_id,
                "hazard_name":   haz.get("name") or "",
                "hazard_description": haz.get("description") or "",
                "scenario_type":     scen.get("type") or "",
                "scenario_description": scen.get("scenario") or "",
                "scenario_exposure":    scen.get("exposure"),
                # Assessment fields
                "hazardous_event":            a.get("hazardous_event") or "",
                "severity":                   a.get("severity"),
                "severity_rationale":         a.get("severity_rationale") or "",
                "controllability":            a.get("controllability"),
                "controllability_rationale":  a.get("controllability_rationale") or "",
                "exposure":                   a.get("exposure"),
                "exposure_rationale":         a.get("exposure_rationale") or "",
                "asil":                       a.get("asil"),
                "safety_goal_id":             a.get("safety_goal_id"),
                "safety_goal":                a.get("safety_goal") or "",
                "safe_state":                 a.get("safe_state") or "",
                "is_generated":               bool(a.get("is_generated")),
                "not_applicable":             bool(a.get("not_applicable")),
                "snapshot": {
                    "hazardId":                hzid,
                    "scenarioId":              os_id,
                    "hazardousEvent":          a.get("hazardous_event"),
                    "severity":                a.get("severity"),
                    "severityRationale":       a.get("severity_rationale"),
                    "controllability":         a.get("controllability"),
                    "controllabilityRationale": a.get("controllability_rationale"),
                    "exposure":                a.get("exposure"),
                    "exposureRationale":       a.get("exposure_rationale"),
                    "asil":                    a.get("asil"),
                },
            })
        return rows

    async def load_per_safety_goal_rows(self) -> List[Dict[str, Any]]:
        """
        One row per UNIQUE safety_goal_id across all risk assessments in
        the HARA. Each row aggregates the safety goal's text + safe_state
        + ASIL + the assessments that derive from it.

        Safety goals live denormalized on every risk assessment that has
        one. We dedup by safety_goal_id (using the first non-empty value
        for safety_goal text and safe_state).
        """
        assessments = await self.get_assessments()
        scenario_by_oid = await self.get_scenario_by_oid()

        # Group by safety_goal_id
        groups: Dict[str, Dict[str, Any]] = {}
        for a in assessments:
            sg_id = a.get("safety_goal_id")
            if not sg_id:
                continue
            if a.get("not_applicable"):
                continue

            scen = scenario_by_oid.get(a.get("scenario_id"))
            os_id = scen.get("operating_scenario_id") if scen else None

            if sg_id not in groups:
                groups[sg_id] = {
                    "row_key_id":      sg_id,
                    "safety_goal_id":  sg_id,
                    "safety_goal":     a.get("safety_goal") or "",
                    "safe_state":      a.get("safe_state") or "",
                    "asil":            a.get("asil"),
                    "derived_from": [],
                }
            grp = groups[sg_id]
            # Fill missing fields from any assessment that has them
            if not grp["safety_goal"] and a.get("safety_goal"):
                grp["safety_goal"] = a["safety_goal"]
            if not grp["safe_state"] and a.get("safe_state"):
                grp["safe_state"] = a["safe_state"]
            # Track highest ASIL across the group (ISO 26262 7.4.4.4 — combined
            # safety goals take the highest ASIL of their constituents)
            grp["asil"] = _max_asil(grp["asil"], a.get("asil"))
            grp["derived_from"].append({
                "hazard_id":             a.get("hazard_id"),
                "operating_scenario_id": os_id,
                "asil":                  a.get("asil"),
            })

        rows = list(groups.values())
        rows.sort(key=lambda r: r["safety_goal_id"])

        # Attach snapshot to each row (same shape as _SAFETY_GOAL_SNAPSHOT in template)
        for r in rows:
            r["snapshot"] = {
                "name":          r["safety_goal_id"],
                "description":   r["safety_goal"],
                "asil":          r["asil"],
                "safeState":     r["safe_state"],
                "operatingMode": None,  # HARA doesn't track operating mode per safety goal yet
            }
        return rows

    async def load_whole_document_row(self) -> Dict[str, Any]:
        """
        One synthetic row for the whole HARA.

        Carries:
          - hara_name, study_type, status
          - vehicle_info + assumptions
          - counts of each entity type
          - hazop_summary  → count of unique source_hazop_study_ids
                             (used by 7.4.2.2.1 to verify HAZOP derivation)
          - hazards         → ALL hazards (id, name, description, source_hazop_study_id)
          - scenarios       → ALL scenarios (id, type, scenario, exposure, exposure_rationale)
          - risk_assessments → ALL assessments (joined to hazard_id + os_id)
          - safety_goals    → unique safety goals aggregated from assessments
                              (id, statement, asil, safe_state, derived_count)

        This is a larger payload than before — sized to give the LLM enough
        context to evaluate completeness, ASIL consistency, and HAZOP
        derivation in one pass. Qwen3's 256k context easily accommodates
        a typical 16-question HARA.

        Staleness: the returned row carries `content_hash`, a SHA-256 over
        the LLM-visible payload (timestamp + audit fields stripped). The
        evaluator persists this on the result row; staleness.py recomputes
        it on every GET and compares. See app/evaluator/content_hash.py.
        """
        hara = await self.get_hara()
        hazards = await self.get_hazards()
        scenarios = await self.get_scenarios()
        assessments = await self.get_assessments()
        vehicle_info = await self.get_vehicle_info()
        scenario_by_oid = await self.get_scenario_by_oid()

        # ── HAZOP derivation summary ────────────────────────────────────────
        # Every hazard carries source_hazop_study_id. If all hazards link to
        # at least one HAZOP, we know derivation was systematic per SLIKWORKS
        # convention. The prompt uses this for 7.4.2.2.1.
        hazop_ids = {
            h.get("source_hazop_study_id")
            for h in hazards if h.get("source_hazop_study_id")
        }
        hazards_with_hazop = sum(1 for h in hazards if h.get("source_hazop_study_id"))
        hazards_without_hazop = len(hazards) - hazards_with_hazop

        # ── Shape hazard list (slim) ────────────────────────────────────────
        hazard_list = [
            {
                "hazard_id":              h.get("hazard_id"),
                "name":                   h.get("name"),
                "description":            h.get("description"),
                "source_hazop_study_id":  h.get("source_hazop_study_id"),
                "upload_method":          h.get("upload_method"),
            }
            for h in hazards
        ]

        # ── Shape scenario list (slim) ──────────────────────────────────────
        scenario_list = [
            {
                "operating_scenario_id": s.get("operating_scenario_id"),
                "type":                  s.get("type"),
                "scenario":              s.get("scenario"),
                "operating_mode":        s.get("operating_mode"),
                "exposure":              s.get("exposure"),
                "exposure_rationale":    s.get("exposure_rationale"),
            }
            for s in scenarios
        ]

        # ── Shape risk assessment list (joined to human-readable ids) ───────
        ra_list: List[Dict[str, Any]] = []
        for a in assessments:
            if a.get("not_applicable"):
                continue
            scen = scenario_by_oid.get(a.get("scenario_id"))
            os_id = scen.get("operating_scenario_id") if scen else None
            ra_list.append({
                "hazard_id":         a.get("hazard_id"),
                "operating_scenario_id": os_id,
                "hazardous_event":   a.get("hazardous_event"),
                "severity":          a.get("severity"),
                "exposure":          a.get("exposure"),
                "controllability":   a.get("controllability"),
                "asil":              a.get("asil"),
                "safety_goal_id":    a.get("safety_goal_id"),
                "safe_state":        a.get("safe_state"),
            })

        # ── Shape safety-goal list (aggregated, like load_per_safety_goal_rows) ──
        sg_groups: Dict[str, Dict[str, Any]] = {}
        for a in assessments:
            sg_id = a.get("safety_goal_id")
            if not sg_id or a.get("not_applicable"):
                continue
            if sg_id not in sg_groups:
                sg_groups[sg_id] = {
                    "safety_goal_id":  sg_id,
                    "safety_goal":     a.get("safety_goal") or "",
                    "safe_state":      a.get("safe_state") or "",
                    "asil":            a.get("asil"),
                    "derived_count":   0,
                }
            grp = sg_groups[sg_id]
            if not grp["safety_goal"] and a.get("safety_goal"):
                grp["safety_goal"] = a["safety_goal"]
            if not grp["safe_state"] and a.get("safe_state"):
                grp["safe_state"] = a["safe_state"]
            grp["asil"] = _max_asil(grp["asil"], a.get("asil"))
            grp["derived_count"] += 1
        sg_list = sorted(sg_groups.values(), key=lambda x: x["safety_goal_id"])

        row = {
            "row_key_id": None,  # whole_document key has no id component
            "hara_name":  hara.get("name") or "",
            "study_type": hara.get("study_type") or "iso26262",
            "status":     hara.get("status") or "draft",
            # Metadata fields exposed for the formal-aspect questions
            # (10.4.5-a..e and 10.4.3-a..d) — read directly off the
            # hara_studies document. Reviewers override inline if the
            # LLM's reading of these fields doesn't match reality.
            "project_id":  hara.get("project_id"),
            "created_by":  hara.get("created_by"),
            "updated_by":  hara.get("updated_by"),
            "created_at":  hara.get("created_at"),
            "updated_at":  hara.get("updated_at"),
            "counts": {
                "hazards":          len(hazards),
                "scenarios":        len(scenarios),
                "risk_assessments": len(ra_list),
                "safety_goals":     len(sg_list),
            },
            "hazop_summary": {
                "unique_hazop_studies":  len(hazop_ids),
                "hazards_with_hazop":    hazards_with_hazop,
                "hazards_without_hazop": hazards_without_hazop,
            },
            "vehicle_info":  _shape_vehicle_info(vehicle_info),
            "assumptions":   _shape_assumptions(vehicle_info),
            "hazards":       hazard_list,
            "scenarios":     scenario_list,
            "risk_assessments": ra_list,
            "safety_goals":  sg_list,
            # The whole_document snapshot just tracks the HARA's updated_at,
            # which the data loader's caller stores in document_updated_at on
            # the result. Empty per-field snapshot.
            "snapshot": {},
            "hara_updated_at": hara.get("updated_at"),
        }

        # Compute the content hash AFTER the row is fully assembled. The
        # hash function strips timestamp + audit keys (created_at,
        # updated_at, created_by, updated_by, project_id, hara_updated_at)
        # so routine HARA writes that don't change LLM-visible content
        # don't flip the hash. See app/evaluator/content_hash.py.
        row["content_hash"] = compute_whole_document_content_hash(row)
        return row


# ── Helpers ───────────────────────────────────────────────────────────────────

_ASIL_RANK = {
    "QM":      0,
    "ASIL A":  1,
    "ASIL B":  2,
    "ASIL C":  3,
    "ASIL D":  4,
}


def _max_asil(a: Optional[str], b: Optional[str]) -> Optional[str]:
    """Return the higher of two ASILs (per ISO 26262 7.4.4.4 combination rule)."""
    if a is None:
        return b
    if b is None:
        return a
    if _ASIL_RANK.get(a, -1) >= _ASIL_RANK.get(b, -1):
        return a
    return b


def _shape_vehicle_info(doc: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not doc:
        return {}
    return {
        "vehicle_type":     doc.get("vehicle_type"),
        "automation_type":  doc.get("automation_type"),
        "max_acceleration": doc.get("max_acceleration"),
        "max_deceleration": doc.get("max_deceleration"),
        "max_speed":        doc.get("max_speed"),
    }


def _shape_assumptions(doc: Optional[Dict[str, Any]]) -> List[Dict[str, str]]:
    if not doc:
        return []
    return [
        {
            "assumption_id": a.get("assumption_id", ""),
            "description":   a.get("description", ""),
        }
        for a in (doc.get("assumptions") or [])
    ]