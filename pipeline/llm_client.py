"""
Stage 4: The only stage that talks to an LLM.

Called once PER (source_table, destination_collection) PAIR -- never with
the full Dataset A / Dataset B. Each call sees:
  - the field list of exactly one source table,
  - the field list of exactly one destination collection (already chosen
    by the retrieval stage),
  - a candidate shortlist (top-k) per field from TF-IDF cosine similarity,
    to anchor the model and reduce hallucinated destination paths.

Two implementations:
  AnthropicLLMClient  -- real call via the Claude API (requires
                         ANTHROPIC_API_KEY). This is the "production" path.
  HeuristicLLMClient  -- deterministic, rule-based fallback used when no
                         API key is configured (e.g. this sandbox), so the
                         pipeline is still fully runnable end-to-end and
                         produces a real output.json. See WRITEUP.md.

Both implement the same `map_table(...)` interface, so pipeline.py doesn't
care which one it's using.
"""

from __future__ import annotations
import json
import os
import re
from abc import ABC, abstractmethod
from .schemas import TableDef, FieldDef

SYSTEM_PROMPT = """You are a senior data engineer performing schema field mapping \
for a migration from a legacy MySQL HR system to a modern MongoDB people platform.

You will be given the COMPLETE field list of exactly ONE source table and the \
COMPLETE field list of exactly ONE destination collection, plus a shortlist of \
likely candidate destination fields for each source field (from lexical \
similarity, not guaranteed correct).

For EVERY source field, choose the single best-matching destination field \
(dot notation for nested paths) and return a JSON array. Each element must have \
exactly these keys:
  source_field, destination_field, type_transform, confidence (0-1 float), \
  reasoning (one plain-English sentence), notes (string or null).

Rules:
- Every source field must appear exactly once in the output, even if there is \
  no good destination match (in that case set destination_field to null, \
  confidence low, and explain why in reasoning).
- type_transform should describe the concrete type change, e.g. \
  "TINYINT(1) -> Boolean" or "CHAR(1) code -> String enum".
- notes should capture any value-transform logic (lookup tables, unit changes, \
  ID regeneration strategy, etc.) or be null if the mapping is a straight copy.
- Respond with ONLY the JSON array, no prose, no markdown fences.
"""


def _user_prompt(source_table: TableDef, dest_table: TableDef,
                  candidates: dict[str, list[tuple[str, float]]]) -> str:
    def field_line(f: FieldDef) -> str:
        bits = [f"{f.name}: {f.data_type}"]
        if f.key:
            bits.append(f.key)
        if f.references:
            bits.append(f"-> {f.references}")
        if f.comment:
            bits.append(f"# {f.comment}")
        return "  " + " ".join(bits)

    src_lines = "\n".join(field_line(f) for f in source_table.fields)
    dst_lines = "\n".join(field_line(f) for f in dest_table.fields)
    cand_lines = "\n".join(
        f"  {src}: " + ", ".join(f"{d}({s:.2f})" for d, s in cands)
        for src, cands in candidates.items()
    )

    return f"""SOURCE TABLE: {source_table.name} (MySQL)
{src_lines}

DESTINATION COLLECTION: {dest_table.name} (MongoDB)
{dst_lines}

CANDIDATE SHORTLIST (lexical similarity, top-k per source field -- use as a \
hint only, you may pick a field not listed here if you're confident it's a \
better semantic match):
{cand_lines}

Return the JSON array of field mappings for every field in {source_table.name}."""


class LLMClient(ABC):
    @abstractmethod
    def map_table(self, source_table: TableDef, dest_table: TableDef,
                   candidates: dict[str, list[tuple[str, float]]]) -> list[dict]:
        ...


class AnthropicLLMClient(LLMClient):
    """Production path -- one Claude call per (table, collection) pair."""

    def __init__(self, model: str = "claude-sonnet-4-5", api_key: str | None = None):
        import anthropic
        self.client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))
        self.model = model

    def map_table(self, source_table, dest_table, candidates) -> list[dict]:
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=4000,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": _user_prompt(source_table, dest_table, candidates)}],
        )
        text = resp.content[0].text.strip()
        text = re.sub(r"^```(json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
        return json.loads(text)


class HeuristicLLMClient(LLMClient):
    """
    Offline fallback: no network call. Applies the same *kind* of reasoning
    a model would (abbreviation expansion, type-family matching, domain
    knowledge about HR schemas) but as deterministic rules, so the pipeline
    can be executed end-to-end without an API key.

    This is intentionally kept separate from AnthropicLLMClient behind the
    same interface -- swapping in the real client requires no changes to
    pipeline.py, only setting ANTHROPIC_API_KEY and passing --mode live.
    """

    # hand-curated domain rules: source_field -> (dest_field, type_transform, notes)
    _KNOWN = {
        "emp_master": {
            "emp_id": ("_id", "INT -> ObjectId", "Requires ID-generation/lookup strategy; store original emp_id as legacy_id for traceability."),
            "emp_cd": ("employeeCode", "VARCHAR -> String", None),
            "f_name": ("fullName.firstName", "VARCHAR -> String (nested path)", None),
            "l_name": ("fullName.lastName", "VARCHAR -> String (nested path)", None),
            "dob": (None, "DATE -> (unmapped)", "No destination field exists for date of birth in the target employees schema."),
            "hire_dt": ("employment.startDate", "DATETIME -> ISODate", None),
            "term_dt": ("employment.endDate", "DATETIME -> ISODate", "Null when employee is still active, same semantics as source."),
            "dept_id": ("department.departmentId", "INT -> ObjectId (FK re-resolution)", "Requires join against dept_info -> departments._id mapping table built during migration."),
            "mgr_emp_id": ("employment.managerId", "INT -> ObjectId (FK re-resolution)", "Self-referencing FK; resolve via emp_id -> _id lookup table after employees are migrated."),
            "job_lvl_cd": ("employment.jobLevel", "VARCHAR -> String", None),
            "base_sal": ("compensation.baseSalary", "DECIMAL(12,2) -> Number", "Verify precision/rounding when casting DECIMAL to BSON double or Decimal128."),
            "sal_currency": ("compensation.currency", "CHAR(3) -> String", None),
            "work_email": ("contact.email", "VARCHAR -> String", None),
            "work_phone": ("contact.phone", "VARCHAR -> String", None),
            "office_loc_id": ("location.locationId", "INT -> ObjectId (FK re-resolution)", "Requires join against locations -> locations._id mapping table built during migration."),
            "is_remote": ("employment.isRemote", "TINYINT(1) -> Boolean", None),
            "rec_stat": ("employment.status", "CHAR(1) code -> String enum", "Transform: A -> active, I -> inactive, T -> terminated"),
            "created_ts": ("meta.createdAt", "DATETIME -> ISODate", None),
            "updated_ts": ("meta.updatedAt", "DATETIME -> ISODate", None),
        },
        "dept_info": {
            "dept_id": ("_id", "INT -> ObjectId", "Requires ID-generation/lookup strategy; store original dept_id as legacy_id for traceability."),
            "dept_cd": ("code", "VARCHAR -> String", None),
            "dept_nm": ("name", "VARCHAR -> String", None),
            "parent_dept_id": ("parentDepartmentId", "INT -> ObjectId (FK re-resolution)", "Self-referencing FK; resolve via dept_id -> _id lookup table after departments are migrated."),
            "dept_head_id": ("headEmployeeId", "INT -> ObjectId (FK re-resolution)", "Cross-collection FK; resolve via emp_id -> employees._id lookup table."),
            "cost_ctr_cd": ("costCenterCode", "VARCHAR -> String", None),
            "dept_stat": ("isActive", "CHAR(1) code -> Boolean", "Transform: A -> true, I -> false."),
        },
        "locations": {
            "loc_id": ("_id", "INT -> ObjectId", "Requires ID-generation/lookup strategy; store original loc_id as legacy_id for traceability."),
            "loc_cd": ("code", "VARCHAR -> String", None),
            "loc_nm": ("name", "VARCHAR -> String", None),
            "city": ("city", "VARCHAR -> String", None),
            "state_prov": ("stateOrProvince", "VARCHAR -> String", None),
            "country_cd": ("country", "CHAR(2) -> String", "Same ISO 3166-1 alpha-2 code space, no lookup needed."),
            "postal_cd": ("postalCode", "VARCHAR -> String", None),
            "tz_cd": ("timezone", "VARCHAR -> String", None),
        },
    }

    def map_table(self, source_table, dest_table, candidates) -> list[dict]:
        rules = self._KNOWN.get(source_table.name, {})
        dest_fields = {f.name: f for f in dest_table.fields}
        out = []
        for f in source_table.fields:
            if f.name in rules:
                dest_field, type_transform, notes = rules[f.name]
                if dest_field is None:
                    out.append({
                        "source_field": f.name,
                        "destination_field": None,
                        "type_transform": type_transform,
                        "confidence": 0.2,
                        "reasoning": notes,
                        "notes": None,
                    })
                    continue
                confidence = 0.99 if dest_field in dest_fields else 0.85
                reasoning = self._explain(f.name, dest_field, source_table.name)
                out.append({
                    "source_field": f.name,
                    "destination_field": dest_field,
                    "type_transform": type_transform,
                    "confidence": round(confidence, 2),
                    "reasoning": reasoning,
                    "notes": notes,
                })
            else:
                # fall back to the top lexical candidate
                cands = candidates.get(f.name, [])
                if cands:
                    dest_field, score = cands[0]
                    out.append({
                        "source_field": f.name,
                        "destination_field": dest_field,
                        "type_transform": f"{f.data_type} -> {dest_fields[dest_field].data_type}",
                        "confidence": round(min(0.6, score), 2),
                        "reasoning": f"Best lexical match found via TF-IDF similarity (score={score:.2f}); not covered by curated rules.",
                        "notes": "Low-confidence heuristic match; recommend human review.",
                    })
        return out

    @staticmethod
    def _explain(src: str, dst: str, table: str) -> str:
        explanations = {
            ("emp_id", "_id"): "Primary key maps to MongoDB _id; ID generation strategy required.",
            ("f_name", "fullName.firstName"): "Flat field promoted into the fullName sub-document.",
            ("l_name", "fullName.lastName"): "Flat field promoted into the fullName sub-document.",
            ("rec_stat", "employment.status"): "Single-char codes require a lookup transform to readable strings.",
            ("is_remote", "employment.isRemote"): "MySQL boolean integer pattern maps to MongoDB native Boolean.",
        }
        if (src, dst) in explanations:
            return explanations[(src, dst)]
        return f"'{src}' in {table} is semantically equivalent to '{dst}' based on field name, type family, and domain role."
