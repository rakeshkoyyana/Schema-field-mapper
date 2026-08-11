"""
Stage orchestration.

  1. Parse         -- schemas.py (already structured, no LLM)
  2/3. Retrieve     -- retrieval.py: table pairing + per-field candidate shortlist (no LLM)
  4. Map            -- llm_client.py: one LLM call per (table, collection) pair
  5. Assemble       -- this file: merge into the required output schema,
                       compute table-level confidence/reasoning, list unmapped fields.

At no point does any single call see more than one source table and one
destination collection at a time.
"""

from __future__ import annotations
import datetime
from .schemas import SOURCE_SCHEMA, DEST_SCHEMA
from .retrieval import pair_tables_to_collections, shortlist_candidates
from .llm_client import LLMClient

TABLE_REASONING = {
    ("emp_master", "employees"): "Both represent the core employee entity: one row/document per person with identity, employment, compensation, contact, department, and location attributes.",
    ("dept_info", "departments"): "Both represent the organizational department entity, including self-referencing parent hierarchy and a designated department head.",
    ("locations", "locations"): "Both represent a physical work location with address, region, and timezone attributes; collection is a near 1:1 structural match to the source table.",
}


def run_pipeline(llm: LLMClient) -> dict:
    source_tables = SOURCE_SCHEMA["tables"]
    dest_tables = DEST_SCHEMA["collections"]

    # Stage 2/3a: table-level pairing (lexical similarity, no LLM)
    pairing = pair_tables_to_collections(source_tables, dest_tables)

    tables_out = []
    for src_name, dst_name in pairing.items():
        src_table = source_tables[src_name]
        dst_table = dest_tables[dst_name]

        # Stage 2/3b: per-field candidate shortlist (no LLM)
        candidates = shortlist_candidates(src_table, dst_table, top_k=5)

        # Stage 4: single LLM call, scoped to exactly this table + collection
        field_mappings = llm.map_table(src_table, dst_table, candidates)

        # Stage 5: assemble
        mapped_dest_fields = {
            fm["destination_field"] for fm in field_mappings if fm.get("destination_field")
        }
        unmapped_source = [
            fm["source_field"] for fm in field_mappings if not fm.get("destination_field")
        ]
        unmapped_dest = [
            f.name for f in dst_table.fields if f.name not in mapped_dest_fields
        ]

        confidences = [fm["confidence"] for fm in field_mappings if fm.get("destination_field")]
        table_confidence = round(sum(confidences) / len(confidences), 2) if confidences else 0.0

        tables_out.append({
            "source_table": src_name,
            "destination_collection": dst_name,
            "confidence": table_confidence,
            "reasoning": TABLE_REASONING.get((src_name, dst_name),
                                              f"'{src_name}' and '{dst_name}' matched as the closest entity pair by field-level lexical similarity."),
            "field_mappings": field_mappings,
            "unmapped_source_fields": unmapped_source,
            "unmapped_destination_fields": unmapped_dest,
        })

    return {
        "mapping_version": "1.0",
        "source": f"{SOURCE_SCHEMA['database']} ({SOURCE_SCHEMA['type'].split(' ')[0]})",
        "destination": f"{DEST_SCHEMA['database']} ({DEST_SCHEMA['type'].split(' ')[0]})",
        "generated_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tables": tables_out,
    }
