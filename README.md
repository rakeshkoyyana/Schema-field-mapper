# Schema Field Mapper

AI pipeline that maps every field in the `legacy_hrm` MySQL schema to its
semantic equivalent in the `people_platform` MongoDB schema, without ever
passing both full schemas to an LLM in one prompt. See `WRITEUP.md` for the
design rationale.

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
# Offline (deterministic, no API key, no network — this is what generated
# output/mapping_result.json in this repo)
python run_pipeline.py --mode offline

# Live (real Claude API calls, one per source-table/destination-collection pair)
export ANTHROPIC_API_KEY=sk-...
python run_pipeline.py --mode live --model claude-sonnet-4-5
```

Output is written to `output/mapping_result.json`, matching the schema
specified in the assignment (`mapping_version`, `source`, `destination`,
`generated_at`, and a `tables` array with `field_mappings`,
`unmapped_source_fields`, `unmapped_destination_fields` per table).

## Structure

```
pipeline/
  schemas.py     Dataset A / Dataset B, parsed into typed field definitions
  retrieval.py   TF-IDF cosine similarity — table pairing + per-field candidate shortlist (no LLM)
  llm_client.py  LLM call (one per table/collection pair) — live Anthropic client + offline rule-based fallback
  pipeline.py    Orchestrates parse -> retrieve -> map -> assemble
run_pipeline.py  CLI entry point
output/mapping_result.json  Generated deliverable
```
