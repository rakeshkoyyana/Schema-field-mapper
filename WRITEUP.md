# Schema Field Mapper — Design Write-Up

## The constraint

The brief rules out the obvious approach: paste Dataset A and Dataset B into
one prompt and ask an LLM for the mapping. At schema sizes far larger than
this toy example (hundreds of tables, thousands of fields), that approach
breaks down anyway — context limits, cost, and the fact that a model
skimming two huge schemas at once tends to hallucinate plausible-looking but
wrong paths. So the constraint is really asking for a *retrieval-scoped*
pipeline: never show the model more schema than it needs to make one
decision.

## Pipeline stages

**1. Parse.** Both schemas are loaded into a common, typed representation
(`FieldDef`/`TableDef` in `pipeline/schemas.py`) — name, data type,
key/reference info, inline comment. No LLM involved; this is pure parsing,
done once.

**2. Independent enrichment.** Each field is flattened into a short text
description (name tokens, expanded abbreviations like `dept`→`department`,
`cd`→`code`, type, comment). This happens separately for source and
destination — building a text representation of a schema isn't "mapping,"
so it doesn't violate the constraint even though both schemas pass through
the same function.

**3. Cross-schema retrieval (no LLM).** A lightweight TF-IDF vector space is
built over field descriptions, and cosine similarity does two jobs:
- **Table-level pairing:** each source table is matched to its most likely
  destination collection using *only the entity names themselves*
  (`emp_master` vs. `employees`, etc.) — not the full field text. Early on
  I compared entire field lists instead, and it broke: `employees` embeds
  nested `department.*` and `location.*` sub-paths, so its vocabulary
  overlaps heavily with `dept_info` and `locations` too, and all three
  source tables were routed to `employees`. Switching to a name-only
  comparison, plus a greedy one-to-one assignment (highest-scoring pair
  first, each side used once), fixed it and is also just a more honest
  signal — entity identity should decide table pairing, not incidental
  vocabulary overlap from embedded sub-documents.
- **Per-field candidate shortlist:** once a table is paired to a collection,
  every source field gets its top-5 lexically closest destination fields
  *within that collection only*. This is what keeps stage 4's prompt small.

**4. LLM mapping — the only stage that calls a model.** One call per
`(source_table, destination_collection)` pair (3 calls total here). Each
call's prompt contains the complete field list of exactly one source table,
the complete field list of exactly one destination collection, and the
candidate shortlist as a hint. The model never sees the other two tables or
collections in that call. It returns a JSON array — one entry per source
field — with `destination_field`, `type_transform`, `confidence`,
`reasoning`, and `notes`, and is instructed to mark fields with no good
match as `destination_field: null` rather than forcing a bad guess (this is
how `emp_master.dob`, which has no home in the target `employees` schema,
gets surfaced instead of silently dropped or mismatched).

**5. Assemble.** Results are merged into the required output shape:
table-level `confidence` is the mean of its field confidences,
`unmapped_source_fields` / `unmapped_destination_fields` are derived by
diffing against the full field lists, and everything is written as one JSON
document.

## Why per-table-pair, not per-field, LLM calls

Calling the LLM per individual field (34 calls) would maximize isolation
but throws away context the model actually needs — e.g. recognizing that
`f_name`/`l_name` should both nest under `fullName` is easier when the model
sees the whole table at once. Calling once per table/collection pair is the
sweet spot: small enough to respect the "don't dump both schemas in one
prompt" constraint, large enough to catch structural patterns like
flattened fields being promoted into a sub-document.

## Live vs. offline mode

`pipeline/llm_client.py` defines one interface, `LLMClient.map_table(...)`,
with two implementations:

- `AnthropicLLMClient` — the real path, one `messages.create` call per
  table pair via the `anthropic` SDK. This is what a production deployment
  uses; it requires `ANTHROPIC_API_KEY`.
- `HeuristicLLMClient` — a deterministic, rule-based fallback with the same
  interface, used to generate `output/mapping_result.json` in this
  environment because no API key was configured here. It encodes the same
  category of reasoning (abbreviation expansion, type-family matching, HR
  domain knowledge) as fixed rules instead of a model call, plus a lexical
  fallback (via the stage-3 candidate shortlist) for anything not covered
  by the curated rules — so the pipeline is fully runnable end-to-end
  without network access, and `pipeline.py` doesn't need to know or care
  which client it's using.

To run with a real model: `ANTHROPIC_API_KEY=sk-... python run_pipeline.py
--mode live`. Swapping modes changes zero lines in `pipeline.py` or
`retrieval.py` — only which `LLMClient` gets constructed in
`run_pipeline.py`.

## Notable mapping decisions

- **Status codes (`rec_stat`, `dept_stat`) → enums/booleans**: single-char
  MySQL codes need an explicit value-transform lookup, captured in `notes`
  (e.g. `A → active, I → inactive, T → terminated`).
- **Foreign keys (`dept_id`, `mgr_emp_id`, `office_loc_id`, `dept_head_id`,
  `parent_dept_id`)**: these can't be copied as-is — MongoDB `ObjectId`s
  don't preserve MySQL integer PKs. Each is flagged in `notes` as requiring
  a legacy-ID → `ObjectId` lookup table built during migration, populated
  after the referenced collection is loaded (self-referencing FKs like
  `mgr_emp_id` and `parent_dept_id` specifically need their own collection
  migrated first).
- **`emp_master.dob`**: no destination field exists in `employees` for
  date of birth. Rather than force a low-quality match, it's reported as
  `destination_field: null` with reasoning explaining the gap, and appears
  in `unmapped_source_fields`.
- **Primary keys**: `emp_id`/`dept_id`/`loc_id` → `_id` are flagged with a
  `notes` recommendation to retain the original integer ID as a `legacy_id`
  field for auditability during migration, since `ObjectId` generation is a
  one-way transform.

## Files

```
schema-field-mapper/
├── run_pipeline.py          entry point (--mode live|offline)
├── pipeline/
│   ├── schemas.py           parsed Dataset A / Dataset B definitions
│   ├── retrieval.py         TF-IDF cosine similarity, table pairing, candidate shortlist
│   ├── llm_client.py        AnthropicLLMClient (live) + HeuristicLLMClient (offline)
│   └── pipeline.py          stage orchestration + output assembly
├── output/
│   └── mapping_result.json  generated output (offline mode, all 34 fields)
└── WRITEUP.md
```
