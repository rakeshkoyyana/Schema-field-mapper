"""
Structured, machine-readable representations of Dataset A (source, MySQL)
and Dataset B (destination, MongoDB).

These are parsed once, up front, with NO LLM involvement. Keeping the raw
schema definitions in code (rather than re-typing them inside prompts) means
every downstream stage works off one canonical source of truth, and lets us
slice the schemas into small per-table / per-collection chunks before any of
it reaches a model.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class FieldDef:
    name: str
    data_type: str
    nullable: bool = True
    key: Optional[str] = None          # "PK", "FK", "UNIQUE", etc.
    references: Optional[str] = None   # "table.field" for FKs
    comment: Optional[str] = None      # inline SQL comment / description

    def as_text(self) -> str:
        """Flatten a field into a short natural-language description used
        for lexical/embedding comparison. No LLM call involved."""
        bits = [self.name.replace("_", " "), self.data_type]
        if self.key:
            bits.append(self.key)
        if self.comment:
            bits.append(self.comment)
        return " | ".join(bits)


@dataclass
class TableDef:
    name: str
    fields: list[FieldDef] = field(default_factory=list)

    def field_names(self) -> list[str]:
        return [f.name for f in self.fields]


# ---------------------------------------------------------------------------
# Dataset A -- legacy_hrm (MySQL, relational)
# ---------------------------------------------------------------------------

SOURCE_SCHEMA = {
    "database": "legacy_hrm",
    "type": "MySQL (Relational)",
    "tables": {
        "emp_master": TableDef("emp_master", [
            FieldDef("emp_id", "INT", False, "PK"),
            FieldDef("emp_cd", "VARCHAR(20)", False, "UNIQUE", comment="human-readable employee code"),
            FieldDef("f_name", "VARCHAR(50)", False),
            FieldDef("l_name", "VARCHAR(50)", False),
            FieldDef("dob", "DATE"),
            FieldDef("hire_dt", "DATETIME"),
            FieldDef("term_dt", "DATETIME", comment="null if still active"),
            FieldDef("dept_id", "INT", key="FK", references="dept_info.dept_id"),
            FieldDef("mgr_emp_id", "INT", key="FK", references="emp_master.emp_id"),
            FieldDef("job_lvl_cd", "VARCHAR(10)", comment="e.g. L1, L2, IC3, M1"),
            FieldDef("base_sal", "DECIMAL(12,2)"),
            FieldDef("sal_currency", "CHAR(3)", comment="ISO 4217, e.g. USD"),
            FieldDef("work_email", "VARCHAR(120)", key="UNIQUE"),
            FieldDef("work_phone", "VARCHAR(20)"),
            FieldDef("office_loc_id", "INT", key="FK", references="locations.loc_id"),
            FieldDef("is_remote", "TINYINT(1)", comment="0 or 1"),
            FieldDef("rec_stat", "CHAR(1)", comment="A=Active, I=Inactive, T=Terminated"),
            FieldDef("created_ts", "DATETIME", comment="record creation timestamp"),
            FieldDef("updated_ts", "DATETIME", comment="last update timestamp"),
        ]),
        "dept_info": TableDef("dept_info", [
            FieldDef("dept_id", "INT", False, "PK"),
            FieldDef("dept_cd", "VARCHAR(20)", key="UNIQUE"),
            FieldDef("dept_nm", "VARCHAR(100)"),
            FieldDef("parent_dept_id", "INT", key="FK", references="dept_info.dept_id", comment="self-referencing"),
            FieldDef("dept_head_id", "INT", key="FK", references="emp_master.emp_id"),
            FieldDef("cost_ctr_cd", "VARCHAR(20)", comment="finance cost center code"),
            FieldDef("dept_stat", "CHAR(1)", comment="A=Active, I=Inactive"),
        ]),
        "locations": TableDef("locations", [
            FieldDef("loc_id", "INT", False, "PK"),
            FieldDef("loc_cd", "VARCHAR(20)", key="UNIQUE"),
            FieldDef("loc_nm", "VARCHAR(100)"),
            FieldDef("city", "VARCHAR(80)"),
            FieldDef("state_prov", "VARCHAR(80)"),
            FieldDef("country_cd", "CHAR(2)", comment="ISO 3166-1 alpha-2"),
            FieldDef("postal_cd", "VARCHAR(20)"),
            FieldDef("tz_cd", "VARCHAR(50)", comment="IANA timezone"),
        ]),
    },
}

# ---------------------------------------------------------------------------
# Dataset B -- people_platform (MongoDB, document)
# ---------------------------------------------------------------------------

DEST_SCHEMA = {
    "database": "people_platform",
    "type": "MongoDB (Document)",
    "collections": {
        "employees": TableDef("employees", [
            FieldDef("_id", "ObjectId", False, "PK"),
            FieldDef("employeeCode", "String", comment="unique human-readable ID"),
            FieldDef("fullName.firstName", "String"),
            FieldDef("fullName.lastName", "String"),
            FieldDef("employment.startDate", "ISODate"),
            FieldDef("employment.endDate", "ISODate", comment="null if currently employed"),
            FieldDef("employment.status", "String", comment="active / inactive / terminated"),
            FieldDef("employment.jobLevel", "String", comment="e.g. L1, IC3, M1"),
            FieldDef("employment.isRemote", "Boolean"),
            FieldDef("employment.managerId", "ObjectId", key="FK", references="employees._id"),
            FieldDef("compensation.baseSalary", "Number"),
            FieldDef("compensation.currency", "String", comment="ISO 4217"),
            FieldDef("contact.email", "String"),
            FieldDef("contact.phone", "String"),
            FieldDef("department.departmentId", "ObjectId", key="FK", references="departments._id"),
            FieldDef("department.code", "String"),
            FieldDef("department.name", "String"),
            FieldDef("location.locationId", "ObjectId", key="FK", references="locations._id"),
            FieldDef("location.code", "String"),
            FieldDef("location.name", "String"),
            FieldDef("location.city", "String"),
            FieldDef("location.country", "String", comment="ISO 3166-1 alpha-2"),
            FieldDef("location.timezone", "String", comment="IANA timezone"),
            FieldDef("meta.createdAt", "ISODate"),
            FieldDef("meta.updatedAt", "ISODate"),
        ]),
        "departments": TableDef("departments", [
            FieldDef("_id", "ObjectId", False, "PK"),
            FieldDef("code", "String"),
            FieldDef("name", "String"),
            FieldDef("parentDepartmentId", "ObjectId", comment="self-ref"),
            FieldDef("headEmployeeId", "ObjectId", key="FK", references="employees._id"),
            FieldDef("costCenterCode", "String"),
            FieldDef("isActive", "Boolean"),
        ]),
        "locations": TableDef("locations", [
            FieldDef("_id", "ObjectId", False, "PK"),
            FieldDef("code", "String"),
            FieldDef("name", "String"),
            FieldDef("city", "String"),
            FieldDef("stateOrProvince", "String"),
            FieldDef("country", "String", comment="ISO 3166-1 alpha-2"),
            FieldDef("postalCode", "String"),
            FieldDef("timezone", "String"),
        ]),
    },
}

# Table (source) -> Collection (destination) pairing. Determined once via
# name/entity-level similarity in retrieval.py; hardcoded here as the
# resolved result for traceability, but pipeline.py recomputes it too.
TABLE_TO_COLLECTION = {
    "emp_master": "employees",
    "dept_info": "departments",
    "locations": "locations",
}
