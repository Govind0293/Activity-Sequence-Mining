"""Pipeline stage: 01 inspection."""


# ---- Source notebook cell 1 ----
from pathlib import Path
import pandas as pd

RAW_DIR = Path((ROOT / 'data/raw'))

CORE_FILES = [
    "projects.csv",
    "activities.csv",
    "activity_dependencies.csv",
    "monitoring_events.csv",
    "milestone_outcomes.csv",
]

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 140)
pd.set_option("display.max_colwidth", 40)

# ------------------------------------------------------------------
# SECTION A: BASIC STRUCTURE, SCHEMA, MISSING VALUES & DUPLICATES
# ------------------------------------------------------------------
dfs = {}
print("=" * 80)
print("SECTION A: BASIC STRUCTURE, SCHEMA, MISSING VALUES & DUPLICATES")
print("=" * 80)

for filename in CORE_FILES:
    file_path = RAW_DIR / filename
    if not file_path.exists():
        # Handle case where ZIP extracted into a nested subfolder
        matches = list(RAW_DIR.rglob(filename))
        if matches:
            file_path = matches[0]
        else:
            print(f"\n[WARNING] File not found: {filename}")
            continue

    df = pd.read_csv(file_path, low_memory=False)
    table_name = filename.replace(".csv", "")
    dfs[table_name] = df

    print(f"\n{'-' * 80}")
    print(f"FILE: {filename} (Path: {file_path})")
    print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"Exact full-row duplicates: {df.duplicated().sum():,}")

    summary_rows = []
    for col in df.columns:
        null_cnt = int(df[col].isna().sum())
        null_pct = (null_cnt / len(df) * 100) if len(df) > 0 else 0.0
        blank_cnt = 0
        if pd.api.types.is_string_dtype(df[col]) or df[col].dtype == "object":
            non_null = df[col].dropna().astype(str)
            blank_cnt = int((non_null.str.strip() == "").sum())
        summary_rows.append({
            "column": col,
            "dtype": str(df[col].dtype),
            "missing_cnt": null_cnt,
            "missing_%": round(null_pct, 2),
            "blank_str_cnt": blank_cnt,
            "n_unique": int(df[col].nunique(dropna=True)),
        })

    print("\nColumn Summary:")
    print(pd.DataFrame(summary_rows).to_string(index=False))

    print("\nFirst 5 Rows:")
    print(df.head(5).to_string(index=False))

# ------------------------------------------------------------------
# SECTION B: DATE COLUMN VALIDATION
# ------------------------------------------------------------------
print("\n" + "=" * 80)
print("SECTION B: DATE COLUMN VALIDATION")
print("=" * 80)

DATE_KEYWORDS = ("date", "time", "timestamp", "_dt")

for table_name, df in dfs.items():
    date_cols = [c for c in df.columns if any(k in c.lower() for k in DATE_KEYWORDS)]
    print(f"\nTable: {table_name} | Detected date-like columns: {date_cols}")
    for col in date_cols:
        non_null_series = df[col].dropna()
        parsed = pd.to_datetime(non_null_series, errors="coerce")
        invalid_mask = parsed.isna()
        invalid_cnt = int(invalid_mask.sum())
        valid_parsed = parsed.dropna()

        min_dt = valid_parsed.min() if not valid_parsed.empty else "N/A"
        max_dt = valid_parsed.max() if not valid_parsed.empty else "N/A"
        print(
            f"  - {col}: non-null={len(non_null_series):,}, "
            f"valid_dates={len(valid_parsed):,}, invalid_dates={invalid_cnt:,}, "
            f"range=[{min_dt} to {max_dt}]"
        )
        if invalid_cnt > 0:
            samples = non_null_series[invalid_mask].unique()[:5].tolist()
            print(f"      Sample invalid values: {samples}")

# ------------------------------------------------------------------
# SECTION C: ID COLUMNS & CROSS-TABLE LINKAGE CHECK
# ------------------------------------------------------------------
print("\n" + "=" * 80)
print("SECTION C: ID COLUMNS & CROSS-TABLE LINKAGE CHECK")
print("=" * 80)

for table_name, df in dfs.items():
    id_cols = [c for c in df.columns if c.lower().endswith("_id") or c.lower() == "id"]
    print(f"\nTable: {table_name} | ID columns: {id_cols}")
    for col in id_cols:
        non_null = df[col].dropna()
        dup_id_cnt = int(non_null.duplicated().sum())
        print(
            f"  - {col}: non-null={len(non_null):,}, "
            f"unique={non_null.nunique():,}, duplicate_values={dup_id_cnt:,}"
        )

print("\nCross-Table Referential Integrity:")
if "projects" in dfs:
    proj_id_cols = [c for c in dfs["projects"].columns if "project" in c.lower() and c.lower().endswith("id")]
    if proj_id_cols:
        pcol = proj_id_cols[0]
        valid_projects = set(dfs["projects"][pcol].dropna())
        for tname, df in dfs.items():
            if tname == "projects" or pcol not in df.columns:
                continue
            child_ids = set(df[pcol].dropna())
            orphans = child_ids - valid_projects
            unreferenced = valid_projects - child_ids
            print(
                f"  - {tname}.{pcol} -> projects.{pcol}: "
                f"matched={len(child_ids & valid_projects):,}, "
                f"orphan_IDs_in_{tname}={len(orphans):,}, "
                f"projects_without_records={len(unreferenced):,}"
            )

if "activities" in dfs:
    act_id_cols = [c for c in dfs["activities"].columns if c.lower() == "activity_id"]
    if act_id_cols:
        acol = act_id_cols[0]
        valid_activities = set(dfs["activities"][acol].dropna())
        for tname, df in dfs.items():
            if tname == "activities":
                continue
            candidate_cols = [
                c for c in df.columns
                if c.lower() == "activity_id"
                or ("predecessor" in c.lower() and c.lower().endswith("id"))
                or ("successor" in c.lower() and c.lower().endswith("id"))
            ]
            for c in candidate_cols:
                child_ids = set(df[c].dropna())
                orphans = child_ids - valid_activities
                print(
                    f"  - {tname}.{c} -> activities.{acol}: "
                    f"matched={len(child_ids & valid_activities):,}, "
                    f"orphan_IDs_in_{tname}={len(orphans):,}"
                )
# ---- Source notebook cell 2 ----
from pathlib import Path
import pandas as pd

RAW_DIR = Path((ROOT / 'data/raw'))
projects = pd.read_csv(RAW_DIR / "projects.csv")
activities = pd.read_csv(RAW_DIR / "activities.csv")
deps = pd.read_csv(RAW_DIR / "activity_dependencies.csv")
events = pd.read_csv(RAW_DIR / "monitoring_events.csv")
milestones = pd.read_csv(RAW_DIR / "milestone_outcomes.csv")

print("=" * 75)
print("1. MILESTONE ID LINKAGE & ALIGNMENT WITH activities.is_milestone")
print("=" * 75)
act_ids = set(activities["activity_id"])
ms_ids = set(milestones["milestone_id"])
act_ms_ids = set(activities.loc[activities["is_milestone"] == 1, "activity_id"])
print(f"milestones in activities.activity_id : {len(ms_ids & act_ids)} / {len(ms_ids)}")
print(f"activities with is_milestone == 1    : {len(act_ms_ids)}")
print(f"exact match with milestone_outcomes  : {ms_ids == act_ms_ids}")

print("\n" + "=" * 75)
print("2. LOGICAL DATE CONSISTENCY CHECKS")
print("=" * 75)
for col in ["planned_start_date", "planned_finish_date", "actual_finish_date"]:
    projects[col] = pd.to_datetime(projects[col])
for col in ["planned_start_date", "planned_finish_date", "actual_start_date", "actual_finish_date"]:
    activities[col] = pd.to_datetime(activities[col])
events["event_date"] = pd.to_datetime(events["event_date"])
for col in ["planned_milestone_date", "actual_milestone_date"]:
    milestones[col] = pd.to_datetime(milestones[col])

print(f"Projects planned_finish < planned_start      : {(projects['planned_finish_date'] < projects['planned_start_date']).sum()}")
print(f"Activities planned_finish < planned_start    : {(activities['planned_finish_date'] < activities['planned_start_date']).sum()}")
print(f"Activities actual_finish < actual_start      : {(activities['actual_finish_date'] < activities['actual_start_date']).sum()}")

# Check if event_sequence_number matches chronological order of event_date per project
events_sorted_seq = events.sort_values(["project_id", "event_sequence_number"])
out_of_order = events_sorted_seq.groupby("project_id")["event_date"].apply(lambda s: (s.diff().dt.days < 0).sum()).sum()
print(f"Events where event_date goes backwards vs event_sequence_number: {out_of_order}")

print("\n" + "=" * 75)
print("3. NEAR-DUPLICATE RECORDS (IGNORING SURROGATE IDs)")
print("=" * 75)
dup_deps = deps.duplicated(subset=["project_id", "predecessor_activity_id", "successor_activity_id"]).sum()
dup_events = events.duplicated(subset=["project_id", "activity_id", "event_date", "event_type"]).sum()
same_day_events = events.duplicated(subset=["project_id", "event_date"]).sum()
print(f"Duplicate dependency pairs (proj, pred, succ)       : {dup_deps}")
print(f"Duplicate events (proj, act, date, type)            : {dup_events}")
print(f"Events occurring on same date within same project   : {same_day_events}")

print("\n" + "=" * 75)
print("4. CATEGORICAL VALUES CHECK (LOOKING FOR TYPOS / CASING ISSUES)")
print("=" * 75)
for name, series in [
    ("projects.project_type", projects["project_type"]),
    ("projects.project_status", projects["project_status"]),
    ("activities.activity_category", activities["activity_category"]),
    ("activities.activity_status", activities["activity_status"]),
    ("deps.dependency_type", deps["dependency_type"]),
    ("events.severity", events["severity"]),
    ("events.event_type", events["event_type"]),
    ("milestones.milestone_name", milestones["milestone_name"]),
]:
    print(f"\n--- {name} ({series.nunique(dropna=False)} unique incl. NaN) ---")
    print(series.value_counts(dropna=False).to_string())