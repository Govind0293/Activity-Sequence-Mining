"""Pipeline stage: 03 cleaning."""


# ---- Source notebook cell 8 ----
from collections import defaultdict, deque
from pathlib import Path
import pandas as pd

RAW_DIR = Path((ROOT / 'data/raw'))
if not (RAW_DIR / "projects.csv").exists():
    raise FileNotFoundError(
        "Raw CSVs not found in /content/data/raw. Re-run the Step 1 upload/extract cell first."
    )

projects = pd.read_csv(RAW_DIR / "projects.csv")
activities = pd.read_csv(RAW_DIR / "activities.csv")
deps = pd.read_csv(RAW_DIR / "activity_dependencies.csv")
events = pd.read_csv(RAW_DIR / "monitoring_events.csv")
milestones = pd.read_csv(RAW_DIR / "milestone_outcomes.csv")

# Parse dates in memory for inspection
for col in ["planned_start_date", "planned_finish_date", "actual_finish_date"]:
    projects[col] = pd.to_datetime(projects[col], errors="coerce")
for col in ["planned_start_date", "planned_finish_date", "actual_start_date", "actual_finish_date"]:
    activities[col] = pd.to_datetime(activities[col], errors="coerce")
events["event_date"] = pd.to_datetime(events["event_date"], errors="coerce")
for col in ["planned_milestone_date", "actual_milestone_date"]:
    milestones[col] = pd.to_datetime(milestones[col], errors="coerce")

# ------------------------------------------------------------------
# 1. INSPECT MISSING VALUES IN activities.csv
# ------------------------------------------------------------------
print("=" * 80)
print("DIAGNOSTIC 1: MISSING VALUES IN activities.csv")
print("=" * 80)
act_miss_finish = activities["actual_finish_date"].isna()
act_miss_delay = activities["delay_days"].isna()
print(f"Rows missing actual_start_date             : {activities['actual_start_date'].isna().sum()}")
print(f"Rows missing actual_finish_date            : {act_miss_finish.sum()}")
print(f"Rows missing delay_days                    : {act_miss_delay.sum()}")
print(f"Missing actual_finish == Missing delay_days: {(act_miss_finish == act_miss_delay).all()}")
print(f"Missing actual_finish on MILESTONE rows    : {(act_miss_finish & (activities['is_milestone'] == 1)).sum()}")
print(f"Missing actual_start on MILESTONE rows     : {(activities['actual_start_date'].isna() & (activities['is_milestone'] == 1)).sum()}")

# Check if delay_days matches (actual_finish - planned_finish) where non-null
non_null_act = activities.dropna(subset=["actual_finish_date", "delay_days"])
calc_act_delay = (non_null_act["actual_finish_date"] - non_null_act["planned_finish_date"]).dt.days
print(f"Non-null activities delay_days exact match : {(non_null_act['delay_days'] == calc_act_delay).all()}")

# ------------------------------------------------------------------
# 2. INSPECT THE 15 NEAR-DUPLICATE MONITORING EVENTS
# ------------------------------------------------------------------
print("\n" + "=" * 80)
print("DIAGNOSTIC 2: NEAR-DUPLICATE EVENTS IN monitoring_events.csv")
print("=" * 80)
key_cols = ["project_id", "activity_id", "event_date", "event_type"]
near_dup_mask = events.duplicated(subset=key_cols, keep=False)
near_dups = events[near_dup_mask].sort_values(key_cols + ["event_sequence_number", "event_id"])

content_cols = ["project_id", "activity_id", "event_date", "event_type", "severity", "event_description"]
exact_content_dups = events.duplicated(subset=content_cols).sum()

print(f"Total rows in near-duplicate groups (proj, act, date, type): {len(near_dups)}")
print(f"Extra rows beyond first occurrence (proj, act, date, type) : {events.duplicated(subset=key_cols).sum()}")
print(f"Extra rows duplicating ALL content fields (+sev, +desc)    : {exact_content_dups}")
print("\nSample of Near-Duplicate Event Groups (first 20 rows):")
cols_show = ["event_id", "project_id", "activity_id", "event_date", "event_type", "severity", "event_sequence_number"]
print(near_dups[cols_show].head(20).to_string(index=False))

# Check whether any missing activity_id rows appear in near-dups
print(f"\nNear-dup rows with missing activity_id: {near_dups['activity_id'].isna().sum()}")

# ------------------------------------------------------------------
# 3. CHECK EVENT NAME CONSISTENCY & TIMELINE BOUNDS
# ------------------------------------------------------------------
print("\n" + "=" * 80)
print("DIAGNOSTIC 3: EVENT NAME CONSISTENCY & TIMELINE BOUNDS")
print("=" * 80)
raw_evt_types = events["event_type"].dropna().unique()
norm_evt_types = pd.Series(raw_evt_types).str.strip().str.lower().str.replace(r"\s+", " ", regex=True).unique()
print(f"Unique raw event_type values        : {len(raw_evt_types)}")
print(f"Unique normalized (lowercase) values: {len(norm_evt_types)}")
print(f"Case/whitespace collisions found    : {len(raw_evt_types) - len(norm_evt_types)}")

# Check whether events fall outside their project's [planned_start_date, actual_finish_date]
ev_proj = events.merge(
    projects[["project_id", "planned_start_date", "actual_finish_date"]],
    on="project_id",
    how="left",
)
before_proj_start = (ev_proj["event_date"] < ev_proj["planned_start_date"]).sum()
after_proj_finish = (ev_proj["event_date"] > ev_proj["actual_finish_date"]).sum()
print(f"Events before project planned_start_date : {before_proj_start}")
print(f"Events after project actual_finish_date  : {after_proj_finish}")

# ------------------------------------------------------------------
# 4. CHECK ACTIVITY DEPENDENCIES GRAPH INTEGRITY (DAG VALIDATION)
# ------------------------------------------------------------------
print("\n" + "=" * 80)
print("DIAGNOSTIC 4: ACTIVITY DEPENDENCY NETWORK CHECKS")
print("=" * 80)
act_to_proj = activities.set_index("activity_id")["project_id"]
self_loops = (deps["predecessor_activity_id"] == deps["successor_activity_id"]).sum()
pred_proj_mismatch = (deps["predecessor_activity_id"].map(act_to_proj) != deps["project_id"]).sum()
succ_proj_mismatch = (deps["successor_activity_id"].map(act_to_proj) != deps["project_id"]).sum()

# Cycle detection per project via Kahn's topological sort
projects_with_cycles = []
for pid, grp in deps.groupby("project_id"):
    adj = defaultdict(list)
    indeg = defaultdict(int)
    nodes = set(grp["predecessor_activity_id"]).union(set(grp["successor_activity_id"]))
    for u, v in zip(grp["predecessor_activity_id"], grp["successor_activity_id"]):
        adj[u].append(v)
        indeg[v] += 1
    queue = deque([n for n in nodes if indeg[n] == 0])
    visited = 0
    while queue:
        curr = queue.popleft()
        visited += 1
        for nxt in adj[curr]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                queue.append(nxt)
    if visited != len(nodes):
        projects_with_cycles.append(pid)

print(f"Self-loop dependencies (pred == succ)         : {self_loops}")
print(f"Cross-project predecessor mismatches          : {pred_proj_mismatch}")
print(f"Cross-project successor mismatches            : {succ_proj_mismatch}")
print(f"Projects with cyclic dependencies (non-DAG)   : {len(projects_with_cycles)}")
if projects_with_cycles:
    print(f"  Affected projects: {projects_with_cycles[:10]}")
# ---- Source notebook cell 9 ----
from pathlib import Path
import pandas as pd

RAW_DIR = Path((ROOT / 'data/raw'))
PROCESSED_DIR = Path((ROOT / 'data/processed'))
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Reload fresh raw copies so this cell is 100% reproducible on its own
projects_clean = pd.read_csv(RAW_DIR / "projects.csv")
activities_clean = pd.read_csv(RAW_DIR / "activities.csv")
deps_clean = pd.read_csv(RAW_DIR / "activity_dependencies.csv")
events_clean = pd.read_csv(RAW_DIR / "monitoring_events.csv")
milestones_clean = pd.read_csv(RAW_DIR / "milestone_outcomes.csv")

raw_counts = {
    "projects": len(projects_clean),
    "activities": len(activities_clean),
    "activity_dependencies": len(deps_clean),
    "monitoring_events": len(events_clean),
    "milestone_outcomes": len(milestones_clean),
}

# ------------------------------------------------------------------
# 1. STANDARDIZE TEXT WHITESPACE ACROSS ALL TABLES
# ------------------------------------------------------------------
def clean_text_columns(df):
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].where(df[col].isna(), df[col].astype(str).str.strip().str.replace(r"\s+", " ", regex=True))
    return df

projects_clean = clean_text_columns(projects_clean)
activities_clean = clean_text_columns(activities_clean)
deps_clean = clean_text_columns(deps_clean)
events_clean = clean_text_columns(events_clean)
milestones_clean = clean_text_columns(milestones_clean)

# ------------------------------------------------------------------
# 2. CLEAN projects.csv
# ------------------------------------------------------------------
for col in ["planned_start_date", "planned_finish_date", "actual_finish_date"]:
    projects_clean[col] = pd.to_datetime(projects_clean[col], errors="coerce")

projects_clean = projects_clean.drop_duplicates().sort_values("project_id").reset_index(drop=True)
projects_clean["planned_duration_days"] = (
    projects_clean["planned_finish_date"] - projects_clean["planned_start_date"]
).dt.days
projects_clean["actual_duration_days"] = (
    projects_clean["actual_finish_date"] - projects_clean["planned_start_date"]
).dt.days
projects_clean["planned_start_year"] = projects_clean["planned_start_date"].dt.year

# ------------------------------------------------------------------
# 3. CLEAN activities.csv
# ------------------------------------------------------------------
for col in ["planned_start_date", "planned_finish_date", "actual_start_date", "actual_finish_date"]:
    activities_clean[col] = pd.to_datetime(activities_clean[col], errors="coerce")

activities_clean = activities_clean.drop_duplicates().sort_values(
    ["project_id", "sequence_number", "activity_id"]
).reset_index(drop=True)

# Preserve rows with missing actual dates (do NOT fabricate dates or break foreign keys)
activities_clean["has_missing_actual_dates"] = (
    activities_clean["actual_start_date"].isna() | activities_clean["actual_finish_date"].isna()
).astype(int)

# Fill missing descriptive WBS code cleanly
activities_clean["wbs_code"] = activities_clean["wbs_code"].fillna("UNKNOWN")

# Derived activity durations
activities_clean["planned_duration_days"] = (
    activities_clean["planned_finish_date"] - activities_clean["planned_start_date"]
).dt.days
activities_clean["actual_duration_days"] = (
    activities_clean["actual_finish_date"] - activities_clean["actual_start_date"]
).dt.days

# ------------------------------------------------------------------
# 4. CLEAN activity_dependencies.csv
# ------------------------------------------------------------------
deps_clean = deps_clean.drop_duplicates(
    subset=["project_id", "predecessor_activity_id", "successor_activity_id"]
).sort_values(["project_id", "predecessor_activity_id", "successor_activity_id"]).reset_index(drop=True)

# Remove any self-loops if present (defensive check)
deps_clean = deps_clean[deps_clean["predecessor_activity_id"] != deps_clean["successor_activity_id"]].reset_index(drop=True)

# ------------------------------------------------------------------
# 5. CLEAN monitoring_events.csv
# ------------------------------------------------------------------
events_clean["event_date"] = pd.to_datetime(events_clean["event_date"], errors="coerce")

# Sort chronologically FIRST so any deduplication deterministically keeps the earliest sequence record
events_clean = events_clean.sort_values(
    ["project_id", "event_date", "event_sequence_number", "event_id"]
).reset_index(drop=True)

# Handle missing categorical/text metadata while preserving project-level events
events_clean["event_scope"] = events_clean["activity_id"].isna().map({True: "Project-Level", False: "Activity-Level"})
events_clean["severity"] = events_clean["severity"].fillna("Unknown")
events_clean["event_description"] = events_clean["event_description"].fillna("Not Provided")

# Drop ONLY unambiguous exact content duplicates (identical project, activity, date, type, severity, description)
content_dup_cols = ["project_id", "activity_id", "event_date", "event_type", "severity", "event_description"]
n_exact_content_dropped = int(events_clean.duplicated(subset=content_dup_cols).sum())
events_clean = events_clean.drop_duplicates(subset=content_dup_cols, keep="first").reset_index(drop=True)

# Flag remaining same-day identical event_type occurrences (kept transparently for inspection)
events_clean["is_same_day_repeat_event_type"] = events_clean.duplicated(
    subset=["project_id", "activity_id", "event_date", "event_type"], keep=False
).astype(int)

# Flag outcome-reporting event ('Milestone Slippage') to prevent target leakage in Step 6
events_clean["is_outcome_leakage_event"] = (events_clean["event_type"] == "Milestone Slippage").astype(int)

# Create clean 1..N chronological event rank per project
events_clean["chronological_event_rank"] = events_clean.groupby("project_id").cumcount() + 1

# ------------------------------------------------------------------
# 6. CLEAN milestone_outcomes.csv
# ------------------------------------------------------------------
for col in ["planned_milestone_date", "actual_milestone_date"]:
    milestones_clean[col] = pd.to_datetime(milestones_clean[col], errors="coerce")

milestones_clean = milestones_clean.drop_duplicates(subset=["milestone_id"]).sort_values(
    ["project_id", "planned_milestone_date", "milestone_id"]
).reset_index(drop=True)

# Add chronological milestone order (1..7) within each project
milestones_clean["milestone_order_in_project"] = milestones_clean.groupby("project_id").cumcount() + 1

# ------------------------------------------------------------------
# 7. SAVE CLEANED DATASETS TO /content/data/processed/
# ------------------------------------------------------------------
cleaned_tables = {
    "projects": projects_clean,
    "activities": activities_clean,
    "activity_dependencies": deps_clean,
    "monitoring_events": events_clean,
    "milestone_outcomes": milestones_clean,
}

for name, df in cleaned_tables.items():
    out_path = PROCESSED_DIR / f"{name}_clean.csv"
    df.to_csv(out_path, index=False, date_format="%Y-%m-%d")

# ------------------------------------------------------------------
# 8. POST-CLEANING AUDIT SUMMARY & REFERENTIAL INTEGRITY CHECK
# ------------------------------------------------------------------
print("=" * 80)
print("STEP 3 CLEANING SUMMARY (BEFORE vs. AFTER)")
print("=" * 80)
summary_rows = []
for name, df in cleaned_tables.items():
    summary_rows.append({
        "table": name,
        "raw_rows": raw_counts[name],
        "clean_rows": len(df),
        "rows_removed": raw_counts[name] - len(df),
        "clean_cols": df.shape[1],
        "remaining_null_cells": int(df.isna().sum().sum()),
    })
print(pd.DataFrame(summary_rows).to_string(index=False))

print(f"\nExact content-duplicate events removed: {n_exact_content_dropped}")
print(f"Remaining null cells breakdown:")
for name, df in cleaned_tables.items():
    nulls = df.isna().sum()
    nulls = nulls[nulls > 0]
    if not nulls.empty:
        print(f"  - {name}: {nulls.to_dict()}")

print("\nPost-Cleaning Referential Integrity Check:")
valid_pids = set(projects_clean["project_id"])
valid_aids = set(activities_clean["activity_id"])
print(f"  - Orphan project_ids in activities            : {len(set(activities_clean['project_id']) - valid_pids)}")
print(f"  - Orphan project_ids in dependencies          : {len(set(deps_clean['project_id']) - valid_pids)}")
print(f"  - Orphan project_ids in monitoring_events     : {len(set(events_clean['project_id']) - valid_pids)}")
print(f"  - Orphan project_ids in milestone_outcomes    : {len(set(milestones_clean['project_id']) - valid_pids)}")
print(f"  - Orphan activity_ids in monitoring_events    : {len(set(events_clean['activity_id'].dropna()) - valid_aids)}")
print(f"  - Orphan milestone_ids in activities          : {len(set(milestones_clean['milestone_id']) - valid_aids)}")

print(f"\nCleaned files saved in {PROCESSED_DIR}:")
for f in sorted(PROCESSED_DIR.glob("*.csv")):
    print(f"  - {f.name} ({f.stat().st_size:,} bytes)")

# ------------------------------------------------------------------
# 9. OPTIONAL READ-ONLY VERIFICATION AGAINST injected_issues_log.csv
#    (NEVER used as a model feature — strictly for Step 3 audit verification)
# ------------------------------------------------------------------
issues_log_path = RAW_DIR / "injected_issues_log.csv"
if issues_log_path.exists():
    print("\n" + "=" * 80)
    print("READ-ONLY AUDIT CHECK: injected_issues_log.csv (VERIFICATION ONLY)")
    print("=" * 80)
    issues_log = pd.read_csv(issues_log_path)
    print(f"Shape: {issues_log.shape[0]} rows x {issues_log.shape[1]} columns")
    print(f"Columns: {list(issues_log.columns)}")
    print("\nFirst 10 rows of injected_issues_log.csv:")
    print(issues_log.head(10).to_string(index=False))
    # Summarize by categorical columns if present
    for col in issues_log.columns:
        if issues_log[col].nunique() <= 15:
            print(f"\nBreakdown by '{col}':")
            print(issues_log[col].value_counts(dropna=False).to_string())
# ---- Source notebook cell 10 ----
from pathlib import Path
import pandas as pd

RAW_DIR = Path((ROOT / 'data/raw'))
PROCESSED_DIR = Path((ROOT / 'data/processed'))

activities_clean = pd.read_csv(
    PROCESSED_DIR / "activities_clean.csv",
    parse_dates=["planned_start_date", "planned_finish_date", "actual_start_date", "actual_finish_date"],
)
deps_clean = pd.read_csv(PROCESSED_DIR / "activity_dependencies_clean.csv")
events_raw = pd.read_csv(RAW_DIR / "monitoring_events.csv", parse_dates=["event_date"])

# ------------------------------------------------------------------
# 1. PROGRAMMATIC CHECK FOR FINISH-TO-START (FS) ACTUAL DATE VIOLATIONS
# ------------------------------------------------------------------
act_dates = activities_clean[["activity_id", "actual_start_date", "actual_finish_date"]]

deps_check = (
    deps_clean
    .merge(
        act_dates.rename(columns={
            "activity_id": "predecessor_activity_id",
            "actual_start_date": "pred_actual_start",
            "actual_finish_date": "pred_actual_finish",
        }),
        on="predecessor_activity_id",
        how="left",
    )
    .merge(
        act_dates.rename(columns={
            "activity_id": "successor_activity_id",
            "actual_start_date": "succ_actual_start",
            "actual_finish_date": "succ_actual_finish",
        }),
        on="successor_activity_id",
        how="left",
    )
)

fs_violation_mask = (
    (deps_check["dependency_type"] == "Finish-to-Start")
    & deps_check["pred_actual_finish"].notna()
    & deps_check["succ_actual_start"].notna()
    & (deps_check["succ_actual_start"] < deps_check["pred_actual_finish"])
)

deps_clean["is_fs_actual_violation"] = fs_violation_mask.astype(int)
deps_clean.to_csv(PROCESSED_DIR / "activity_dependencies_clean.csv", index=False)

print("=" * 80)
print("STEP 3B-1: FINISH-TO-START (FS) ACTUAL-DATE VIOLATION CHECK")
print("=" * 80)
print(f"Total FS actual-date violations detected programmatically: {int(fs_violation_mask.sum())}")
if fs_violation_mask.any():
    cols = [
        "project_id", "predecessor_activity_id", "successor_activity_id",
        "pred_actual_finish", "succ_actual_start",
    ]
    print(deps_check.loc[fs_violation_mask, cols].to_string(index=False))

# ------------------------------------------------------------------
# 2. INSPECT THE 1 EXACT CONTENT-MATCHING EVENT PAIR
# ------------------------------------------------------------------
print("\n" + "=" * 80)
print("STEP 3B-2: INSPECT THE 1 EXACT CONTENT-MATCHING EVENT PAIR")
print("=" * 80)
content_cols = ["project_id", "activity_id", "event_date", "event_type", "severity", "event_description"]
dup_pair = events_raw[events_raw.duplicated(subset=content_cols, keep=False)].sort_values(
    ["project_id", "event_date", "event_sequence_number"]
)
print(dup_pair[["event_id", "project_id", "activity_id", "event_date", "event_type", "severity", "event_sequence_number"]].to_string(index=False))