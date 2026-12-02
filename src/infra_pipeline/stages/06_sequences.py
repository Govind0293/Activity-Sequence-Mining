"""Pipeline stage: 06 sequences."""


# ---- Source notebook cell 18 ----
import json
from pathlib import Path
import pandas as pd

# ------------------------------------------------------------------
# 1. SEQUENCE PREPARATION CONFIGURATION
# ------------------------------------------------------------------
EXCLUDE_LEAKAGE_EVENTS = True      # Exclude 'Milestone Slippage' outcome events
INCLUSIVE_PLANNED_DATE = True      # True -> event_date <= planned_milestone_date

PROCESSED_DIR = Path((ROOT / 'data/processed'))
OUT_DIR = Path((ROOT / 'outputs/step6_sequences'))
OUT_DIR.mkdir(parents=True, exist_ok=True)

required_files = [
    "projects_clean.csv",
    "activities_clean.csv",
    "monitoring_events_clean.csv",
    "milestone_outcomes_labeled.csv",
]
if not all((PROCESSED_DIR / f).exists() for f in required_files):
    raise FileNotFoundError(
        "Required cleaned/labeled CSVs not found in /content/data/processed. "
        "Re-run Step 1 extraction, Step 3 Cell 2, and Step 4 Cell 1 first."
    )

projects = pd.read_csv(
    PROCESSED_DIR / "projects_clean.csv",
    parse_dates=["planned_start_date", "planned_finish_date", "actual_finish_date"],
)
activities = pd.read_csv(
    PROCESSED_DIR / "activities_clean.csv",
    parse_dates=["planned_start_date", "planned_finish_date", "actual_start_date", "actual_finish_date"],
)
events = pd.read_csv(
    PROCESSED_DIR / "monitoring_events_clean.csv",
    parse_dates=["event_date"],
)
milestones = pd.read_csv(
    PROCESSED_DIR / "milestone_outcomes_labeled.csv",
    parse_dates=["planned_milestone_date", "actual_milestone_date"],
)

# ------------------------------------------------------------------
# 2. FILTER & SORT CANDIDATE MONITORING EVENTS
# ------------------------------------------------------------------
events_work = events.copy()

# Attach activity_category if activity_id is present (for optional context/filtering)
act_cat_map = activities.set_index("activity_id")["activity_category"]
events_work["activity_category"] = events_work["activity_id"].map(act_cat_map).fillna("Project-Level")

n_events_total = len(events_work)
n_leakage_excluded = 0

if EXCLUDE_LEAKAGE_EVENTS:
    if "is_outcome_leakage_event" in events_work.columns:
        leak_mask = events_work["is_outcome_leakage_event"] == 1
    else:
        leak_mask = events_work["event_type"] == "Milestone Slippage"
    n_leakage_excluded = int(leak_mask.sum())
    events_work = events_work[~leak_mask].copy()

# Deterministic chronological ordering per project
events_work = events_work.sort_values(
    ["project_id", "event_date", "event_sequence_number", "event_id"]
).reset_index(drop=True)

# ------------------------------------------------------------------
# 3. PAIR EVENTS WITH (project_id, milestone_id) CASES (STRICTLY PRE-PLAN)
# ------------------------------------------------------------------
ms_cases = milestones.merge(
    projects[["project_id", "project_name", "project_type", "location", "project_status"]],
    on="project_id",
    how="left",
)
ms_cases["sequence_case_id"] = ms_cases["project_id"] + "::" + ms_cases["milestone_id"]

# Join on project_id and keep only events occurring on or before planned_milestone_date
paired = ms_cases[
    [
        "sequence_case_id",
        "project_id",
        "project_type",
        "milestone_id",
        "milestone_name",
        "milestone_order_in_project",
        "planned_milestone_date",
        "actual_milestone_date",
        "milestone_delay_days",
        "is_delayed",
        "delay_category",
    ]
].merge(
    events_work[
        [
            "project_id",
            "event_id",
            "activity_id",
            "activity_category",
            "event_scope",
            "event_date",
            "event_type",
            "severity",
            "event_sequence_number",
        ]
    ],
    on="project_id",
    how="inner",
)

n_post_plan_excluded = int(
    (
        paired["event_date"] > paired["planned_milestone_date"]
        if INCLUSIVE_PLANNED_DATE
        else paired["event_date"] >= paired["planned_milestone_date"]
    ).sum()
)

if INCLUSIVE_PLANNED_DATE:
    valid_paired = paired[paired["event_date"] <= paired["planned_milestone_date"]].copy()
else:
    valid_paired = paired[paired["event_date"] < paired["planned_milestone_date"]].copy()

# Sort chronologically within each sequence case
valid_paired = valid_paired.sort_values(
    ["sequence_case_id", "event_date", "event_sequence_number", "event_id"]
).reset_index(drop=True)

# Compute lead time (days between event occurrence and planned milestone date)
valid_paired["days_before_planned_milestone"] = (
    valid_paired["planned_milestone_date"] - valid_paired["event_date"]
).dt.days
valid_paired["event_pos_in_case"] = valid_paired.groupby("sequence_case_id").cumcount() + 1

# ------------------------------------------------------------------
# 4. AGGREGATE INTO ONE SEQUENCE RECORD PER (project_id, milestone_id)
# ------------------------------------------------------------------
seq_grouped = (
    valid_paired.groupby("sequence_case_id", sort=False)
    .agg(
        event_sequence=("event_type", list),
        event_dates=("event_date", lambda s: [d.strftime("%Y-%m-%d") for d in s]),
        event_ids=("event_id", list),
        days_before_planned_list=("days_before_planned_milestone", list),
        seq_length=("event_type", "count"),
        unique_event_types=("event_type", "nunique"),
        first_event_date=("event_date", "min"),
        last_event_date=("event_date", "max"),
        min_lead_time_days=("days_before_planned_milestone", "min"),
        max_lead_time_days=("days_before_planned_milestone", "max"),
    )
    .reset_index()
)

sequences_df = ms_cases[
    [
        "sequence_case_id",
        "project_id",
        "project_name",
        "project_type",
        "milestone_id",
        "milestone_name",
        "milestone_order_in_project",
        "planned_milestone_date",
        "actual_milestone_date",
        "milestone_delay_days",
        "is_delayed",
        "delay_category",
        "data_label",
    ]
].merge(seq_grouped, on="sequence_case_id", how="left")

# Fill empty sequences (milestones with 0 pre-plan events) cleanly
empty_mask = sequences_df["event_sequence"].isna()
for col in ["event_sequence", "event_dates", "event_ids", "days_before_planned_list"]:
    sequences_df[col] = sequences_df[col].apply(lambda x: x if isinstance(x, list) else [])

sequences_df["seq_length"] = sequences_df["seq_length"].fillna(0).astype(int)
sequences_df["unique_event_types"] = sequences_df["unique_event_types"].fillna(0).astype(int)
sequences_df["has_events"] = (sequences_df["seq_length"] > 0).astype(int)

# ------------------------------------------------------------------
# 5. PRINT SUMMARY & LEAKAGE VERIFICATION CHECKS
# ------------------------------------------------------------------
print("=" * 80)
print("STEP 6.1: SEQUENCE DATASET SUMMARY (SYNTHETIC DATA)")
print("=" * 80)
print(f"Total clean monitoring events               : {n_events_total:,}")
print(f"Leakage events excluded ('Milestone Slippage'): {n_leakage_excluded:,}")
print(f"Post-plan candidate pairs excluded          : {n_post_plan_excluded:,}")
print(f"Total sequence cases (project x milestone)  : {len(sequences_df):,}")
print(f"Cases with >= 1 pre-plan event              : {int(sequences_df['has_events'].sum()):,} "
      f"({sequences_df['has_events'].mean()*100:.1f}%)")
print(f"Cases with 0 pre-plan events (empty seq)    : {int((sequences_df['seq_length'] == 0).sum()):,}")
print(f"Distinct event tokens in sequences          : "
      f"{len({tok for seq in sequences_df['event_sequence'] for tok in seq})}")

print("\nSequence Length Summary (All 700 Cases):")
print(sequences_df["seq_length"].describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).round(2).to_string())

print("\nSequence Length by Delay Status (is_delayed):")
print(
    sequences_df.groupby("is_delayed")["seq_length"]
    .agg(["count", "mean", "median", "min", "max"])
    .round(2)
    .to_string()
)

print("\nLeakage & Chronology Safety Checks:")
# Check 1: No 'Milestone Slippage' in any sequence
has_slip_token = any("Milestone Slippage" in seq for seq in sequences_df["event_sequence"])
print(f"  1. Any 'Milestone Slippage' token in sequences : {has_slip_token} (Expected: False)")
# Check 2: Every last_event_date <= planned_milestone_date
non_empty = sequences_df[sequences_df["seq_length"] > 0]
date_safe = (non_empty["last_event_date"] <= non_empty["planned_milestone_date"]).all()
print(f"  2. All last_event_date <= planned_milestone_date: {date_safe} (Expected: True)")
# Check 3: No target columns inside event_sequence strings
target_leak = any(
    any(k in tok.lower() for tok in seq for k in ["delay", "slippage", "on-time", "on_time"])
    for seq in sequences_df["event_sequence"]
)
print(f"  3. Any outcome/delay keyword in sequence items : {target_leak} (Expected: False)")

# ------------------------------------------------------------------
# 6. DISPLAY EXAMPLE SEQUENCES (DELAYED & NON-DELAYED)
# ------------------------------------------------------------------
print("\n" + "=" * 80)
print("STEP 6.2: EXAMPLE ACTIVITY SEQUENCES (DELAYED vs. NOT DELAYED)")
print("=" * 80)

def print_example_cases(df_sub: pd.DataFrame, title: str, n: int = 4):
    print(f"\n--- {title} ---")
    for _, row in df_sub.head(n).iterrows():
        seq_preview = row["event_sequence"][:8]
        more_txt = f" ... (+{len(row['event_sequence']) - 8} more)" if len(row["event_sequence"]) > 8 else ""
        print(
            f"Case: {row['sequence_case_id']} | Type: {row['project_type']} | "
            f"Milestone #{row['milestone_order_in_project']}: {row['milestone_name']}"
        )
        print(
            f"  Planned: {row['planned_milestone_date'].strftime('%Y-%m-%d')} | "
            f"Actual: {row['actual_milestone_date'].strftime('%Y-%m-%d')} | "
            f"Delay: {row['milestone_delay_days']}d | is_delayed={row['is_delayed']} ({row['delay_category']})"
        )
        print(
            f"  Length: {row['seq_length']} events | "
            f"Window: {row['first_event_date'].strftime('%Y-%m-%d') if pd.notna(row['first_event_date']) else 'N/A'} "
            f"to {row['last_event_date'].strftime('%Y-%m-%d') if pd.notna(row['last_event_date']) else 'N/A'} | "
            f"Lead time to plan: {row['min_lead_time_days']}..{row['max_lead_time_days']}d"
        )
        print(f"  Sequence: {seq_preview}{more_txt}")

# Pick non-empty illustrative examples across delayed and non-delayed milestones
delayed_examples = sequences_df[(sequences_df["is_delayed"] == 1) & (sequences_df["seq_length"] >= 4)]
ontime_examples = sequences_df[(sequences_df["is_delayed"] == 0) & (sequences_df["seq_length"] >= 4)]

print_example_cases(delayed_examples, "Sample DELAYED Milestone Sequences (is_delayed = 1)", n=4)
print_example_cases(ontime_examples, "Sample NOT-DELAYED Milestone Sequences (is_delayed = 0)", n=4)

# ------------------------------------------------------------------
# 7. SAVE PREPARED SEQUENCE ARTIFACTS FOR STEP 7 & STEP 8
# ------------------------------------------------------------------
parquet_path = PROCESSED_DIR / "milestone_sequences.parquet"
sequences_df.to_parquet(parquet_path, index=False)

# Also save a JSON-serialized CSV version for portability / inspection
sequences_csv_export = sequences_df.copy()
for col in ["event_sequence", "event_dates", "event_ids", "days_before_planned_list"]:
    sequences_csv_export[col] = sequences_csv_export[col].apply(json.dumps)
csv_seq_path = PROCESSED_DIR / "milestone_sequences.csv"
sequences_csv_export.to_csv(csv_seq_path, index=False)

# Save case-level event detail table (useful for Step 8 lead-time & event traceability)
valid_paired.to_parquet(PROCESSED_DIR / "sequence_case_events.parquet", index=False)

print(f"\nSaved sequence artifacts:")
print(f"  - {parquet_path} ({parquet_path.stat().st_size:,} bytes)")
print(f"  - {csv_seq_path} ({csv_seq_path.stat().st_size:,} bytes)")
print(f"  - {PROCESSED_DIR / 'sequence_case_events.parquet'} "
      f"({(PROCESSED_DIR / 'sequence_case_events.parquet').stat().st_size:,} bytes)")
# ---- Source notebook cell 19 ----
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")

fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.5))

# Panel A: Sequence length distribution by delay status
sns.histplot(
    data=sequences_df,
    x="seq_length",
    hue="is_delayed",
    bins=25,
    element="step",
    stat="density",
    common_norm=False,
    palette={0: "#4E79A7", 1: "#E15759"},
    ax=axes[0],
)
axes[0].set_title(
    "Pre-Milestone Sequence Length Density by Delay Status\n(Leakage Events Excluded, <= Planned Date)",
    fontsize=11,
    fontweight="bold",
)
axes[0].set_xlabel("Number of Prior Events in Sequence Case")
axes[0].set_ylabel("Density")

# Panel B: Mean sequence length across milestone order (1 to 7)
order_len = (
    sequences_df.groupby(["milestone_order_in_project", "is_delayed"])["seq_length"]
    .mean()
    .reset_index()
)
sns.lineplot(
    data=order_len,
    x="milestone_order_in_project",
    y="seq_length",
    hue="is_delayed",
    marker="o",
    linewidth=2.2,
    palette={0: "#4E79A7", 1: "#E15759"},
    ax=axes[1],
)
axes[1].set_title("Average Pre-Milestone Sequence Length by Milestone Order (1–7)", fontsize=11, fontweight="bold")
axes[1].set_xlabel("Milestone Order Within Project (1 = Earliest, 7 = Handover)")
axes[1].set_ylabel("Mean Sequence Length (Events)")
axes[1].set_xticks(range(1, 8))

plt.tight_layout()
seq_chart_path = OUT_DIR / "step6_sequence_lengths.png"
plt.savefig(seq_chart_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"Saved Step 6 chart to: {seq_chart_path}")