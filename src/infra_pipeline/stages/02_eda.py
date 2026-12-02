"""Pipeline stage: 02 eda."""


# ---- Source notebook cell 4 ----
from pathlib import Path
import numpy as np
import pandas as pd

# ------------------------------------------------------------------
# 1. LOAD CORE TABLES & PARSE DATES IN MEMORY (RAW FILES UNTOUCHED)
# ------------------------------------------------------------------
RAW_DIR = Path((ROOT / 'data/raw'))
OUT_DIR = Path((ROOT / 'outputs/eda_charts'))
OUT_DIR.mkdir(parents=True, exist_ok=True)

if not (RAW_DIR / "projects.csv").exists():
    raise FileNotFoundError(
        "Raw CSVs not found in /content/data/raw. "
        "If Colab reset your runtime, re-run the Step 1 upload/extract cell first."
    )

projects = pd.read_csv(RAW_DIR / "projects.csv")
activities = pd.read_csv(RAW_DIR / "activities.csv")
dependencies = pd.read_csv(RAW_DIR / "activity_dependencies.csv")
events = pd.read_csv(RAW_DIR / "monitoring_events.csv")
milestones = pd.read_csv(RAW_DIR / "milestone_outcomes.csv")

# Parse date columns in memory for EDA calculations
for col in ["planned_start_date", "planned_finish_date", "actual_finish_date"]:
    projects[col] = pd.to_datetime(projects[col])

for col in ["planned_start_date", "planned_finish_date", "actual_start_date", "actual_finish_date"]:
    activities[col] = pd.to_datetime(activities[col])

events["event_date"] = pd.to_datetime(events["event_date"])

for col in ["planned_milestone_date", "actual_milestone_date"]:
    milestones[col] = pd.to_datetime(milestones[col])

# Derived durations for EDA
projects["planned_duration_days"] = (projects["planned_finish_date"] - projects["planned_start_date"]).dt.days
projects["actual_duration_days"] = (projects["actual_finish_date"] - projects["planned_start_date"]).dt.days
projects["computed_delay_days"] = (projects["actual_finish_date"] - projects["planned_finish_date"]).dt.days

milestones["computed_delay_days"] = (milestones["actual_milestone_date"] - milestones["planned_milestone_date"]).dt.days
milestones["delayed_ge_7d"] = (milestones["milestone_delay_days"] >= 7).astype(int)

# ------------------------------------------------------------------
# 2. HIGH-LEVEL DATASET COUNTS
# ------------------------------------------------------------------
print("=" * 80)
print("EDA 1: OVERALL DATASET COUNTS (SYNTHETIC DATASET)")
print("=" * 80)
print(f"Total projects             : {len(projects):,}")
print(f"Total activities           : {len(activities):,} (avg {len(activities)/len(projects):.1f} per project)")
print(f"Total dependencies         : {len(dependencies):,} (avg {len(dependencies)/len(projects):.1f} per project)")
print(f"Total monitoring events    : {len(events):,} (avg {len(events)/len(projects):.1f} per project)")
print(f"Total milestones           : {len(milestones):,} (avg {len(milestones)/len(projects):.1f} per project)")

# ------------------------------------------------------------------
# 3. PROJECTS: TYPES, DURATIONS & DELAYS
# ------------------------------------------------------------------
print("\n" + "=" * 80)
print("EDA 2: PROJECT TYPES, DURATIONS & DELAY DISTRIBUTION")
print("=" * 80)
proj_summary = projects.groupby("project_type").agg(
    n_projects=("project_id", "count"),
    n_delayed_status=("project_status", lambda s: (s == "Completed - Delayed").sum()),
    avg_planned_days=("planned_duration_days", "mean"),
    avg_actual_days=("actual_duration_days", "mean"),
    mean_delay_days=("total_delay_days", "mean"),
    median_delay_days=("total_delay_days", "median"),
    max_delay_days=("total_delay_days", "max"),
).round(2)
proj_summary["delayed_%"] = (proj_summary["n_delayed_status"] / proj_summary["n_projects"] * 100).round(1)
print(proj_summary.to_string())

print("\nOverall Project Duration & Delay Summary Statistics:")
print(projects[["planned_duration_days", "actual_duration_days", "total_delay_days"]].describe().round(2).to_string())
print(f"Check: projects.total_delay_days matches (actual - planned) on all rows? "
      f"{(projects['total_delay_days'] == projects['computed_delay_days']).all()}")

# ------------------------------------------------------------------
# 4. ACTIVITIES: CATEGORIES & DELAYS
# ------------------------------------------------------------------
print("\n" + "=" * 80)
print("EDA 3: ACTIVITY CATEGORIES & ACTIVITY DELAYS")
print("=" * 80)
act_summary = activities.groupby("activity_category").agg(
    n_activities=("activity_id", "count"),
    pct_late=("activity_status", lambda s: (s == "Completed Late").mean() * 100),
    mean_delay=("delay_days", "mean"),
    median_delay=("delay_days", "median"),
    max_delay=("delay_days", "max"),
).round(2).sort_values("n_activities", ascending=False)
print(act_summary.to_string())

# ------------------------------------------------------------------
# 5. MONITORING EVENTS: TYPES, SEVERITIES & PER-PROJECT FREQUENCY
# ------------------------------------------------------------------
print("\n" + "=" * 80)
print("EDA 4: MONITORING EVENT TYPES & SEVERITY DISTRIBUTION")
print("=" * 80)
evt_per_proj = events.groupby("project_id").size()
print(f"Events per project -> min={evt_per_proj.min()}, median={evt_per_proj.median():.1f}, "
      f"mean={evt_per_proj.mean():.1f}, max={evt_per_proj.max()}")

evt_summary = events.groupby("event_type").agg(
    count=("event_id", "count"),
    pct_of_events=("event_id", lambda s: len(s) / len(events) * 100),
    n_projects=("project_id", "nunique"),
    high_or_crit_pct=("severity", lambda s: s.isin(["High", "Critical"]).mean() * 100),
).round(2).sort_values("count", ascending=False)
print(evt_summary.to_string())

# Quick diagnostic on 'Milestone Slippage' events flagged in Step 1
ms_slip_events = events[events["event_type"] == "Milestone Slippage"].merge(
    activities[["activity_id", "is_milestone", "planned_finish_date", "actual_finish_date"]],
    on="activity_id",
    how="left"
)
print("\n[Diagnostic] 'Milestone Slippage' Event Inspection:")
print(f"  Total 'Milestone Slippage' events              : {len(ms_slip_events)}")
print(f"  Attached to a milestone activity (is_ms == 1)  : {(ms_slip_events['is_milestone'] == 1).sum()}")
print(f"  Attached to non-milestone activity (is_ms == 0): {(ms_slip_events['is_milestone'] == 0).sum()}")
print(f"  Missing activity_id                            : {ms_slip_events['activity_id'].isna().sum()}")
valid_diff = (ms_slip_events["event_date"] - ms_slip_events["planned_finish_date"]).dt.days.dropna()
if not valid_diff.empty:
    print(f"  (event_date - linked activity planned_finish)  : min={valid_diff.min():.0f}d, "
          f"median={valid_diff.median():.1f}d, max={valid_diff.max():.0f}d")

# ------------------------------------------------------------------
# 6. MILESTONE OUTCOMES & DELAY DISTRIBUTIONS
# ------------------------------------------------------------------
print("\n" + "=" * 80)
print("EDA 5: MILESTONE DELAY OUTCOMES & THRESHOLD CHECK")
print("=" * 80)
print(f"Check: milestone_delay_days matches (actual - planned) on all rows? "
      f"{(milestones['milestone_delay_days'] == milestones['computed_delay_days']).all()}")

print("\nCounts by Existing Flags vs. >=7 Days Threshold:")
for col, label in [
    ("is_delayed", "Raw is_delayed (existing column)"),
    ("is_significant_delay", "Raw is_significant_delay (existing column)"),
    ("delayed_ge_7d", "Computed milestone_delay_days >= 7"),
]:
    n1 = int(milestones[col].sum())
    n0 = len(milestones) - n1
    min_pos = milestones.loc[milestones[col] == 1, "milestone_delay_days"].min()
    max_neg = milestones.loc[milestones[col] == 0, "milestone_delay_days"].max()
    print(f"  - {label:42s}: Delayed={n1:3d} ({n1/len(milestones)*100:5.1f}%), "
          f"Not Delayed={n0:3d} ({n0/len(milestones)*100:5.1f}%) | "
          f"cutoff check: max(0)={max_neg}d, min(1)={min_pos}d")

print("\nMilestone Delay Days Summary Statistics:")
print(milestones["milestone_delay_days"].describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9, 0.95]).round(2).to_string())

print("\nDelay Breakdown by Milestone Name:")
ms_by_name = milestones.groupby("milestone_name").agg(
    n_milestones=("milestone_id", "count"),
    mean_delay=("milestone_delay_days", "mean"),
    median_delay=("milestone_delay_days", "median"),
    max_delay=("milestone_delay_days", "max"),
    pct_ge_7d=("delayed_ge_7d", lambda s: s.mean() * 100),
).round(2).sort_values("pct_ge_7d", ascending=False)
print(ms_by_name.to_string())
# ---- Source notebook cell 5 ----
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")

# ------------------------------------------------------------------
# FIGURE 1: Project Types & Delay Status + Project Duration vs Delay
# ------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

# 1A: Stacked bar of Project Types by Project Status
pt_status = pd.crosstab(projects["project_type"], projects["project_status"])
pt_status = pt_status.loc[pt_status.sum(axis=1).sort_values(ascending=False).index]
pt_status.plot(
    kind="bar",
    stacked=True,
    ax=axes[0],
    color=["#E15759", "#4E79A7"] if list(pt_status.columns)[0].endswith("Delayed") else ["#4E79A7", "#E15759"],
    edgecolor="white",
)
axes[0].set_title("Projects by Infrastructure Type and Completion Status", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Project Type")
axes[0].set_ylabel("Number of Projects")
axes[0].tick_params(axis="x", rotation=25)
axes[0].legend(title="Project Status")

# 1B: Distribution of Project Total Delay Days
sns.histplot(projects["total_delay_days"], bins=20, kde=True, color="#4E79A7", ax=axes[1])
axes[1].axvline(0, color="black", linestyle="--", linewidth=1.2, label="On Time (0 days)")
axes[1].axvline(7, color="#E15759", linestyle="--", linewidth=1.2, label="7-day Threshold")
axes[1].set_title("Distribution of Overall Project Delay (Days)", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Total Project Delay (Days)")
axes[1].set_ylabel("Number of Projects")
axes[1].legend()

plt.tight_layout()
plt.savefig(OUT_DIR / "01_projects_type_and_delay.png", dpi=150, bbox_inches="tight")
plt.show()

# ------------------------------------------------------------------
# FIGURE 2: Planned vs. Actual Project Duration Distribution
# ------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

sns.histplot(projects["planned_duration_days"], bins=18, color="#4E79A7", alpha=0.55, label="Planned Duration", ax=axes[0])
sns.histplot(projects["actual_duration_days"], bins=18, color="#F28E2B", alpha=0.55, label="Actual Duration", ax=axes[0])
axes[0].set_title("Planned vs. Actual Project Duration Distribution", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Project Duration (Days)")
axes[0].set_ylabel("Number of Projects")
axes[0].legend()

sns.boxplot(data=projects, x="project_type", y="total_delay_days", color="#76B7B2", ax=axes[1])
axes[1].axhline(0, color="black", linestyle="--", linewidth=1)
axes[1].set_title("Project Delay Spread by Infrastructure Type", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Project Type")
axes[1].set_ylabel("Total Delay (Days)")
axes[1].tick_params(axis="x", rotation=25)

plt.tight_layout()
plt.savefig(OUT_DIR / "02_project_duration_and_type_delay.png", dpi=150, bbox_inches="tight")
plt.show()

# ------------------------------------------------------------------
# FIGURE 3: Activity Categories & Monitoring Event Frequencies
# ------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(16, 7))

act_counts = activities["activity_category"].value_counts().sort_values()
axes[0].barh(act_counts.index, act_counts.values, color="#59A14F")
axes[0].set_title("Activity Count by Category (n = 7,371)", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Number of Activities")
axes[0].set_ylabel("Activity Category")
for i, v in enumerate(act_counts.values):
    axes[0].text(v + 20, i, f"{v:,}", va="center", fontsize=9)

evt_counts = events["event_type"].value_counts().sort_values()
colors = ["#E15759" if e == "Milestone Slippage" else "#4E79A7" for e in evt_counts.index]
axes[1].barh(evt_counts.index, evt_counts.values, color=colors)
axes[1].set_title("Monitoring Event Frequency by Type (n = 3,860)\n(Red = Potential Leakage Event)", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Number of Events")
axes[1].set_ylabel("Event Type")
for i, v in enumerate(evt_counts.values):
    axes[1].text(v + 4, i, f"{v:,}", va="center", fontsize=8.5)

plt.tight_layout()
plt.savefig(OUT_DIR / "03_activity_categories_and_events.png", dpi=150, bbox_inches="tight")
plt.show()

# ------------------------------------------------------------------
# FIGURE 4: Milestone Delay Distribution & Delay Rate by Milestone Type
# ------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

sns.histplot(milestones["milestone_delay_days"], bins=30, kde=True, color="#B07AA1", ax=axes[0])
axes[0].axvline(0, color="black", linestyle="--", linewidth=1.2, label="On Time (0 days)")
axes[0].axvline(7, color="#E15759", linestyle="--", linewidth=1.4, label="7-day Delay Threshold")
axes[0].set_title("Distribution of Milestone Delay Days (n = 700)", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Milestone Delay (Days = Actual - Planned)")
axes[0].set_ylabel("Number of Milestones")
axes[0].legend()

ms_order = milestones.groupby("milestone_name")["milestone_delay_days"].median().sort_values().index
sns.boxplot(data=milestones, y="milestone_name", x="milestone_delay_days", order=ms_order, color="#EDC948", ax=axes[1])
axes[1].axvline(0, color="black", linestyle="--", linewidth=1)
axes[1].axvline(7, color="#E15759", linestyle="--", linewidth=1.2)
axes[1].set_title("Milestone Delay Distribution by Milestone Type", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Milestone Delay (Days)")
axes[1].set_ylabel("Milestone Name")

plt.tight_layout()
plt.savefig(OUT_DIR / "04_milestone_delay_distribution.png", dpi=150, bbox_inches="tight")
plt.show()

print(f"Static charts saved to: {OUT_DIR}")
# ---- Source notebook cell 6 ----
import plotly.express as px
import plotly.graph_objects as go

# ------------------------------------------------------------------
# PLOTLY CHART 1: Planned vs. Actual Milestone Completion Dates
# ------------------------------------------------------------------
ms_plot = milestones.merge(projects[["project_id", "project_name", "project_type"]], on="project_id", how="left")
ms_plot["delay_group"] = np.where(ms_plot["milestone_delay_days"] >= 7, "Delayed (>= 7 days)", "On-Time / Minor (< 7 days)")

min_ms_dt = min(ms_plot["planned_milestone_date"].min(), ms_plot["actual_milestone_date"].min())
max_ms_dt = max(ms_plot["planned_milestone_date"].max(), ms_plot["actual_milestone_date"].max())

fig1 = px.scatter(
    ms_plot,
    x="planned_milestone_date",
    y="actual_milestone_date",
    color="delay_group",
    color_discrete_map={"Delayed (>= 7 days)": "#E15759", "On-Time / Minor (< 7 days)": "#4E79A7"},
    hover_data=["project_id", "project_type", "milestone_name", "milestone_delay_days"],
    title="Planned vs. Actual Milestone Completion Dates (Points Above Line = Late)",
    labels={
        "planned_milestone_date": "Planned Milestone Date",
        "actual_milestone_date": "Actual Milestone Date",
        "delay_group": "Delay Group",
    },
    opacity=0.75,
)
fig1.add_trace(
    go.Scatter(
        x=[min_ms_dt, max_ms_dt],
        y=[min_ms_dt, max_ms_dt],
        mode="lines",
        line=dict(color="black", dash="dash", width=1.5),
        name="On-Time Reference (Actual = Planned)",
    )
)
fig1.update_layout(height=550)
fig1.show()

# ------------------------------------------------------------------
# PLOTLY CHART 2: Project Planned Duration vs. Total Project Delay
# ------------------------------------------------------------------
fig2 = px.scatter(
    projects,
    x="planned_duration_days",
    y="total_delay_days",
    color="project_type",
    symbol="project_status",
    hover_data=["project_id", "project_name", "location", "planned_finish_date", "actual_finish_date"],
    title="Project Planned Duration vs. Total Delay Days by Project Type",
    labels={
        "planned_duration_days": "Planned Duration (Days)",
        "total_delay_days": "Total Project Delay (Days)",
        "project_type": "Project Type",
    },
)
fig2.add_hline(y=0, line_dash="dash", line_color="black")
fig2.add_hline(y=7, line_dash="dot", line_color="#E15759", annotation_text="7-day line")
fig2.update_layout(height=500)
fig2.show()

# ------------------------------------------------------------------
# PLOTLY CHART 3: Event Types Broken Down by Severity
# ------------------------------------------------------------------
evt_sev = events.copy()
evt_sev["severity_clean"] = evt_sev["severity"].fillna("Missing")
sev_counts = evt_sev.groupby(["event_type", "severity_clean"]).size().reset_index(name="count")
evt_order = events["event_type"].value_counts().index.tolist()

fig3 = px.bar(
    sev_counts,
    y="event_type",
    x="count",
    color="severity_clean",
    orientation="h",
    category_orders={
        "event_type": evt_order,
        "severity_clean": ["Low", "Medium", "High", "Critical", "Missing"],
    },
    color_discrete_map={
        "Low": "#76B7B2",
        "Medium": "#EDC948",
        "High": "#F28E2B",
        "Critical": "#E15759",
        "Missing": "#BAB0AC",
    },
    title="Monitoring Event Types by Severity Level",
    labels={"event_type": "Event Type", "count": "Event Count", "severity_clean": "Severity"},
)
fig3.update_layout(height=650, yaxis={"autorange": "reversed"})
fig3.show()