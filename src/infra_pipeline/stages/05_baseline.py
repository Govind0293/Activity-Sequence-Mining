"""Pipeline stage: 05 baseline."""


# ---- Source notebook cell 15 ----
import json
from pathlib import Path
import pandas as pd

# ------------------------------------------------------------------
# 1. LOAD LABELED MILESTONES & CLEANED PROJECTS
# ------------------------------------------------------------------
PROCESSED_DIR = Path((ROOT / 'data/processed'))
OUT_DIR = Path((ROOT / 'outputs/step5_baseline'))
OUT_DIR.mkdir(parents=True, exist_ok=True)

ms_path = PROCESSED_DIR / "milestone_outcomes_labeled.csv"
proj_path = PROCESSED_DIR / "projects_clean.csv"

if not ms_path.exists() or not proj_path.exists():
    raise FileNotFoundError(
        "Required files not found in /content/data/processed. "
        "Re-run Step 1 extraction, Step 3 Cell 2, and Step 4 Cell 1 first."
    )

milestones = pd.read_csv(
    ms_path, parse_dates=["planned_milestone_date", "actual_milestone_date"]
)
projects = pd.read_csv(
    proj_path, parse_dates=["planned_start_date", "planned_finish_date", "actual_finish_date"]
)

# Merge project metadata onto milestones for richer baseline breakdowns
ms = milestones.merge(
    projects[["project_id", "project_name", "project_type", "location", "project_status", "total_delay_days"]],
    on="project_id",
    how="left",
)

cat_order = ["On-Time", "Minor Delay", "Moderate Delay", "Severe Delay"]
ms["delay_category"] = pd.Categorical(ms["delay_category"], categories=cat_order, ordered=True)

# ------------------------------------------------------------------
# 2. OVERALL BASELINE METRICS
# ------------------------------------------------------------------
total_ms = len(ms)
delayed_ms = int(ms["is_delayed"].sum())
not_delayed_ms = total_ms - delayed_ms
delayed_pct = round(delayed_ms / total_ms * 100, 2)
severe_ms = int((ms["delay_category"] == "Severe Delay").sum())
moderate_ms = int((ms["delay_category"] == "Moderate Delay").sum())

delayed_only = ms[ms["is_delayed"] == 1]

baseline_kpis = {
    "dataset_type": "SYNTHETIC",
    "delay_threshold_days": int(ms["delay_threshold_days"].iloc[0]),
    "total_projects": int(ms["project_id"].nunique()),
    "total_milestones": total_ms,
    "delayed_milestones": delayed_ms,
    "not_delayed_milestones": not_delayed_ms,
    "delayed_milestone_pct": delayed_pct,
    "moderate_delay_count": moderate_ms,
    "severe_delay_count": severe_ms,
    "overall_mean_delay_days": round(float(ms["milestone_delay_days"].mean()), 2),
    "overall_median_delay_days": round(float(ms["milestone_delay_days"].median()), 2),
    "delayed_only_mean_days": round(float(delayed_only["milestone_delay_days"].mean()), 2),
    "delayed_only_median_days": round(float(delayed_only["milestone_delay_days"].median()), 2),
    "baseline_advance_warning_lead_time_days": 0.0,
}

print("=" * 80)
print("BASELINE 1: OVERALL MILESTONE-SLIP COUNTING SUMMARY (SYNTHETIC DATA)")
print("=" * 80)
for k, v in baseline_kpis.items():
    print(f"  {k:42s}: {v}")

# ------------------------------------------------------------------
# 3. PROJECT-LEVEL MILESTONE SLIPPAGE (FREQUENT-SLIP PROJECTS)
# ------------------------------------------------------------------
proj_slips = (
    ms.groupby(["project_id", "project_name", "project_type", "project_status"], as_index=False)
    .agg(
        total_milestones=("milestone_id", "count"),
        delayed_milestones=("is_delayed", "sum"),
        moderate_delays=("delay_category", lambda s: (s == "Moderate Delay").sum()),
        severe_delays=("delay_category", lambda s: (s == "Severe Delay").sum()),
        mean_ms_delay_days=("milestone_delay_days", "mean"),
        max_ms_delay_days=("milestone_delay_days", "max"),
        cumulative_positive_slip_days=("milestone_delay_days", lambda s: s[s > 0].sum()),
    )
)
proj_slips["slip_rate_%"] = (proj_slips["delayed_milestones"] / proj_slips["total_milestones"] * 100).round(1)
proj_slips["mean_ms_delay_days"] = proj_slips["mean_ms_delay_days"].round(2)
proj_slips = proj_slips.sort_values(
    ["delayed_milestones", "severe_delays", "max_ms_delay_days"], ascending=False
).reset_index(drop=True)

print("\n" + "=" * 80)
print("BASELINE 2: DISTRIBUTION OF DELAYED MILESTONES PER PROJECT (OUT OF 7)")
print("=" * 80)
slip_dist = proj_slips["delayed_milestones"].value_counts().sort_index()
slip_dist_df = pd.DataFrame({
    "delayed_milestones_in_project": slip_dist.index,
    "n_projects": slip_dist.values,
    "pct_of_projects": (slip_dist.values / len(proj_slips) * 100).round(1),
})
print(slip_dist_df.to_string(index=False))

n_proj_ge3 = int((proj_slips["delayed_milestones"] >= 3).sum())
n_proj_zero = int((proj_slips["delayed_milestones"] == 0).sum())
print(f"\nProjects with 0 delayed milestones      : {n_proj_zero} / {len(proj_slips)}")
print(f"Projects with >= 3 delayed milestones   : {n_proj_ge3} / {len(proj_slips)} (frequent-slip projects)")

print("\nTop 15 Projects with Most Frequent Milestone Slippage:")
cols_p = [
    "project_id", "project_type", "delayed_milestones", "slip_rate_%",
    "moderate_delays", "severe_delays", "mean_ms_delay_days", "max_ms_delay_days",
]
print(proj_slips[cols_p].head(15).to_string(index=False))

# ------------------------------------------------------------------
# 4. PROJECT-TYPE MILESTONE SLIPPAGE
# ------------------------------------------------------------------
print("\n" + "=" * 80)
print("BASELINE 3: MILESTONE SLIPPAGE BY PROJECT TYPE")
print("=" * 80)
type_slips = (
    ms.groupby("project_type")
    .agg(
        n_projects=("project_id", "nunique"),
        total_milestones=("milestone_id", "count"),
        delayed_milestones=("is_delayed", "sum"),
        delayed_pct=("is_delayed", lambda s: s.mean() * 100),
        severe_delays=("delay_category", lambda s: (s == "Severe Delay").sum()),
        mean_delay_days=("milestone_delay_days", "mean"),
    )
    .round(2)
    .sort_values("delayed_pct", ascending=False)
)
print(type_slips.to_string())

# ------------------------------------------------------------------
# 5. COMMONLY DELAYED MILESTONE TYPES
# ------------------------------------------------------------------
print("\n" + "=" * 80)
print("BASELINE 4: COMMONLY DELAYED MILESTONE TYPES (RANKED BY SLIP RATE)")
print("=" * 80)
ms_type_slips = (
    ms.groupby("milestone_name", as_index=False)
    .agg(
        total_milestones=("milestone_id", "count"),
        delayed_count=("is_delayed", "sum"),
        on_time_count=("delay_category", lambda s: (s == "On-Time").sum()),
        minor_count=("delay_category", lambda s: (s == "Minor Delay").sum()),
        moderate_count=("delay_category", lambda s: (s == "Moderate Delay").sum()),
        severe_count=("delay_category", lambda s: (s == "Severe Delay").sum()),
        mean_delay_days=("milestone_delay_days", "mean"),
        median_delay_days=("milestone_delay_days", "median"),
        max_delay_days=("milestone_delay_days", "max"),
    )
)
ms_type_slips["delayed_%"] = (ms_type_slips["delayed_count"] / ms_type_slips["total_milestones"] * 100).round(2)
ms_type_slips["mean_delay_days"] = ms_type_slips["mean_delay_days"].round(2)
ms_type_slips = ms_type_slips.sort_values(["delayed_%", "delayed_count"], ascending=False).reset_index(drop=True)
print(ms_type_slips.to_string(index=False))

# ------------------------------------------------------------------
# 6. PLANNED VS. ACTUAL COMPLETION DATE COMPARISON
# ------------------------------------------------------------------
print("\n" + "=" * 80)
print("BASELINE 5: PLANNED VS. ACTUAL MILESTONE COMPLETION COMPARISON")
print("=" * 80)
early_cnt = int((ms["milestone_delay_days"] < 0).sum())
exact_cnt = int((ms["milestone_delay_days"] == 0).sum())
late_1_6 = int(((ms["milestone_delay_days"] >= 1) & (ms["milestone_delay_days"] < 7)).sum())
late_ge_7 = int((ms["milestone_delay_days"] >= 7).sum())
print(f"Finished Early   (Actual < Planned)       : {early_cnt:3d} ({early_cnt/total_ms*100:5.1f}%)")
print(f"Finished On-Date (Actual == Planned)      : {exact_cnt:3d} ({exact_cnt/total_ms*100:5.1f}%)")
print(f"Minor Late       (1 to 6 days late)       : {late_1_6:3d} ({late_1_6/total_ms*100:5.1f}%)")
print(f"Delayed          (>= 7 days late)         : {late_ge_7:3d} ({late_ge_7/total_ms*100:5.1f}%)")

# ------------------------------------------------------------------
# 7. SAVE BASELINE ARTIFACTS FOR STEP 9 & STEP 10
# ------------------------------------------------------------------
proj_slips.to_csv(OUT_DIR / "baseline_project_slips.csv", index=False)
ms_type_slips.to_csv(OUT_DIR / "baseline_milestone_type_slips.csv", index=False)
with open(OUT_DIR / "baseline_summary_metrics.json", "w") as f:
    json.dump(baseline_kpis, f, indent=2)

print(f"\nSaved baseline tables & metrics to: {OUT_DIR}")
# ---- Source notebook cell 16 ----
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go

sns.set_theme(style="whitegrid", context="notebook")

# ------------------------------------------------------------------
# FIGURE 1: Project-Level Milestone Slippage Frequency & Top 15 Projects
# ------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(16, 5.8))

# 1A: Histogram/Bar of Delayed Milestones per Project
bars = axes[0].bar(
    slip_dist_df["delayed_milestones_in_project"],
    slip_dist_df["n_projects"],
    color="#4E79A7",
    edgecolor="white",
)
axes[0].set_title("Baseline: Distribution of Delayed Milestones per Project\n(Out of 7 Milestones per Project)", fontsize=11.5, fontweight="bold")
axes[0].set_xlabel("Number of Delayed Milestones (>= 7 days) in Project")
axes[0].set_ylabel("Number of Projects")
axes[0].set_xticks(slip_dist_df["delayed_milestones_in_project"])
for bar, val in zip(bars, slip_dist_df["n_projects"]):
    axes[0].text(bar.get_x() + bar.get_width() / 2, val + 0.5, str(val), ha="center", va="bottom", fontweight="bold")

# 1B: Top 15 Projects by Delayed Milestone Count (Stacked: Moderate vs Severe)
top15 = proj_slips.head(15).iloc[::-1]
axes[1].barh(top15["project_id"], top15["moderate_delays"], color="#F28E2B", label="Moderate Delay (7–21d)")
axes[1].barh(top15["project_id"], top15["severe_delays"], left=top15["moderate_delays"], color="#E15759", label="Severe Delay (>= 22d)")
axes[1].set_title("Top 15 Projects with Most Frequent Milestone Slippage", fontsize=11.5, fontweight="bold")
axes[1].set_xlabel("Number of Delayed Milestones (out of 7)")
axes[1].set_ylabel("Project ID")
axes[1].set_xlim(0, 7.6)
axes[1].legend(loc="lower right")

plt.tight_layout()
plt.savefig(OUT_DIR / "01_baseline_project_slippage.png", dpi=150, bbox_inches="tight")
plt.show()

# ------------------------------------------------------------------
# FIGURE 2: Delay Frequency & Severity Breakdown by Milestone Type
# ------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.2))

# 2A: Delay Rate (%) by Milestone Type
ms_sorted = ms_type_slips.sort_values("delayed_%", ascending=True)
axes[0].barh(ms_sorted["milestone_name"], ms_sorted["delayed_%"], color="#E15759")
axes[0].axvline(delayed_pct, color="black", linestyle="--", linewidth=1.2, label=f"Overall Baseline ({delayed_pct:.1f}%)")
axes[0].set_title("Baseline: Milestone Delay Rate (%) by Milestone Type", fontsize=11.5, fontweight="bold")
axes[0].set_xlabel("Delayed Milestones (>= 7 days) [%]")
axes[0].set_ylabel("Milestone Type")
axes[0].legend()
for i, v in enumerate(ms_sorted["delayed_%"]):
    axes[0].text(v + 0.8, i, f"{v:.1f}%", va="center", fontsize=9)
axes[0].set_xlim(0, ms_sorted["delayed_%"].max() + 10)

# 2B: 100% Stacked Severity Breakdown by Milestone Type
sev_pct = ms_sorted[["milestone_name", "on_time_count", "minor_count", "moderate_count", "severe_count"]].set_index("milestone_name")
sev_pct = sev_pct.div(sev_pct.sum(axis=1), axis=0) * 100
sev_pct.columns = ["On-Time (<=0d)", "Minor (1–6d)", "Moderate (7–21d)", "Severe (>=22d)"]
sev_pct.plot(
    kind="barh",
    stacked=True,
    ax=axes[1],
    color=["#59A14F", "#76B7B2", "#F28E2B", "#E15759"],
    edgecolor="white",
)
axes[1].set_title("Baseline: Delay Severity Share (%) by Milestone Type", fontsize=11.5, fontweight="bold")
axes[1].set_xlabel("Share of Milestones (%)")
axes[1].set_ylabel("")
axes[1].legend(title="Severity", bbox_to_anchor=(1.02, 1), loc="upper left")

plt.tight_layout()
plt.savefig(OUT_DIR / "02_baseline_milestone_type_severity.png", dpi=150, bbox_inches="tight")
plt.show()

# ------------------------------------------------------------------
# PLOTLY CHART: Planned vs. Actual Milestone Completion Dates by Severity
# ------------------------------------------------------------------
min_dt = min(ms["planned_milestone_date"].min(), ms["actual_milestone_date"].min())
max_dt = max(ms["planned_milestone_date"].max(), ms["actual_milestone_date"].max())

fig_p = px.scatter(
    ms,
    x="planned_milestone_date",
    y="actual_milestone_date",
    color="delay_category",
    category_orders={"delay_category": cat_order},
    color_discrete_map={
        "On-Time": "#59A14F",
        "Minor Delay": "#76B7B2",
        "Moderate Delay": "#F28E2B",
        "Severe Delay": "#E15759",
    },
    hover_data=["project_id", "project_type", "milestone_name", "milestone_delay_days"],
    title="Baseline: Planned vs. Actual Milestone Completion Dates by Delay Severity",
    labels={
        "planned_milestone_date": "Planned Milestone Date",
        "actual_milestone_date": "Actual Milestone Date",
        "delay_category": "Delay Severity",
    },
    opacity=0.8,
)
fig_p.add_trace(
    go.Scatter(
        x=[min_dt, max_dt],
        y=[min_dt, max_dt],
        mode="lines",
        line=dict(color="black", dash="dash", width=1.5),
        name="On-Time Line (Actual = Planned)",
    )
)
fig_p.update_layout(height=550)
fig_p.show()

print(f"Baseline charts saved to: {OUT_DIR}")