"""Pipeline stage: 04 delay outcome."""


# ---- Source notebook cell 12 ----
from pathlib import Path
import pandas as pd

# ------------------------------------------------------------------
# 1. CONFIGURABLE DELAY PARAMETERS (CHANGE HERE TO TEST ALTERNATIVES)
# ------------------------------------------------------------------
DELAY_THRESHOLD_DAYS = 7          # Primary binary threshold: delayed if >= 7 days
SEVERE_DELAY_THRESHOLD_DAYS = 22  # Severe delay cutoff: > 3 weeks (>= 22 days)

PROCESSED_DIR = Path((ROOT / 'data/processed'))
OUT_DIR = Path((ROOT / 'outputs/step4_delay_outcome'))
OUT_DIR.mkdir(parents=True, exist_ok=True)

ms_path = PROCESSED_DIR / "milestone_outcomes_clean.csv"
proj_path = PROCESSED_DIR / "projects_clean.csv"

if not ms_path.exists() or not proj_path.exists():
    raise FileNotFoundError(
        "Cleaned files not found in /content/data/processed. "
        "If Colab reset your runtime, re-run Step 1 extraction and Step 3 Cell 2 first."
    )

milestones = pd.read_csv(
    ms_path, parse_dates=["planned_milestone_date", "actual_milestone_date"]
)
projects = pd.read_csv(proj_path)

# ------------------------------------------------------------------
# 2. REPRODUCIBLE DELAY-LABELING FUNCTION
# ------------------------------------------------------------------
def label_milestone_delays(
    df: pd.DataFrame,
    delay_threshold: int = 7,
    severe_threshold: int = 22,
) -> pd.DataFrame:
    """
    Validate milestone_delay_days and assign standardized binary and categorical delay labels.
    """
    if severe_threshold <= delay_threshold:
        raise ValueError("severe_threshold must be strictly greater than delay_threshold.")

    out = df.copy()

    # Preserve raw is_delayed (>= 1 day) for full traceability before standardizing
    if "is_delayed" in out.columns and "raw_is_delayed_ge1d" not in out.columns:
        out = out.rename(columns={"is_delayed": "raw_is_delayed_ge1d"})

    # Recompute delay days directly from validated datetime columns
    computed_delay = (out["actual_milestone_date"] - out["planned_milestone_date"]).dt.days
    if "milestone_delay_days" in out.columns:
        mismatch_cnt = int((out["milestone_delay_days"] != computed_delay).sum())
        if mismatch_cnt > 0:
            raise ValueError(f"Found {mismatch_cnt} mismatches in milestone_delay_days!")
    out["milestone_delay_days"] = computed_delay.astype(int)

    # Standardized configurable binary target
    out["is_delayed"] = (out["milestone_delay_days"] >= delay_threshold).astype(int)
    out["delay_threshold_days"] = int(delay_threshold)

    # 4-tier delay severity category aligned directly to delay_threshold
    def _categorize(days: int) -> str:
        if days <= 0:
            return "On-Time"
        elif days < delay_threshold:
            return "Minor Delay"
        elif days < severe_threshold:
            return "Moderate Delay"
        else:
            return "Severe Delay"

    cat_order = ["On-Time", "Minor Delay", "Moderate Delay", "Severe Delay"]
    out["delay_category"] = pd.Categorical(
        out["milestone_delay_days"].apply(_categorize),
        categories=cat_order,
        ordered=True,
    )
    return out


milestones_labeled = label_milestone_delays(
    milestones,
    delay_threshold=DELAY_THRESHOLD_DAYS,
    severe_threshold=SEVERE_DELAY_THRESHOLD_DAYS,
)

# ------------------------------------------------------------------
# 3. VALIDATION & INTEGRITY CHECKS
# ------------------------------------------------------------------
print("=" * 80)
print("STEP 4.1: DELAY DEFINITION VALIDATION CHECKS")
print("=" * 80)
print(f"Configured delay threshold        : >= {DELAY_THRESHOLD_DAYS} days")
print(f"Configured severe delay threshold : >= {SEVERE_DELAY_THRESHOLD_DAYS} days")
print(f"Total milestones labeled          : {len(milestones_labeled):,}")
print(f"Missing values in target columns  : "
      f"{int(milestones_labeled[['milestone_delay_days', 'is_delayed', 'delay_category']].isna().sum().sum())}")

# Verify exact alignment between is_delayed and (Moderate + Severe) categories
cat_aligned = (
    (milestones_labeled["is_delayed"] == 1)
    == milestones_labeled["delay_category"].isin(["Moderate Delay", "Severe Delay"])
).all()
print(f"Exact alignment (is_delayed == Moderate|Severe)   : {cat_aligned}")

if "is_significant_delay" in milestones_labeled.columns:
    sig_match = (milestones_labeled["is_delayed"] == milestones_labeled["is_significant_delay"]).all()
    print(f"Matches raw is_significant_delay (at 7-day cutoff): {sig_match}")

# ------------------------------------------------------------------
# 4. BINARY TARGET & SEVERITY CATEGORY DISTRIBUTIONS
# ------------------------------------------------------------------
print("\n" + "=" * 80)
print(f"STEP 4.2: BINARY DELAY TARGET DISTRIBUTION (is_delayed >= {DELAY_THRESHOLD_DAYS} DAYS)")
print("=" * 80)
bin_summary = (
    milestones_labeled.groupby("is_delayed")
    .agg(
        count=("milestone_id", "count"),
        pct=("milestone_id", lambda s: len(s) / len(milestones_labeled) * 100),
        min_days=("milestone_delay_days", "min"),
        median_days=("milestone_delay_days", "median"),
        mean_days=("milestone_delay_days", "mean"),
        max_days=("milestone_delay_days", "max"),
    )
    .round(2)
)
bin_summary.index = bin_summary.index.map({0: f"0 - Not Delayed (< {DELAY_THRESHOLD_DAYS}d)", 1: f"1 - Delayed (>= {DELAY_THRESHOLD_DAYS}d)"})
print(bin_summary.to_string())

print("\n" + "=" * 80)
print("STEP 4.3: DELAY SEVERITY CATEGORY BREAKDOWN")
print("=" * 80)
cat_summary = (
    milestones_labeled.groupby("delay_category", observed=False)
    .agg(
        count=("milestone_id", "count"),
        pct=("milestone_id", lambda s: len(s) / len(milestones_labeled) * 100),
        min_days=("milestone_delay_days", "min"),
        median_days=("milestone_delay_days", "median"),
        mean_days=("milestone_delay_days", "mean"),
        max_days=("milestone_delay_days", "max"),
        is_delayed_flag=("is_delayed", "first"),
    )
    .round(2)
)
print(cat_summary.to_string())

# ------------------------------------------------------------------
# 5. THRESHOLD SENSITIVITY ANALYSIS (ACADEMIC JUSTIFICATION)
# ------------------------------------------------------------------
print("\n" + "=" * 80)
print("STEP 4.4: THRESHOLD SENSITIVITY CHECK (EFFECT OF CHANGING THRESHOLD)")
print("=" * 80)
sens_rows = []
for thr in [1, 3, 5, 7, 10, 14, 21, 30]:
    n_del = int((milestones_labeled["milestone_delay_days"] >= thr).sum())
    sens_rows.append({
        "threshold_days": thr,
        "delayed_milestones": n_del,
        "not_delayed_milestones": len(milestones_labeled) - n_del,
        "delayed_%": round(n_del / len(milestones_labeled) * 100, 2),
        "selected": "<-- SELECTED" if thr == DELAY_THRESHOLD_DAYS else "",
    })
sens_df = pd.DataFrame(sens_rows)
print(sens_df.to_string(index=False))

# ------------------------------------------------------------------
# 6. SAMPLE LABELED MILESTONES (2 FROM EACH CATEGORY) & SAVE FILE
# ------------------------------------------------------------------
print("\n" + "=" * 80)
print("STEP 4.5: SAMPLE LABELED MILESTONES (2 PER CATEGORY)")
print("=" * 80)
sample_rows = (
    milestones_labeled.groupby("delay_category", observed=False, group_keys=False)
    .head(2)
    .sort_values("milestone_delay_days")
)
cols_show = [
    "project_id", "milestone_id", "milestone_name",
    "planned_milestone_date", "actual_milestone_date",
    "milestone_delay_days", "raw_is_delayed_ge1d", "is_delayed", "delay_category",
]
print(sample_rows[cols_show].to_string(index=False))

# Save standardized labeled milestone table for Steps 5–10
labeled_out_path = PROCESSED_DIR / "milestone_outcomes_labeled.csv"
milestones_labeled.to_csv(labeled_out_path, index=False, date_format="%Y-%m-%d")
print(f"\nSaved labeled milestone outcomes to: {labeled_out_path} "
      f"({milestones_labeled.shape[0]} rows x {milestones_labeled.shape[1]} cols)")
# ---- Source notebook cell 13 ----
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")

fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))

# Panel A: Count by Delay Category (color-coded by binary is_delayed status)
cat_counts = milestones_labeled["delay_category"].value_counts().reindex(
    ["On-Time", "Minor Delay", "Moderate Delay", "Severe Delay"]
)
palette = ["#59A14F", "#76B7B2", "#F28E2B", "#E15759"]
bars = axes[0].bar(cat_counts.index, cat_counts.values, color=palette, edgecolor="white")
axes[0].set_title(
    f"Milestone Counts by Delay Category (n = {len(milestones_labeled)})\n"
    f"Green/Teal = Not Delayed (<{DELAY_THRESHOLD_DAYS}d) | Orange/Red = Delayed (>={DELAY_THRESHOLD_DAYS}d)",
    fontsize=11,
    fontweight="bold",
)
axes[0].set_xlabel("Delay Category")
axes[0].set_ylabel("Number of Milestones")
for bar, val in zip(bars, cat_counts.values):
    pct = val / len(milestones_labeled) * 100
    axes[0].text(
        bar.get_x() + bar.get_width() / 2,
        val + 6,
        f"{val}\n({pct:.1f}%)",
        ha="center",
        va="bottom",
        fontsize=9.5,
        fontweight="bold",
    )
axes[0].set_ylim(0, cat_counts.max() * 1.18)

# Panel B: Threshold Sensitivity Curve
axes[1].plot(
    sens_df["threshold_days"],
    sens_df["delayed_%"],
    marker="o",
    linewidth=2.2,
    color="#4E79A7",
)
sel_row = sens_df[sens_df["threshold_days"] == DELAY_THRESHOLD_DAYS].iloc[0]
axes[1].scatter(
    [sel_row["threshold_days"]],
    [sel_row["delayed_%"]],
    color="#E15759",
    s=110,
    zorder=5,
    label=f"Selected Threshold: {DELAY_THRESHOLD_DAYS}d ({sel_row['delayed_%']:.1f}%)",
)
axes[1].axvline(DELAY_THRESHOLD_DAYS, color="#E15759", linestyle="--", linewidth=1.2, alpha=0.8)
axes[1].set_title("Threshold Sensitivity: Delayed Milestone Rate vs. Cutoff (Days)", fontsize=11, fontweight="bold")
axes[1].set_xlabel("Delay Threshold (Days)")
axes[1].set_ylabel("Milestones Labeled Delayed (%)")
axes[1].set_xticks(sens_df["threshold_days"])
axes[1].legend()

plt.tight_layout()
chart_path = OUT_DIR / "step4_delay_categories_and_sensitivity.png"
plt.savefig(chart_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"Saved Step 4 chart to: {chart_path}")