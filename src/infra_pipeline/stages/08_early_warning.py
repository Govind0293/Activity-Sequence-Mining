"""Pipeline stage: 08 early warning."""


# ---- Source notebook cell 24 ----
import ast
import json
from pathlib import Path
import numpy as np
import pandas as pd

# ------------------------------------------------------------------
# 1. RANKING & FILTERING CONFIGURATION
# ------------------------------------------------------------------
MIN_PATTERN_LENGTH = 2       # Focus early-warning ranking on multi-step sequences
MIN_DELAYED_MATCHES = 20     # Require at least 20 delayed cases for statistical stability
MIN_LIFT_THRESHOLD = 1.05    # Require at least 5% lift above overall delay base rate

PROCESSED_DIR = Path((ROOT / 'data/processed'))
STEP7_DIR = Path((ROOT / 'outputs/step7_prefixspan'))
OUT_DIR = Path((ROOT / 'outputs/step8_early_warning'))
OUT_DIR.mkdir(parents=True, exist_ok=True)

seq_parquet = PROCESSED_DIR / "milestone_sequences.parquet"
seq_csv = PROCESSED_DIR / "milestone_sequences.csv"
pat_csv = STEP7_DIR / "frequent_sequences_primary.csv"

if pat_csv.exists():
    freq_df = pd.read_csv(pat_csv)
    freq_df["pattern"] = freq_df["pattern_json"].apply(json.loads)
else:
    raise FileNotFoundError(
        "frequent_sequences_primary.csv not found in /content/outputs/step7_prefixspan. "
        "Re-run Step 7 Cell 1 first."
    )

if seq_parquet.exists():
    cases_df = pd.read_parquet(seq_parquet)
elif seq_csv.exists():
    cases_df = pd.read_csv(seq_csv)
    for c in ["event_sequence", "event_dates", "event_ids", "days_before_planned_list"]:
        cases_df[c] = cases_df[c].apply(json.loads)
else:
    raise FileNotFoundError("Prepared sequences not found in /content/data/processed. Re-run Step 6 Cell 1 first.")

cases_df["planned_milestone_date"] = pd.to_datetime(cases_df["planned_milestone_date"])
cases_df["actual_milestone_date"] = pd.to_datetime(cases_df["actual_milestone_date"])

# ------------------------------------------------------------------
# 2. SUBSEQUENCE MATCHING & COMPLETION-DATE EXTRACTION
# ------------------------------------------------------------------
def find_first_subsequence_end_index(seq: list[str], pattern: list[str]) -> int | None:
    """
    Return the index in `seq` where `pattern` first completes as an order-preserving
    subsequence (allowing intervening items), or None if `pattern` does not occur.
    """
    if not pattern:
        return None
    p_idx = 0
    for s_idx, tok in enumerate(seq):
        if tok == pattern[p_idx]:
            p_idx += 1
            if p_idx == len(pattern):
                return s_idx
    return None


n_cases = len(cases_df)
n_delayed_total = int(cases_df["is_delayed"].sum())
base_delay_rate = n_delayed_total / n_cases

seq_lists = cases_df["event_sequence"].tolist()
date_lists = cases_df["event_dates"].tolist()
is_delayed_arr = cases_df["is_delayed"].to_numpy()
delay_days_arr = cases_df["milestone_delay_days"].to_numpy()
planned_dt_arr = cases_df["planned_milestone_date"].to_numpy()
actual_dt_arr = cases_df["actual_milestone_date"].to_numpy()

records = []
for _, prow in freq_df.iterrows():
    pat = prow["pattern"]
    sup_cnt = int(prow["support_count"])
    sup = float(prow["support"])

    matched_indices = []
    delayed_matched_indices = []
    planned_lead_times = []
    actual_lead_times = []
    delayed_planned_lead_times = []

    for idx in range(n_cases):
        end_pos = find_first_subsequence_end_index(seq_lists[idx], pat)
        if end_pos is not None:
            matched_indices.append(idx)
            end_dt = pd.Timestamp(date_lists[idx][end_pos])
            p_dt = pd.Timestamp(planned_dt_arr[idx])
            a_dt = pd.Timestamp(actual_dt_arr[idx])

            p_lead = float((p_dt - end_dt).days)
            a_lead = float((a_dt - end_dt).days)
            planned_lead_times.append(p_lead)
            actual_lead_times.append(a_lead)

            if is_delayed_arr[idx] == 1:
                delayed_matched_indices.append(idx)
                delayed_planned_lead_times.append(p_lead)

    del_cnt = len(delayed_matched_indices)
    non_del_cnt = len(matched_indices) - del_cnt
    conf = (del_cnt / sup_cnt) if sup_cnt > 0 else 0.0
    lift = (conf / base_delay_rate) if base_delay_rate > 0 else 0.0

    # Composite early-warning score: balances predictive lift, statistical confidence, and positive lead time
    med_p_lead = float(np.median(planned_lead_times)) if planned_lead_times else np.nan
    mean_p_lead = float(np.mean(planned_lead_times)) if planned_lead_times else np.nan
    med_del_p_lead = float(np.median(delayed_planned_lead_times)) if delayed_planned_lead_times else np.nan
    mean_a_lead = float(np.mean(actual_lead_times)) if actual_lead_times else np.nan
    mean_delay_when_matched = float(np.mean(delay_days_arr[matched_indices])) if matched_indices else np.nan

    # Normalized warning score (lift above 1.0 * confidence * log1p(delayed_matches) * lead_factor)
    lead_factor = max(0.1, min(2.0, (med_del_p_lead if pd.notna(med_del_p_lead) else 0.0) / 30.0))
    warning_score = max(0.0, (lift - 1.0)) * conf * np.log1p(del_cnt) * lead_factor

    records.append({
        "pattern_str": prow["pattern_str"],
        "pattern_length": int(prow["pattern_length"]),
        "support_count": sup_cnt,
        "support": round(sup, 4),
        "delayed_matches": del_cnt,
        "non_delayed_matches": non_del_cnt,
        "confidence": round(conf, 4),
        "base_delay_rate": round(base_delay_rate, 4),
        "lift": round(lift, 4),
        "mean_delay_days_when_matched": round(mean_delay_when_matched, 2),
        "median_planned_lead_days": round(med_p_lead, 1) if pd.notna(med_p_lead) else np.nan,
        "mean_planned_lead_days": round(mean_p_lead, 1) if pd.notna(mean_p_lead) else np.nan,
        "median_delayed_planned_lead_days": round(med_del_p_lead, 1) if pd.notna(med_del_p_lead) else np.nan,
        "mean_actual_lead_days": round(mean_a_lead, 1) if pd.notna(mean_a_lead) else np.nan,
        "warning_score": round(warning_score, 4),
        "pattern_json": prow["pattern_json"],
    })

metrics_df = pd.DataFrame(records)

# ------------------------------------------------------------------
# 3. FILTER & RANK EARLY-WARNING SEQUENCES
# ------------------------------------------------------------------
warnings_df = metrics_df[
    (metrics_df["pattern_length"] >= MIN_PATTERN_LENGTH)
    & (metrics_df["delayed_matches"] >= MIN_DELAYED_MATCHES)
    & (metrics_df["lift"] >= MIN_LIFT_THRESHOLD)
].copy()

warnings_df = warnings_df.sort_values(
    ["lift", "confidence", "delayed_matches", "median_delayed_planned_lead_days"],
    ascending=[False, False, False, False],
).reset_index(drop=True)
warnings_df["warning_rank"] = warnings_df.index + 1

# Also check top single-event patterns for comparison (showing why multi-step ranking matters)
top_single_df = (
    metrics_df[metrics_df["pattern_length"] == 1]
    .sort_values(["lift", "confidence", "support"], ascending=[False, False, False])
    .reset_index(drop=True)
)

print("=" * 80)
print("STEP 8.1: EARLY-WARNING EVALUATION OVERVIEW (SYNTHETIC DATA)")
print("=" * 80)
print(f"Total sequence cases                : {n_cases:,}")
print(f"Overall baseline delay rate P(Del)  : {base_delay_rate:.4f} ({base_delay_rate*100:.2f}%, {n_delayed_total}/{n_cases})")
print(f"Frequent patterns evaluated (Step 7): {len(metrics_df):,}")
print(f"Multi-step patterns (len >= {MIN_PATTERN_LENGTH})    : {int((metrics_df['pattern_length'] >= MIN_PATTERN_LENGTH).sum()):,}")
print(f"Qualified early-warning sequences   : {len(warnings_df):,} "
      f"(len >= {MIN_PATTERN_LENGTH}, delayed_matches >= {MIN_DELAYED_MATCHES}, lift >= {MIN_LIFT_THRESHOLD})")

print("\n" + "=" * 80)
print("STEP 8.2: TOP 20 EARLY-WARNING SEQUENCES (RANKED BY LIFT & CONFIDENCE)")
print("=" * 80)
cols_warn = [
    "warning_rank", "pattern_str", "pattern_length", "support",
    "delayed_matches", "confidence", "lift",
    "median_planned_lead_days", "median_delayed_planned_lead_days",
    "mean_delay_days_when_matched",
]
if not warnings_df.empty:
    print(warnings_df[cols_warn].head(20).to_string(index=False))
else:
    print("No sequences met the strict filter—consider lowering MIN_DELAYED_MATCHES or MIN_LIFT_THRESHOLD.")

print("\n" + "=" * 80)
print("STEP 8.3: TOP SEQUENCES BY COMPOSITE WARNING SCORE (LIFT + CONFIDENCE + LEAD TIME)")
print("=" * 80)
by_score = warnings_df.sort_values(["warning_score", "lift"], ascending=[False, False]).reset_index(drop=True)
print(by_score[cols_warn + ["warning_score"]].head(15).to_string(index=False))

print("\n" + "=" * 80)
print("STEP 8.4: HIGHEST-SUPPORT SEQUENCES VS. HIGHEST-LIFT SEQUENCES (CONTRAST)")
print("=" * 80)
print("Top 5 by SUPPORT (frequent, but check their lift):")
print(metrics_df.sort_values("support", ascending=False)[
    ["pattern_str", "pattern_length", "support", "confidence", "lift", "median_planned_lead_days"]
].head(5).to_string(index=False))

print("\nTop 5 Single-Event Patterns (length == 1) by LIFT:")
print(top_single_df[
    ["pattern_str", "support", "delayed_matches", "confidence", "lift", "median_planned_lead_days"]
].head(5).to_string(index=False))

# ------------------------------------------------------------------
# 4. SAVE RANKED WARNING TABLES FOR STEP 9 & STEP 10
# ------------------------------------------------------------------
metrics_df.to_csv(OUT_DIR / "all_frequent_sequences_evaluated.csv", index=False)
warnings_df.to_csv(OUT_DIR / "early_warning_sequences_ranked.csv", index=False)

print(f"\nSaved Step 8 evaluation tables to: {OUT_DIR}")
# ---- Source notebook cell 25 ----
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")

fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.2))

# Panel A: Lift vs. Support colored by Confidence (multi-step patterns)
multi_eval = metrics_df[metrics_df["pattern_length"] >= MIN_PATTERN_LENGTH]
sc = axes[0].scatter(
    multi_eval["support"] * 100,
    multi_eval["lift"],
    c=multi_eval["confidence"] * 100,
    cmap="YlOrRd",
    alpha=0.75,
    s=38,
    edgecolors="gray",
    linewidths=0.3,
)
axes[0].axhline(1.0, color="black", linestyle="--", linewidth=1.2, label="No Lift Baseline (Lift = 1.0)")
axes[0].axhline(MIN_LIFT_THRESHOLD, color="#E15759", linestyle=":", linewidth=1.2, label=f"Min Lift Cutoff ({MIN_LIFT_THRESHOLD})")
axes[0].set_title(
    "Multi-Step Sequences (len >= 2): Support vs. Lift\n(Color = Delay Confidence %)",
    fontsize=11,
    fontweight="bold",
)
axes[0].set_xlabel("Support (% of All 700 Sequence Cases)")
axes[0].set_ylabel("Lift vs. Overall Delay Rate (33.0%)")
axes[0].legend(loc="upper right")
cbar = plt.colorbar(sc, ax=axes[0])
cbar.set_label("Confidence (%)")

# Panel B: Median Planned Lead Time (Days Before Planned Milestone) for Top 12 Warning Sequences
top12_w = warnings_df.head(12).iloc[::-1]
if not top12_w.empty:
    axes[1].barh(top12_w["pattern_str"], top12_w["median_planned_lead_days"], color="#4E79A7")
    axes[1].axvline(0, color="black", linestyle="--", linewidth=1)
    axes[1].set_title(
        "Top 12 Early-Warning Sequences: Median Planned Lead Time\n(Days Between Pattern Completion and Planned Milestone Date)",
        fontsize=11,
        fontweight="bold",
    )
    axes[1].set_xlabel("Median Planned Lead Time (Days)")
    axes[1].set_ylabel("Early-Warning Sequence")
    for i, (_, r) in enumerate(top12_w.iterrows()):
        axes[1].text(
            r["median_planned_lead_days"] + 1.5,
            i,
            f"{r['median_planned_lead_days']:.0f}d (Lift {r['lift']:.2f})",
            va="center",
            fontsize=8.5,
        )
    axes[1].set_xlim(0, top12_w["median_planned_lead_days"].max() * 1.25 + 10)

plt.tight_layout()
chart_path = OUT_DIR / "step8_early_warning_lift_and_leadtime.png"
plt.savefig(chart_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"Saved Step 8 chart to: {chart_path}")