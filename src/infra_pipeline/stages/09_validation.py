"""Pipeline stage: 09 validation."""


# ---- Source notebook cell 27 ----
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

# ------------------------------------------------------------------
# 1. ENSURE prefixspan IS AVAILABLE
# ------------------------------------------------------------------
try:
    from prefixspan import PrefixSpan
except ImportError:
    print("Installing 'prefixspan' via pip...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "prefixspan"])
    from prefixspan import PrefixSpan

# ------------------------------------------------------------------
# 2. CONFIGURATION & LOAD PREPARED SEQUENCES
# ------------------------------------------------------------------
TEST_SIZE = 0.20
RANDOM_STATE = 42
TRAIN_MIN_SUPPORT = 0.15     # Same 15% support threshold, applied strictly to TRAIN cases
MIN_PATTERN_LEN = 2
MIN_TRAIN_DELAYED = 15       # Scaled proportionally for 80% train split
MIN_TRAIN_LIFT = 1.05

PROCESSED_DIR = Path((ROOT / 'data/processed'))
OUT_DIR = Path((ROOT / 'outputs/step9_validation'))
OUT_DIR.mkdir(parents=True, exist_ok=True)

seq_parquet = PROCESSED_DIR / "milestone_sequences.parquet"
seq_csv = PROCESSED_DIR / "milestone_sequences.csv"

if seq_parquet.exists():
    seq_df = pd.read_parquet(seq_parquet)
elif seq_csv.exists():
    seq_df = pd.read_csv(seq_csv)
    for c in ["event_sequence", "event_dates", "event_ids", "days_before_planned_list"]:
        seq_df[c] = seq_df[c].apply(json.loads)
else:
    raise FileNotFoundError(
        "Prepared sequences not found in /content/data/processed. Re-run Step 6 Cell 1 first."
    )

seq_df["planned_milestone_date"] = pd.to_datetime(seq_df["planned_milestone_date"])
seq_df["actual_milestone_date"] = pd.to_datetime(seq_df["actual_milestone_date"])

# ------------------------------------------------------------------
# 3. PROJECT-LEVEL TRAIN / TEST SPLIT (ZERO PROJECT OVERLAP)
# ------------------------------------------------------------------
proj_meta = seq_df[["project_id", "project_type"]].drop_duplicates().sort_values("project_id")
train_pids, test_pids = train_test_split(
    proj_meta["project_id"],
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=proj_meta["project_type"],
)

train_pids_set = set(train_pids)
test_pids_set = set(test_pids)
assert len(train_pids_set & test_pids_set) == 0, "Leakage detected: project in both train and test!"

train_df = seq_df[seq_df["project_id"].isin(train_pids_set)].reset_index(drop=True)
test_df = seq_df[seq_df["project_id"].isin(test_pids_set)].reset_index(drop=True)

train_base_rate = float(train_df["is_delayed"].mean())
test_base_rate = float(test_df["is_delayed"].mean())

print("=" * 80)
print("STEP 9.1: PROJECT-LEVEL TRAIN / TEST SPLIT SUMMARY (SYNTHETIC DATA)")
print("=" * 80)
print(f"Train projects : {len(train_pids_set):3d} | Train milestones: {len(train_df):3d} | "
      f"Delayed: {int(train_df['is_delayed'].sum()):3d} ({train_base_rate*100:.2f}%)")
print(f"Test projects  : {len(test_pids_set):3d} | Test milestones : {len(test_df):3d} | "
      f"Delayed: {int(test_df['is_delayed'].sum()):3d} ({test_base_rate*100:.2f}%)")
print(f"Project overlap between Train and Test: {len(train_pids_set & test_pids_set)} (Expected: 0)")

# ------------------------------------------------------------------
# 4. HELPER FUNCTIONS FOR PATTERN EVALUATION
# ------------------------------------------------------------------
def find_first_subsequence_end_index(seq: list[str], pattern: list[str]) -> int | None:
    p_idx = 0
    for s_idx, tok in enumerate(seq):
        if tok == pattern[p_idx]:
            p_idx += 1
            if p_idx == len(pattern):
                return s_idx
    return None


def evaluate_pattern_on_df(df: pd.DataFrame, pattern: list[str], base_rate: float) -> dict:
    seqs = df["event_sequence"].tolist()
    dates = df["event_dates"].tolist()
    y = df["is_delayed"].to_numpy()
    planned = df["planned_milestone_date"].to_numpy()

    matched = 0
    delayed_matched = 0
    lead_times = []
    delayed_lead_times = []

    for i in range(len(df)):
        end_pos = find_first_subsequence_end_index(seqs[i], pattern)
        if end_pos is not None:
            matched += 1
            lead = float((pd.Timestamp(planned[i]) - pd.Timestamp(dates[i][end_pos])).days)
            lead_times.append(lead)
            if y[i] == 1:
                delayed_matched += 1
                delayed_lead_times.append(lead)

    n = len(df)
    sup = matched / n if n > 0 else 0.0
    conf = delayed_matched / matched if matched > 0 else np.nan
    lift = (conf / base_rate) if (matched > 0 and base_rate > 0) else np.nan
    med_lead = float(np.median(lead_times)) if lead_times else np.nan
    med_del_lead = float(np.median(delayed_lead_times)) if delayed_lead_times else np.nan

    return {
        "matches": matched,
        "support": round(sup, 4),
        "delayed_matches": delayed_matched,
        "confidence": round(conf, 4) if pd.notna(conf) else np.nan,
        "lift": round(lift, 4) if pd.notna(lift) else np.nan,
        "median_planned_lead_days": round(med_lead, 1) if pd.notna(med_lead) else np.nan,
        "median_delayed_lead_days": round(med_del_lead, 1) if pd.notna(med_del_lead) else np.nan,
    }

# ------------------------------------------------------------------
# 5. MINE PATTERNS STRICTLY ON TRAINING PROJECTS
# ------------------------------------------------------------------
train_seqs = train_df["event_sequence"].tolist()
train_min_cnt = max(1, int(TRAIN_MIN_SUPPORT * len(train_seqs) + 1e-12))

ps = PrefixSpan(train_seqs)
raw_train_patterns = ps.frequent(train_min_cnt)

train_rules = []
for sup_cnt, pat in raw_train_patterns:
    pat_list = list(pat)
    if len(pat_list) < MIN_PATTERN_LEN:
        continue
    tr_stats = evaluate_pattern_on_df(train_df, pat_list, train_base_rate)
    if tr_stats["delayed_matches"] >= MIN_TRAIN_DELAYED and tr_stats["lift"] >= MIN_TRAIN_LIFT:
        train_rules.append({
            "pattern": pat_list,
            "pattern_str": " -> ".join(pat_list),
            "pattern_length": len(pat_list),
            "train_matches": tr_stats["matches"],
            "train_support": tr_stats["support"],
            "train_delayed": tr_stats["delayed_matches"],
            "train_confidence": tr_stats["confidence"],
            "train_lift": tr_stats["lift"],
            "train_med_lead_days": tr_stats["median_planned_lead_days"],
        })

train_rules_df = (
    pd.DataFrame(train_rules)
    .sort_values(["train_lift", "train_confidence", "train_delayed"], ascending=[False, False, False])
    .reset_index(drop=True)
)
train_rules_df["train_rank"] = train_rules_df.index + 1

print(f"\nTrain-only PrefixSpan (min_support={TRAIN_MIN_SUPPORT:.2f}, >= {train_min_cnt} train cases):")
print(f"  Total raw patterns mined on TRAIN     : {len(raw_train_patterns):,}")
print(f"  Qualified multi-step rules on TRAIN   : {len(train_rules_df):,}")

# ------------------------------------------------------------------
# 6. RULE-LEVEL GENERALIZATION ON UNSEEN TEST PROJECTS (TOP 15)
# ------------------------------------------------------------------
top_n_check = min(50, len(train_rules_df))
gen_rows = []
for _, r in train_rules_df.head(top_n_check).iterrows():
    te_stats = evaluate_pattern_on_df(test_df, r["pattern"], test_base_rate)
    gen_rows.append({
        "train_rank": int(r["train_rank"]),
        "pattern_str": r["pattern_str"],
        "pattern_length": int(r["pattern_length"]),
        "train_support": r["train_support"],
        "train_conf": r["train_confidence"],
        "train_lift": r["train_lift"],
        "test_matches": te_stats["matches"],
        "test_support": te_stats["support"],
        "test_conf": te_stats["confidence"],
        "test_lift": te_stats["lift"],
        "test_med_lead_days": te_stats["median_planned_lead_days"],
    })

gen_df = pd.DataFrame(gen_rows)

print("\n" + "=" * 80)
print("STEP 9.2: TOP 15 TRAINING RULES EVALUATED ON UNSEEN TEST PROJECTS")
print("=" * 80)
print(gen_df.head(15).to_string(index=False))

valid_gen = gen_df.dropna(subset=["test_lift"])
print(f"\nTop-{top_n_check} Rules Generalization Summary on Unseen Test Projects:")
print(f"  Rules matching >= 1 test case      : {len(valid_gen)} / {top_n_check}")
print(f"  Rules maintaining Test Lift > 1.0  : {int((valid_gen['test_lift'] > 1.0).sum())} / {len(valid_gen)}")
print(f"  Mean Train Lift vs. Mean Test Lift : {valid_gen['train_lift'].mean():.3f} -> {valid_gen['test_lift'].mean():.3f}")
print(f"  Mean Train Conf vs. Mean Test Conf : {valid_gen['train_conf'].mean():.3f} -> {valid_gen['test_conf'].mean():.3f}")

# ------------------------------------------------------------------
# 7. CASE-LEVEL CLASSIFICATION & BASELINE COMPARISON ON TEST SET
# ------------------------------------------------------------------
y_test = test_df["is_delayed"].to_numpy()
test_seqs = test_df["event_sequence"].tolist()
test_dates = test_df["event_dates"].tolist()
test_planned = test_df["planned_milestone_date"].to_numpy()

def compute_cls_metrics(name: str, y_true: np.ndarray, y_pred: np.ndarray, tp_lead_times: list[float]) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    acc = accuracy_score(y_true, y_pred)
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    med_lead = float(np.median(tp_lead_times)) if tp_lead_times else 0.0
    return {
        "method": name,
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "accuracy": round(acc, 4),
        "specificity": round(spec, 4),
        "median_tp_lead_days": round(med_lead, 1),
    }

comparison_rows = []

# Baseline A: Reactive Milestone-Slip Counting (Step 5 — no advance warning)
comparison_rows.append({
    "method": "Baseline A: Reactive Slip Counting (Step 5)",
    "TP": 0, "FP": 0, "FN": int(y_test.sum()), "TN": int((y_test == 0).sum()),
    "precision": 0.0, "recall": 0.0, "f1_score": 0.0,
    "accuracy": round(float((y_test == 0).mean()), 4),
    "specificity": 1.0,
    "median_tp_lead_days": 0.0,
})

# Baseline B: Prospective Prior-Slip Heuristic (flag if an earlier milestone in same project already slipped >= 7d before curr planned date)
prior_slip_preds = np.zeros(len(test_df), dtype=int)
prior_slip_leads = []

for pid, grp in test_df.groupby("project_id"):
    grp_sorted = grp.sort_values("milestone_order_in_project")
    indices = grp_sorted.index.tolist()
    for pos, idx in enumerate(indices):
        curr_planned = test_df.loc[idx, "planned_milestone_date"]
        # Check strictly earlier milestones whose actual completion already happened <= curr_planned
        prior_idxs = indices[:pos]
        slipped_dates = []
        for p_idx in prior_idxs:
            if (
                test_df.loc[p_idx, "is_delayed"] == 1
                and test_df.loc[p_idx, "actual_milestone_date"] <= curr_planned
            ):
                slipped_dates.append(test_df.loc[p_idx, "actual_milestone_date"])
        if slipped_dates:
            prior_slip_preds[idx] = 1
            if y_test[idx] == 1:
                # Earliest warning from prior milestone slip
                lead = float((curr_planned - min(slipped_dates)).days)
                prior_slip_leads.append(lead)

comparison_rows.append(
    compute_cls_metrics("Baseline B: Prior Milestone-Slip Heuristic", y_test, prior_slip_preds, prior_slip_leads)
)

# PrefixSpan Early-Warning Rules (Top-K trained rules)
for k in [5, 10, 20, 50]:
    top_k_pats = train_rules_df.head(k)["pattern"].tolist()
    preds = np.zeros(len(test_df), dtype=int)
    tp_leads = []

    for i in range(len(test_df)):
        earliest_end_dt = None
        for pat in top_k_pats:
            end_pos = find_first_subsequence_end_index(test_seqs[i], pat)
            if end_pos is not None:
                dt = pd.Timestamp(test_dates[i][end_pos])
                if earliest_end_dt is None or dt < earliest_end_dt:
                    earliest_end_dt = dt
        if earliest_end_dt is not None:
            preds[i] = 1
            if y_test[i] == 1:
                tp_leads.append(float((pd.Timestamp(test_planned[i]) - earliest_end_dt).days))

    comparison_rows.append(
        compute_cls_metrics(f"PrefixSpan Warning Rules (Top-{k} Train)", y_test, preds, tp_leads)
    )

comp_df = pd.DataFrame(comparison_rows)

print("\n" + "=" * 80)
print("STEP 9.3: UNSEEN TEST SET EVALUATION — BASELINE VS. PREFIXSPAN RULES")
print("=" * 80)
print(comp_df.to_string(index=False))

# ------------------------------------------------------------------
# 8. SAVE VALIDATION ARTIFACTS FOR STEP 10 DASHBOARD & STEP 11 REPORT
# ------------------------------------------------------------------
gen_df.to_csv(OUT_DIR / "step9_rule_generalization.csv", index=False)
comp_df.to_csv(OUT_DIR / "step9_baseline_vs_prefixspan.csv", index=False)
with open(OUT_DIR / "step9_split_info.json", "w") as f:
    json.dump({
        "train_projects": sorted(list(train_pids_set)),
        "test_projects": sorted(list(test_pids_set)),
        "train_milestones": len(train_df),
        "test_milestones": len(test_df),
        "train_base_delay_rate": round(train_base_rate, 4),
        "test_base_delay_rate": round(test_base_rate, 4),
    }, f, indent=2)

print(f"\nSaved Step 9 validation outputs to: {OUT_DIR}")
# ---- Source notebook cell 28 ----
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")

fig, axes = plt.subplots(1, 2, figsize=(16.5, 5.8))

# Panel A: Train Lift vs. Test Lift for Top-50 Training Rules
plot_gen = gen_df.dropna(subset=["test_lift"])
axes[0].scatter(
    plot_gen["train_lift"],
    plot_gen["test_lift"],
    c=plot_gen["test_support"] * 100,
    cmap="viridis",
    s=60,
    alpha=0.85,
    edgecolors="black",
    linewidths=0.4,
)
axes[0].axhline(1.0, color="#E15759", linestyle="--", linewidth=1.2, label="Test Lift = 1.0 (Baseline)")
axes[0].axvline(1.0, color="gray", linestyle=":", linewidth=1.0)
axes[0].set_title(
    "Out-of-Sample Generalization: Train Lift vs. Test Lift\n(Top 50 Training Rules on 20 Unseen Test Projects)",
    fontsize=11,
    fontweight="bold",
)
axes[0].set_xlabel("Training Lift (80 Projects)")
axes[0].set_ylabel("Unseen Test Lift (20 Projects)")
axes[0].legend(loc="lower right")

# Panel B: Precision, Recall, and F1-Score Comparison on Unseen Test Set
comp_plot = comp_df.set_index("method")[["precision", "recall", "f1_score"]]
comp_plot.plot(
    kind="bar",
    ax=axes[1],
    color=["#4E79A7", "#F28E2B", "#59A14F"],
    edgecolor="white",
)
axes[1].set_title(
    "Unseen Test Set Performance: Baselines vs. PrefixSpan Warning Rules",
    fontsize=11,
    fontweight="bold",
)
axes[1].set_xlabel("")
axes[1].set_ylabel("Score (0.0 to 1.0)")
axes[1].set_ylim(0, 1.05)
axes[1].tick_params(axis="x", rotation=22)
axes[1].legend(title="Metric", loc="upper left")

plt.tight_layout()
val_chart_path = OUT_DIR / "step9_validation_comparison.png"
plt.savefig(val_chart_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"Saved Step 9 chart to: {val_chart_path}")