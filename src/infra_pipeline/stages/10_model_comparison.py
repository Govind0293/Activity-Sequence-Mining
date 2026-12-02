"""Pipeline stage: 10 model comparison."""


# ---- Source notebook cell 30 ----
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# ------------------------------------------------------------------
# 1. ENSURE prefixspan IS INSTALLED & LOAD SEQUENCE DATASET
# ------------------------------------------------------------------
try:
    from prefixspan import PrefixSpan
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "prefixspan"])
    from prefixspan import PrefixSpan

PROCESSED_DIR = Path((ROOT / 'data/processed'))
OUT_DIR = Path((ROOT / 'outputs/step9_validation'))
OUT_DIR.mkdir(parents=True, exist_ok=True)

seq_parquet = PROCESSED_DIR / "milestone_sequences.parquet"
if not seq_parquet.exists():
    raise FileNotFoundError(
        "milestone_sequences.parquet not found in /content/data/processed. "
        "Re-run Step 6 (or src/run_pipeline.py) first."
    )

seq_df = pd.read_parquet(seq_parquet)
seq_df["planned_milestone_date"] = pd.to_datetime(seq_df["planned_milestone_date"])
seq_df["actual_milestone_date"] = pd.to_datetime(seq_df["actual_milestone_date"])

# ------------------------------------------------------------------
# 2. IDENTICAL PROJECT-LEVEL 80/20 SPLIT (ZERO PROJECT OVERLAP)
# ------------------------------------------------------------------
TEST_SIZE = 0.20
RANDOM_STATE = 42
TRAIN_MIN_SUPPORT = 0.15

proj_meta = seq_df[["project_id", "project_type"]].drop_duplicates().sort_values("project_id")
train_pids, test_pids = train_test_split(
    proj_meta["project_id"],
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=proj_meta["project_type"],
)

train_df = seq_df[seq_df["project_id"].isin(set(train_pids))].reset_index(drop=True)
test_df = seq_df[seq_df["project_id"].isin(set(test_pids))].reset_index(drop=True)

y_train = train_df["is_delayed"].to_numpy()
y_test = test_df["is_delayed"].to_numpy()
train_base_rate = float(y_train.mean())

# ------------------------------------------------------------------
# 3. HELPER FUNCTIONS (LEAKAGE-FREE FEATURES & METRICS)
# ------------------------------------------------------------------
def find_first_subsequence_end_index(seq: list[str], pattern: list[str]) -> int | None:
    p_idx = 0
    for s_idx, tok in enumerate(seq):
        if tok == pattern[p_idx]:
            p_idx += 1
            if p_idx == len(pattern):
                return s_idx
    return None


def compute_prior_slip_features(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[float | None]]:
    """Leakage-free prior milestone slip indicator & count (prev actual <= curr planned)."""
    has_prior = np.zeros(len(df), dtype=int)
    prior_cnt = np.zeros(len(df), dtype=int)
    earliest_lead: list[float | None] = [None] * len(df)

    for _, grp in df.groupby("project_id"):
        idxs = grp.sort_values("milestone_order_in_project").index.tolist()
        for pos, idx in enumerate(idxs):
            curr_planned = df.loc[idx, "planned_milestone_date"]
            slipped_dates = [
                df.loc[p, "actual_milestone_date"]
                for p in idxs[:pos]
                if df.loc[p, "is_delayed"] == 1 and df.loc[p, "actual_milestone_date"] <= curr_planned
            ]
            if slipped_dates:
                has_prior[idx] = 1
                prior_cnt[idx] = len(slipped_dates)
                earliest_lead[idx] = float((curr_planned - min(slipped_dates)).days)
    return has_prior, prior_cnt, earliest_lead


def get_window_end_lead_days(df: pd.DataFrame) -> np.ndarray:
    """Lead time at end of pre-plan event window (planned_date - last_event_date)."""
    leads = np.zeros(len(df), dtype=float)
    for i in range(len(df)):
        dates = df.loc[i, "event_dates"]
        if len(dates) > 0:
            last_dt = pd.Timestamp(dates[-1])
            leads[i] = float((df.loc[i, "planned_milestone_date"] - last_dt).days)
    return leads


def build_bag_of_events_df(df: pd.DataFrame, vocab: list[str]) -> pd.DataFrame:
    """Unordered event-count feature table (Bag-of-Events) + metadata."""
    rows = []
    for seq in df["event_sequence"]:
        counts = {tok: 0 for tok in vocab}
        for tok in seq:
            if tok in counts:
                counts[tok] += 1
        rows.append(counts)
    feat_df = pd.DataFrame(rows, index=df.index)
    feat_df["seq_length"] = df["seq_length"].values
    feat_df["milestone_order_in_project"] = df["milestone_order_in_project"].values
    feat_df["project_type"] = df["project_type"].values
    return feat_df


def evaluate_model(
    model_name: str,
    category: str,
    uses_order: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None,
    tp_leads: list[float],
) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    auc = round(float(roc_auc_score(y_true, y_prob)), 4) if y_prob is not None else np.nan
    return {
        "model": model_name,
        "category": category,
        "uses_sequence_order": uses_order,
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "specificity": round(float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0, 4),
        "roc_auc": auc,
        "median_tp_lead_days": round(float(np.median(tp_leads)), 1) if tp_leads else 0.0,
    }


results = []
test_window_leads = get_window_end_lead_days(test_df)

# ------------------------------------------------------------------
# 4. HEURISTIC & UNORDERED RULE BASELINES
# ------------------------------------------------------------------
# Model 1: Baseline A — Reactive Milestone-Slip Counting (Step 5)
results.append(evaluate_model(
    "1. Reactive Slip Counting (Step 5)", "Heuristic Baseline", "No",
    y_test, np.zeros_like(y_test), None, [],
))

# Model 2: Baseline B — Prior Milestone-Slip Heuristic
tr_prior_flag, tr_prior_cnt, _ = compute_prior_slip_features(train_df)
te_prior_flag, te_prior_cnt, te_prior_leads = compute_prior_slip_features(test_df)
prior_tp_leads = [
    te_prior_leads[i] for i in range(len(test_df))
    if te_prior_flag[i] == 1 and y_test[i] == 1 and te_prior_leads[i] is not None
]
results.append(evaluate_model(
    "2. Prior Milestone-Slip Heuristic", "Heuristic Baseline", "No",
    y_test, te_prior_flag, te_prior_cnt.astype(float), prior_tp_leads,
))

# Model 3: Event-Count Volume Threshold (best F1 threshold tuned strictly on TRAIN)
best_thr, best_tr_f1 = 1, -1.0
for thr in range(5, 55):
    f1_tr = f1_score(y_train, (train_df["seq_length"].to_numpy() >= thr).astype(int), zero_division=0)
    if f1_tr > best_tr_f1:
        best_tr_f1, best_thr = f1_tr, thr
vol_preds = (test_df["seq_length"].to_numpy() >= best_thr).astype(int)
vol_tp_leads = [test_window_leads[i] for i in range(len(test_df)) if vol_preds[i] == 1 and y_test[i] == 1]
results.append(evaluate_model(
    f"3. Event-Count Threshold (len >= {best_thr})", "Heuristic Baseline", "No",
    y_test, vol_preds, test_df["seq_length"].to_numpy(dtype=float), vol_tp_leads,
))

# Mine PrefixSpan strictly on TRAIN (used for Single-Event, PrefixSpan Top-K, and Hybrid)
train_seqs = train_df["event_sequence"].tolist()
train_min_cnt = max(1, int(TRAIN_MIN_SUPPORT * len(train_seqs) + 1e-12))
raw_train_pats = PrefixSpan(train_seqs).frequent(train_min_cnt)

single_rules, multi_rules = [], []
for _, pat in raw_train_pats:
    pat_l = list(pat)
    m = sum(1 for s in train_seqs if find_first_subsequence_end_index(s, pat_l) is not None)
    d = sum(1 for i, s in enumerate(train_seqs) if y_train[i] == 1 and find_first_subsequence_end_index(s, pat_l) is not None)
    conf = d / m if m > 0 else 0.0
    lift = conf / train_base_rate if train_base_rate > 0 else 0.0
    rec = {"pattern": pat_l, "len": len(pat_l), "delayed": d, "conf": conf, "lift": lift}
    if len(pat_l) == 1 and d >= 15 and lift >= 1.05:
        single_rules.append(rec)
    elif len(pat_l) >= 2 and d >= 15 and lift >= 1.05:
        multi_rules.append(rec)

single_rules_df = pd.DataFrame(single_rules).sort_values(["lift", "conf", "delayed"], ascending=False).reset_index(drop=True)
multi_rules_df = pd.DataFrame(multi_rules).sort_values(["lift", "conf", "delayed"], ascending=False).reset_index(drop=True)

# Model 4: Top-3 Single-Event Unordered Rules (Length-1 only)
top3_single = single_rules_df.head(3)["pattern"].tolist()
s_preds = np.zeros(len(test_df), dtype=int)
s_scores = np.zeros(len(test_df), dtype=float)
s_leads = []
for i in range(len(test_df)):
    earliest = None
    hits = 0
    for pat in top3_single:
        ep = find_first_subsequence_end_index(test_df.loc[i, "event_sequence"], pat)
        if ep is not None:
            hits += 1
            dt = pd.Timestamp(test_df.loc[i, "event_dates"][ep])
            if earliest is None or dt < earliest:
                earliest = dt
    s_scores[i] = hits / max(1, len(top3_single))
    if earliest is not None:
        s_preds[i] = 1
        if y_test[i] == 1:
            s_leads.append(float((test_df.loc[i, "planned_milestone_date"] - earliest).days))
results.append(evaluate_model(
    "4. Single-Event Rules (Top-3 Len-1)", "Unordered Rule", "No",
    y_test, s_preds, s_scores, s_leads,
))

# ------------------------------------------------------------------
# 5. NON-SEQUENTIAL MACHINE LEARNING BASELINES (BAG-OF-EVENTS)
# ------------------------------------------------------------------
vocab = sorted({tok for seq in train_seqs for tok in seq})
X_train_tab = build_bag_of_events_df(train_df, vocab)
X_test_tab = build_bag_of_events_df(test_df, vocab)

num_cols = vocab + ["seq_length", "milestone_order_in_project"]
cat_cols = ["project_type"]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ]
)

ml_baselines = [
    ("5. Logistic Regression (Bag-of-Events)", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
    ("6. Decision Tree (Bag-of-Events)", DecisionTreeClassifier(max_depth=4, min_samples_leaf=10, class_weight="balanced", random_state=RANDOM_STATE)),
    ("7. Random Forest (Bag-of-Events)", RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=5, class_weight="balanced", random_state=RANDOM_STATE)),
    ("8. Gradient Boosting (Bag-of-Events)", GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=RANDOM_STATE)),
]

for m_name, clf in ml_baselines:
    pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
    pipe.fit(X_train_tab, y_train)
    probs = pipe.predict_proba(X_test_tab)[:, 1]
    preds = (probs >= 0.50).astype(int)
    tp_leads = [test_window_leads[i] for i in range(len(test_df)) if preds[i] == 1 and y_test[i] == 1]
    results.append(evaluate_model(m_name, "Non-Sequential ML", "No", y_test, preds, probs, tp_leads))

# ------------------------------------------------------------------
# 6. PREFIXSPAN SEQUENTIAL MODELS & HYBRID MODEL
# ------------------------------------------------------------------
for k in [20, 50]:
    pats = multi_rules_df.head(k)["pattern"].tolist()
    preds = np.zeros(len(test_df), dtype=int)
    scores = np.zeros(len(test_df), dtype=float)
    leads = []
    for i in range(len(test_df)):
        earliest = None
        hits = 0
        for pat in pats:
            ep = find_first_subsequence_end_index(test_df.loc[i, "event_sequence"], pat)
            if ep is not None:
                hits += 1
                dt = pd.Timestamp(test_df.loc[i, "event_dates"][ep])
                if earliest is None or dt < earliest:
                    earliest = dt
        scores[i] = hits / k
        if earliest is not None:
            preds[i] = 1
            if y_test[i] == 1:
                leads.append(float((test_df.loc[i, "planned_milestone_date"] - earliest).days))
    results.append(evaluate_model(
        f"9. PrefixSpan Rules (Top-{k} Train)", "Sequence Mining", "Yes",
        y_test, preds, scores, leads,
    ))

# Model 10: Hybrid — Top-30 PrefixSpan Pattern Flags + Tabular Bag-of-Events + Prior Slip
top30_pats = multi_rules_df.head(30)["pattern"].tolist()

def build_hybrid_features(df_base: pd.DataFrame, tab_df: pd.DataFrame, prior_flag: np.ndarray, prior_cnt: np.ndarray) -> pd.DataFrame:
    hyb = tab_df.copy()
    hyb["has_prior_ms_slip"] = prior_flag
    hyb["prior_ms_slip_cnt"] = prior_cnt
    pat_hits = np.zeros(len(df_base), dtype=int)
    for j, pat in enumerate(top30_pats):
        col_vals = [1 if find_first_subsequence_end_index(seq, pat) is not None else 0 for seq in df_base["event_sequence"]]
        hyb[f"ps_rule_{j+1}"] = col_vals
        pat_hits += np.array(col_vals)
    hyb["ps_top30_hit_count"] = pat_hits
    return hyb

X_train_hyb = build_hybrid_features(train_df, X_train_tab, tr_prior_flag, tr_prior_cnt)
X_test_hyb = build_hybrid_features(test_df, X_test_tab, te_prior_flag, te_prior_cnt)

hyb_num_cols = [c for c in X_train_hyb.columns if c != "project_type"]
hyb_prep = ColumnTransformer([
    ("num", StandardScaler(), hyb_num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["project_type"]),
])
hyb_pipe = Pipeline([
    ("prep", hyb_prep),
    ("clf", LogisticRegression(max_iter=1000, C=0.2, class_weight="balanced", random_state=RANDOM_STATE)),
])
hyb_pipe.fit(X_train_hyb, y_train)
hyb_probs = hyb_pipe.predict_proba(X_test_hyb)[:, 1]
hyb_preds = (hyb_probs >= 0.50).astype(int)
hyb_tp_leads = [test_window_leads[i] for i in range(len(test_df)) if hyb_preds[i] == 1 and y_test[i] == 1]

results.append(evaluate_model(
    "10. Hybrid (PrefixSpan + Prior Slip + LogReg)", "Hybrid Sequence + ML", "Yes",
    y_test, hyb_preds, hyb_probs, hyb_tp_leads,
))

# ------------------------------------------------------------------
# 7. PRINT RANKED COMPARISON TABLE & SAVE ARTIFACT
# ------------------------------------------------------------------
comp_all_df = pd.DataFrame(results)
print("=" * 115)
print("MULTI-BASELINE MODEL COMPARISON ON 20 UNSEEN TEST PROJECTS (140 MILESTONES: 33 DELAYED, 107 NOT DELAYED)")
print("=" * 115)
cols_show = [
    "model", "category", "uses_sequence_order",
    "precision", "recall", "f1_score", "accuracy", "roc_auc", "median_tp_lead_days",
]
print(comp_all_df[cols_show].to_string(index=False))

print("\n" + "=" * 115)
print("TOP MODELS RANKED BY F1-SCORE (BALANCED PRECISION & RECALL):")
print("=" * 115)
print(
    comp_all_df.sort_values(["f1_score", "roc_auc"], ascending=False)[
        ["model", "f1_score", "precision", "recall", "roc_auc", "median_tp_lead_days"]
    ].to_string(index=False)
)

comp_all_df.to_csv(OUT_DIR / "step9_multi_baseline_comparison.csv", index=False)
print(f"\nSaved full comparison table to: {OUT_DIR / 'step9_multi_baseline_comparison.csv'}")
# ---- Source notebook cell 31 ----
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")

fig, axes = plt.subplots(1, 2, figsize=(17, 6.8))

# Panel A: Horizontal grouped bar of F1, Precision, Recall (sorted by F1)
plot_df = comp_all_df.sort_values("f1_score", ascending=True)
y_pos = np.arange(len(plot_df))
h = 0.26

axes[0].barh(y_pos + h, plot_df["precision"], height=h, color="#4E79A7", label="Precision")
axes[0].barh(y_pos, plot_df["recall"], height=h, color="#F28E2B", label="Recall")
axes[0].barh(y_pos - h, plot_df["f1_score"], height=h, color="#59A14F", label="F1-Score")
axes[0].set_yticks(y_pos)
axes[0].set_yticklabels(plot_df["model"], fontsize=9)
axes[0].set_xlim(0, 1.05)
axes[0].set_xlabel("Score (0.0 to 1.0)")
axes[0].set_title("Unseen Test Set (140 Milestones): Precision, Recall & F1-Score", fontsize=11.5, fontweight="bold")
axes[0].legend(loc="lower right")

# Panel B: F1-Score vs. Median Advance Warning Lead Time (Trade-off Scatter)
cat_colors = {
    "Heuristic Baseline": "#76B7B2",
    "Unordered Rule": "#BAB0AC",
    "Non-Sequential ML": "#4E79A7",
    "Sequence Mining": "#E15759",
    "Hybrid Sequence + ML": "#59A14F",
}
for cat, grp in comp_all_df.groupby("category"):
    axes[1].scatter(
        grp["median_tp_lead_days"],
        grp["f1_score"],
        s=130,
        color=cat_colors.get(cat, "#333333"),
        edgecolors="black",
        linewidths=0.8,
        label=cat,
        zorder=4,
    )
for _, r in comp_all_df.iterrows():
    short_lbl = r["model"].split(".")[0]  # Model number 1..10
    axes[1].annotate(
        f"M{short_lbl}",
        (r["median_tp_lead_days"], r["f1_score"]),
        textcoords="offset points",
        xytext=(6, 4),
        fontsize=9,
        fontweight="bold",
    )

axes[1].set_title("Performance vs. Early-Warning Lead Time Trade-Off\n(Top-Right = High F1 AND Long Advance Warning)", fontsize=11.5, fontweight="bold")
axes[1].set_xlabel("Median True-Positive Advance Warning Lead Time (Days)")
axes[1].set_ylabel("F1-Score on Unseen Test Projects")
axes[1].set_ylim(-0.05, 1.0)
axes[1].legend(title="Model Family", loc="lower right")

plt.tight_layout()
out_png = OUT_DIR / "step9_multi_baseline_comparison.png"
plt.savefig(out_png, dpi=150, bbox_inches="tight")
plt.show()
print(f"Saved multi-baseline chart to: {out_png}")