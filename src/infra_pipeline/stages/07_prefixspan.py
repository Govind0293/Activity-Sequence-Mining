"""Pipeline stage: 07 prefixspan."""


# ---- Source notebook cell 21 ----
import json
from pathlib import Path
import subprocess
import sys
import pandas as pd

# ------------------------------------------------------------------
# 1. ENSURE prefixspan PACKAGE IS AVAILABLE (WITH TRANSPARENT FALLBACK)
# ------------------------------------------------------------------
try:
    from prefixspan import PrefixSpan
    PREFIXSPAN_AVAILABLE = True
except ImportError:
    print("Installing 'prefixspan' via pip...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "prefixspan"])
    try:
        from prefixspan import PrefixSpan
        PREFIXSPAN_AVAILABLE = True
    except Exception as exc:
        print(f"Could not import 'prefixspan' ({exc}). Using transparent fallback miner.")
        PREFIXSPAN_AVAILABLE = False


def contains_subsequence(seq: list[str], pattern: list[str]) -> bool:
    """Order-preserving subsequence check (gaps allowed between items)."""
    if not pattern:
        return True
    idx = 0
    for item in seq:
        if item == pattern[idx]:
            idx += 1
            if idx == len(pattern):
                return True
    return False


def mine_sequences_fallback(sequences: list[list[str]], min_count: int) -> list[tuple[int, list[str]]]:
    """
    Transparent breadth-first prefix-extension miner used only if the `prefixspan`
    library is unavailable. Unlike PrefixSpan's suffix-projection optimization, it
    tests candidate extensions directly against sequences, so its mathematical
    subsequence support is identical while being slower on large datasets.
    """
    n_cases = len(sequences)
    if n_cases == 0 or min_count > n_cases:
        return []

    # 1-item frequent patterns
    item_counts: dict[str, int] = {}
    for seq in sequences:
        for tok in set(seq):
            item_counts[tok] = item_counts.get(tok, 0) + 1

    freq_1 = [
        (cnt, [tok])
        for tok, cnt in sorted(item_counts.items())
        if cnt >= min_count
    ]
    results: list[tuple[int, list[str]]] = list(freq_1)
    frontier = [pat for _, pat in freq_1]
    frequent_items = [tok for _, [tok] in freq_1]

    while frontier:
        next_frontier = []
        for prefix in frontier:
            for tok in frequent_items:
                cand = prefix + [tok]
                cnt = sum(1 for seq in sequences if contains_subsequence(seq, cand))
                if cnt >= min_count:
                    results.append((cnt, cand))
                    next_frontier.append(cand)
        frontier = next_frontier

    return results


def run_prefixspan_mining(sequences: list[list[str]], min_support_frac: float) -> pd.DataFrame:
    """
    Run PrefixSpan (or transparent fallback) and return a clean DataFrame
    with support_count, support, pattern_length, and pattern_str.
    """
    n_cases = len(sequences)
    if n_cases == 0:
        return pd.DataFrame(columns=["pattern", "pattern_str", "pattern_length", "support_count", "support"])

    # Convert fractional support into integer count threshold matching PrefixSpan semantics
    min_count = max(1, int(min_support_frac * n_cases + 1e-12))

    if PREFIXSPAN_AVAILABLE:
        ps = PrefixSpan(sequences)
        raw_patterns = ps.frequent(min_count)  # returns list of (support_count, pattern_list)
    else:
        raw_patterns = mine_sequences_fallback(sequences, min_count)

    rows = []
    for sup_cnt, pat in raw_patterns:
        pat_list = list(pat)
        rows.append({
            "pattern": pat_list,
            "pattern_str": " -> ".join(pat_list),
            "pattern_length": len(pat_list),
            "support_count": int(sup_cnt),
            "support": round(float(sup_cnt) / n_cases, 4),
        })

    df_pat = pd.DataFrame(rows)
    if not df_pat.empty:
        df_pat = df_pat.sort_values(
            ["support_count", "pattern_length", "pattern_str"],
            ascending=[False, False, True],
        ).reset_index(drop=True)
    return df_pat


# ------------------------------------------------------------------
# 2. LOAD PREPARED SEQUENCES FROM STEP 6
# ------------------------------------------------------------------
PROCESSED_DIR = Path((ROOT / 'data/processed'))
OUT_DIR = Path((ROOT / 'outputs/step7_prefixspan'))
OUT_DIR.mkdir(parents=True, exist_ok=True)

parquet_path = PROCESSED_DIR / "milestone_sequences.parquet"
csv_path = PROCESSED_DIR / "milestone_sequences.csv"

if parquet_path.exists():
    seq_df = pd.read_parquet(parquet_path)
elif csv_path.exists():
    seq_df = pd.read_csv(csv_path)
    seq_df["event_sequence"] = seq_df["event_sequence"].apply(json.loads)
else:
    raise FileNotFoundError(
        "Prepared sequences not found in /content/data/processed. "
        "Re-run Step 6 Cell 1 first."
    )

sequences = seq_df["event_sequence"].tolist()
n_total_cases = len(sequences)
min_sup_count_req = lambda s: max(1, int(s * n_total_cases + 1e-12))

print("=" * 80)
print("STEP 7.1: MINIMUM SUPPORT THRESHOLD EXPERIMENTATION (SYNTHETIC DATA)")
print("=" * 80)
print(f"Engine used          : {'prefixspan library' if PREFIXSPAN_AVAILABLE else 'transparent fallback miner'}")
print(f"Total sequence cases : {n_total_cases:,}")

thresholds = [0.35, 0.25, 0.20, 0.15, 0.10]
exp_rows = []
mined_by_thr = {}

for thr in thresholds:
    df_p = run_prefixspan_mining(sequences, thr)
    mined_by_thr[thr] = df_p
    len_counts = df_p["pattern_length"].value_counts().to_dict() if not df_p.empty else {}
    exp_rows.append({
        "min_support": thr,
        "min_case_count": min_sup_count_req(thr),
        "total_patterns": len(df_p),
        "len_1": len_counts.get(1, 0),
        "len_2": len_counts.get(2, 0),
        "len_3": len_counts.get(3, 0),
        "len_4+": sum(v for k, v in len_counts.items() if k >= 4),
        "max_pattern_len": int(df_p["pattern_length"].max()) if not df_p.empty else 0,
    })

exp_df = pd.DataFrame(exp_rows)
print("\nSupport Threshold Comparison Table:")
print(exp_df.to_string(index=False))

# ------------------------------------------------------------------
# 3. SELECT PRIMARY WORKING THRESHOLD & DISPLAY FREQUENT PATTERNS
# ------------------------------------------------------------------
# min_support = 0.15 (15% of 700 cases = 105 cases) balances breadth & multi-step depth
SELECTED_MIN_SUPPORT = 0.15
freq_patterns = mined_by_thr[SELECTED_MIN_SUPPORT].copy()

print("\n" + "=" * 80)
print(f"STEP 7.2: FREQUENT PATTERNS AT min_support = {SELECTED_MIN_SUPPORT:.2f} "
      f"(>= {min_sup_count_req(SELECTED_MIN_SUPPORT)} / {n_total_cases} cases)")
print("=" * 80)
print(f"Extracted {len(freq_patterns)} frequent sequences.")

print("\nTop 20 Most Frequent Patterns Overall (All Lengths):")
cols_show = ["pattern_str", "pattern_length", "support_count", "support"]
print(freq_patterns[cols_show].head(20).to_string(index=False))

print("\nTop 15 Multi-Step Warning Candidate Sequences (pattern_length >= 2):")
multi_step = freq_patterns[freq_patterns["pattern_length"] >= 2]
print(multi_step[cols_show].head(15).to_string(index=False))

# ------------------------------------------------------------------
# 4. SAVE FREQUENT PATTERNS & THRESHOLD EXPERIMENTS FOR STEP 8 & STEP 10
# ------------------------------------------------------------------
patterns_export = freq_patterns.copy()
patterns_export["pattern_json"] = patterns_export["pattern"].apply(json.dumps)
patterns_export.drop(columns=["pattern"]).to_csv(
    OUT_DIR / "frequent_sequences_primary.csv", index=False
)
exp_df.to_csv(OUT_DIR / "support_threshold_experiments.csv", index=False)

print(f"\nSaved Step 7 outputs to: {OUT_DIR}")
# ---- Source notebook cell 22 ----
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")

fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.2))

# Panel A: Pattern count by length across min_support thresholds
plot_exp = exp_df.set_index("min_support")[["len_1", "len_2", "len_3", "len_4+"]]
plot_exp.index = [f"{x:.2f}\n({min_sup_count_req(x)} cases)" for x in exp_df["min_support"]]
plot_exp.plot(
    kind="bar",
    stacked=True,
    ax=axes[0],
    color=["#4E79A7", "#59A14F", "#F28E2B", "#E15759"],
    edgecolor="white",
)
axes[0].set_title(
    "PrefixSpan Pattern Counts by Sequence Length vs. min_support",
    fontsize=11.5,
    fontweight="bold",
)
axes[0].set_xlabel("Minimum Support Threshold (and Case Count out of 700)")
axes[0].set_ylabel("Number of Frequent Sequences")
axes[0].legend(title="Pattern Length")

# Panel B: Top 15 most frequent sequences at SELECTED_MIN_SUPPORT
top15_pat = freq_patterns.head(15).iloc[::-1]
bar_colors = ["#59A14F" if l >= 2 else "#4E79A7" for l in top15_pat["pattern_length"]]
axes[1].barh(top15_pat["pattern_str"], top15_pat["support"] * 100, color=bar_colors)
axes[1].axvline(SELECTED_MIN_SUPPORT * 100, color="#E15759", linestyle="--", linewidth=1.2, label=f"min_support = {SELECTED_MIN_SUPPORT*100:.0f}%")
axes[1].set_title(
    f"Top 15 Frequent Activity Sequences (min_support = {SELECTED_MIN_SUPPORT:.2f})\n"
    "Blue = Length-1 Event | Green = Multi-Step Sequence (Length >= 2)",
    fontsize=11,
    fontweight="bold",
)
axes[1].set_xlabel("Support (% of 700 Sequence Cases)")
axes[1].set_ylabel("Activity Sequence")
for i, (_, r) in enumerate(top15_pat.iterrows()):
    axes[1].text(r["support"] * 100 + 0.8, i, f"{r['support']*100:.1f}% ({r['support_count']})", va="center", fontsize=8.5)
axes[1].set_xlim(0, top15_pat["support"].max() * 100 + 12)
axes[1].legend(loc="lower right")

plt.tight_layout()
chart_path = OUT_DIR / "step7_prefixspan_frequent_sequences.png"
plt.savefig(chart_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"Saved Step 7 chart to: {chart_path}")