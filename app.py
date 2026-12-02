import json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ------------------------------------------------------------------
# 1. PAGE CONFIG & PATH RESOLUTION (WORKS IN COLAB & LOCALLY)
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Activity Sequence Mining — Infrastructure Monitoring",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded",
)

def resolve_project_root() -> Path:
    """Use the project directory containing this dashboard."""
    return Path(__file__).resolve().parent

ROOT = resolve_project_root()
PROCESSED_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "outputs"

DELAY_CAT_ORDER = ["On-Time", "Minor Delay", "Moderate Delay", "Severe Delay"]
DELAY_CAT_COLORS = {
    "On-Time": "#59A14F",
    "Minor Delay": "#76B7B2",
    "Moderate Delay": "#F28E2B",
    "Severe Delay": "#E15759",
}

# ------------------------------------------------------------------
# 2. CACHED DATA LOADING
# ------------------------------------------------------------------
@st.cache_data
def load_all_artifacts():
    data = {}
    required = {
        "projects": PROCESSED_DIR / "projects_clean.csv",
        "activities": PROCESSED_DIR / "activities_clean.csv",
        "events": PROCESSED_DIR / "monitoring_events_clean.csv",
        "milestones": PROCESSED_DIR / "milestone_outcomes_labeled.csv",
        "step5_proj": OUT_DIR / "step5_baseline" / "baseline_project_slips.csv",
        "step5_ms": OUT_DIR / "step5_baseline" / "baseline_milestone_type_slips.csv",
        "step7_freq": OUT_DIR / "step7_prefixspan" / "frequent_sequences_primary.csv",
        "step7_exp": OUT_DIR / "step7_prefixspan" / "support_threshold_experiments.csv",
        "step8_all": OUT_DIR / "step8_early_warning" / "all_frequent_sequences_evaluated.csv",
        "step8_ranked": OUT_DIR / "step8_early_warning" / "early_warning_sequences_ranked.csv",
        "step9_gen": OUT_DIR / "step9_validation" / "step9_rule_generalization.csv",
        "step9_comp": OUT_DIR / "step9_validation" / "step9_baseline_vs_prefixspan.csv",
    }

    missing = [str(p) for p in required.values() if not p.exists()]
    if missing:
        return None, missing

    projects = pd.read_csv(
        required["projects"],
        parse_dates=["planned_start_date", "planned_finish_date", "actual_finish_date"],
    )
    activities = pd.read_csv(
        required["activities"],
        parse_dates=["planned_start_date", "planned_finish_date", "actual_start_date", "actual_finish_date"],
    )
    events = pd.read_csv(required["events"], parse_dates=["event_date"])
    milestones = pd.read_csv(
        required["milestones"],
        parse_dates=["planned_milestone_date", "actual_milestone_date"],
    )

    # Enrich milestones with project metadata and readable delay status label
    milestones = milestones.merge(
        projects[["project_id", "project_name", "project_type", "location", "project_status"]],
        on="project_id",
        how="left",
    )
    milestones["delay_status_label"] = np.where(
        milestones["is_delayed"] == 1, "Delayed (>= 7 days)", "Not Delayed (< 7 days)"
    )
    milestones["delay_category"] = pd.Categorical(
        milestones["delay_category"], categories=DELAY_CAT_ORDER, ordered=True
    )

    # Enrich activities & events with project_type and activity_category
    activities = activities.merge(projects[["project_id", "project_type"]], on="project_id", how="left")
    act_cat_map = activities.set_index("activity_id")["activity_category"]
    events = events.merge(projects[["project_id", "project_type"]], on="project_id", how="left")
    events["activity_category"] = events["activity_id"].map(act_cat_map).fillna("Project-Level")

    data["projects"] = projects
    data["activities"] = activities
    data["events"] = events
    data["milestones"] = milestones
    data["step5_proj"] = pd.read_csv(required["step5_proj"])
    data["step5_ms"] = pd.read_csv(required["step5_ms"])
    data["step7_freq"] = pd.read_csv(required["step7_freq"])
    data["step7_exp"] = pd.read_csv(required["step7_exp"])
    data["step8_all"] = pd.read_csv(required["step8_all"])
    data["step8_ranked"] = pd.read_csv(required["step8_ranked"])
    data["step9_gen"] = pd.read_csv(required["step9_gen"])
    data["step9_comp"] = pd.read_csv(required["step9_comp"])

    split_json = OUT_DIR / "step9_validation" / "step9_split_info.json"
    data["step9_split"] = json.loads(split_json.read_text()) if split_json.exists() else {}

    base_json = OUT_DIR / "step5_baseline" / "baseline_summary_metrics.json"
    data["step5_kpis"] = json.loads(base_json.read_text()) if base_json.exists() else {}

    multi_csv = OUT_DIR / "step9_validation" / "step9_multi_baseline_comparison.csv"
    data["step9_multi"] = pd.read_csv(multi_csv) if multi_csv.exists() else pd.DataFrame()

    return data, []


data, missing_files = load_all_artifacts()
if missing_files:
    st.error("Missing required pipeline files. Run Steps 3–9 before launching the dashboard:")
    for mf in missing_files:
        st.code(mf)
    st.stop()

projects_df = data["projects"]
activities_df = data["activities"]
events_df = data["events"]
milestones_df = data["milestones"]

# ------------------------------------------------------------------
# 3. HEADER & SYNTHETIC DATA NOTICE
# ------------------------------------------------------------------
st.title("🏗️ Activity Sequence Mining in Infrastructure Project Monitoring")
st.info(
    "**Academic Methodology Demonstration (`data_label = SYNTHETIC`):** "
    "All metrics, mined PrefixSpan sequences, early-warning rankings, and validation comparisons "
    "are computed on a synthetic infrastructure dataset to demonstrate the analytical pipeline "
    "rather than prove real-world construction delay relationships."
)

# ------------------------------------------------------------------
# 4. SIDEBAR FILTERS (ALL 5 REQUIRED FILTERS)
# ------------------------------------------------------------------
st.sidebar.header("🔎 Global Dashboard Filters")

# Filter 1: Project Type
all_project_types = sorted(projects_df["project_type"].dropna().unique().tolist())
sel_project_types = st.sidebar.multiselect(
    "1. Project Type",
    options=all_project_types,
    default=all_project_types,
)

# Filter 2: Project ID (scoped to selected project types)
scoped_projects = projects_df[projects_df["project_type"].isin(sel_project_types)]
all_project_ids = sorted(scoped_projects["project_id"].unique().tolist())
select_all_pids = st.sidebar.checkbox("Select all matching Project IDs", value=True)
if select_all_pids:
    sel_project_ids = all_project_ids
else:
    sel_project_ids = st.sidebar.multiselect(
        "2. Project ID",
        options=all_project_ids,
        default=all_project_ids[:10],
    )

# Filter 3: Activity Category
all_act_cats = sorted(activities_df["activity_category"].dropna().unique().tolist())
sel_act_cats = st.sidebar.multiselect(
    "3. Activity Category",
    options=all_act_cats,
    default=all_act_cats,
)

# Filter 4: Event Type (+ leakage toggle)
exclude_leakage = st.sidebar.checkbox(
    "Exclude 'Milestone Slippage' leakage event in Event Charts",
    value=True,
    help="In Step 2 & Step 6, 'Milestone Slippage' was identified as an outcome-reporting event rather than an upstream predictor.",
)
avail_event_types = sorted(
    events_df.loc[
        events_df["event_type"] != "Milestone Slippage" if exclude_leakage else slice(None),
        "event_type",
    ].dropna().unique().tolist()
)
sel_event_types = st.sidebar.multiselect(
    "4. Event Type",
    options=avail_event_types,
    default=avail_event_types,
)

# Filter 5: Delay Status
delay_status_options = ["Delayed (>= 7 days)", "Not Delayed (< 7 days)"]
sel_delay_status = st.sidebar.multiselect(
    "5. Delay Status",
    options=delay_status_options,
    default=delay_status_options,
)

st.sidebar.divider()
filter_sequences_by_events = st.sidebar.checkbox(
    "Apply Event Type filter to Sequence Tables (Tabs 4–7)",
    value=False,
    help="When enabled, sequence tables only show patterns containing at least one selected Event Type.",
)

# Apply filters cleanly
f_projects = projects_df[
    projects_df["project_type"].isin(sel_project_types)
    & projects_df["project_id"].isin(sel_project_ids)
].copy()

f_milestones = milestones_df[
    milestones_df["project_type"].isin(sel_project_types)
    & milestones_df["project_id"].isin(sel_project_ids)
    & milestones_df["delay_status_label"].isin(sel_delay_status)
].copy()

f_activities = activities_df[
    activities_df["project_type"].isin(sel_project_types)
    & activities_df["project_id"].isin(sel_project_ids)
    & activities_df["activity_category"].isin(sel_act_cats)
].copy()

f_events = events_df[
    events_df["project_type"].isin(sel_project_types)
    & events_df["project_id"].isin(sel_project_ids)
    & events_df["event_type"].isin(sel_event_types)
    & (
        events_df["activity_category"].isin(sel_act_cats)
        | (events_df["activity_category"] == "Project-Level")
    )
].copy()

def apply_event_filter_to_patterns(df_pat: pd.DataFrame) -> pd.DataFrame:
    if not filter_sequences_by_events or not sel_event_types:
        return df_pat
    sel_set = set(sel_event_types)
    mask = df_pat["pattern_str"].apply(
        lambda s: any(tok.strip() in sel_set for tok in str(s).split("->"))
    )
    return df_pat[mask].copy()

# ------------------------------------------------------------------
# 5. EIGHT DASHBOARD SECTIONS (TABS)
# ------------------------------------------------------------------
tabs = st.tabs([
    "1. Project Overview",
    "2. Milestone Delays",
    "3. Activities & Events",
    "4. Frequent Sequences",
    "5. Early-Warning Rankings",
    "6. Support, Conf & Lift",
    "7. Lead-Time Analysis",
    "8. Baseline vs. PrefixSpan",
])

# ==================================================================
# TAB 1: PROJECT OVERVIEW
# ==================================================================
with tabs[0]:
    st.subheader("1. Project Portfolio Overview")
    if f_projects.empty:
        st.warning("No projects match the current sidebar filters.")
    else:
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Projects Selected", f"{len(f_projects):,}")
        c2.metric("Activities Selected", f"{len(f_activities):,}")
        c3.metric("Monitoring Events", f"{len(f_events):,}")
        c4.metric("Milestones Selected", f"{len(f_milestones):,}")
        del_rate = (f_milestones["is_delayed"].mean() * 100) if not f_milestones.empty else 0.0
        c5.metric("Milestone Delay Rate (>=7d)", f"{del_rate:.1f}%")

        col_a, col_b = st.columns(2)
        with col_a:
            pt_counts = (
                f_projects.groupby(["project_type", "project_status"])
                .size()
                .reset_index(name="n_projects")
            )
            fig = px.bar(
                pt_counts,
                x="project_type",
                y="n_projects",
                color="project_status",
                barmode="stack",
                color_discrete_map={
                    "Completed - On Time": "#4E79A7",
                    "Completed - Delayed": "#E15759",
                },
                title="Projects by Infrastructure Type & Completion Status",
                labels={"project_type": "Project Type", "n_projects": "Projects", "project_status": "Status"},
            )
            st.plotly_chart(fig, use_container_width=True)

        with col_b:
            fig = px.box(
                f_projects,
                x="project_type",
                y="total_delay_days",
                color="project_type",
                points="all",
                hover_data=["project_id", "project_name", "location"],
                title="Project Total Delay Distribution (Days) by Project Type",
                labels={"project_type": "Project Type", "total_delay_days": "Total Delay (Days)"},
            )
            fig.add_hline(y=0, line_dash="dash", line_color="black")
            fig.add_hline(y=7, line_dash="dot", line_color="#E15759", annotation_text="7d cutoff")
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

        with st.expander("View Filtered Project Master Table"):
            st.dataframe(
                f_projects[
                    [
                        "project_id", "project_name", "project_type", "location",
                        "planned_start_date", "planned_finish_date", "actual_finish_date",
                        "project_status", "total_delay_days", "data_label",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )

# ==================================================================
# TAB 2: MILESTONE DELAY ANALYSIS
# ==================================================================
with tabs[1]:
    st.subheader("2. Milestone Delay Analysis (Configurable Threshold: >= 7 Days)")
    if f_milestones.empty:
        st.warning("No milestones match the current sidebar filters.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        n_del = int(f_milestones["is_delayed"].sum())
        n_sev = int((f_milestones["delay_category"] == "Severe Delay").sum())
        c1.metric("Total Milestones", f"{len(f_milestones):,}")
        c2.metric("Delayed (>= 7 days)", f"{n_del:,} ({n_del/len(f_milestones)*100:.1f}%)")
        c3.metric("Severe Delays (>= 22d)", f"{n_sev:,}")
        c4.metric("Median / Mean Delay", f"{f_milestones['milestone_delay_days'].median():.1f}d / {f_milestones['milestone_delay_days'].mean():.1f}d")

        col_a, col_b = st.columns(2)
        with col_a:
            cat_df = (
                f_milestones["delay_category"]
                .value_counts()
                .reindex(DELAY_CAT_ORDER, fill_value=0)
                .reset_index()
            )
            cat_df.columns = ["delay_category", "count"]
            fig = px.bar(
                cat_df,
                x="delay_category",
                y="count",
                color="delay_category",
                color_discrete_map=DELAY_CAT_COLORS,
                text="count",
                title="Milestone Counts by Delay Severity Tier",
                labels={"delay_category": "Delay Category", "count": "Milestones"},
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

        with col_b:
            ms_type_df = (
                f_milestones.groupby("milestone_name", as_index=False)
                .agg(
                    total=("milestone_id", "count"),
                    delayed_pct=("is_delayed", lambda s: s.mean() * 100),
                    mean_delay=("milestone_delay_days", "mean"),
                )
                .sort_values("delayed_pct", ascending=True)
            )
            fig = px.bar(
                ms_type_df,
                y="milestone_name",
                x="delayed_pct",
                orientation="h",
                color="mean_delay",
                color_continuous_scale="YlOrRd",
                hover_data=["total", "mean_delay"],
                title="Delay Rate (%) by Milestone Type",
                labels={"milestone_name": "Milestone", "delayed_pct": "Delayed >= 7d (%)", "mean_delay": "Mean Delay (d)"},
            )
            st.plotly_chart(fig, use_container_width=True)

        # Planned vs. Actual Milestone Completion Scatter
        min_dt = min(f_milestones["planned_milestone_date"].min(), f_milestones["actual_milestone_date"].min())
        max_dt = max(f_milestones["planned_milestone_date"].max(), f_milestones["actual_milestone_date"].max())
        fig_sc = px.scatter(
            f_milestones,
            x="planned_milestone_date",
            y="actual_milestone_date",
            color="delay_category",
            category_orders={"delay_category": DELAY_CAT_ORDER},
            color_discrete_map=DELAY_CAT_COLORS,
            hover_data=["project_id", "project_type", "milestone_name", "milestone_delay_days"],
            title="Planned vs. Actual Milestone Completion Dates (Points Above Dashed Line = Late)",
            labels={"planned_milestone_date": "Planned Date", "actual_milestone_date": "Actual Date"},
            opacity=0.8,
        )
        fig_sc.add_trace(
            go.Scatter(
                x=[min_dt, max_dt],
                y=[min_dt, max_dt],
                mode="lines",
                line=dict(color="black", dash="dash", width=1.5),
                name="On-Time Line",
            )
        )
        st.plotly_chart(fig_sc, use_container_width=True)

# ==================================================================
# TAB 3: ACTIVITY & EVENT ANALYSIS
# ==================================================================
with tabs[2]:
    st.subheader("3. Activity Schedule & Monitoring Event Analysis")
    col_a, col_b = st.columns(2)
    with col_a:
        if f_activities.empty:
            st.warning("No activities match the current filters.")
        else:
            act_agg = (
                f_activities.groupby("activity_category", as_index=False)
                .agg(
                    n_activities=("activity_id", "count"),
                    pct_late=("activity_status", lambda s: (s == "Completed Late").mean() * 100),
                    mean_delay=("delay_days", "mean"),
                )
                .sort_values("mean_delay", ascending=True)
            )
            fig = px.bar(
                act_agg,
                y="activity_category",
                x="mean_delay",
                orientation="h",
                color="pct_late",
                color_continuous_scale="Tealrose",
                hover_data=["n_activities", "pct_late"],
                title="Mean Activity Delay (Days) & Late Rate by Activity Category",
                labels={
                    "activity_category": "Activity Category",
                    "mean_delay": "Mean Delay (Days)",
                    "pct_late": "Completed Late (%)",
                },
            )
            st.plotly_chart(fig, use_container_width=True)

    with col_b:
        if f_events.empty:
            st.warning("No monitoring events match the current filters.")
        else:
            ev_sev = f_events.groupby(["event_type", "severity"]).size().reset_index(name="count")
            ev_order = f_events["event_type"].value_counts().index.tolist()
            fig = px.bar(
                ev_sev,
                y="event_type",
                x="count",
                color="severity",
                orientation="h",
                category_orders={
                    "event_type": ev_order,
                    "severity": ["Low", "Medium", "High", "Critical", "Unknown"],
                },
                color_discrete_map={
                    "Low": "#76B7B2",
                    "Medium": "#EDC948",
                    "High": "#F28E2B",
                    "Critical": "#E15759",
                    "Unknown": "#BAB0AC",
                },
                title="Monitoring Event Frequencies by Severity",
                labels={"event_type": "Event Type", "count": "Event Count"},
            )
            fig.update_layout(height=550, yaxis={"autorange": "reversed"})
            st.plotly_chart(fig, use_container_width=True)

# ==================================================================
# TAB 4: FREQUENT ACTIVITY SEQUENCES (PREFIXSPAN)
# ==================================================================
with tabs[3]:
    st.subheader("4. Frequent Activity Sequences Discovered by PrefixSpan (Step 7)")
    freq_df = apply_event_filter_to_patterns(data["step7_freq"])

    c_len, c_sup = st.columns(2)
    min_len_f = c_len.slider("Minimum Pattern Length", 1, 6, 2, key="tab4_len")
    min_sup_f = c_sup.slider("Minimum Support (%)", 15.0, 85.0, 20.0, 1.0, key="tab4_sup")

    sub_freq = freq_df[
        (freq_df["pattern_length"] >= min_len_f)
        & (freq_df["support"] * 100 >= min_sup_f)
    ].copy()

    top15_f = sub_freq.head(15).iloc[::-1]
    if top15_f.empty:
        st.warning("No frequent sequences match the selected length/support sliders.")
    else:
        fig = px.bar(
            top15_f,
            y="pattern_str",
            x=top15_f["support"] * 100,
            orientation="h",
            color="pattern_length",
            color_continuous_scale="Blues",
            title=f"Top Frequent Sequences (len >= {min_len_f}, support >= {min_sup_f:.0f}%)",
            labels={
                "x": "Support (% of 700 cases)",
                "pattern_str": "Activity Sequence",
                "pattern_length": "Length",
            },
        )
        fig.update_layout(
            height=650,
            margin=dict(l=40, r=40, t=82, b=64),
            title=dict(x=0.02, xanchor="left", y=0.97),
            yaxis=dict(automargin=True, title_standoff=12, tickfont=dict(size=11)),
            xaxis=dict(automargin=True),
        )
        st.plotly_chart(fig, use_container_width=True)

    st.caption(f"Showing top 50 of {len(sub_freq):,} matching frequent patterns (min_support = 0.15 primary run):")
    st.dataframe(
        sub_freq[["pattern_str", "pattern_length", "support_count", "support"]].head(50),
        use_container_width=True,
        hide_index=True,
    )

# ==================================================================
# TAB 5: EARLY-WARNING SEQUENCE RANKINGS
# ==================================================================
with tabs[4]:
    st.subheader("5. Ranked Early-Warning Activity Sequences (Step 8)")
    warn_df = apply_event_filter_to_patterns(data["step8_ranked"])

    c1, c2, c3, c4 = st.columns(4)
    w_min_lift = c1.slider("Min Lift", 1.05, 2.10, 1.50, 0.05)
    w_min_conf = c2.slider("Min Confidence (%)", 35.0, 70.0, 50.0, 1.0)
    w_len_opts = sorted(warn_df["pattern_length"].unique().tolist()) if not warn_df.empty else [2, 3, 4, 5]
    w_lens = c3.multiselect("Pattern Lengths", options=w_len_opts, default=w_len_opts)
    w_sort_by = c4.selectbox("Rank By", ["lift", "confidence", "warning_score", "median_planned_lead_days"])

    f_warn = warn_df[
        (warn_df["lift"] >= w_min_lift)
        & (warn_df["confidence"] * 100 >= w_min_conf)
        & (warn_df["pattern_length"].isin(w_lens))
    ].sort_values(w_sort_by, ascending=False)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Matching Warning Rules", f"{len(f_warn):,}")
    if not f_warn.empty:
        m2.metric("Highest Lift", f"{f_warn['lift'].max():.2f}x")
        m3.metric("Highest Confidence", f"{f_warn['confidence'].max()*100:.1f}%")
        m4.metric("Median Planned Lead Time", f"{f_warn['median_planned_lead_days'].median():.1f} days")

        top_bar = f_warn.head(15).iloc[::-1]
        fig = px.bar(
            top_bar,
            y="pattern_str",
            x=w_sort_by,
            orientation="h",
            color="confidence",
            color_continuous_scale="YlOrRd",
            hover_data=["pattern_length", "support", "delayed_matches", "lift", "median_planned_lead_days"],
            title=f"Top 15 Early-Warning Sequences Ranked by {w_sort_by}",
            labels={"pattern_str": "Early-Warning Sequence"},
        )
        fig.update_layout(height=540)
        st.plotly_chart(fig, use_container_width=True)

        cols_display = [
            "warning_rank", "pattern_str", "pattern_length", "support",
            "delayed_matches", "confidence", "lift",
            "median_planned_lead_days", "median_delayed_planned_lead_days",
            "mean_delay_days_when_matched", "warning_score",
        ]
        st.dataframe(f_warn[cols_display].head(50), use_container_width=True, hide_index=True)
    else:
        st.warning("No early-warning sequences meet the current slider thresholds.")

# ==================================================================
# TAB 6: SUPPORT, CONFIDENCE & LIFT ANALYSIS
# ==================================================================
with tabs[5]:
    st.subheader("6. Support, Confidence & Lift Relationship Analysis")
    eval_df = apply_event_filter_to_patterns(data["step8_all"])

    if eval_df.empty:
        st.warning("No evaluated sequences match the current Event Type filter.")
    else:
        sample_plot = eval_df.sort_values("lift", ascending=False).head(1500)
        fig_scl = px.scatter(
            sample_plot,
            x=sample_plot["support"] * 100,
            y="lift",
            color=sample_plot["confidence"] * 100,
            size="delayed_matches",
            symbol=sample_plot["pattern_length"].astype(str),
            color_continuous_scale="YlOrRd",
            hover_data=["pattern_str", "pattern_length", "support_count", "delayed_matches", "median_planned_lead_days"],
            title="Support vs. Lift Across Mined Sequences (Top 1,500 by Lift; Color = Confidence %, Size = Delayed Matches)",
            labels={"x": "Support (% of 700 Cases)", "lift": "Lift vs. 33.0% Base Rate", "color": "Confidence (%)"},
        )
        fig_scl.add_hline(y=1.0, line_dash="dash", line_color="black", annotation_text="No-Lift Baseline (1.0)")
        fig_scl.update_layout(height=540)
        st.plotly_chart(fig_scl, use_container_width=True)

        col_a, col_b = st.columns(2)
        with col_a:
            len_lift = (
                eval_df.groupby("pattern_length", as_index=False)
                .agg(
                    n_patterns=("pattern_str", "count"),
                    mean_lift=("lift", "mean"),
                    max_lift=("lift", "max"),
                    max_conf=("confidence", "max"),
                )
                .round(3)
            )
            fig_ll = px.bar(
                len_lift,
                x="pattern_length",
                y="max_lift",
                text="max_lift",
                color="mean_lift",
                color_continuous_scale="Blues",
                title="Peak Lift by Sequence Length (Why Multi-Step Beats Single Events)",
                labels={"pattern_length": "Sequence Length", "max_lift": "Max Lift", "mean_lift": "Mean Lift"},
            )
            st.plotly_chart(fig_ll, use_container_width=True)

        with col_b:
            st.markdown("**High-Support vs. High-Lift Contrast (Key Methodology Insight)**")
            st.caption("Frequent single events occur in most milestones (Lift ~ 1.0–1.2), whereas multi-step warning chains double delay risk (Lift > 2.0).")
            contrast_df = pd.concat([
                eval_df.sort_values("support", ascending=False).head(5).assign(group="Highest Support"),
                eval_df[eval_df["pattern_length"] >= 2].sort_values("lift", ascending=False).head(5).assign(group="Highest Lift (Multi-Step)"),
            ])
            st.dataframe(
                contrast_df[["group", "pattern_str", "pattern_length", "support", "confidence", "lift"]],
                use_container_width=True,
                hide_index=True,
            )

# ==================================================================
# TAB 7: WARNING LEAD-TIME ANALYSIS
# ==================================================================
with tabs[6]:
    st.subheader("7. Warning Lead-Time Analysis (Days Before Planned Milestone Date)")
    st.caption(
        "Lead Time = `planned_milestone_date - pattern_completion_date` (earliest chronological completion of the sequence). "
        "Positive values indicate advance warning *before* the scheduled milestone date."
    )
    warn_lt = apply_event_filter_to_patterns(data["step8_ranked"])

    if warn_lt.empty:
        st.warning("No early-warning sequences match the current filters.")
    else:
        top50_lt = warn_lt.head(50)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Top-50 Median Planned Lead", f"{top50_lt['median_planned_lead_days'].median():.1f} days")
        c2.metric("Top-50 Median Delayed Lead", f"{top50_lt['median_delayed_planned_lead_days'].median():.1f} days")
        c3.metric("Top-50 Mean Actual Lead", f"{top50_lt['mean_actual_lead_days'].mean():.1f} days")
        c4.metric("Baseline Slip-Counting Lead", "0.0 days (Reactive)")

        top15_lt = warn_lt.head(15).iloc[::-1].copy()
        # Keep each full sequence on a single line and reserve plot space for labels.
        top15_lt["pattern_label"] = top15_lt["pattern_str"].astype(str)
        fig = px.bar(
            top15_lt,
            y="pattern_label",
            x="median_delayed_planned_lead_days",
            orientation="h",
            color="lift",
            color_continuous_scale="Viridis",
            hover_data={
                "pattern_label": False,
                "pattern_str": True,
                "median_planned_lead_days": ":.1f",
                "mean_actual_lead_days": ":.1f",
                "confidence": ":.1%",
            },
            title="Top 15 Warning Sequences: Median Lead Time on Delayed Milestones",
            labels={
                "pattern_label": "Early-Warning Sequence",
                "median_delayed_planned_lead_days": "Median Lead Time Before Planned Date (Days)",
            },
        )
        fig.update_layout(
            height=650,
            margin=dict(l=600, r=92, t=82, b=64),
            title=dict(x=0.02, xanchor="left", y=0.97),
            yaxis=dict(automargin=False, title_standoff=12, tickfont=dict(size=9)),
            xaxis=dict(automargin=True, domain=[0, 0.68]),
        )
        st.plotly_chart(fig, use_container_width=True)

        scatter_lt = warn_lt.head(300).copy()
        scatter_lt["confidence_pct"] = scatter_lt["confidence"] * 100
        fig = px.scatter(
            scatter_lt,
            x="median_delayed_planned_lead_days",
            y="confidence_pct",
            color="lift",
            size="delayed_matches",
            color_continuous_scale="YlOrRd",
            hover_data=["pattern_str", "pattern_length", "support"],
            title="Advance Warning Horizon vs. Delay Confidence (Top 300 Warning Rules)",
            labels={
                "median_delayed_planned_lead_days": "Median Planned Lead Time on Delayed Cases (Days)",
                "confidence_pct": "Delay Confidence (%)",
            },
        )
        fig.update_layout(
            height=560,
            margin=dict(l=32, r=32, t=82, b=64),
            title=dict(x=0.02, xanchor="left", y=0.97),
            yaxis=dict(automargin=True),
            xaxis=dict(automargin=True),
        )
        st.plotly_chart(fig, use_container_width=True)

# ==================================================================
# TAB 8: MULTI-BASELINE BENCHMARK & SEQUENCE-MINING VALIDATION (STEP 9)
# ==================================================================
with tabs[7]:
    st.subheader("8. Out-of-Sample Multi-Baseline Benchmark & PrefixSpan Validation (Step 9)")
    multi_df = data.get("step9_multi", pd.DataFrame()).copy()
    comp_df = data["step9_comp"]
    gen_df = data["step9_gen"]
    split_info = data["step9_split"]
    valid_gen = gen_df.dropna(subset=["test_lift"])

    # --- Top KPI Strip ---
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Train / Unseen Test Split",
        f"{len(split_info.get('train_projects', []))} / {len(split_info.get('test_projects', []))} proj",
        help=f"{split_info.get('train_milestones', 560)} train milestones vs. {split_info.get('test_milestones', 140)} unseen test milestones (0 overlap).",
    )
    if not multi_df.empty:
        best_f1_row = multi_df.sort_values(["f1_score", "roc_auc"], ascending=False).iloc[0]
        c2.metric(
            "Highest Classification F1",
            f"{best_f1_row['f1_score']:.4f}",
            delta=best_f1_row["model"].split(". ", 1)[-1],
            delta_color="off",
        )
        seq_rows = multi_df[multi_df["uses_sequence_order"] == "Yes"].sort_values("f1_score", ascending=False)
        if not seq_rows.empty:
            best_seq = seq_rows.iloc[0]
            c3.metric(
                "Best Sequence Model (Lead Time)",
                f"{best_seq['median_tp_lead_days']:.0f} days",
                delta=f"F1 {best_seq['f1_score']:.4f} | Rec {best_seq['recall']*100:.1f}%",
                delta_color="off",
            )
        else:
            c3.metric("Top-50 Rules w/ Test Lift > 1", f"{int((valid_gen['test_lift'] > 1.0).sum())} / {len(valid_gen)}")
    else:
        c2.metric("Unseen Test Milestones", f"{split_info.get('test_milestones', 140)}")
        c3.metric("Top-50 Rules w/ Test Lift > 1", f"{int((valid_gen['test_lift'] > 1.0).sum())} / {len(valid_gen)}")

    c4.metric(
        "Top-50 Rules Keeping Lift > 1",
        f"{int((valid_gen['test_lift'] > 1.0).sum())} / {len(valid_gen)}",
        delta=f"Mean Test Lift: {valid_gen['test_lift'].mean():.2f}x",
        delta_color="off",
    )

    st.divider()

    # --- Full 11-Model Multi-Baseline Comparison ---
    if multi_df.empty:
        st.warning(
            "Multi-baseline file `outputs/step9_validation/step9_multi_baseline_comparison.csv` was not found. "
            "Run the Multi-Baseline evaluation cell to unlock the 11-model benchmark. Showing base PrefixSpan comparison below."
        )
        st.dataframe(comp_df, use_container_width=True, hide_index=True)
    else:
        st.markdown("### 11-Model Out-of-Sample Benchmark (20 Unseen Test Projects / 140 Milestones)")

        ctrl1, ctrl2 = st.columns([2.2, 1.0])
        all_families = multi_df["category"].unique().tolist()
        sel_families = ctrl1.multiselect(
            "Filter by Model Family",
            options=all_families,
            default=all_families,
            key="tab8_families",
        )
        sort_col = ctrl2.selectbox(
            "Sort Benchmark Table By",
            options=["f1_score", "roc_auc", "recall", "precision", "median_tp_lead_days", "accuracy"],
            index=0,
            key="tab8_sort",
        )

        f_multi = multi_df[multi_df["category"].isin(sel_families)].copy()

        if f_multi.empty:
            st.warning("Select at least one Model Family to display the benchmark charts.")
        else:
            # Build clean short labels for scatter plot annotations (distinguishing Top-20 vs Top-50)
            def _short_tag(m_name: str) -> str:
                prefix = m_name.split(".")[0].strip()
                if "Top-20" in m_name:
                    return f"M{prefix}a (Top-20)"
                if "Top-50" in m_name:
                    return f"M{prefix}b (Top-50)"
                return f"M{prefix}"

            f_multi["short_label"] = f_multi["model"].apply(_short_tag)

            col_a, col_b = st.columns(2)

            # Chart A: Horizontal Grouped Bar (Precision, Recall, F1 sorted by F1)
            with col_a:
                bar_order = f_multi.sort_values("f1_score", ascending=True)["model"].tolist()
                bar_melt = f_multi.melt(
                    id_vars=["model"],
                    value_vars=["precision", "recall", "f1_score"],
                    var_name="Metric",
                    value_name="Score",
                )
                bar_melt["Metric"] = bar_melt["Metric"].map({
                    "precision": "Precision",
                    "recall": "Recall",
                    "f1_score": "F1-Score",
                })
                fig_bar = px.bar(
                    bar_melt,
                    y="model",
                    x="Score",
                    color="Metric",
                    orientation="h",
                    barmode="group",
                    category_orders={"model": bar_order},
                    color_discrete_map={
                        "Precision": "#4E79A7",
                        "Recall": "#F28E2B",
                        "F1-Score": "#59A14F",
                    },
                    title="Precision, Recall & F1-Score Across Baseline & Sequence Models",
                    labels={"model": "", "Score": "Score (0.0 to 1.0)"},
                )
                fig_bar.update_layout(height=520, xaxis_range=[0, 1.05], legend=dict(orientation="h", y=-0.16))
                st.plotly_chart(fig_bar, use_container_width=True)

            # Chart B: F1-Score vs. Median Advance Warning Lead Time Scatter
            with col_b:
                cat_color_map = {
                    "Heuristic Baseline": "#76B7B2",
                    "Unordered Rule": "#BAB0AC",
                    "Non-Sequential ML": "#4E79A7",
                    "Sequence Mining": "#E15759",
                    "Hybrid Sequence + ML": "#59A14F",
                }
                fig_trade = px.scatter(
                    f_multi,
                    x="median_tp_lead_days",
                    y="f1_score",
                    color="category",
                    text="short_label",
                    color_discrete_map=cat_color_map,
                    hover_name="model",
                    hover_data={
                        "category": True,
                        "uses_sequence_order": True,
                        "precision": ":.4f",
                        "recall": ":.4f",
                        "f1_score": ":.4f",
                        "roc_auc": ":.4f",
                        "median_tp_lead_days": ":.1f",
                        "short_label": False,
                    },
                    title="Operational Trade-Off: F1-Score vs. Advance Warning Lead Time",
                    labels={
                        "median_tp_lead_days": "Median True-Positive Lead Time (Days Before Planned Date)",
                        "f1_score": "F1-Score on Unseen Test Projects",
                        "category": "Model Family",
                    },
                )
                fig_trade.update_traces(
                    marker=dict(size=14, line=dict(width=1.2, color="black")),
                    textposition="top center",
                    textfont=dict(size=10),
                )
                fig_trade.add_vline(
                    x=30,
                    line_dash="dot",
                    line_color="gray",
                    annotation_text="30d operational window",
                    annotation_position="top right",
                )
                fig_trade.update_layout(
                    height=520,
                    yaxis_range=[-0.05, 0.85],
                    xaxis_range=[-20, max(360, float(f_multi["median_tp_lead_days"].max()) + 40)],
                    legend=dict(orientation="h", y=-0.16),
                )
                st.plotly_chart(fig_trade, use_container_width=True)

            st.caption(
                "**Key Takeaway:** Prior Milestone-Slip (M2) leads raw classification F1 (0.6667) once slippage starts, "
                "Decision Tree (M6) leads bag-of-events ML (0.5474) with a short 14-day window, and "
                "PrefixSpan Top-20 (M9a) delivers the strongest proactive root-cause warning (F1 0.4792, 69.7% recall, 228.0-day lead time)."
            )

            # Full 11-Model Table
            st.markdown("**Full 11-Model Benchmark Table (Unseen Test Set: 33 Delayed, 107 Not Delayed)**")
            table_cols = [
                "model", "category", "uses_sequence_order",
                "TP", "FP", "FN", "TN",
                "precision", "recall", "f1_score", "accuracy", "roc_auc", "median_tp_lead_days",
            ]
            st.dataframe(
                f_multi.sort_values([sort_col, "f1_score"], ascending=False)[table_cols],
                use_container_width=True,
                hide_index=True,
            )

    st.divider()

    # --- Rule-Level Generalization (Train Lift vs. Unseen Test Lift) ---
    st.markdown("### PrefixSpan Rule Generalization: Training (80 Projects) vs. Unseen Test (20 Projects)")
    col_g1, col_g2 = st.columns([1.05, 1.15])
    with col_g1:
        fig_gen = px.scatter(
            valid_gen,
            x="train_lift",
            y="test_lift",
            size="test_matches",
            color="test_conf",
            color_continuous_scale="Viridis",
            hover_data=["train_rank", "pattern_str", "test_med_lead_days"],
            title="Top-50 Training Rules: Train Lift vs. Unseen Test Lift",
            labels={"train_lift": "Training Lift", "test_lift": "Unseen Test Lift", "test_conf": "Test Confidence"},
        )
        fig_gen.add_hline(y=1.0, line_dash="dash", line_color="#E15759", annotation_text="Test Lift = 1.0")
        st.plotly_chart(fig_gen, use_container_width=True)

    with col_g2:
        st.markdown("**Top 15 Training-Discovered Rules on Unseen Test Projects**")
        st.dataframe(
            gen_df.head(15)[
                ["train_rank", "pattern_str", "train_lift", "test_matches", "test_conf", "test_lift", "test_med_lead_days"]
            ],
            use_container_width=True,
            hide_index=True,
        )
