#!/usr/bin/env python3
"""
validate_dataset.py - integrity checks for the SYNTHETIC infrastructure monitoring dataset.

Usage: python validate_dataset.py [dataset_dir] [--threshold 7]
Exit code 0 = all hard checks passed; 1 = at least one hard check failed.
"Soft" checks tolerate the small, deliberately injected inconsistencies
(see injected_issues_log.csv) up to a stated rate.
"""
import argparse
import os
import re
import sys
from collections import defaultdict, deque

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("path", nargs="?", default=os.path.dirname(os.path.abspath(__file__)))
ap.add_argument("--threshold", type=int, default=7)
args = ap.parse_args()
rd = lambda n: pd.read_csv(os.path.join(args.path, f"{n}.csv"), dtype=str, keep_default_na=False)

P, A, D, E, M = (rd(n) for n in ["projects", "activities", "activity_dependencies",
                                  "monitoring_events", "milestone_outcomes"])
results = []


def check(name, ok, detail="", hard=True):
    results.append((name, ok, detail, hard))


def dates(df, cols):
    return {c: pd.to_datetime(df[c].replace("", pd.NA), format="%Y-%m-%d", errors="coerce") for c in cols}


def fmt_ok(df, cols, allow_blank=()):
    bad = 0
    for c in cols:
        s = df[c]
        if c in allow_blank:
            s = s[s != ""]
        bad += int((~s.str.fullmatch(r"\d{4}-\d{2}-\d{2}")).sum())
        bad += int(pd.to_datetime(s, format="%Y-%m-%d", errors="coerce").isna().sum())
    return bad


# 1. labels & counts
for n, df in [("projects", P), ("activities", A), ("activity_dependencies", D),
              ("monitoring_events", E), ("milestone_outcomes", M)]:
    check(f"{n}: every row labelled SYNTHETIC", (df["data_label"] == "SYNTHETIC").all())
check("100 projects", len(P) == 100, f"{len(P)}")
apc = A.groupby("project_id").size()
check("50-100 activities per project", apc.min() >= 50 and apc.max() <= 100, f"min={apc.min()} max={apc.max()}")
check("5,000-10,000 activity records", 5000 <= len(A) <= 10000, f"{len(A)}")

# 2. keys
check("project_id unique", P.project_id.is_unique)
pids = set(P.project_id)
for n, df in [("activities", A), ("dependencies", D), ("events", E), ("milestones", M)]:
    check(f"{n}: all project_id valid", df.project_id.isin(pids).all())
check("activity_id unique", A.activity_id.is_unique)
check("event_id unique", E.event_id.is_unique)
aid = set(A.activity_id)
a2p = dict(zip(A.activity_id, A.project_id))
check("dependency endpoints exist", D.predecessor_activity_id.isin(aid).all() and D.successor_activity_id.isin(aid).all())
check("dependency endpoints belong to the row's project",
      (D.predecessor_activity_id.map(a2p) == D.project_id).all() and (D.successor_activity_id.map(a2p) == D.project_id).all())
ev_act = E[E.activity_id != ""]
check("event activity_id valid & same project", ev_act.activity_id.isin(aid).all() and
      (ev_act.activity_id.map(a2p) == ev_act.project_id).all(),
      f"{(E.activity_id == '').sum()} project-level events w/o activity_id")
check("milestone_id valid & flagged milestone",
      M.milestone_id.isin(set(A[A.is_milestone == "1"].activity_id)).all())
check("every project has milestones", set(M.project_id) == pids)

# 3. date format
check("YYYY-MM-DD: projects", fmt_ok(P, ["planned_start_date", "planned_finish_date", "actual_finish_date"]) == 0)
check("YYYY-MM-DD: activities", fmt_ok(A, ["planned_start_date", "planned_finish_date", "actual_start_date",
                                           "actual_finish_date"], allow_blank=("actual_start_date", "actual_finish_date")) == 0)
check("YYYY-MM-DD: events", fmt_ok(E, ["event_date"]) == 0)
check("YYYY-MM-DD: milestones", fmt_ok(M, ["planned_milestone_date", "actual_milestone_date"]) == 0)

# 4. date logic
pd_ = dates(P, ["planned_start_date", "planned_finish_date", "actual_finish_date"])
dur = (pd_["planned_finish_date"] - pd_["planned_start_date"]).dt.days
check("project duration 6 months - 3 years", dur.between(180, 1096).all(), f"{dur.min()}..{dur.max()} days")
check("project total_delay_days = actual - planned finish",
      ((pd_["actual_finish_date"] - pd_["planned_finish_date"]).dt.days == P.total_delay_days.astype(int)).all())
ad = dates(A, ["planned_start_date", "planned_finish_date", "actual_start_date", "actual_finish_date"])
check("planned_start <= planned_finish", (ad["planned_start_date"] <= ad["planned_finish_date"]).all())
both = ad["actual_start_date"].notna() & ad["actual_finish_date"].notna()
check("actual_start <= actual_finish (where present)", (ad["actual_start_date"][both] <= ad["actual_finish_date"][both]).all())
fin = ad["actual_finish_date"].notna()
chk = (ad["actual_finish_date"][fin] - ad["planned_finish_date"][fin]).dt.days
check("delay_days = actual_finish - planned_finish", (chk == A.delay_days[fin].astype(int)).all())
pm = A.merge(P[["project_id", "planned_start_date", "planned_finish_date", "actual_finish_date"]], on="project_id", suffixes=("", "_p"))
pdp = dates(pm, ["planned_start_date_p", "planned_finish_date_p", "actual_finish_date_p"])
adp = dates(pm, ["planned_start_date", "planned_finish_date", "actual_start_date", "actual_finish_date"])
check("activity planned dates inside project planned window",
      ((adp["planned_start_date"] >= pdp["planned_start_date_p"]) & (adp["planned_finish_date"] <= pdp["planned_finish_date_p"])).all())
check("activity actual dates not before project start",
      (adp["actual_start_date"].dropna() >= pdp["planned_start_date_p"][adp["actual_start_date"].notna()]).all())
over = (adp["actual_finish_date"] > pdp["actual_finish_date_p"]).sum()
check("activity actual_finish <= project actual_finish (soft, <=2%)", over / len(A) <= 0.02, f"{over} activities", hard=False)
seq_ok = A.groupby("project_id").sequence_number.apply(lambda s: sorted(s.astype(int)) == list(range(1, len(s) + 1))).all()
check("sequence_number is 1..N per project", seq_ok)

# 5. milestones
md = dates(M, ["planned_milestone_date", "actual_milestone_date"])
calc = (md["actual_milestone_date"] - md["planned_milestone_date"]).dt.days
check("milestone_delay_days = actual - planned", (calc == M.milestone_delay_days.astype(int)).all())
check("is_delayed = (delay > 0)", (M.is_delayed.astype(int) == (calc > 0).astype(int)).all())
check(f"is_significant_delay = (delay >= {args.threshold})", (M.is_significant_delay.astype(int) == (calc >= args.threshold).astype(int)).all())
mm = M.merge(A[["activity_id", "planned_finish_date", "actual_finish_date"]], left_on="milestone_id", right_on="activity_id")
check("milestone dates match milestone activity dates",
      ((mm.planned_milestone_date == mm.planned_finish_date) & (mm.actual_milestone_date == mm.actual_finish_date)).all())
last = M.sort_values("planned_milestone_date").groupby("project_id").tail(1).set_index("project_id")
check("project delay = final milestone delay",
      (last.milestone_delay_days.astype(int) == P.set_index("project_id").total_delay_days.astype(int).reindex(last.index)).all())
mono = M.assign(a=pd.to_datetime(M.actual_milestone_date)).sort_values(["project_id", "planned_milestone_date"]) \
    .groupby("project_id").a.apply(lambda s: s.is_monotonic_increasing).all()
check("milestone actual dates in planned order", mono)

# 6. dependencies
check("dependency types valid", D.dependency_type.isin(["Finish-to-Start", "Start-to-Start", "Finish-to-Finish", "Start-to-Finish"]).all())
check("no self / duplicate dependency",
      (D.predecessor_activity_id != D.successor_activity_id).all() and not D.duplicated(["predecessor_activity_id", "successor_activity_id"]).any())
indeg, adj = defaultdict(int), defaultdict(list)
for p, s in zip(D.predecessor_activity_id, D.successor_activity_id):
    adj[p].append(s)
    indeg[s] += 1
q = deque([a for a in aid if indeg[a] == 0])
seen = 0
while q:
    x = q.popleft()
    seen += 1
    for y in adj[x]:
        indeg[y] -= 1
        if indeg[y] == 0:
            q.append(y)
check("dependency graph is acyclic", seen == len(aid), f"{len(aid) - seen} nodes in cycles")
ai = A.set_index("activity_id")
dd = D.copy()
for c, col in [("ps", "actual_start_date"), ("pf", "actual_finish_date")]:
    dd["p_" + c] = pd.to_datetime(dd.predecessor_activity_id.map(ai[col]).replace("", pd.NA), errors="coerce")
    dd["s_" + c] = pd.to_datetime(dd.successor_activity_id.map(ai[col]).replace("", pd.NA), errors="coerce")
viol = pd.Series(False, index=dd.index)
t = dd.dependency_type
viol |= (t == "Finish-to-Start") & (dd.s_ps < dd.p_pf)
viol |= (t == "Start-to-Start") & (dd.s_ps < dd.p_ps)
viol |= (t == "Finish-to-Finish") & (dd.s_pf < dd.p_pf)
viol |= (t == "Start-to-Finish") & (dd.s_pf < dd.p_ps)
check("successors respect dependencies (soft, <=3% violations)", viol.mean() <= 0.03,
      f"{int(viol.sum())} of {len(dd)} ({viol.mean():.2%})", hard=False)

# 7. events
ed = pd.to_datetime(E.event_date)
E2 = E.assign(d=ed, seq=E.event_sequence_number.astype(int)).merge(
    P[["project_id", "planned_start_date", "actual_finish_date"]], on="project_id")
check("events within project timeline", ((E2.d >= pd.to_datetime(E2.planned_start_date)) & (E2.d <= pd.to_datetime(E2.actual_finish_date))).all())
ok = E2.sort_values(["project_id", "seq"]).groupby("project_id").apply(
    lambda g: g.d.is_monotonic_increasing and list(g.seq) == list(range(1, len(g) + 1)), include_groups=False).all()
check("event_sequence_number consecutive & chronological per project", ok)
check("event_type values present", E.event_type.str.len().gt(0).all())
required = ["Material Procurement Delay", "Drawing Revision", "Design Approval Delay", "Equipment Breakdown", "Labour Shortage",
            "Material Inspection Failure", "Rework Required", "Site Work Interruption", "Weather Interruption",
            "Quality Inspection Failure", "Activity Rescheduling", "Resource Shortage", "Foundation Work Delay",
            "Concrete Pouring Delay", "Milestone Slippage"]
check("all required event types appear", set(required) <= set(E.event_type), str(set(required) - set(E.event_type)))
slip = E[E.event_type == "Milestone Slippage"].merge(M[["milestone_id", "milestone_delay_days"]], left_on="activity_id", right_on="milestone_id")
check("Milestone Slippage events only on delayed milestones", (slip.milestone_delay_days.astype(int) > 0).all())
for c in ["event_description", "severity"]:
    check(f"missing {c} rate <= 3% (injected)", (E[c] == "").mean() <= 0.03, f"{(E[c] == '').mean():.2%}", hard=False)

# 8. analysis suitability
nd = (P.total_delay_days.astype(int) >= args.threshold).sum()
check("enough delayed AND on-time projects (>=20 each)", nd >= 20 and len(P) - nd >= 20, f"delayed={nd}, on-time={len(P) - nd}")
sig = M.is_significant_delay.astype(int)
check("enough significant milestone delays (>=100) and non-delays (>=100)", sig.sum() >= 100 and (1 - sig).sum() >= 100,
      f"delayed={sig.sum()}, not={len(M) - sig.sum()}")

# report
w = max(len(r[0]) for r in results)
fails = 0
for name, ok, detail, hard in results:
    tag = "PASS" if ok else ("FAIL" if hard else "WARN")
    fails += (not ok) and hard
    print(f"[{tag}] {name:<{w}}  {detail}")
print(f"\n{sum(r[1] for r in results)}/{len(results)} checks passed; hard failures: {fails}")
sys.exit(1 if fails else 0)
