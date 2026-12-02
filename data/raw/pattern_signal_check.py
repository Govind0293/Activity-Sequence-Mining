#!/usr/bin/env python3
"""
pattern_signal_check.py - sanity check (NOT a full mining pipeline).

For each (project, milestone) build the event sequence that occurred in the
LOOKBACK_DAYS before the milestone's planned date (excluding 'Milestone
Slippage' itself), test whether each of the 5 designed warning patterns occurs
as an ordered (gapped) subsequence, and report support / confidence / lift /
lead time against the outcome 'significant milestone delay'.

Usage: python pattern_signal_check.py [dataset_dir] [--lookback 120]
"""
import argparse
import os

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("path", nargs="?", default=os.path.dirname(os.path.abspath(__file__)))
ap.add_argument("--lookback", type=int, default=120)
args = ap.parse_args()
rd = lambda n: pd.read_csv(os.path.join(args.path, f"{n}.csv"))

E, M, P = rd("monitoring_events"), rd("milestone_outcomes"), rd("projects")
E["event_date"] = pd.to_datetime(E.event_date)
M["planned"] = pd.to_datetime(M.planned_milestone_date)
E = E[E.event_type != "Milestone Slippage"].sort_values(["project_id", "event_sequence_number"])
by_proj = {p: g for p, g in E.groupby("project_id")}

PATTERNS = {
    "P1 Material": ["Material Procurement Delay", "Material Inspection Failure", "Rework Required"],
    "P2 Design": ["Drawing Revision", "Design Approval Delay", "Site Work Interruption"],
    "P3 Equipment": ["Equipment Breakdown", "Equipment Maintenance", "Activity Rescheduling"],
    "P4 Labour": ["Labour Shortage", "Reduced Work Progress", "Activity Rescheduling"],
    "P5 Quality": ["Quality Inspection Failure", "Rework Required", "Reinspection"],
}


def first_match_date(seq, pat):
    """Return date of first event of the pattern's earliest complete ordered match, else None."""
    i, first = 0, None
    for d, t in seq:
        if t == pat[i]:
            first = first or d
            i += 1
            if i == len(pat):
                return first
    return None


rows = []
for _, m in M.iterrows():
    g = by_proj.get(m.project_id)
    seq = []
    if g is not None:
        w = g[(g.event_date <= m.planned) & (g.event_date >= m.planned - pd.Timedelta(days=args.lookback))]
        seq = list(zip(w.event_date, w.event_type))
    rec = dict(project_id=m.project_id, y=int(m.is_significant_delay), planned=m.planned)
    for name, pat in PATTERNS.items():
        d = first_match_date(seq, pat)
        rec[name] = d is not None
        rec[name + "_lead"] = (m.planned - d).days if d is not None else None
    rows.append(rec)
df = pd.DataFrame(rows)
N, base = len(df), df.y.mean()
print(f"Sequences (project x milestone): {N} | baseline P(significant delay) = {base:.3f} | lookback = {args.lookback} d\n")
print(f"{'pattern':<14}{'n_seq':>6}{'support':>9}{'conf':>7}{'lift':>6}{'med_lead_d':>11}")
for name in PATTERNS:
    a = df[name]
    n, hit = int(a.sum()), int((a & (df.y == 1)).sum())
    conf = hit / n if n else float("nan")
    print(f"{name:<14}{n:>6}{hit / N:>9.3f}{conf:>7.2f}{conf / base:>6.2f}{df.loc[a, name + '_lead'].median():>11.0f}")
any_p = df[list(PATTERNS)].any(axis=1)
print(f"\nAny pattern present: {int(any_p.sum())} sequences, P(delay | any) = {df.y[any_p].mean():.2f} vs "
      f"P(delay | none) = {df.y[~any_p].mean():.2f}")

proj = df.groupby("project_id").agg(any_pat=(list(PATTERNS)[0], "size")).index
pat_proj = df.assign(a=any_p).groupby("project_id").a.any()
delayed = P.set_index("project_id").total_delay_days.ge(7)
anysig = df.groupby("project_id").y.max().astype(bool)
print(f"Projects with a significantly delayed milestone: {int(anysig.sum())}; of these, with NO pattern anywhere: "
      f"{int((anysig & ~pat_proj).sum())}")
print(f"Projects with >=1 pattern but NO significant milestone delay: {int((pat_proj & ~anysig).sum())}")
slip_base = M.is_significant_delay.sum()
print(f"Baseline milestone-slip count: {int(slip_base)} of {len(M)} milestones ({slip_base / len(M):.1%})")
