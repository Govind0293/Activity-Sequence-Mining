#!/usr/bin/env python3
"""
generate_dataset.py
===================
Generates a SYNTHETIC dataset for "Activity Sequence Mining in Infrastructure
Project Monitoring". Every record is fictional. Nothing here represents real
projects, companies, or people.

Usage:  python generate_dataset.py [--seed 42] [--out .] [--threshold 7]

Outputs (CSV): projects, activities, activity_dependencies, monitoring_events,
milestone_outcomes, injected_issues_log + dataset_summary.json
"""
import argparse
import json
import os
import random
from datetime import date, timedelta

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
N_PROJECTS_BY_TYPE = {
    "Building": 24, "Road": 18, "Bridge": 16,
    "Industrial Facility": 16, "Airport": 10, "Utility": 16,
}                                                   # = 100 projects
DURATION_RANGE = {                                  # planned duration, days
    "Building": (240, 900), "Road": (200, 800), "Bridge": (365, 1095),
    "Industrial Facility": (300, 1000), "Airport": (420, 1095), "Utility": (183, 540),
}
TYPE_RISK_BUMP = {"Building": 0.0, "Road": 0.0, "Bridge": 0.05,
                  "Industrial Facility": 0.02, "Airport": 0.05, "Utility": -0.02}
FIRST_START = date(2020, 1, 6)
LAST_PLANNED_FINISH = date(2026, 3, 31)
DATA_LABEL = "SYNTHETIC"

# Delay-generation parameters (see README "How delays were generated")
BASE_P = 0.07            # baseline milestone-delay probability
RISK_P = 0.08            # extra probability per unit of project latent risk r
EFFECT_FULL = 0.58       # added probability for a (near-)complete warning sequence
EFFECT_PARTIAL = 0.22    # added probability for a partial warning sequence
CARRY_P = 0.08           # added probability if a previous milestone is significantly late

PHASES = [  # (category, window_start_frac, window_end_frac, activity share)
    ("Design & Approvals", 0.00, 0.15, 0.10),
    ("Procurement", 0.06, 0.38, 0.12),
    ("Site Preparation", 0.10, 0.25, 0.08),
    ("Foundation Works", 0.22, 0.40, 0.14),
    ("Main Works", 0.38, 0.65, 0.22),
    ("Systems Installation", 0.55, 0.82, 0.14),
    ("Finishing Works", 0.70, 0.90, 0.10),
    ("Testing & Commissioning", 0.85, 0.95, 0.06),
    ("Handover & Closeout", 0.93, 1.00, 0.04),
]
# milestone index -> (phase index, fraction of planned duration)
MILESTONES = [(0, 0.15), (2, 0.25), (3, 0.40), (4, 0.65), (5, 0.82), (7, 0.95), (8, 1.00)]
MS_NAMES = {
    0: "Design Approval Sign-off", 1: "Site Mobilisation Complete", 2: "Foundation Complete",
    5: "Testing and Commissioning Complete", 6: "Project Handover", 4: "Systems Installation Complete",
}
MS3_NAME = {"Building": "Structural Frame Complete", "Road": "Pavement Works Complete",
            "Bridge": "Superstructure Complete", "Industrial Facility": "Mechanical Erection Complete",
            "Airport": "Airfield Paving Complete", "Utility": "Pipeline Installation Complete"}

PREFIX = ["Marlowe", "Kestrel", "Halden", "Ironvale", "Silverbrook", "Cedar Ridge", "Northgate",
          "Eastmere", "Westhaven", "Lakemont", "Redfern", "Stonebridge", "Briarwood", "Ashgrove",
          "Falcon Point", "Oakhurst", "Windmere", "Thornfield", "Harrowgate", "Pinecrest",
          "Copperfield", "Blackwater", "Greymoor", "Sunvale", "Rookwood", "Tidewater", "Elmstead",
          "Quarry Hill", "Mistral", "Dunmore", "Fenwick", "Larkspur", "Oldmoor", "Brightwater"]
NOUNS = {
    "Building": ["Commercial Tower", "Hospital Wing", "Residential Complex", "Mixed-Use Block",
                 "Convention Centre", "University Library", "Office Campus"],
    "Road": ["Bypass Highway", "Ring Road Extension", "Arterial Road Upgrade", "Expressway Section",
             "Flyover Corridor"],
    "Bridge": ["River Crossing Bridge", "Viaduct", "Cable-Stayed Bridge", "Rail Overbridge",
               "Estuary Bridge"],
    "Industrial Facility": ["Processing Plant", "Fabrication Works", "Cold Storage Complex",
                            "Water Treatment Plant", "Substation Complex"],
    "Airport": ["Terminal Expansion", "Runway Rehabilitation", "Cargo Apron Development",
                "Taxiway Upgrade"],
    "Utility": ["Water Main Replacement", "Sewer Network Extension", "Gas Pipeline Section",
                "Power Cable Corridor", "Stormwater Drainage Upgrade"],
}
LOCATIONS = ["Northvale Region", "Eastmere District", "Port Halden", "Cedar County", "Lakeshore Basin",
             "Ironwood Valley", "Southbank Metro", "Highland Plateau", "Westhaven Coast",
             "Riverbend Province"]
ZONES = {
    "Building": ["Basement", "Podium", "Level 1", "Level 2", "Level 3", "Level 4", "Level 5",
                 "Level 6", "Roof", "Block A", "Block B", "Block C"],
    "Road": ["Ch 0+000-2+000", "Ch 2+000-4+000", "Ch 4+000-6+000", "Ch 6+000-8+000",
             "Ch 8+000-10+000", "Ch 10+000-12+000"],
    "Bridge": ["Pier P1", "Pier P2", "Pier P3", "Pier P4", "Span S1", "Span S2", "Span S3",
               "Abutment A1", "Abutment A2"],
    "Industrial Facility": ["Unit 100", "Unit 200", "Unit 300", "Unit 400", "Utility Block",
                            "Tank Farm", "Control Building"],
    "Airport": ["Apron Bay 1", "Apron Bay 2", "Runway Segment A", "Runway Segment B", "Taxiway T1",
                "Taxiway T2", "Terminal Zone N", "Terminal Zone S"],
    "Utility": ["Section 1", "Section 2", "Section 3", "Section 4", "Section 5", "Section 6",
                "Section 7"],
}
BASES = {
    0: ["Concept Design Development", "Detailed Design Package {z}", "Structural Drawing Issue {z}",
        "Design Review Meeting {z}", "Statutory Approval Submission", "Environmental Clearance Filing",
        "Geotechnical Investigation", "Shop Drawing Approval {z}", "Value Engineering Review",
        "Utility Impact Study", "BIM Coordination Review {z}"],
    1: ["Procure Reinforcement Steel {z}", "Procure Cement and Aggregates", "Procure Structural Steel {z}",
        "Order Precast Elements {z}", "Procure Electrical Switchgear", "Procure HVAC Equipment",
        "Subcontract Tender Evaluation {z}", "Mobilise Heavy Plant", "Procure Formwork Systems",
        "Procure Piping and Fittings {z}", "Procure Bituminous Materials"],
    2: ["Site Survey and Setting Out", "Site Clearing and Grubbing", "Temporary Site Offices",
        "Temporary Access Road", "Utility Diversion {z}", "Dewatering System Setup",
        "Site Fencing and Hoarding", "Batching Plant Setup", "Safety Induction Programme"],
    3: ["Excavation {z}", "Piling Works {z}", "Pile Cap Reinforcement {z}", "Foundation Concrete Pour {z}",
        "Substructure Waterproofing {z}", "Backfill and Compaction {z}", "Blinding Concrete {z}",
        "Footing Formwork {z}", "Ground Beam Casting {z}"],
    5: ["Electrical Conduit Installation {z}", "Cable Pulling {z}", "HVAC Duct Installation {z}",
        "Plumbing Rough-in {z}", "Fire Protection Installation {z}", "Instrumentation Wiring {z}",
        "Cable Tray Installation {z}", "Lighting Fixture Installation {z}", "Pump Set Installation"],
    6: ["Plastering {z}", "Flooring Installation {z}", "Painting Works {z}", "Road Markings and Signage",
        "Landscaping Works", "Facade Cladding {z}", "Kerb and Footpath Finishing", "Fencing and Barriers",
        "Ceiling Installation {z}", "Joinery and Doors {z}"],
    7: ["Pressure Testing {z}", "Electrical Testing {z}", "Load Testing {z}", "Fire System Testing {z}",
        "Commissioning Trial Run", "Snag List Inspection", "Authority Inspection", "Performance Verification",
        "Leak Testing {z}"],
    8: ["As-Built Drawings Submission", "O&M Manual Handover", "Final Inspection", "Defects Liability Setup",
        "Training of Operations Staff", "Close-out Documentation"],
}
MAIN_BASES = {
    "Building": ["Column Reinforcement {z}", "Formwork Erection {z}", "Slab Concrete Pouring {z}",
                 "Masonry Walls {z}", "Staircase Casting {z}", "Beam Reinforcement {z}",
                 "Post-tensioning {z}", "Shear Wall Casting {z}"],
    "Road": ["Subgrade Preparation {z}", "Embankment Fill {z}", "Culvert Construction {z}",
             "Granular Sub-base Layer {z}", "Wet Mix Macadam {z}", "Bituminous Base Course {z}",
             "Drainage Works {z}", "Retaining Wall Construction {z}"],
    "Bridge": ["Pier Foundation {z}", "Pier Shaft Casting {z}", "Bearing Installation {z}",
               "Girder Fabrication {z}", "Girder Launching {z}", "Deck Slab Casting {z}",
               "Expansion Joint Installation {z}", "Crash Barrier Casting {z}"],
    "Industrial Facility": ["Equipment Foundation {z}", "Steel Frame Erection {z}",
                            "Process Equipment Setting {z}", "Piping Fabrication {z}",
                            "Piping Erection {z}", "Tank Erection {z}", "Crane Rail Installation {z}"],
    "Airport": ["Runway Subgrade {z}", "Apron Concrete Paving {z}", "Taxiway Base Course {z}",
                "Terminal Steel Erection {z}", "Airfield Drainage {z}", "Airfield Lighting Ducts {z}",
                "Pavement Joint Sealing {z}"],
    "Utility": ["Trench Excavation {z}", "Pipe Laying {z}", "Pipe Joint Welding {z}",
                "Manhole Construction {z}", "Pumping Station Civil Works {z}", "Cable Duct Laying {z}",
                "Trench Backfill {z}"],
}

# Events -------------------------------------------------------------------- #
PATTERNS = {   # warning part only; "Milestone Slippage" is the outcome event
    "P1_Material": ["Material Procurement Delay", "Material Inspection Failure", "Rework Required"],
    "P2_Design": ["Drawing Revision", "Design Approval Delay", "Site Work Interruption"],
    "P3_Equipment": ["Equipment Breakdown", "Equipment Maintenance", "Activity Rescheduling"],
    "P4_Labour": ["Labour Shortage", "Reduced Work Progress", "Activity Rescheduling"],
    "P5_Quality": ["Quality Inspection Failure", "Rework Required", "Reinspection"],
}
PATTERN_WEIGHT = {"P1_Material": 0.25, "P2_Design": 0.20, "P3_Equipment": 0.20,
                  "P4_Labour": 0.20, "P5_Quality": 0.15}
PATTERN_MS_WEIGHTS = {   # relevance per milestone index 0..6
    "P1_Material": [0.2, 1.0, 2.0, 2.0, 1.5, 0.5, 0.3],
    "P2_Design": [2.0, 2.0, 1.5, 1.0, 0.5, 0.2, 0.1],
    "P3_Equipment": [0.0, 0.5, 2.0, 2.5, 2.0, 0.7, 0.3],
    "P4_Labour": [0.2, 0.5, 1.5, 2.5, 2.0, 1.0, 0.5],
    "P5_Quality": [0.0, 0.3, 1.5, 2.0, 2.0, 2.0, 1.0],
}
MODES = ["full", "skip_middle", "partial", "swap_last_two"]
MODE_W = [0.60, 0.15, 0.15, 0.10]

NOISE_TYPES = {  # background event type -> weight
    "Weather Interruption": 10, "Material Procurement Delay": 6, "Drawing Revision": 6,
    "Design Approval Delay": 4, "Equipment Breakdown": 5, "Equipment Maintenance": 5,
    "Labour Shortage": 6, "Reduced Work Progress": 4, "Material Inspection Failure": 4,
    "Rework Required": 7, "Site Work Interruption": 6, "Quality Inspection Failure": 5,
    "Reinspection": 4, "Activity Rescheduling": 7, "Resource Shortage": 5,
    "Foundation Work Delay": 3, "Concrete Pouring Delay": 4, "Permit Delay": 3,
    "Site Access Restriction": 3, "Change Order Issued": 4,
}
PREFER_CATS = {
    "Material Procurement Delay": ["Procurement"],
    "Drawing Revision": ["Design & Approvals"], "Design Approval Delay": ["Design & Approvals"],
    "Equipment Breakdown": ["Site Preparation", "Foundation Works", "Main Works"],
    "Equipment Maintenance": ["Site Preparation", "Foundation Works", "Main Works"],
    "Labour Shortage": ["Foundation Works", "Main Works", "Systems Installation", "Finishing Works"],
    "Reduced Work Progress": ["Foundation Works", "Main Works", "Systems Installation", "Finishing Works"],
    "Material Inspection Failure": ["Foundation Works", "Main Works", "Systems Installation"],
    "Rework Required": ["Foundation Works", "Main Works", "Systems Installation", "Finishing Works"],
    "Quality Inspection Failure": ["Foundation Works", "Main Works", "Systems Installation", "Finishing Works"],
    "Reinspection": ["Foundation Works", "Main Works", "Systems Installation", "Finishing Works"],
    "Foundation Work Delay": ["Foundation Works"],
    "Weather Interruption": ["Site Preparation", "Foundation Works", "Main Works", "Finishing Works"],
    "Permit Delay": ["Design & Approvals", "Site Preparation"],
}
DESC = {
    "Material Procurement Delay": ["Supplier delivery slipped for materials needed by '{a}'",
                                   "Purchase order lead time extended, affecting '{a}'",
                                   "Late material dispatch reported for '{a}'"],
    "Material Inspection Failure": ["Delivered material failed incoming inspection for '{a}'",
                                    "Test certificates rejected for material used in '{a}'"],
    "Rework Required": ["Completed work in '{a}' to be partially demolished and redone",
                        "Non-conformance raised; rework ordered on '{a}'"],
    "Drawing Revision": ["Revised drawings issued affecting '{a}'",
                         "Design clash resolved through drawing revision for '{a}'"],
    "Design Approval Delay": ["Consultant approval pending for '{a}'",
                              "Authority comments outstanding on design for '{a}'"],
    "Site Work Interruption": ["Work on '{a}' halted pending clarification",
                               "Site stand-down affecting '{a}'"],
    "Equipment Breakdown": ["Key plant failed during '{a}'", "Crane/excavator breakdown reported on '{a}'"],
    "Equipment Maintenance": ["Unplanned maintenance carried out for plant used in '{a}'",
                              "Plant taken offline for repairs during '{a}'"],
    "Activity Rescheduling": ["'{a}' resequenced in the look-ahead programme",
                              "Planned dates for '{a}' revised after progress review"],
    "Labour Shortage": ["Crew below planned strength on '{a}'", "Skilled labour unavailable for '{a}'"],
    "Reduced Work Progress": ["Productivity below plan on '{a}'", "Progress measured under target for '{a}'"],
    "Quality Inspection Failure": ["Quality inspection failed for '{a}'", "Hold-point inspection not passed on '{a}'"],
    "Reinspection": ["Reinspection scheduled after corrective action on '{a}'",
                     "Follow-up inspection carried out for '{a}'"],
    "Weather Interruption": ["Heavy rain/wind stopped outdoor work on '{a}'", "Weather delay recorded for '{a}'"],
    "Resource Shortage": ["Resource constraint reported for '{a}'", "Shared resources unavailable for '{a}'"],
    "Foundation Work Delay": ["Foundation progress behind plan at '{a}'", "Ground conditions slowed '{a}'"],
    "Concrete Pouring Delay": ["Concrete delivery delayed for '{a}'", "Pour for '{a}' postponed"],
    "Permit Delay": ["Work permit not yet issued for '{a}'", "Permit renewal delayed for '{a}'"],
    "Site Access Restriction": ["Access restricted around '{a}'", "Third-party access conflict affecting '{a}'"],
    "Change Order Issued": ["Client change order impacts scope of '{a}'", "Variation instruction received for '{a}'"],
    "Milestone Slippage": ["Milestone '{a}' forecast/recorded behind planned date",
                           "Slippage flagged against milestone '{a}'"],
}
SEV = ["Low", "Medium", "High", "Critical"]
DEP_TYPES = {"FS": "Finish-to-Start", "SS": "Start-to-Start", "FF": "Finish-to-Finish", "SF": "Start-to-Finish"}


# --------------------------------------------------------------------------- #
def interp(points, x):
    if x <= points[0][0]:
        return points[0][1]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x <= x1:
            return y1 if x1 == x0 else y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return points[-1][1]


def build(seed, threshold):
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)
    projects, activities, deps, events, miles, issues = [], [], [], [], [], []
    used_names = set()
    pn = 0
    type_list = [t for t, c in N_PROJECTS_BY_TYPE.items() for _ in range(c)]
    rng.shuffle(type_list)

    for ptype in type_list:
        pn += 1
        pid = f"PRJ-{pn:03d}"
        # ---------------- project skeleton ---------------- #
        lo, hi = DURATION_RANGE[ptype]
        D = rng.randint(lo, hi)
        span = (LAST_PLANNED_FINISH - timedelta(days=D) - FIRST_START).days
        start = FIRST_START + timedelta(days=rng.randint(0, span))
        pfinish = start + timedelta(days=D)
        r = float(np.clip(nrng.beta(2, 3) + TYPE_RISK_BUMP[ptype], 0, 1))   # latent risk
        while True:
            pname = f"{rng.choice(PREFIX)} {rng.choice(NOUNS[ptype])}"
            if pname not in used_names:
                used_names.add(pname)
                break
        N = int(np.clip(round(nrng.normal(75, 13)), 50, 100))
        zones = ZONES[ptype][:]
        rng.shuffle(zones)

        # ---------------- planned activities ---------------- #
        M = N - len(MILESTONES)
        counts = [max(2, round(p[3] * M)) for p in PHASES]
        counts[4] += M - sum(counts)
        acts = []
        seen = set()
        for pi, (cat, f0, f1, _) in enumerate(PHASES):
            ws, we = round(f0 * D), round(f1 * D)
            L = max(2, we - ws)
            bases = (MAIN_BASES[ptype] if pi == 4 else BASES[pi])[:]
            rng.shuffle(bases)
            for i in range(counts[pi]):
                base = bases[i % len(bases)]
                cyc = i // len(bases)
                name = base.format(z=zones[(cyc + i) % len(zones)]) if "{z}" in base else \
                    (base if cyc == 0 else f"{base} - Package {cyc + 1}")
                k = 2
                while (pi, name) in seen:
                    name = f"{name} (Stage {k})"
                    k += 1
                seen.add((pi, name))
                maxdur = max(2, int(L * 0.35))
                dur = min(rng.randint(2, maxdur), L)
                off = rng.randint(0, max(0, L - dur))
                ps = start + timedelta(days=ws + off)
                acts.append(dict(name=name, cat=cat, phase=pi, ps=ps, pf=ps + timedelta(days=dur),
                                 ms=False, k=None, zone=None))
        msd = []
        for k, (pi, frac) in enumerate(MILESTONES):
            d = start + timedelta(days=round(frac * D))
            msd.append(d)
            nm = MS3_NAME[ptype] if k == 3 else MS_NAMES[k]
            acts.append(dict(name=nm, cat=PHASES[pi][0], phase=pi, ps=d, pf=d, ms=True, k=k, zone=None))
        acts.sort(key=lambda a: (a["ps"], a["ms"], a["pf"], a["phase"]))
        for i, a in enumerate(acts):
            a["i"] = i
            a["id"] = f"{pid}-A{i + 1:03d}"
            a["seq"] = i + 1
            a["pdur"] = (a["pf"] - a["ps"]).days
        ms_idx = {a["k"]: a["i"] for a in acts if a["ms"]}

        # WBS
        per_phase = {}
        for a in acts:
            per_phase[a["phase"]] = per_phase.get(a["phase"], 0) + 1
            a["wbs"] = f"{a['phase'] + 1}.{(per_phase[a['phase']] - 1) // 10 + 1}.{(per_phase[a['phase']] - 1) % 10 + 1:02d}"

        # ---------------- dependencies (j < i  => acyclic) ---------------- #
        edges = {}   # (j,i) -> type
        def add(j, i, t):
            if j != i and (j, i) not in edges and (i, j) not in edges:
                edges[(j, i)] = t
        for i, a in enumerate(acts):
            if a["ms"]:
                phase_acts = sorted([j for j in range(i) if acts[j]["phase"] == a["phase"] and not acts[j]["ms"]
                                     and acts[j]["pf"] <= a["ps"]], key=lambda j: acts[j]["pf"], reverse=True)[:3]
                for j in phase_acts:
                    add(j, i, "FS")
                if a["k"] > 0:
                    add(ms_idx[a["k"] - 1], i, "FS")
                continue
            cands = sorted([j for j in range(i) if acts[j]["pf"] <= a["ps"]], key=lambda j: acts[j]["pf"],
                           reverse=True)
            pool = cands[:6]
            if pool:
                for j in rng.sample(pool, min(len(pool), 1 if rng.random() < 0.65 else 2)):
                    add(j, i, "FS")
            prev_ms = [ms_idx[k] for k in ms_idx if acts[ms_idx[k]]["pf"] <= a["ps"] and ms_idx[k] < i]
            if prev_ms and rng.random() < 0.35:
                add(max(prev_ms), i, "FS")
            if i > 3 and rng.random() < 0.12:
                j = rng.choice([x for x in range(max(0, i - 15), i) if not acts[x]["ms"]] or [None])
                if j is not None and acts[j]["ps"] <= a["ps"]:
                    add(j, i, "SS")
            if i > 3 and rng.random() < 0.07:
                j = rng.choice([x for x in range(max(0, i - 15), i) if not acts[x]["ms"]] or [None])
                if j is not None and acts[j]["pf"] <= a["pf"]:
                    add(j, i, "FF")
            if i > 3 and rng.random() < 0.02:
                j = rng.choice([x for x in range(max(0, i - 15), i) if not acts[x]["ms"]] or [None])
                if j is not None and acts[j]["ps"] <= a["pf"]:
                    add(j, i, "SF")
        preds = {i: [] for i in range(len(acts))}
        for (j, i), t in edges.items():
            preds[i].append((j, t))
            deps.append(dict(project_id=pid, predecessor_activity_id=acts[j]["id"],
                             successor_activity_id=acts[i]["id"], dependency_type=DEP_TYPES[t],
                             data_label=DATA_LABEL))

        # ---------------- warning-sequence instances (latent) ---------------- #
        n_inst = int(min(6, nrng.poisson(0.4 + 3.0 * r)))
        instances = []
        for _ in range(n_inst):
            pat = rng.choices(list(PATTERNS), weights=[PATTERN_WEIGHT[p] for p in PATTERNS])[0]
            w = PATTERN_MS_WEIGHTS[pat][:]
            for _try in range(10):
                k = rng.choices(range(7), weights=w)[0]
                max_lead = (msd[k] - start).days - 3
                if max_lead >= 8:
                    break
            else:
                continue
            lead = rng.randint(14, min(100, max_lead)) if max_lead >= 14 else rng.randint(8, max_lead)
            mode = rng.choices(MODES, weights=MODE_W)[0]
            t = PATTERNS[pat]
            types = {"full": t, "skip_middle": [t[0], t[2]], "partial": t[:2],
                     "swap_last_two": [t[0], t[2], t[1]]}[mode]
            days_before = sorted(rng.sample(range(2, lead + 1), len(types)), reverse=True)
            instances.append(dict(pat=pat, k=k, mode=mode, types=types, days_before=days_before, lead=lead))

        # ---------------- probabilistic milestone delays (latent) ---------------- #
        eff = [0.0] * 7
        for ins in instances:
            eff[ins["k"]] += EFFECT_PARTIAL if ins["mode"] == "partial" else EFFECT_FULL
        scale = float(np.clip((D / 365) ** 0.5, 0.7, 1.6))
        cum, latent = 0.0, []
        for k in range(7):
            p = BASE_P + RISK_P * r + eff[k] + (CARRY_P if cum >= threshold else 0.0)
            p = min(p, 0.80)
            if rng.random() < p:
                sev = rng.choices(["minor", "moderate", "severe"], weights=[0.40, 0.42, 0.18])[0]
                new = {"minor": rng.randint(1, 6), "moderate": rng.randint(7, 20),
                       "severe": rng.randint(21, 60)}[sev] * (scale if sev != "minor" else 1.0)
                cum = cum * 0.88 + new
            else:
                cum = cum * 0.72 + rng.randint(-4, 1)
            cum = max(cum, -10.0)
            latent.append(int(round(cum)))
        pts = [(start.toordinal(), 0)] + [(msd[k].toordinal(), latent[k]) for k in range(7)]

        # ---------------- actual dates ---------------- #
        for i, a in enumerate(acts):
            if a["ms"]:
                continue
            so = interp(pts, a["ps"].toordinal()) + nrng.normal(0, 1.5)
            fo = interp(pts, a["pf"].toordinal()) + nrng.normal(0, 2.0)
            a["as"] = max(start, a["ps"] + timedelta(days=int(round(so))))
            a["af"] = a["pf"] + timedelta(days=int(round(fo)))
            a["mind"] = max(1, a["pdur"] - 2)
            a["af"] = max(a["af"], a["as"] + timedelta(days=a["mind"]))
        for i, a in enumerate(acts):           # dependency repair in sequence order
            if a["ms"]:
                k = a["k"]
                d = msd[k] + timedelta(days=latent[k])
                for j, t in preds[i]:
                    d = max(d, acts[j]["af"])
                a["as"] = a["af"] = d
                continue
            for j, t in preds[i]:
                p_ = acts[j]
                if t == "FS":
                    a["as"] = max(a["as"], p_["af"])
                elif t == "SS":
                    a["as"] = max(a["as"], p_["as"])
            for j, t in preds[i]:
                p_ = acts[j]
                if t == "FF":
                    a["af"] = max(a["af"], p_["af"])
                elif t == "SF":
                    a["af"] = max(a["af"], p_["as"])
            a["af"] = max(a["af"], a["as"] + timedelta(days=a["mind"]))
        for a in acts:
            a["delay"] = (a["af"] - a["pf"]).days
        pact_finish = acts[ms_idx[6]]["af"]
        # final milestone outcomes
        ms_final = []
        for k in range(7):
            a = acts[ms_idx[k]]
            dl = (a["af"] - a["pf"]).days
            ms_final.append(dl)
            miles.append(dict(project_id=pid, milestone_id=a["id"], milestone_name=a["name"],
                              planned_milestone_date=a["pf"].isoformat(),
                              actual_milestone_date=a["af"].isoformat(), milestone_delay_days=dl,
                              is_delayed=int(dl > 0), is_significant_delay=int(dl >= threshold),
                              data_label=DATA_LABEL))

        # ---------------- injected minor inconsistencies ---------------- #
        act_issue = {}
        for i, a in enumerate(acts):
            if a["ms"]:
                continue
            fs_preds = [j for j, t in preds[i] if t == "FS"]
            if fs_preds and rng.random() < 0.015:
                shift = rng.randint(1, 3)
                new_s = max(start, a["as"] - timedelta(days=shift))
                if new_s < max(acts[j]["af"] for j in fs_preds):
                    a["as"] = new_s
                    issues.append(dict(project_id=pid, record_id=a["id"], file="activities.csv",
                                       issue="actual_start earlier than predecessor actual_finish (FS violation)"))
            u = rng.random()
            if u < 0.010:
                act_issue[i] = "wbs"
            elif u < 0.016:
                act_issue[i] = "as"
            elif u < 0.019:
                act_issue[i] = "af"

        # ---------------- events ---------------- #
        ev = []   # (date, order, type, act_idx or None, severity_kind)
        order = [0]
        non_ms = [a for a in acts if not a["ms"]]

        def act_for_date(d, cats=None):
            act_ = [a for a in non_ms if a["as"] <= d <= a["af"]]
            if cats:
                f = [a for a in act_ if a["cat"] in cats]
                act_ = f or act_
            if not act_:
                act_ = [min(non_ms, key=lambda a: abs((a["as"] - d).days))]
            return rng.choice(act_)

        def push(d, typ, a, kind):
            d = max(start + timedelta(days=1), min(d, pact_finish))
            order[0] += 1
            ev.append((d, order[0], typ, a, kind))
            return d

        last_warn = {}
        for ins in instances:
            k = ins["k"]
            ms_act = acts[ms_idx[k]]
            for typ, db in zip(ins["types"], ins["days_before"]):
                d = msd[k] - timedelta(days=db)
                d = min(d, ms_act["af"] - timedelta(days=1))
                a = act_for_date(d, PREFER_CATS.get(typ))
                dd = push(d, typ, a, "warn")
                last_warn[k] = max(last_warn.get(k, dd), dd)
        lam = 8 + D / 30 + 10 * r
        for _ in range(int(nrng.poisson(lam))):
            typ = rng.choices(list(NOISE_TYPES), weights=list(NOISE_TYPES.values()))[0]
            cands = non_ms
            if typ == "Concrete Pouring Delay":
                cands = [a for a in non_ms if any(w in a["name"] for w in ("Concrete", "Pour", "Casting", "Slab"))] or non_ms
            elif typ in PREFER_CATS:
                cands = [a for a in non_ms if a["cat"] in PREFER_CATS[typ]] or non_ms
            for _t in range(4):
                a = rng.choice(cands)
                d = a["as"] + timedelta(days=rng.randint(0, max(0, (a["af"] - a["as"]).days)))
                if typ != "Weather Interruption" or d.month in (6, 7, 8, 9) or rng.random() < 0.4:
                    break
            push(d, typ, a, "noise")
        for k in range(7):
            dl = ms_final[k]
            if (dl >= threshold and rng.random() < 0.92) or (0 < dl < threshold and rng.random() < 0.30):
                a = acts[ms_idx[k]]
                d = min(msd[k] + timedelta(days=rng.randint(-2, 10)), a["af"])
                if k in last_warn:
                    d = max(d, last_warn[k] + timedelta(days=1))
                push(d, "Milestone Slippage", a, "slip:%d" % dl)
        ev.sort(key=lambda e: (e[0], e[1]))
        for n, (d, _, typ, a, kind) in enumerate(ev, 1):
            if kind == "warn":
                sev = rng.choices(SEV, weights=[0.15, 0.35, 0.35, 0.15])[0]
            elif kind.startswith("slip"):
                dl = int(kind.split(":")[1])
                sev = rng.choices(SEV, weights=[0.45, 0.45, 0.10, 0.0] if dl < 7 else
                                  ([0, 0.35, 0.5, 0.15] if dl < 21 else [0, 0.05, 0.45, 0.5]))[0]
            else:
                sev = rng.choices(SEV, weights=[0.40, 0.35, 0.20, 0.05])[0]
            desc = rng.choice(DESC[typ]).format(a=a["name"])
            act_id = a["id"]
            if kind == "noise" and typ in ("Weather Interruption", "Permit Delay", "Site Access Restriction") \
                    and rng.random() < 0.12:
                act_id = ""                                   # project-level event
            row = dict(event_id="", project_id=pid, activity_id=act_id, event_date=d.isoformat(),
                       event_type=typ, event_description=desc, severity=sev, event_sequence_number=n,
                       data_label=DATA_LABEL)
            if rng.random() < 0.015:
                row["event_description"] = ""
                issues.append(dict(project_id=pid, record_id=f"{pid}#seq{n}", file="monitoring_events.csv",
                                   issue="missing event_description"))
            if rng.random() < 0.010:
                row["severity"] = ""
                issues.append(dict(project_id=pid, record_id=f"{pid}#seq{n}", file="monitoring_events.csv",
                                   issue="missing severity"))
            events.append(row)

        # ---------------- write activity rows ---------------- #
        for i, a in enumerate(acts):
            dl = a["delay"]
            status = "Completed Late" if dl > 3 else ("Completed Early" if dl < -2 else "Completed")
            row = dict(activity_id=a["id"], project_id=pid, activity_name=a["name"], activity_category=a["cat"],
                       planned_start_date=a["ps"].isoformat(), planned_finish_date=a["pf"].isoformat(),
                       actual_start_date=a["as"].isoformat(), actual_finish_date=a["af"].isoformat(),
                       activity_status=status, delay_days=dl, sequence_number=a["seq"],
                       is_milestone=int(a["ms"]), wbs_code=a["wbs"], data_label=DATA_LABEL)
            kind = act_issue.get(i)
            if kind == "wbs":
                row["wbs_code"] = ""
                issues.append(dict(project_id=pid, record_id=a["id"], file="activities.csv", issue="missing wbs_code"))
            elif kind == "as":
                row["actual_start_date"] = ""
                issues.append(dict(project_id=pid, record_id=a["id"], file="activities.csv", issue="missing actual_start_date"))
            elif kind == "af":
                row["actual_finish_date"] = ""
                row["delay_days"] = ""
                issues.append(dict(project_id=pid, record_id=a["id"], file="activities.csv",
                                   issue="missing actual_finish_date and delay_days"))
            activities.append(row)

        total_delay = ms_final[6]
        projects.append(dict(
            project_id=pid, project_name=pname, project_type=ptype, location=rng.choice(LOCATIONS),
            planned_start_date=start.isoformat(), planned_finish_date=pfinish.isoformat(),
            actual_finish_date=pact_finish.isoformat(),
            project_status="Completed - Delayed" if total_delay >= threshold else "Completed - On Time",
            total_delay_days=total_delay, data_label=DATA_LABEL))

    # global event ids
    events.sort(key=lambda e: (e["project_id"], e["event_sequence_number"]))
    for n, e in enumerate(events, 1):
        e["event_id"] = f"EVT-{n:06d}"
    return projects, activities, deps, events, miles, issues


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--threshold", type=int, default=7, help="significant delay threshold (days, >=7)")
    args = ap.parse_args()
    assert args.threshold >= 7, "threshold must be at least 7 days"
    P, A, D, E, M, I = build(args.seed, args.threshold)
    cols = {
        "projects": ["project_id", "project_name", "project_type", "location", "planned_start_date",
                     "planned_finish_date", "actual_finish_date", "project_status", "total_delay_days", "data_label"],
        "activities": ["activity_id", "project_id", "activity_name", "activity_category", "planned_start_date",
                       "planned_finish_date", "actual_start_date", "actual_finish_date", "activity_status",
                       "delay_days", "sequence_number", "is_milestone", "wbs_code", "data_label"],
        "activity_dependencies": ["project_id", "predecessor_activity_id", "successor_activity_id",
                                  "dependency_type", "data_label"],
        "monitoring_events": ["event_id", "project_id", "activity_id", "event_date", "event_type",
                              "event_description", "severity", "event_sequence_number", "data_label"],
        "milestone_outcomes": ["project_id", "milestone_id", "milestone_name", "planned_milestone_date",
                               "actual_milestone_date", "milestone_delay_days", "is_delayed",
                               "is_significant_delay", "data_label"],
    }
    data = {"projects": P, "activities": A, "activity_dependencies": D, "monitoring_events": E,
            "milestone_outcomes": M}
    os.makedirs(args.out, exist_ok=True)
    for name, rows in data.items():
        pd.DataFrame(rows)[cols[name]].to_csv(os.path.join(args.out, f"{name}.csv"), index=False)
    pd.DataFrame(I, columns=["project_id", "record_id", "file", "issue"]).to_csv(
        os.path.join(args.out, "injected_issues_log.csv"), index=False)
    pm, ps = pd.DataFrame(M), pd.DataFrame(P)
    summary = dict(
        label="SYNTHETIC - not real infrastructure data", seed=args.seed,
        significant_delay_threshold_days=args.threshold,
        n_projects=len(P), n_activities=len(A), n_milestone_activities=int(sum(a["is_milestone"] for a in A)),
        n_dependencies=len(D), n_events=len(E), n_milestones=len(M),
        n_delayed_milestones_any=int(pm.is_delayed.sum()),
        n_significantly_delayed_milestones=int(pm.is_significant_delay.sum()),
        pct_significantly_delayed_milestones=round(float(pm.is_significant_delay.mean()) * 100, 1),
        n_projects_delayed=int((ps.total_delay_days >= args.threshold).sum()),
        n_projects_on_time=int((ps.total_delay_days < args.threshold).sum()),
        activities_per_project_min=int(pd.DataFrame(A).groupby("project_id").size().min()),
        activities_per_project_max=int(pd.DataFrame(A).groupby("project_id").size().max()),
        projects_by_type=ps.project_type.value_counts().to_dict(),
        events_by_type=pd.DataFrame(E).event_type.value_counts().to_dict(),
        n_injected_issues=len(I))
    with open(os.path.join(args.out, "dataset_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("events_by_type",)}, indent=2))


if __name__ == "__main__":
    main()
