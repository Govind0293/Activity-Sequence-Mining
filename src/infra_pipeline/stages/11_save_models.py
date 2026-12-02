"""Pipeline stage: 11 save models."""


# ---- Source notebook cell 39 ----
import json
from pathlib import Path
import joblib
import sklearn
from sklearn.base import clone
from sklearn.pipeline import Pipeline

MODELS_DIR = Path((ROOT / 'models'))
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# 1. Save PrefixSpan rules, vocabulary & heuristic thresholds as portable JSON
rules_bundle = {
    "sklearn_version": sklearn.__version__,
    "random_state": RANDOM_STATE,
    "train_base_rate": float(train_base_rate),
    "event_count_threshold": int(best_thr),
    "vocab": list(vocab),
    "top_single_rules": single_rules_df.head(10).to_dict(orient="records"),
    "top_multi_rules_50": multi_rules_df.head(50).to_dict(orient="records"),
    "hybrid_top30_patterns": [list(p) for p in top30_pats],
}
rules_path = MODELS_DIR / "prefixspan_rules.json"
rules_path.write_text(json.dumps(rules_bundle, indent=2))
print(f"Saved PrefixSpan rules & metadata -> {rules_path}")

# 2. Save each Non-Sequential ML Pipeline (cloned preprocessor so each is self-contained)
ml_file_map = {
    "5. Logistic Regression (Bag-of-Events)": "logreg_bag_of_events.joblib",
    "6. Decision Tree (Bag-of-Events)": "decision_tree_bag_of_events.joblib",
    "7. Random Forest (Bag-of-Events)": "random_forest_bag_of_events.joblib",
    "8. Gradient Boosting (Bag-of-Events)": "gradient_boosting_bag_of_events.joblib",
}

for m_name, clf in ml_baselines:
    pipe = Pipeline([("prep", clone(preprocessor)), ("clf", clone(clf))])
    pipe.fit(X_train_tab, y_train)
    out_file = MODELS_DIR / ml_file_map[m_name]
    joblib.dump(pipe, out_file)
    print(f"Saved {m_name:42s} -> {out_file}")

# 3. Save Hybrid Model (PrefixSpan + Prior Slip + LogReg)
hyb_path = MODELS_DIR / "hybrid_prefixspan_logreg.joblib"
joblib.dump(hyb_pipe, hyb_path)
print(f"Saved Hybrid Model                             -> {hyb_path}")

print("\nAll saved model files:")
for p in sorted(MODELS_DIR.iterdir()):
    print(f"  - {p.name:40s} ({p.stat().st_size:,} bytes)")