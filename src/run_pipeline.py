from __future__ import annotations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGES = [
    "01_inspection", "02_eda", "03_cleaning", "04_delay_outcome",
    "05_baseline", "06_sequences", "07_prefixspan", "08_early_warning",
    "09_validation", "10_model_comparison", "11_save_models",
]

def main() -> None:
    context = {"ROOT": ROOT, "__name__": "__pipeline__"}
    for stage in STAGES:
        path = ROOT / "src" / "infra_pipeline" / "stages" / f"{stage}.py"
        print(f"\n{'=' * 78}\nRUNNING {stage}\n{'=' * 78}")
        exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), context)
    print("\nPipeline completed. Outputs: outputs/ | Cleaned data: data/processed/ | Models: models/")

if __name__ == "__main__":
    main()
