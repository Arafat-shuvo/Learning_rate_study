"""Run the complete 110-experiment optimizer/LR study."""
from pathlib import Path
import csv
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiment import ADAPTIVE_START_LR, OPTIMIZERS, run_experiment

FIXED_LRS = [0.00001, 0.0001, 0.0005, 0.001, 0.005,
             0.01, 0.05, 0.1, 0.5, 1.0]


def main():
    results = []
    total = len(OPTIMIZERS) * (len(FIXED_LRS) + 1)
    current = 0

    # 100 fixed learning-rate experiments: every optimizer × every LR.
    for optimizer_name in OPTIMIZERS:
        for lr in FIXED_LRS:
            current += 1
            name = f"fixed_{optimizer_name.lower()}_lr_{lr:g}"
            print(f"\n[{current}/{total}] {optimizer_name} | fixed LR={lr:g}")
            results.append(run_experiment(optimizer_name, lr, name, adaptive=False))

    # 10 adaptive experiments: one scheduler-based run per optimizer.
    for optimizer_name, initial_lr in ADAPTIVE_START_LR.items():
        current += 1
        name = f"adaptive_{optimizer_name.lower()}"
        print(f"\n[{current}/{total}] {optimizer_name} | adaptive scheduler")
        results.append(run_experiment(optimizer_name, initial_lr, name, adaptive=True))

    output_dir = ROOT / "results"
    output_dir.mkdir(exist_ok=True)
    (output_dir / "summary.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    completed = sum(item["status"] == "completed" for item in results)
    print(f"\nFinished: {len(results)} experiments; {completed} completed, "
          f"{len(results) - completed} diverged.")
    print(f"Combined results: {output_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
