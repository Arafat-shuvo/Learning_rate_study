"""Run all 11 experiments for SGD_Momentum: 10 fixed LRs + 1 adaptive LR."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.experiment import run_experiment

OPTIMIZER = "SGD_Momentum"
FIXED_LEARNING_RATES = [0.00001,0.0001,0.0005,0.001,0.005,0.01,0.05,0.1,0.5,1]
ADAPTIVE_INITIAL_LR = 0.01

if __name__ == "__main__":
    for lr in FIXED_LEARNING_RATES:
        tag = str(lr).replace(".", "_")
        print(f"\n=== {OPTIMIZER}: fixed LR={lr} ===")
        run_experiment(OPTIMIZER, lr, f"fixed_sgd_momentum_lr_{tag}", adaptive=False)

    print(f"\n=== {OPTIMIZER}: adaptive LR (initial={ADAPTIVE_INITIAL_LR}) ===")
    run_experiment(
        OPTIMIZER,
        ADAPTIVE_INITIAL_LR,
        "adaptive_sgd_momentum",
        adaptive=True,
    )
