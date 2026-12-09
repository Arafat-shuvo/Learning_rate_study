"""Fixed-LR experiment: SGD, learning rate 0.0001."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.experiment import run_experiment

if __name__ == "__main__":
    run_experiment("SGD", 0.0001, "fixed_sgd_lr_0_0001", adaptive=False)
