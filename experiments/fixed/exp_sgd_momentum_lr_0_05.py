"""Fixed-LR experiment: SGD_Momentum, learning rate 0.05."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.experiment import run_experiment

if __name__ == "__main__":
    run_experiment("SGD_Momentum", 0.05, "fixed_sgd_momentum_lr_0_05", adaptive=False)
