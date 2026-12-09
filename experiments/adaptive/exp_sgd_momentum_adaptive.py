"""Adaptive-scheduler experiment: SGD_Momentum, initial learning rate 0.01."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.experiment import run_experiment
if __name__ == "__main__":
    run_experiment("SGD_Momentum", 0.01, "adaptive_sgd_momentum", adaptive=True)
