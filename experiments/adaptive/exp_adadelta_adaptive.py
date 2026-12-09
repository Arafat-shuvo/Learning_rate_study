"""Adaptive-scheduler experiment: Adadelta, initial learning rate 1."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.experiment import run_experiment
if __name__ == "__main__":
    run_experiment("Adadelta", 1, "adaptive_adadelta", adaptive=True)
