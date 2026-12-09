"""Adaptive-scheduler experiment: RMSprop, initial learning rate 0.001."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.experiment import run_experiment
if __name__ == "__main__":
    run_experiment("RMSprop", 0.001, "adaptive_rmsprop", adaptive=True)
