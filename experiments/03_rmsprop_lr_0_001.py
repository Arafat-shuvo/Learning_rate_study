"""Run RMSprop with learning rate 0.001."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.experiment import run_experiment

if __name__ == "__main__":
    run_experiment("RMSprop", 0.001, "03_rmsprop_lr_0_001")
