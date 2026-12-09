"""Run Adagrad with learning rate 0.01."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.experiment import run_experiment

if __name__ == "__main__":
    run_experiment("Adagrad", 0.01, "06_adagrad_lr_0_01")
