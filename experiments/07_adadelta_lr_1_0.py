"""Run Adadelta with learning rate 1."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.experiment import run_experiment

if __name__ == "__main__":
    run_experiment("Adadelta", 1, "07_adadelta_lr_1_0")
