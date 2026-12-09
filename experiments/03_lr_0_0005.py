"""Run the learning-rate 0.0005 experiment."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.experiment import run_experiment
if __name__ == "__main__":
    run_experiment(0.0005, "lr_0.0005")
