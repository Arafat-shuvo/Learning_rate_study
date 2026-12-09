"""Run Adamax with learning rate 0.002."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.experiment import run_experiment

if __name__ == "__main__":
    run_experiment("Adamax", 0.002, "08_adamax_lr_0_002")
