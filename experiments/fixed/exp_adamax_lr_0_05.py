"""Fixed-LR experiment: Adamax, learning rate 0.05."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.experiment import run_experiment
if __name__ == "__main__":
    run_experiment("Adamax", 0.05, "fixed_adamax_lr_0_05", adaptive=False)
