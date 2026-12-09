"""Run SGD_Momentum with learning rate 0.01."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.experiment import run_experiment

if __name__ == "__main__":
    run_experiment("SGD_Momentum", 0.01, "02_sgd_momentum_lr_0_01")
