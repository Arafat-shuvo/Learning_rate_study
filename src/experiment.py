"""Shared, reproducible optimizer and learning-rate experiment."""
from pathlib import Path
import argparse
import json
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn


OPTIMIZERS = {
    "SGD": lambda params, lr: torch.optim.SGD(params, lr=lr),
    "SGD_Momentum": lambda params, lr: torch.optim.SGD(params, lr=lr, momentum=0.9),
    "RMSprop": lambda params, lr: torch.optim.RMSprop(params, lr=lr),
    "Adam": lambda params, lr: torch.optim.Adam(params, lr=lr),
    "AdamW": lambda params, lr: torch.optim.AdamW(params, lr=lr),
    "Adagrad": lambda params, lr: torch.optim.Adagrad(params, lr=lr),
    "Adadelta": lambda params, lr: torch.optim.Adadelta(params, lr=lr),
    "Adamax": lambda params, lr: torch.optim.Adamax(params, lr=lr),
    "NAdam": lambda params, lr: torch.optim.NAdam(params, lr=lr),
    "RAdam": lambda params, lr: torch.optim.RAdam(params, lr=lr),
}


def run_experiment(optimizer_name: str, lr: float, run_name: str) -> None:
    if optimizer_name not in OPTIMIZERS:
        raise ValueError(f"Unknown optimizer: {optimizer_name}. Choose from {list(OPTIMIZERS)}")

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    x = torch.linspace(-2, 2, 800).unsqueeze(1)
    generator = torch.Generator().manual_seed(42)
    y = 3.0 * x + 0.5 + 0.15 * torch.randn(x.shape, generator=generator)
    permutation = torch.randperm(len(x), generator=generator)
    x, y = x[permutation].to(device), y[permutation].to(device)
    split = int(0.8 * len(x))
    x_train, x_val = x[:split], x[split:]
    y_train, y_val = y[:split], y[split:]

    model = nn.Sequential(nn.Linear(1, 32), nn.Tanh(), nn.Linear(32, 1)).to(device)
    optimizer = OPTIMIZERS[optimizer_name](model.parameters(), lr)
    criterion = nn.MSELoss()
    train_losses, val_losses = [], []
    epochs = 150

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x_train), y_train)
        if not torch.isfinite(loss):
            print(f"{run_name}: diverged at epoch {epoch + 1}")
            break
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(x_val), y_val).item()
        train_losses.append(float(loss.item()))
        val_losses.append(float(val_loss))

    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)
    safe_name = run_name.replace(".", "_").replace("-", "_")
    if train_losses:
        plt.figure(figsize=(8, 5))
        plt.plot(range(1, len(train_losses) + 1), train_losses, label="Train loss")
        plt.plot(range(1, len(val_losses) + 1), val_losses, label="Validation loss")
        plt.xlabel("Epoch")
        plt.ylabel("MSE loss")
        plt.title(f"{optimizer_name} | learning rate = {lr:g}")
        plt.grid(alpha=0.25)
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / f"{safe_name}_loss.png", dpi=150)
        plt.close()

    result = {
        "experiment": run_name,
        "optimizer": optimizer_name,
        "learning_rate": lr,
        "epochs_completed": len(train_losses),
        "final_train_mse": train_losses[-1] if train_losses else None,
        "final_validation_mse": val_losses[-1] if val_losses else None,
        "device": str(device),
        "status": "diverged" if len(train_losses) < epochs else "completed",
    }
    (output_dir / f"{safe_name}_metrics.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--optimizer", choices=OPTIMIZERS, required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--name", default="custom_experiment")
    args = parser.parse_args()
    run_experiment(args.optimizer, args.lr, args.name)
