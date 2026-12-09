# Learning Rate Study: 10 Experiments

This project compares 10 learning rates on the same synthetic regression task. The dataset, model, seed, Adam optimizer and training budget are held constant; only the learning rate changes.

## Learning rates and expected behavior

| # | Learning rate | What you may observe |
|---:|---:|---|
| 1 | 0.00001 | Very slow learning; tiny parameter updates. |
| 2 | 0.0001 | Stable but may need more epochs. |
| 3 | 0.0005 | More progress than 1e-4 in many runs. |
| 4 | 0.001 | Common Adam baseline. |
| 5 | 0.005 | Faster updates; monitor validation loss. |
| 6 | 0.01 | Aggressive updates; possible oscillation. |
| 7 | 0.05 | Overshooting becomes more likely. |
| 8 | 0.1 | May be unstable or fail to settle. |
| 9 | 0.5 | Extremely high; likely unstable. |
| 10 | 1.0 | Extremely high; likely to diverge. |

These are tendencies, not guaranteed outcomes. The actual result depends on initialization, data, architecture, optimizer and training duration.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run all experiments

```bash
python experiments/01_lr_0_00001.py
python experiments/02_lr_0_0001.py
python experiments/03_lr_0_0005.py
python experiments/04_lr_0_001.py
python experiments/05_lr_0_005.py
python experiments/06_lr_0_01.py
python experiments/07_lr_0_05.py
python experiments/08_lr_0_1.py
python experiments/09_lr_0_5.py
python experiments/10_lr_1_0.py
```

Each run saves a loss curve and JSON metrics under results/. The shared implementation is src/experiment.py.

## Custom learning rate

```bash
python src/experiment.py --lr 0.002 --name custom_0_002
```

## Interpret results

- Too low: loss decreases slowly and may remain high after 150 epochs.
- Useful range: training and validation losses decrease smoothly.
- Too high: loss oscillates, increases, or becomes non-finite (diverges).
- Compare validation loss as well as training loss; low training loss alone does not prove good generalization.