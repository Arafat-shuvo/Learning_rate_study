# Optimizer and Learning Rate Study: 110 Experiments

This repository runs a controlled study of **10 optimizers × 10 fixed learning rates (100 runs)**, plus **one adaptive-learning-rate run for each optimizer (10 runs)**: **110 experiments total**.

The same synthetic regression dataset, model architecture, random seed, train/validation split and epoch budget are used across runs. The optimizer and learning-rate strategy are the variables being studied.

## 1. Ten optimizers

1. SGD
2. SGD with Momentum (0.9)
3. RMSprop
4. Adam
5. AdamW
6. Adagrad
7. Adadelta
8. Adamax
9. NAdam
10. RAdam

## 2. Ten fixed learning rates per optimizer

Every optimizer is tested with every value below. This creates 10 × 10 = **100 fixed-LR experiments**.

| # | Fixed learning rate |
|---:|---:|
| 1 | 0.00001 |
| 2 | 0.0001 |
| 3 | 0.0005 |
| 4 | 0.001 |
| 5 | 0.005 |
| 6 | 0.01 |
| 7 | 0.05 |
| 8 | 0.1 |
| 9 | 0.5 |
| 10 | 1.0 |

Some combinations may converge slowly or diverge. That is useful information in a learning-rate sensitivity study; the results are not assumed in advance.

## 3. Ten adaptive-learning-rate experiments

There is one additional adaptive run for each of the 10 optimizers. These runs use **PyTorch ReduceLROnPlateau**, which monitors validation loss and reduces the learning rate by a factor of 0.5 after 8 epochs without sufficient improvement (minimum LR 1e-7).

| Optimizer | Initial LR for adaptive run |
|---|---:|
| SGD | 0.01 |
| SGD with Momentum | 0.01 |
| RMSprop | 0.001 |
| Adam | 0.001 |
| AdamW | 0.001 |
| Adagrad | 0.01 |
| Adadelta | 1.0 |
| Adamax | 0.002 |
| NAdam | 0.002 |
| RAdam | 0.001 |

**Total: 100 fixed-LR runs + 10 adaptive-scheduler runs = 110 runs.**

Note: Adaptive here means a learning-rate scheduler that changes the optimizer's LR during training. It is distinct from optimizers such as Adam or RMSprop, whose update rules already adapt parameter-wise step sizes.


## 4. Repository folder structure

Each optimizer has its own folder. Open its `run_all.py` to run the 10 fixed learning rates and its one adaptive run. This keeps all experiments for one optimizer together.

```text
experiments/
├── optimizers/
│   ├── SGD/
│   │   └── run_all.py       # 10 fixed LRs + 1 adaptive run
│   ├── SGD_Momentum/
│   │   └── run_all.py
│   ├── RMSprop/
│   │   └── run_all.py
│   ├── Adam/
│   │   └── run_all.py
│   ├── AdamW/
│   │   └── run_all.py
│   ├── Adagrad/
│   │   └── run_all.py
│   ├── Adadelta/
│   │   └── run_all.py
│   ├── Adamax/
│   │   └── run_all.py
│   ├── NAdam/
│   │   └── run_all.py
│   └── RAdam/
│       └── run_all.py
└── run_all_110.py           # runs the complete study

src/
└── experiment.py            # shared experiment implementation
results/                     # generated after running experiments
```

Run a single optimizer's 11 experiments from the repository root, for example:

```bash
python experiments/optimizers/Adam/run_all.py
```

Run the complete 110-run study:

```bash
python experiments/run_all_110.py
```

## 5. Install

Ubuntu/Linux:

```bash
git clone https://github.com/Arafat-shuvo/Learning_rate_study.git
cd Learning_rate_study
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 6. Run all 110 experiments

```bash
python experiments/run_all_110.py
```

The script runs all 100 fixed combinations first, then the 10 adaptive-scheduler experiments. It writes individual loss-curve PNG files and JSON metrics under `results/`, plus a combined `results/summary.csv` and `results/summary.json`.

To run one custom fixed-LR experiment:

```bash
python src/experiment.py --optimizer Adam --lr 0.0005 --name adam_custom
```

To run one adaptive-scheduler experiment:

```bash
python src/experiment.py --optimizer Adam --lr 0.001 --name adam_adaptive --adaptive
```

## 7. How to interpret results

- Compare final validation MSE, not training loss alone.
- A steadily decreasing loss suggests the chosen LR is workable for this task.
- Oscillation, rising loss or non-finite values can indicate an excessively high LR.
- A very slow decrease may indicate an LR that is too small.
- For adaptive runs, inspect both initial and final learning rates to see whether the scheduler reduced the LR.

## 8. Reproducibility and scope

All runs use the same seeded synthetic regression task and model so the optimizer/LR settings can be compared under consistent conditions. This is an educational benchmark, not evidence that one optimizer is universally best. For research conclusions, repeat with multiple seeds and validate on the target dataset/model.
