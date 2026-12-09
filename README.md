# Optimizer and Learning Rate Study: 10 Experiments

This project compares 10 optimizer–learning-rate combinations on the same synthetic regression task. The dataset, model, random seed, train/validation split and training budget are kept constant. Both optimizer and learning rate vary between experiments.

## Experiment plan

| # | Optimizer | Learning rate | What to observe |
|---:|---|---:|---|
| 1 | SGD | 0.01 | Basic gradient descent; may converge more slowly. |
| 2 | SGD with momentum | 0.01 | Momentum may smooth updates and accelerate progress. |
| 3 | RMSprop | 0.001 | Adaptive per-parameter updates. |
| 4 | Adam | 0.001 | Common adaptive baseline. |
| 5 | AdamW | 0.001 | Adam with decoupled weight decay (default weight decay is zero here). |
| 6 | Adagrad | 0.01 | Adaptive learning rates; effective step sizes can shrink over time. |
| 7 | Adadelta | 1.0 | Uses running update/gradient statistics to scale updates. |
| 8 | Adamax | 0.002 | Adam variant based on the infinity norm. |
| 9 | NAdam | 0.002 | Adam with Nesterov-style momentum. |
| 10 | RAdam | 0.001 | Rectified Adam variant. |

These are starting-point learning rates, not guaranteed best values. Optimizers have different update rules and may need different learning-rate ranges. Results depend on the task, model, initialization and training duration.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run all experiments

```bash
python experiments/01_sgd_lr_0_01.py
python experiments/02_sgd_momentum_lr_0_01.py
python experiments/03_rmsprop_lr_0_001.py
python experiments/04_adam_lr_0_001.py
python experiments/05_adamw_lr_0_001.py
python experiments/06_adagrad_lr_0_01.py
python experiments/07_adadelta_lr_1_0.py
python experiments/08_adamax_lr_0_002.py
python experiments/09_nadam_lr_0_002.py
python experiments/10_radam_lr_0_001.py
```

Each run saves a loss-curve PNG and JSON metrics under `results/`. The shared implementation is `src/experiment.py`.

## Custom experiment

```bash
python src/experiment.py --optimizer Adam --lr 0.0005 --name adam_custom_0_0005
```

Supported optimizers: `SGD`, `SGD_Momentum`, `RMSprop`, `Adam`, `AdamW`, `Adagrad`, `Adadelta`, `Adamax`, `NAdam`, and `RAdam`.

## How to interpret

- Slow, steady loss reduction: the learning rate may be conservative.
- Smooth reduction to a low value: a promising optimizer/LR combination for this task.
- Oscillation or rising loss: the learning rate may be too high for that optimizer.
- Non-finite loss: the run is marked as diverged.
- Compare validation MSE as well as training MSE.

**Fair-comparison note:** this first study compares practical optimizer/LR combinations. To isolate the effect of optimizer alone, keep the learning rate fixed; to isolate learning rate alone, keep the optimizer fixed. A later grid search can test every optimizer across several learning rates.
