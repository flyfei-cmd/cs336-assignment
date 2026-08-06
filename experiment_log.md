# Experiment Log

This document is the running record for Section 7 experiments. Each experiment should point to the run directory created by `train_lm.py`, which contains:

- `config.json`: command-line configuration and resolved device
- `metrics.csv`: train/validation losses with gradient step and wall-clock time
- `checkpoints/`: periodic model and optimizer checkpoints

本文件用于记录 Section 7 的所有实验。每次实验都应该对应一个由 `train_lm.py` 创建的 run 目录，其中包含配置、loss 曲线和 checkpoint。

## Logging Infrastructure

Training command template:

```bash
BEST_LR=3e-3 ./scripts/run_tinystories_7_2.sh final
```

The default output layout is:

```text
runs/
  tinystories_m3_final_lr_3e-4/
    config.json
    metrics.csv
    checkpoints/
      step_1000.pt
      final.pt
```

The `metrics.csv` file has the following columns:

| column | meaning |
| --- | --- |
| `step` | Completed gradient step |
| `split` | `train` or `val` |
| `loss` | Cross-entropy loss |
| `lr` | Learning rate at that step |
| `elapsed_seconds` | Wall-clock seconds since the run started |

## Experiments

Before running long experiments, run:

```bash
./scripts/run_tinystories_7_2.sh tokenize
./scripts/run_tinystories_7_2.sh overfit
```

The overfit run checks a fixed minibatch, key activation shapes, activation norms, parameter norm, and gradient norm. It should show the training loss decreasing steadily on the same minibatch.

| Run name | Problem | Dataset | Key change | Metrics file | Final val loss | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| `debug_overfit` | Architecture debugging | TinyStories | Single-minibatch overfit with shape/norm checks | console output | N/A | Run before LR sweep |
| `tinystories_m3_lr_1e-4_1000steps` | `learning_rate` | TinyStories | LR = 1e-4, short sweep | `runs/tinystories_m3_lr_1e-4_1000steps/metrics.csv` | 3.054 | Stable but too slow |
| `tinystories_m3_lr_3e-4_1000steps` | `learning_rate` | TinyStories | LR = 3e-4, short sweep | `runs/tinystories_m3_lr_3e-4_1000steps/metrics.csv` | 2.581 | Stable, slower than larger LRs |
| `tinystories_m3_lr_1e-3_1000steps` | `learning_rate` | TinyStories | LR = 1e-3, short sweep | `runs/tinystories_m3_lr_1e-3_1000steps/metrics.csv` | 2.192 | Stable and strong |
| `tinystories_m3_lr_3e-3_1000steps` | `learning_rate` | TinyStories | LR = 3e-3, short sweep | `runs/tinystories_m3_lr_3e-3_1000steps/metrics.csv` | 2.141 | Best short-sweep result |
| `tinystories_m3_lr_1e-2_1000steps` | `learning_rate` | TinyStories | LR = 1e-2, short sweep | `runs/tinystories_m3_lr_1e-2_1000steps/metrics.csv` | 2.776 | Stable but worse; near/above useful range |
| `tinystories_m3_lr_1e-1_edge_200steps` | `learning_rate` | TinyStories | LR = 1e-1, edge check, warmup=20 | `runs/tinystories_m3_lr_1e-1_edge_200steps/metrics.csv` | 4.873 | Early val loss spike to 15.876; unstable but recovers as LR decays |
| `tinystories_m3_lr_1e0_edge_100steps` | `learning_rate` | TinyStories | LR = 1e0, edge check, warmup=10 | `runs/tinystories_m3_lr_1e0_edge_100steps/metrics.csv` | 38.648 | Loss explodes to hundreds; far beyond stability |
| `tinystories_m3_final_lr_3e-3` | `learning_rate` | TinyStories | Best LR, 5000 steps | `runs/tinystories_m3_final_lr_3e-3/metrics.csv` | 1.858 | 40.96M-token low-resource run, perplexity 6.41 |
| `tinystories_m3_bs_1_1000steps` | `batch_size_experiment` | TinyStories | Batch size = 1, lr=3e-4 | `runs/tinystories_m3_bs_1_1000steps/metrics.csv` | 3.555 | 21.0s, 12.2k tok/s; very noisy/undertrained |
| `tinystories_m3_bs_8_1000steps` | `batch_size_experiment` | TinyStories | Batch size = 8, lr=3e-4 | `runs/tinystories_m3_bs_8_1000steps/metrics.csv` | 3.004 | 80.0s, 25.6k tok/s; best throughput |
| `tinystories_m3_bs_32_1000steps` | `batch_size_experiment` | TinyStories | Batch size = 32, lr=3e-4 | `runs/tinystories_m3_bs_32_1000steps/metrics.csv` | 2.581 | 417.8s, 19.6k tok/s; low-resource default |
| `tinystories_m3_bs_64_1000steps` | `batch_size_experiment` | TinyStories | Batch size = 64, lr=3e-4 | `runs/tinystories_m3_bs_64_1000steps/metrics.csv` | 2.439 | 838.5s, 19.5k tok/s; better fixed-step loss |
| `tinystories_m3_bs_128_1000steps` | `batch_size_experiment` | TinyStories | Batch size = 128, lr=3e-4 | `runs/tinystories_m3_bs_128_1000steps/metrics.csv` | 2.332 | 1724.9s, 19.0k tok/s; best fixed-step loss but slowest |

## Entry Template

### Run: `<run_name>`

**Problem:**  
**Dataset:**  
**Command:**

```bash

```

**Changed variable:**  
**Controlled variables:**  
**Metrics:** `runs/<run_name>/metrics.csv`  
**Checkpoint:** `runs/<run_name>/checkpoints/final.pt`  
**Result:**  
**Conclusion / Next step:**  
