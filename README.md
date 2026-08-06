# CS336 Assignment 1: Basics

这是我在学习 Stanford CS336 Assignment 1 过程中完成的代码、实验脚本和书面问答整理。仓库重点覆盖：

- BPE tokenizer
- Transformer language model architecture
- loss、optimizer、learning-rate schedule、gradient clipping
- data loading、checkpointing、training loop
- TinyStories 训练、调参、batch-size 实验和文本生成

原始作业说明见 [cs336_assignment1_basics.pdf](./cs336_assignment1_basics.pdf)，整理后的问答见 [writeup.md](./writeup.md)。

## Repository Layout

```text
cs336_basics/
  bpe.py              # BPE trainer/tokenizer
  transformer.py      # Linear, Embedding, RMSNorm, RoPE, Attention, Transformer LM
  optimizer.py        # AdamW, cosine LR schedule, gradient clipping
  data.py             # memory-mapped batch sampling
  serialization.py    # checkpoint save/load
  generation.py       # temperature/top-p decoding

tests/
  adapters.py         # adapter functions connected to the assignment tests
  test_*.py           # provided unit tests

scripts/
  run_tinystories_7_2.sh  # TinyStories tokenization, overfit debug, LR sweep, final run

train_lm.py           # reusable Transformer LM training entrypoint
tokenize_dataset.py   # stream text dataset into token ID binary files
debug_overfit.py      # single-minibatch overfit/debug utility
generate_text.py      # generate text from a trained checkpoint
profile_tokenization.py

writeup.md            # written answers and experiment conclusions
experiment_log.md     # run names, metrics paths, validation losses, notes
```

## Setup

This project uses `uv`.

```bash
uv sync
uv run pytest
```

If you only want to run one group of tests:

```bash
uv run pytest -k test_transformer_lm
uv run pytest -k test_adamw
uv run pytest -k test_get_batch
```

## Data

Large datasets and generated token binaries are intentionally not committed. Download the original text files into `cs336_basics/data/`:

```bash
mkdir -p cs336_basics/data
cd cs336_basics/data

wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt
wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt

wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_train.txt.gz
gunzip owt_train.txt.gz
wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_valid.txt.gz
gunzip owt_valid.txt.gz

cd ../..
```

The committed tokenizer JSON files are small enough to keep in the repo:

- `cs336_basics/tinyStory_trained_tokenizers/`
- `cs336_basics/trained_tokenizers/`

## TinyStories Workflow

The main experiment helper is [scripts/run_tinystories_7_2.sh](./scripts/run_tinystories_7_2.sh).

```bash
./scripts/run_tinystories_7_2.sh tokenize
./scripts/run_tinystories_7_2.sh overfit
./scripts/run_tinystories_7_2.sh lr-sweep
BEST_LR=3e-3 ./scripts/run_tinystories_7_2.sh final
BEST_LR=3e-3 ./scripts/run_tinystories_7_2.sh batch-sweep
```

On Apple Silicon/MPS, the script uses the low-resource TinyStories setting discussed in the assignment:

```text
batch_size = 32
context_length = 256
num_steps = 5000
tokens processed ~= 40.96M
```

Generated checkpoints are ignored by git. The small `runs/*/metrics.csv` and `runs/*/config.json` files can be committed as experiment evidence.

## Main Results

TinyStories final run:

- run: `runs/tinystories_m3_final_lr_3e-3`
- train loss: `1.765`
- validation loss: `1.858`
- perplexity: `exp(1.858) ~= 6.41`
- hardware: Apple Silicon M3 / MPS
- elapsed time: about `31.9` minutes

Learning-rate sweep summary:

- `3e-3` was the best 1000-step LR sweep result.
- `1e-2` remained stable but worse.
- `1e-1` became visibly unstable.
- `1e0` was far beyond the stability boundary.

Batch-size sweep summary:

- Larger batch sizes achieved lower validation loss in fixed-step comparisons because they processed more tokens.
- `batch_size=8` had the best measured tokens/sec in this M3/MPS run.
- `batch_size=32` was kept as the practical low-resource default.

See [writeup.md](./writeup.md) and [experiment_log.md](./experiment_log.md) for the detailed written answers and run table.

## GitHub Notes

The repo intentionally excludes:

- raw datasets under `cs336_basics/data/`
- tokenized `.bin` files under `data_tokens/`
- model checkpoints under `runs/**/checkpoints/`
- virtual environments, caches, and generated local artifacts

Before pushing, check:

```bash
git status --short
git add -n .
```

If this repository is for a course submission or a public portfolio, make sure public sharing is allowed by the course policy.
