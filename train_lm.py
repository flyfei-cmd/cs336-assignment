from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from cs336_basics.data import get_batch
from cs336_basics.optimizer import AdamW, clip_gradients, get_lr_cosine_schedule
from cs336_basics.serialization import load_checkpoint, save_checkpoint
from cs336_basics.transformer import TransformerLM, cross_entropy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a CS336 Transformer language model.")

    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--val-data", type=Path, default=None)
    parser.add_argument("--data-dtype", type=str, default="uint16")
    parser.add_argument("--device", type=str, default="auto")

    parser.add_argument("--vocab-size", type=int, required=True)
    parser.add_argument("--context-length", type=int, default=256)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--d-ff", type=int, default=1344)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=16)
    parser.add_argument("--rope-theta", type=float, default=10000.0)

    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-steps", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=3e-5)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)

    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=10)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--log-path", type=Path, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--checkpoint-interval", type=int, default=500)
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--compile-backend", type=str, default="auto")

    return parser.parse_args()


def get_device(device: str) -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_tokens(path: Path, dtype: str) -> np.ndarray:
    if path.suffix == ".npy":
        return np.load(path, mmap_mode="r")
    return np.memmap(path, mode="r", dtype=np.dtype(dtype))


def make_run_dir(args: argparse.Namespace) -> Path:
    if args.run_dir is not None:
        return args.run_dir

    run_name = args.run_name
    if run_name is None:
        run_name = time.strftime("run-%Y%m%d-%H%M%S")
    return args.runs_dir / run_name


def save_config(args: argparse.Namespace, run_dir: Path, device: torch.device) -> None:
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    config["resolved_device"] = str(device)
    config["run_dir"] = str(run_dir)
    config["torch_version"] = torch.__version__

    config_path = run_dir / "config.json"
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")


def maybe_compile_model(model: TransformerLM, device: torch.device, args: argparse.Namespace) -> torch.nn.Module:
    if not args.compile:
        return model

    backend = args.compile_backend
    compile_kwargs = {}
    if backend == "auto":
        if device.type == "mps":
            backend = "aot_eager"
        elif device.type == "cpu":
            backend = "inductor"
        else:
            backend = None

    if backend is not None:
        compile_kwargs["backend"] = backend

    backend_label = backend if backend is not None else "default"
    print(f"Compiling model with torch.compile backend={backend_label}")
    return torch.compile(model, **compile_kwargs)


@torch.no_grad()
def estimate_loss(
    model: torch.nn.Module,
    dataset: np.ndarray,
    batch_size: int,
    context_length: int,
    device: torch.device,
    num_batches: int,
) -> float:
    model.eval()
    losses: list[float] = []
    for _ in range(num_batches):
        x, y = get_batch(dataset, batch_size, context_length, device)
        logits = model(x)
        loss = cross_entropy(logits, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def write_log_row(log_writer: csv.DictWriter | None, row: dict[str, float | int | str]) -> None:
    if log_writer is not None:
        log_writer.writerow(row)


def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    run_dir = make_run_dir(args)
    run_dir.mkdir(parents=True, exist_ok=True)

    if args.log_path is None:
        args.log_path = run_dir / "metrics.csv"
    if args.checkpoint_dir is None:
        args.checkpoint_dir = run_dir / "checkpoints"
    save_config(args, run_dir, device)
    print(f"Run directory: {run_dir}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_data = load_tokens(args.train_data, args.data_dtype)
    val_data = load_tokens(args.val_data, args.data_dtype) if args.val_data is not None else None

    model = TransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        rope_theta=args.rope_theta,
        device=device,
    )
    optimizer = AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(args.beta1, args.beta2),
        eps=args.eps,
        weight_decay=args.weight_decay,
    )

    start_step = 0
    if args.resume_from is not None:
        start_step = load_checkpoint(args.resume_from, model, optimizer)
        print(f"Resumed from {args.resume_from} at step {start_step}")

    forward_model = maybe_compile_model(model, device, args)

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_file = None
    log_writer = None
    if args.log_path is not None:
        args.log_path.parent.mkdir(parents=True, exist_ok=True)
        log_file = args.log_path.open("a", newline="")
        log_writer = csv.DictWriter(log_file, fieldnames=["step", "split", "loss", "lr", "elapsed_seconds"])
        if log_file.tell() == 0:
            log_writer.writeheader()

    start_time = time.time()
    forward_model.train()

    try:
        for step in range(start_step, args.num_steps):
            lr = get_lr_cosine_schedule(
                it=step,
                max_learning_rate=args.lr,
                min_learning_rate=args.min_lr,
                warmup_iters=args.warmup_steps,
                cosine_cycle_iters=args.num_steps,
            )
            for group in optimizer.param_groups:
                group["lr"] = lr

            x, y = get_batch(train_data, args.batch_size, args.context_length, device)
            logits = forward_model(x)
            loss = cross_entropy(logits, y)

            optimizer.zero_grad()
            loss.backward()
            if args.max_grad_norm > 0:
                clip_gradients(model.parameters(), args.max_grad_norm)
            optimizer.step()

            completed_step = step + 1
            elapsed = time.time() - start_time

            if completed_step % args.log_interval == 0 or completed_step == 1:
                train_loss = loss.item()
                print(f"step {completed_step:6d} | train loss {train_loss:.4f} | lr {lr:.2e} | {elapsed:.1f}s")
                write_log_row(
                    log_writer,
                    {
                        "step": completed_step,
                        "split": "train",
                        "loss": train_loss,
                        "lr": lr,
                        "elapsed_seconds": elapsed,
                    },
                )

            if val_data is not None and completed_step % args.eval_interval == 0:
                val_loss = estimate_loss(
                    model=forward_model,
                    dataset=val_data,
                    batch_size=args.batch_size,
                    context_length=args.context_length,
                    device=device,
                    num_batches=args.eval_batches,
                )
                print(f"step {completed_step:6d} | val loss   {val_loss:.4f}")
                write_log_row(
                    log_writer,
                    {
                        "step": completed_step,
                        "split": "val",
                        "loss": val_loss,
                        "lr": lr,
                        "elapsed_seconds": elapsed,
                    },
                )

            if completed_step % args.checkpoint_interval == 0:
                checkpoint_path = args.checkpoint_dir / f"step_{completed_step}.pt"
                save_checkpoint(model, optimizer, completed_step, checkpoint_path)
                print(f"saved checkpoint to {checkpoint_path}")

        final_path = args.checkpoint_dir / "final.pt"
        save_checkpoint(model, optimizer, args.num_steps, final_path)
        print(f"saved final checkpoint to {final_path}")
    finally:
        if log_file is not None:
            log_file.close()


if __name__ == "__main__":
    main()
