from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch

from cs336_basics.data import get_batch
from cs336_basics.optimizer import AdamW, clip_gradients
from cs336_basics.transformer import TransformerLM, cross_entropy
from train_lm import get_device, load_tokens


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Overfit a TransformerLM to one fixed minibatch for debugging.")

    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--data-dtype", type=str, default="uint16")
    parser.add_argument("--device", type=str, default="auto")

    parser.add_argument("--vocab-size", type=int, required=True)
    parser.add_argument("--context-length", type=int, default=256)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--d-ff", type=int, default=1344)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=16)
    parser.add_argument("--rope-theta", type=float, default=10000.0)

    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--inspect-shapes", action="store_true")
    parser.add_argument("--seed", type=int, default=0)

    return parser.parse_args()


def tensor_from_output(output: object) -> torch.Tensor | None:
    if torch.is_tensor(output):
        return output
    if isinstance(output, (tuple, list)):
        for item in output:
            tensor = tensor_from_output(item)
            if tensor is not None:
                return tensor
    if isinstance(output, dict):
        for item in output.values():
            tensor = tensor_from_output(item)
            if tensor is not None:
                return tensor
    return None


def l2_norm(tensors: list[torch.Tensor]) -> float:
    if not tensors:
        return 0.0
    total = sum(torch.sum(t.detach().float() ** 2).item() for t in tensors)
    return math.sqrt(total)


def parameter_norm(model: torch.nn.Module) -> float:
    return l2_norm([p for p in model.parameters()])


def gradient_norm(model: torch.nn.Module) -> float:
    return l2_norm([p.grad for p in model.parameters() if p.grad is not None])


def register_activation_hooks(
    model: TransformerLM,
    activation_stats: dict[str, tuple[tuple[int, ...], float, float]],
) -> list[torch.utils.hooks.RemovableHandle]:
    handles = []
    module_names = ["token_embeddings", "ln_final", "lm_head"]
    module_names.extend(f"layers.{i}" for i in range(len(model.layers)))

    named_modules = dict(model.named_modules())
    for name in module_names:
        module = named_modules[name]

        def hook(_module, _inputs, output, *, module_name=name):
            tensor = tensor_from_output(output)
            if tensor is None:
                return
            tensor = tensor.detach().float()
            activation_stats[module_name] = (
                tuple(tensor.shape),
                tensor.norm().item(),
                tensor.abs().max().item(),
            )

        handles.append(module.register_forward_hook(hook))
    return handles


def print_activation_stats(activation_stats: dict[str, tuple[tuple[int, ...], float, float]]) -> None:
    print("activation stats:")
    for name, (shape, norm, max_abs) in activation_stats.items():
        print(f"  {name:20s} shape={shape} norm={norm:.4e} max_abs={max_abs:.4e}")


def main() -> None:
    args = parse_args()
    device = get_device(args.device)

    torch.manual_seed(args.seed)
    dataset = load_tokens(args.train_data, args.data_dtype)
    x, y = get_batch(dataset, args.batch_size, args.context_length, device)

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

    activation_stats: dict[str, tuple[tuple[int, ...], float, float]] = {}
    handles = register_activation_hooks(model, activation_stats)

    try:
        model.train()
        logits = model(x)
        initial_loss = cross_entropy(logits, y)
        print(f"fixed batch x={tuple(x.shape)} y={tuple(y.shape)} logits={tuple(logits.shape)}")
        print(f"initial loss {initial_loss.item():.6f}")
        if args.inspect_shapes:
            print_activation_stats(activation_stats)

        for step in range(1, args.num_steps + 1):
            optimizer.zero_grad()
            logits = model(x)
            loss = cross_entropy(logits, y)
            loss.backward()

            grad_norm_before_clip = gradient_norm(model)
            if args.max_grad_norm > 0:
                clip_gradients(model.parameters(), args.max_grad_norm)
            grad_norm_after_clip = gradient_norm(model)
            optimizer.step()

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at step {step}: {loss.item()}")

            if step == 1 or step % args.log_interval == 0 or step == args.num_steps:
                print(
                    f"step {step:5d} | loss {loss.item():.6f} "
                    f"| param_norm {parameter_norm(model):.4e} "
                    f"| grad_norm {grad_norm_before_clip:.4e}->{grad_norm_after_clip:.4e}"
                )
                if args.inspect_shapes:
                    print_activation_stats(activation_stats)
    finally:
        for handle in handles:
            handle.remove()


if __name__ == "__main__":
    main()
