from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from cs336_basics.bpe import Tokenizer
from cs336_basics.generation import generate_tokens
from cs336_basics.transformer import TransformerLM


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate text from a trained CS336 Transformer LM checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, required=True)
    parser.add_argument("--merges", type=Path, required=True)
    parser.add_argument("--prompt", type=str, default="Once upon a time")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--special-token", action="append", default=None)
    return parser.parse_args()


def get_device(device: str) -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def main() -> None:
    args = parse_args()
    device = get_device(args.device)

    config = json.loads(args.config.read_text())
    special_tokens = args.special_token or ["<|endoftext|>"]
    tokenizer = Tokenizer.from_files(
        vocab_filepath=str(args.vocab),
        merges_filepath=str(args.merges),
        special_tokens=special_tokens,
    )

    model = TransformerLM(
        vocab_size=int(config["vocab_size"]),
        context_length=int(config["context_length"]),
        d_model=int(config["d_model"]),
        num_layers=int(config["num_layers"]),
        num_heads=int(config["num_heads"]),
        d_ff=int(config["d_ff"]),
        rope_theta=float(config["rope_theta"]),
        device=device,
    )

    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model"])

    prompt_token_ids = tokenizer.encode(args.prompt)
    eos_token_id = tokenizer.reverse_vocab.get(special_tokens[0].encode("utf-8"))
    output_token_ids = generate_tokens(
        model=model,
        prompt_token_ids=prompt_token_ids,
        max_new_tokens=args.max_new_tokens,
        eos_token_id=eos_token_id,
        temperature=args.temperature,
        top_p=args.top_p,
        device=device,
    )

    print(tokenizer.decode(output_token_ids))


if __name__ == "__main__":
    main()
