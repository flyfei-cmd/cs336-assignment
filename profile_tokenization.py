from __future__ import annotations

import argparse
import cProfile
import pstats
from pathlib import Path

from cs336_basics.bpe import Tokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Profile BPE tokenization on a bounded text sample.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, required=True)
    parser.add_argument("--merges", type=Path, required=True)
    parser.add_argument("--special-token", action="append", default=None)
    parser.add_argument("--max-bytes", type=int, default=1_000_000)
    parser.add_argument("--mode", choices=["single-string", "iterable-lines"], default="single-string")
    parser.add_argument("--sort", type=str, default="cumtime")
    parser.add_argument("--limit", type=int, default=30)
    return parser.parse_args()


def load_sample(path: Path, max_bytes: int) -> str:
    with path.open("rb") as file:
        return file.read(max_bytes).decode("utf-8", errors="replace")


def run_tokenization(tokenizer: Tokenizer, sample: str, mode: str) -> int:
    if mode == "single-string":
        return len(tokenizer.encode(sample))

    return sum(1 for _ in tokenizer.encode_iterable(sample.splitlines(keepends=True)))


def main() -> None:
    args = parse_args()
    tokenizer = Tokenizer.from_files(
        vocab_filepath=str(args.vocab),
        merges_filepath=str(args.merges),
        special_tokens=args.special_token or ["<|endoftext|>"],
    )
    sample = load_sample(args.input, args.max_bytes)

    profiler = cProfile.Profile()
    profiler.enable()
    token_count = run_tokenization(tokenizer, sample, args.mode)
    profiler.disable()

    print(f"Profiled {len(sample):,} chars from {args.input}")
    print(f"Produced {token_count:,} tokens with mode={args.mode}")

    stats = pstats.Stats(profiler).strip_dirs().sort_stats(args.sort)
    stats.print_stats(args.limit)


if __name__ == "__main__":
    main()
