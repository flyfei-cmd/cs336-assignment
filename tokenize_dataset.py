from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from tqdm import tqdm

from cs336_basics.bpe import Tokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tokenize a text file into a uint16 token-id binary file.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, required=True)
    parser.add_argument("--merges", type=Path, required=True)
    parser.add_argument("--special-token", action="append", default=None)
    parser.add_argument("--dtype", type=str, default="uint16")
    parser.add_argument("--flush-tokens", type=int, default=1_000_000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dtype = np.dtype(args.dtype)
    tokenizer = Tokenizer.from_files(
        vocab_filepath=str(args.vocab),
        merges_filepath=str(args.merges),
        special_tokens=args.special_token or ["<|endoftext|>"],
    )

    if len(tokenizer.vocab) > np.iinfo(dtype).max + 1:
        raise ValueError(f"vocab size {len(tokenizer.vocab)} does not fit in {dtype}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp_output = args.output.with_name(args.output.name + ".tmp")
    token_buffer: list[int] = []
    total_tokens = 0

    with args.input.open("r", encoding="utf-8", errors="replace") as input_file:
        with tmp_output.open("wb") as output_file:
            for token_id in tqdm(tokenizer.encode_iterable(input_file), desc=f"tokenizing {args.input.name}"):
                token_buffer.append(token_id)
                if len(token_buffer) >= args.flush_tokens:
                    np.asarray(token_buffer, dtype=dtype).tofile(output_file)
                    total_tokens += len(token_buffer)
                    token_buffer.clear()

            if token_buffer:
                np.asarray(token_buffer, dtype=dtype).tofile(output_file)
                total_tokens += len(token_buffer)

    tmp_output.replace(args.output)
    print(f"Wrote {total_tokens:,} tokens to {args.output}")


if __name__ == "__main__":
    main()
