from __future__ import annotations

import numpy as np
import torch


def get_batch(
    dataset: np.ndarray,
    batch_size: int,
    context_length: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_start = len(dataset) - context_length
    if max_start <= 0:
        raise ValueError("dataset must be longer than context_length")

    starts = np.random.randint(0, max_start, size=batch_size)
    offsets = np.arange(context_length)
    indices = starts[:, None] + offsets[None, :]

    x_np = np.asarray(dataset[indices], dtype=np.int64)
    y_np = np.asarray(dataset[indices + 1], dtype=np.int64)

    x = torch.as_tensor(x_np, dtype=torch.long, device=device)
    y = torch.as_tensor(y_np, dtype=torch.long, device=device)
    return x, y
