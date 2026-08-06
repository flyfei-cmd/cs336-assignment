from __future__ import annotations

import torch

from cs336_basics.transformer import TransformerLM


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_p: float | None = None,
) -> int:
    if temperature <= 0:
        return int(torch.argmax(logits).item())

    logits = logits / temperature
    probs = torch.softmax(logits, dim=-1)

    if top_p is not None and top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, descending=True)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        sorted_mask = cumulative_probs > top_p
        sorted_mask[1:] = sorted_mask[:-1].clone()
        sorted_mask[0] = False
        sorted_probs = sorted_probs.masked_fill(sorted_mask, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum()

        sampled_sorted_index = torch.multinomial(sorted_probs, num_samples=1)
        return int(sorted_indices[sampled_sorted_index].item())

    return int(torch.multinomial(probs, num_samples=1).item())


@torch.no_grad()
def generate_tokens(
    model: TransformerLM,
    prompt_token_ids: list[int],
    max_new_tokens: int,
    eos_token_id: int | None = None,
    temperature: float = 1.0,
    top_p: float | None = None,
    device: torch.device | str | None = None,
) -> list[int]:
    model.eval()
    model_device = device if device is not None else next(model.parameters()).device
    token_ids = list(prompt_token_ids)

    for _ in range(max_new_tokens):
        context = token_ids[-model.context_length :]
        x = torch.tensor([context], dtype=torch.long, device=model_device)
        logits = model(x)[0, -1]
        next_token_id = sample_next_token(logits, temperature=temperature, top_p=top_p)
        token_ids.append(next_token_id)

        if eos_token_id is not None and next_token_id == eos_token_id:
            break

    return token_ids
