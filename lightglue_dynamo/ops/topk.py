import torch
import torch.nn.functional as F


def chunked_topk(
    scores: torch.Tensor, count: int, chunk_size: int | None, *, sort_chunks: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select global top-k scores and indices with two smaller TopK operations."""
    if chunk_size is None:
        top = scores.topk(count)
        return top.values, top.indices
    if chunk_size < count:
        raise ValueError(f"topk_chunk_size ({chunk_size}) must be at least the candidate count ({count})")

    # A value outside its own chunk's top-k cannot rank higher than the global cutoff.
    length = scores.shape[-1]
    padding = -length % chunk_size
    chunks = F.pad(scores, (0, padding), value=-torch.inf).reshape(scores.shape[0], -1, chunk_size)
    local_values, local_indices = chunks.topk(count, dim=-1, sorted=sort_chunks)
    offsets = torch.arange(chunks.shape[1], device=scores.device, dtype=local_indices.dtype).reshape(1, -1, 1)
    local_indices = (local_indices + offsets * chunk_size).flatten(1)
    values, order = local_values.flatten(1).topk(count, dim=-1)
    return values, local_indices.gather(1, order)
