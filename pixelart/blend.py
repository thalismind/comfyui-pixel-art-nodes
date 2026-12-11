"""Prompt blends: text conditions mixed by weight, and interpolated across a batch of frames.

Tokens and pooled vector are interpolated linearly; the attention mask is the union of the masks with weight, so the
zero padding of a shorter prompt fades into the longer one's tokens.
"""

import torch


def mix(conditions, weights):
    """Weighted mean of (tokens, mask, pool) conditions; the weights should sum to 1."""
    used = [(w, c) for w, c in zip(weights, conditions) if w]
    tokens = sum(w * c[0] for w, c in used)
    pool = sum(w * c[2] for w, c in used)
    mask = torch.stack([c[1] for _, c in used]).any(0)
    return tokens, mask, pool


def blend(start, end, frames, middle=None):
    """frames conditions from start to end (inclusive), through middle at the halfway frame if given."""
    if frames < 2:
        raise ValueError("a blend needs at least 2 frames")
    out = []
    for i in range(frames):
        w = i / (frames - 1)
        if middle is None:
            out.append(mix([start, end], [1 - w, w]))
        elif w <= 0.5:
            out.append(mix([start, middle], [1 - 2 * w, 2 * w]))
        else:
            out.append(mix([middle, end], [2 - 2 * w, 2 * w - 1]))
    return tuple(torch.cat([c[j] for c in out]) for j in range(3))
