"""Prompt weights for Solstice, with ComfyUI's own parser.

Syntax is ComfyUI's (comfy/sd1_clip.py token_weights): ``(word)`` x1.1, ``((word))`` x1.21, ``(word:1.3)`` sets
1.3, ``\\(`` and ``\\)`` are literal brackets, ``[word]`` is plain text.

Weighting differs from ComfyUI's ``(z - z_empty) * w + z_empty``: Solstice's empty prompt is all zeros and the model
RMS-normalises every text token, so ComfyUI's rule is a pure rescale the model never sees. Here the reference is the
prompt's own mean token (its pool), ``z = (z - pool) * w + pool``, and the pool becomes the weight-averaged mean of
the weighted tokens. Same as generate.py in the Solstice 62M repo.

The whole templated prompt is tokenized once with the syntax removed (ComfyUI tokenizes each weighted piece
separately), so unweighted prompts stay bit-identical; a token takes the weight of its first non-space character.
The template and padding weigh 1.0.
"""

import torch
from comfy.sd1_clip import escape_important, token_weights, unescape_important

TEMPLATE = "pixel art, 32px, <caption>"


def parse(prompt):
    """[(text, weight)] in order; joining the texts gives the prompt without the weight syntax."""
    return [(unescape_important(t), w) for t, w in token_weights(escape_important(prompt), 1.0)]


def prompt_token_weights(tokenizer, prompts, template=TEMPLATE, length=64):
    """(plain prompts, weights [N, length] or None): the prompts without the syntax, and one weight per token of
    template.replace("<caption>", plain), padded and truncated to `length`. None when every weight is 1.0."""
    parsed = [parse(p) for p in prompts]
    plain = ["".join(t for t, _ in pieces) for pieces in parsed]
    if all(w == 1.0 for pieces in parsed for _, w in pieces):
        return plain, None
    head = template.index("<caption>")
    weights = torch.ones(len(prompts), length)
    batch = tokenizer([template.replace("<caption>", p) for p in plain], padding="max_length", max_length=length,
                      truncation=True, return_offsets_mapping=True)
    for row, (pieces, offsets, mask) in enumerate(zip(parsed, batch["offset_mapping"], batch["attention_mask"])):
        text = template.replace("<caption>", plain[row])
        chars = [1.0] * head
        for piece, w in pieces:
            chars += [w] * len(piece)
        chars += [1.0] * (len(text) - len(chars))
        for col, ((start, end), keep) in enumerate(zip(offsets, mask)):
            first = next((i for i in range(start, end) if not text[i].isspace()), None) if keep else None
            if first is not None:
                weights[row, col] = chars[first]
    return plain, weights


def apply(condition, weights):
    """Weighted (tokens, mask, pool): z = (z - pool) * w + pool per weighted token, pool = weight-averaged mean."""
    if weights is None:
        return condition
    tokens, mask, pool = condition
    w = weights.to(tokens.device, tokens.dtype)[..., None]
    m = mask[..., None].to(tokens.dtype)
    ref = pool[:, None]
    tokens = torch.where(w != 1.0, (tokens - ref) * w + ref, tokens) * m
    pool = (tokens * w * m).sum(1) / (w * m).sum(1).clamp(min=1e-6)
    return tokens, mask, pool
