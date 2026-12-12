"""
Compares the OLD attention (one Head object per head, as in gpt_v2) with the NEW one
(all heads at once, gpt_v3). It does two things:

  1) CHECK: with the same weights, both give the same numbers.
  2) TIME:  forward + backward of n_layer attention layers on YOUR device.

Run it before the long training:   python bench_attention.py
If the scaled_dot_product_attention line says it failed, set USE_SDPA = False in gpt_v3.py.
"""
import time

import torch
import torch.nn as nn
from torch.nn import functional as F

import gpt_v3
from gpt_v3 import n_embd, n_head, n_layer, block_size, batch_size, dropout, device


# ---- OLD attention: copied from gpt_v2 -------------------------------------------
class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        v = self.value(x)
        return wei @ v


class OldMultiHeadAttention(nn.Module):
    def __init__(self):
        super().__init__()
        head_size = n_embd // n_head
        self.heads = nn.ModuleList([Head(head_size) for _ in range(n_head)])
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))
# -----------------------------------------------------------------------------------


def copy_weights(old, new):
    """Put the weights of the 6 Heads into the single big c_attn matrix."""
    hs = n_embd // n_head
    with torch.no_grad():
        for h, head in enumerate(old.heads):
            rows = slice(h * hs, (h + 1) * hs)
            new.c_attn.weight[0 * n_embd:1 * n_embd][rows] = head.query.weight   # Q block
            new.c_attn.weight[1 * n_embd:2 * n_embd][rows] = head.key.weight     # K block
            new.c_attn.weight[2 * n_embd:3 * n_embd][rows] = head.value.weight   # V block
        new.proj.load_state_dict(old.proj.state_dict())


def sync():
    if device == "mps":
        torch.mps.synchronize()


def time_stack(make_layer, label, steps=10):
    layers = nn.ModuleList([make_layer() for _ in range(n_layer)]).to(device).train()
    x = torch.randn(batch_size, block_size, n_embd, device=device, requires_grad=True)
    try:
        for i in range(3 + steps):          # the first 3 are warm-up
            if i == 3:
                sync()
                t0 = time.time()
            h = x
            for layer in layers:
                h = h + layer(h)
            h.sum().backward()
        sync()
    except Exception as e:                  # e.g. an operation not supported on this device
        print(f"{label:<38} FAILED: {type(e).__name__}: {str(e)[:120]}")
        return None
    ms = (time.time() - t0) / steps * 1000
    print(f"{label:<38} {ms:8.1f} ms per forward+backward")
    return ms


if __name__ == "__main__":
    torch.manual_seed(0)
    print(f"device: {device} | batch {batch_size} x {block_size} tokens | {n_layer} layers, {n_head} heads\n")

    # 1) CHECK: same weights -> same numbers (eval mode = no dropout)
    old = OldMultiHeadAttention().eval()
    x = torch.randn(4, block_size, n_embd)
    with torch.no_grad():
        y_old = old(x)
        for use_sdpa in (False, True):
            new = gpt_v3.CausalSelfAttention(use_sdpa=use_sdpa).eval()
            copy_weights(old, new)
            diff = (y_old - new(x)).abs().max().item()
            name = "scaled_dot_product_attention" if use_sdpa else "by hand (fused heads)"
            print(f"max difference old vs {name:<30} {diff:.2e}   {'OK' if diff < 1e-4 else 'DIFFERENT!'}")
    print()

    # 2) TIME
    t_old = time_stack(lambda: OldMultiHeadAttention(), "old: one Head per head")
    t_hand = time_stack(lambda: gpt_v3.CausalSelfAttention(use_sdpa=False), "new: fused heads, by hand")
    t_sdpa = time_stack(lambda: gpt_v3.CausalSelfAttention(use_sdpa=True), "new: fused heads + SDPA")
    if t_old:
        for label, t in (("fused by hand", t_hand), ("fused + SDPA", t_sdpa)):
            if t:
                print(f"speed-up {label}: {t_old / t:.2f}x (attention only; the whole step gains less)")
