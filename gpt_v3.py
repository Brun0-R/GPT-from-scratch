import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F

import config
from BPE_v3 import Tokenizer

# Hyperparameters
batch_size = 64
block_size = 256
max_iters = 15000
eval_interval = 500
log_interval = 100
save_interval = 1000
eval_iters = 50

learning_rate = 6e-4     # peak LR, reached after the warmup
min_lr = 6e-5            # LR at the end of the cosine decay
warmup_iters = 500
grad_clip = 1.0

n_embd = 384
n_head = 6
n_layer = 6
dropout = 0.1

USE_SDPA = True          # False = same maths written by hand (see CausalSelfAttention)

device = "mps" if torch.backends.mps.is_available() else "cpu"

datasets = {}            # filled in __main__: "train" and one "val_<source>" per source


# data loading
def load_data():
    datasets["train"] = np.memmap(config.ROUTE_MIX_TRAIN_TOKENS, dtype=np.uint16, mode="r")
    for s in config.MIX_SOURCES:
        datasets[f"val_{s}"] = np.memmap(config.mix_val_tokens_path(s), dtype=np.uint16, mode="r")


def get_batch(split):
    data = datasets[split]
    ix = torch.randint(len(data) - block_size - 1, (batch_size,)).tolist()
    x = torch.stack([torch.from_numpy(data[i:i+block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i+1:i+block_size+1].astype(np.int64)) for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y


@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in datasets:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def get_lr(step):
    # 1) linear warmup, 2) cosine decay from learning_rate down to min_lr
    if step < warmup_iters:
        return learning_rate * (step + 1) / warmup_iters
    if step >= max_iters:
        return min_lr
    ratio = (step - warmup_iters) / (max_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))   # goes from 1 to 0
    return min_lr + coeff * (learning_rate - min_lr)


class CausalSelfAttention(nn.Module):
    """
    ALL the heads at once. Same maths as Head + MultiHeadAttention of gpt_v2,
    but in a few big operations instead of 6 small groups of operations.

    Shapes (B = batch, T = tokens, C = n_embd = 384, n_head = 6, head_size = 64):
        x                      (B, T, 384)
        c_attn(x)              (B, T, 1152)    = Q, K and V of every head, stacked
        q, k, v                (B, T, 384)     each one
        q, k, v after view     (B, T, 6, 64)   split the 384 numbers into 6 heads
        after transpose(1, 2)  (B, 6, T, 64)   heads move next to the batch dimension
        attention              (B, 6, T, 64)   each (batch, head) pair is independent
        back to                (B, T, 384)
    """

    def __init__(self, use_sdpa=None):
        super().__init__()
        assert n_embd % n_head == 0
        self.head_size = n_embd // n_head
        self.use_sdpa = USE_SDPA if use_sdpa is None else use_sdpa

        self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=False)   # your key/query/value had bias=False too
        self.proj = nn.Linear(n_embd, n_embd)
        self.attn_dropout = nn.Dropout(dropout)    # only used by the by-hand path
        self.resid_dropout = nn.Dropout(dropout)
        if not self.use_sdpa:
            mask = torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size)
            self.register_buffer("tril", mask, persistent=False)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(n_embd, dim=2)
        q = q.view(B, T, n_head, self.head_size).transpose(1, 2)
        k = k.view(B, T, n_head, self.head_size).transpose(1, 2)
        v = v.view(B, T, n_head, self.head_size).transpose(1, 2)

        if self.use_sdpa:
            # One call: q @ k^T / sqrt(head_size), causal mask, softmax, dropout, @ v
            out = F.scaled_dot_product_attention(
                q, k, v, dropout_p=dropout if self.training else 0.0, is_causal=True
            )
        else:
            # The same steps by hand (this is what your Head did, for all heads together)
            att = (q @ k.transpose(-2, -1)) * self.head_size ** -0.5      # (B, 6, T, T)
            att = att.masked_fill(self.tril[:, :, :T, :T] == 0, float("-inf"))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            out = att @ v                                                 # (B, 6, T, 64)

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.proj(out))


class FeedFoward(nn.Module):
    """ A simple linear layer followed by a non-linearity"""

    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """ Transformer block"""
    def __init__(self, n_embd, n_head):
        super().__init__()
        self.sa = CausalSelfAttention()
        self.ffwd = FeedFoward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)

        # WEIGHT TYING: the output layer and the input embedding are the SAME matrix.
        self.lm_head.weight = self.token_embedding_table.weight

        # Small initial weights (std 0.02). Needed with tying: PyTorch's default for
        # nn.Embedding is std 1, which would make the first logits huge.
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        tok_emb = self.token_embedding_table(idx) # (B,T,C)
        pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, stop_id=None):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("Inf")
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
            if stop_id is not None and idx_next.item() == stop_id:   # only for batch size 1
                break
        return idx


if __name__ == "__main__":
    torch.manual_seed(1337)
    print(f"Usando dispositivo: {device}")
    print(f"Attention: {'scaled_dot_product_attention' if USE_SDPA else 'by hand (fused heads)'}")

    bpe = Tokenizer.load(config.ROUTE_MIX_BPE)
    vocab_size = bpe.vocab_size
    eos_id = bpe.special_caracters["<EOS>"]

    load_data()
    n_train = len(datasets["train"])
    assert int(datasets["train"].max()) < vocab_size, "Tokens file does not match the tokenizer"
    tokens_per_step = batch_size * block_size
    print(f"Train tokens: {n_train/1e6:.1f}M | tokens per step: {tokens_per_step} | "
          f"epochs in {max_iters} steps: {max_iters * tokens_per_step / n_train:.1f}")

    model = GPT(vocab_size=vocab_size)
    m = model.to(device)
    print(f"Parámetros del modelo: {sum(p.numel() for p in m.parameters())/1e6:.2f}M")

    optimizer = torch.optim.AdamW(m.parameters(), lr=learning_rate)

    name = input("Name of the training: ")
    ruta = Path(f"data/{name}")
    ruta.mkdir(parents=True, exist_ok=True)
    ckpt_path = ruta / "ckpt.pt"      # model + optimizer + step: lets you resume after a crash

    start_step = 0
    best_val = float("inf")
    if ckpt_path.exists() and input("Checkpoint found. Resume? (y/n): ").strip().lower() == "y":
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        m.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = ckpt["step"]
        best_val = ckpt["best_val"]
        print(f"Resuming from step {start_step}")

    t0, n_since = time.time(), 0
    for step in range(start_step, max_iters):
        lr = get_lr(step)
        for g in optimizer.param_groups:
            g["lr"] = lr

        if step % eval_interval == 0 or step == max_iters - 1:
            losses = estimate_loss()
            val = float(np.mean([v for k, v in losses.items() if k.startswith("val_")]))
            print(f"step {step}: " + " | ".join(f"{k} {v:.4f}" for k, v in losses.items()) + f" | val mean {val:.4f}")
            if val < best_val:
                best_val = val
                torch.save(m.state_dict(), ruta / "best_model.pt")
                print(f"New best model (val mean {best_val:.4f})")
            t0, n_since = time.time(), 0

        xb, yb = get_batch("train")

        logits, loss = m(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), grad_clip)
        optimizer.step()
        n_since += 1

        if (step + 1) % log_interval == 0:
            ms = (time.time() - t0) / n_since * 1000   # loss.item() below waits for the GPU
            print(f"step {step + 1}/{max_iters} | loss {loss.item():.4f} | lr {lr:.2e} | {ms:.0f} ms/step")
            t0, n_since = time.time(), 0

        if (step + 1) % save_interval == 0:
            torch.save(
                {"model": m.state_dict(), "optimizer": optimizer.state_dict(),
                 "step": step + 1, "best_val": best_val},
                ckpt_path,
            )

    torch.save(m.state_dict(), ruta / "final_model.pt")
    print(f"Modelo final guardado en: {ruta / 'final_model.pt'}")

    # Generate from the model. EOS = "a new document starts here".
    m.eval()
    context = torch.tensor([[eos_id]], dtype=torch.long, device=device)
    out = m.generate(context, max_new_tokens=400, temperature=0.8, top_k=40, stop_id=eos_id)
    print(bpe.decode(out[0].tolist()[1:]))
