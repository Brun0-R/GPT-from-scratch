import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

import config
import gpt_v3
from gpt_v3 import GPT, device
from BPE_v3 import Tokenizer
from chat_format import reply

# ---------------- Settings ----------------
BASE_CHECKPOINT = "data/Test_1(15K)/best_model.pt"   # <- the pretrained model (from gpt_v3.py)
OUT_DIR = f"data/{str(input("Pon el nombre del SFT: "))}"                          # where the SFT model is saved
SFT_DIR = os.path.join("data", "sft")              # where prepare_sft.py wrote its files

batch_size = 64
epochs = 2
learning_rate = 1e-4      # lower than the 6e-4 of the pretraining
min_lr = 1e-5
warmup_iters = 100
grad_clip = 1.0
eval_interval = 250
log_interval = 50
eval_iters = 20
replay_fraction = 0.1     # 10% of the steps use pretraining text, so it does not forget it. 0 = off.


def get_lr(step):
    if step < warmup_iters:
        return learning_rate * (step + 1) / warmup_iters
    ratio = (step - warmup_iters) / max(1, max_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
    return min_lr + coeff * (learning_rate - min_lr)


def batch_from(x, y, idx):
    xb = torch.from_numpy(x[idx].astype(np.int64)).to(device)
    yb = torch.from_numpy(y[idx].astype(np.int64)).to(device)    # -100 where the loss is ignored
    return xb, yb


@torch.no_grad()
def estimate_loss():
    model.eval()
    out = {}
    losses = []
    for _ in range(eval_iters):
        idx = np.random.randint(0, len(val_x), batch_size)
        _, loss = model(*batch_from(val_x, val_y, idx))
        losses.append(loss.item())
    out["sft_val"] = float(np.mean(losses))
    # The pretraining validation sets tell us how much it forgets the stories and wikihow text.
    for split in gpt_v3.datasets:
        if split.startswith("val_"):
            losses = []
            for _ in range(eval_iters):
                _, loss = model(*gpt_v3.get_batch(split))
                losses.append(loss.item())
            out[f"pre_{split}"] = float(np.mean(losses))
    model.train()
    return out


if __name__ == "__main__":
    torch.manual_seed(1337)
    np.random.seed(1337)
    random.seed(1337)
    print(f"Usando dispositivo: {device}")

    bpe = Tokenizer.load(config.ROUTE_MIX_BPE)
    train_x, train_y = np.load(os.path.join(SFT_DIR, "train_x.npy")), np.load(os.path.join(SFT_DIR, "train_y.npy"))
    val_x, val_y = np.load(os.path.join(SFT_DIR, "val_x.npy")), np.load(os.path.join(SFT_DIR, "val_y.npy"))
    gpt_v3.load_data()                                  # the pretraining text, for replay and for monitoring

    n_train = len(train_x)
    sft_steps = epochs * (n_train // batch_size)
    max_iters = int(sft_steps / (1 - replay_fraction))
    print(f"{n_train} training conversations, {len(val_x)} validation | {epochs} epochs = {sft_steps} SFT steps "
          f"(+ {max_iters - sft_steps} replay steps) = {max_iters} steps")

    model = GPT(vocab_size=bpe.vocab_size)
    model.load_state_dict(torch.load(BASE_CHECKPOINT, map_location=device, weights_only=True))
    m = model.to(device)
    optimizer = torch.optim.AdamW(m.parameters(), lr=learning_rate)   # new optimizer: it is a new training
    out_dir = Path(OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    def sft_batches():
        while True:
            perm = np.random.permutation(n_train)
            for i in range(0, n_train - batch_size + 1, batch_size):
                yield batch_from(train_x, train_y, perm[i:i + batch_size])

    sft_iter = sft_batches()
    best_val = float("inf")
    t0, n_since = time.time(), 0
    for step in range(max_iters):
        lr = get_lr(step)
        for g in optimizer.param_groups:
            g["lr"] = lr

        if step % eval_interval == 0 or step == max_iters - 1:
            losses = estimate_loss()
            print(f"step {step}: " + " | ".join(f"{k} {v:.4f}" for k, v in losses.items()))
            if losses["sft_val"] < best_val:
                best_val = losses["sft_val"]
                torch.save(m.state_dict(), out_dir / "sft_best.pt")
                print(f"New best model (sft_val {best_val:.4f})")
            t0, n_since = time.time(), 0

        if random.random() < replay_fraction:
            xb, yb = gpt_v3.get_batch("train")          # normal pretraining batch: every token counts
        else:
            xb, yb = next(sft_iter)                     # chat batch: only the assistant's tokens count

        logits, loss = m(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), grad_clip)
        optimizer.step()
        n_since += 1

        if (step + 1) % log_interval == 0:
            ms = (time.time() - t0) / n_since * 1000
            print(f"step {step + 1}/{max_iters} | loss {loss.item():.4f} | lr {lr:.2e} | {ms:.0f} ms/step")
            t0, n_since = time.time(), 0

    torch.save(m.state_dict(), out_dir / "sft_final.pt")
    print(f"Final model saved in {out_dir / 'sft_final.pt'}")

    # A few test chats with the best model
    m.load_state_dict(torch.load(out_dir / "sft_best.pt", map_location=device, weights_only=True))
    m.eval()
    for text in ["Hello!", "I like dogs.", "Can you tell me a story?"]:
        print(f"\nUser: {text}\nAssistant: {reply(m, bpe, [], text, device, gpt_v3.block_size)}")
