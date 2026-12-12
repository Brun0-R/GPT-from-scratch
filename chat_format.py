"""
The chat format, in ONE place. prepare_sft.py, sft.py and chat.py all use it.
If training and chatting built the text in different ways, the model would get confused.

A conversation looks like this (<EOS> is the special token of your tokenizer):

    <EOS>User: Hi!\nAssistant: Hello, Ben!\nUser: ...\nAssistant: ...\n<EOS>

Every piece is tokenized separately, so we always know which tokens belong to whom.
"""
import torch
from torch.nn import functional as F

USER = "User:"
ASSISTANT = "Assistant:"


def user_tokens(bpe, text):
    return bpe.encode(f"{USER} {text}\n")      # masked in training (the user writes it)


def assistant_header(bpe):
    return bpe.encode(ASSISTANT)               # masked in training (the chat adds it for you)


def assistant_body(bpe, text):
    return bpe.encode(f" {text}\n")            # COUNTED in training (the model must write it)


def stop_ids(bpe):
    """Where an assistant turn ends: EOS, or any token that contains a newline."""
    eos = bpe.special_caracters["<EOS>"]
    return {eos} | {i for i, b in bpe.vocab.items() if b"\n" in b}


@torch.no_grad()
def reply(model, bpe, history, user_text, device, block_size,
          max_new_tokens=80, temperature=0.8, top_k=40):
    """
    history: list of (user_text, assistant_text) from earlier turns.
    The model only sees `block_size` tokens, so the oldest turns are forgotten when they do not fit.
    """
    eos = bpe.special_caracters["<EOS>"]
    max_new = min(max_new_tokens, block_size // 2)
    user_text = user_text.replace("<EOS>", "").replace("\n", " ").strip()
    header = assistant_header(bpe)

    turns = [user_tokens(bpe, u) + header + assistant_body(bpe, a) for u, a in history]
    current = user_tokens(bpe, user_text) + header
    room = block_size - max_new                      # tokens available for the prompt
    while turns and 1 + sum(len(t) for t in turns) + len(current) > room:
        turns.pop(0)                                 # forget the oldest turn
    ids = [eos] + [tok for turn in turns for tok in turn] + current
    ids = ids[-room:]                                # a single huge message: keep its end

    stops = stop_ids(bpe)
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    new = []
    for _ in range(max_new):
        logits, _ = model(idx[:, -block_size:])
        logits = logits[:, -1, :] / temperature
        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float("Inf")
        probs = F.softmax(logits, dim=-1)
        nxt = torch.multinomial(probs, num_samples=1)
        tok = nxt.item()
        new.append(tok)
        if tok in stops:
            break
        idx = torch.cat((idx, nxt), dim=1)
    text = bpe.decode(new)
    return text.split("\n")[0].replace("<EOS>", "").strip()
