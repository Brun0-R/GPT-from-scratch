"""
Turns TinyDialogues into chat examples for SFT (supervised fine-tuning).

    mkdir -p data/sft
    curl -L -o data/sft/tinydialogue_train_ordered.txt https://huggingface.co/datasets/styfeng/TinyDialogues/resolve/main/tinydialogue_train_ordered.txt
    curl -L -o data/sft/tinydialogue_val_ordered.txt https://huggingface.co/datasets/styfeng/TinyDialogues/resolve/main/tinydialogue_val_ordered.txt

    python prepare_sft.py peek     # look at the data and some statistics FIRST
    python prepare_sft.py          # write data/sft/train_x.npy, train_y.npy, val_x.npy, val_y.npy

What it does with every conversation:
  1. Splits it into turns by the speaker labels (**Mom**: ...).
  2. The "Child" becomes `User`. Mom, Dad, Babysitter... become `Assistant`.
  3. Cleans the text (stage directions, emoji, quotes) and merges neighbouring turns of the same side.
  4. Turns it into tokens (X) and labels (Y). Y is -100 wherever the loss must be IGNORED.
  5. Cuts it at a turn boundary if it does not fit in the context window.
"""
import os
import random
import sys
from collections import Counter

import numpy as np
import regex as re

import config
from BPE_v3 import Tokenizer
from chat_format import user_tokens, assistant_header, assistant_body
from gpt_v3 import block_size

SFT_DIR = os.path.join("data", "sft")
RAW_TRAIN = [os.path.join(SFT_DIR, "tinydialogue_train_ordered.txt")]
RAW_VAL = [os.path.join(SFT_DIR, "tinydialogue_val_ordered.txt")]
USER_SPEAKERS = {"Child"}      # who plays the User. Everybody else is the Assistant.
N_VAL = 3000
SEED = 0
IGNORE = -100                  # PyTorch's cross_entropy skips targets with this value

SPEAKER = re.compile(r"\*\*([^*\n]{1,40})\*\*:\s*")


def clean(text):
    text = text.replace("**", "")                          # leftover bold marks
    text = re.sub(r"\*[^*]*\*", " ", text)                 # *stage directions*
    text = text.replace("*", "")
    text = re.sub(r"\([^)]{0,100}\)", " ", text)           # (stage directions)
    text = (text.replace("\u2019", "'").replace("\u2018", "'")
                .replace("\u201c", '"').replace("\u201d", '"'))
    text = text.encode("ascii", "ignore").decode("ascii")  # drops emoji and other symbols
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"' and text.count('"') == 2:
        text = text[1:-1].strip()                          # "Hello!" -> Hello!
    return text


def parse_conversation(line):
    """-> list of (role, text), alternating user / assistant, starting with the user."""
    line = line.replace("\\n", " ")                        # in the file the newlines may be the 2 characters \n
    parts = SPEAKER.split(line)                            # [before, name1, text1, name2, text2, ...]
    turns = []
    for name, text in zip(parts[1::2], parts[2::2]):
        text = clean(text)
        if not text:
            continue
        role = "user" if name.strip() in USER_SPEAKERS else "assistant"
        if turns and turns[-1][0] == role:
            turns[-1] = (role, turns[-1][1] + " " + text)  # merge neighbours of the same side
        else:
            turns.append((role, text))
    while turns and turns[0][0] != "user":                 # the chat starts with the user...
        turns.pop(0)
    if turns and turns[-1][0] != "assistant":              # ...and ends with the assistant
        turns.pop()
    return turns


def build_example(bpe, turns, max_len):
    """
    Returns (full_ids, learn_flags, used_pairs, total_pairs) or None.
    full_ids = [EOS] user assistant user assistant ... [EOS], at most max_len tokens.
    learn_flags[i] is True when token i must be learned (it is written by the assistant).
    """
    eos = bpe.special_caracters["<EOS>"]
    header = assistant_header(bpe)
    pairs = list(zip(turns[0::2], turns[1::2]))
    full, learn, used = [eos], [False], 0
    for (_, u), (_, a) in pairs:
        seg_u, seg_a = user_tokens(bpe, u), assistant_body(bpe, a)
        if len(full) + len(seg_u) + len(header) + len(seg_a) + 1 > max_len:   # +1: the final EOS
            break
        full += seg_u + header + seg_a
        learn += [False] * (len(seg_u) + len(header)) + [True] * len(seg_a)
        used += 1
    if used == 0:
        return None
    full.append(eos)
    learn.append(True)      # the final EOS is learned: this is how it learns to stop
    return full, learn, used, len(pairs)


def to_row(full, learn):
    """Next-token prediction: X is the text, Y is the same text shifted by one (-100 = ignore)."""
    x = full[:-1]
    y = [t if keep else IGNORE for t, keep in zip(full[1:], learn[1:])]
    return x, y


def read_lines(paths):
    lines = []
    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            lines += [ln for ln in (raw.strip() for raw in f) if ln]
    return lines


def build_arrays(bpe, lines, label):
    eos = bpe.special_caracters["<EOS>"]
    X = np.full((len(lines), block_size), eos, dtype=np.uint16)   # padding = EOS
    Y = np.full((len(lines), block_size), IGNORE, dtype=np.int16)
    n, skipped, truncated, counted, real = 0, 0, 0, 0, 0
    for i, line in enumerate(lines):
        turns = parse_conversation(line)
        ex = build_example(bpe, turns, max_len=block_size + 1) if len(turns) >= 2 else None
        if ex is None:
            skipped += 1
            continue
        full, learn, used, total = ex
        x, y = to_row(full, learn)
        X[n, :len(x)] = x
        Y[n, :len(y)] = y
        n += 1
        truncated += used < total
        counted += sum(learn)
        real += len(x)
        if (i + 1) % 10000 == 0:
            print(f"  {label}: {i + 1}/{len(lines)}")
    print(f"{label}: {n} examples kept, {skipped} skipped, {truncated} cut to fit {block_size} tokens "
          f"({100 * truncated / max(n, 1):.0f}%)")
    print(f"{label}: {real / max(n, 1):.0f} tokens per example on average, "
          f"{100 * counted / max(real, 1):.0f}% of them are learned (the rest are ignored)")
    return X[:n], Y[:n]


def peek(bpe):
    lines = read_lines(RAW_TRAIN)
    print(f"{len(lines)} lines (conversations). Average length: {sum(map(len, lines)) / len(lines):.0f} characters")
    sample = random.Random(SEED).sample(lines, min(2000, len(lines)))
    speakers = Counter(name.strip() for ln in sample for name in SPEAKER.findall(ln))
    print("Most common speakers:", speakers.most_common(10))
    kept = [parse_conversation(ln) for ln in sample]
    with_pair = sum(len(t) >= 2 for t in kept)
    print(f"{with_pair}/{len(sample)} conversations have at least one user->assistant exchange")
    print(f"Average turns after cleaning: {sum(map(len, kept)) / len(kept):.1f}")
    built = [build_example(bpe, t, block_size + 1) if len(t) >= 2 else None for t in kept]
    cut = sum(1 for ex in built if ex is not None and ex[2] < ex[3])
    print(f"Conversations that do not fit in {block_size} tokens (they get cut): {cut}/{len(sample)}")
    shown = 0
    for ln, turns, ex in zip(sample, kept, built):
        if ex is None or len(turns) < 4:
            continue
        print("\n--- RAW (first 300 characters) ---")
        print(repr(ln[:300]))
        full, learn, used, total = ex
        print("--- WHAT THE MODEL SEES (ignored part) ---")
        print(bpe.decode([t for t, k in zip(full, learn) if not k]))
        print("--- WHAT THE MODEL LEARNS TO WRITE ---")
        print(bpe.decode([t for t, k in zip(full, learn) if k]))
        shown += 1
        if shown == 2:
            break


if __name__ == "__main__":
    bpe = Tokenizer.load(config.ROUTE_MIX_BPE)
    if len(sys.argv) > 1 and sys.argv[1] == "peek":
        peek(bpe)
    else:
        rng = random.Random(SEED)
        train_lines = read_lines(RAW_TRAIN)
        rng.shuffle(train_lines)           # the file is ordered by age: mix it
        val_lines = read_lines(RAW_VAL)
        rng.shuffle(val_lines)
        val_lines = val_lines[:N_VAL]
        for name, lines in (("train", train_lines), ("val", val_lines)):
            X, Y = build_arrays(bpe, lines, name)
            assert (Y != IGNORE).any(axis=1).all(), "an example without any learned token"
            np.save(os.path.join(SFT_DIR, f"{name}_x.npy"), X)
            np.save(os.path.join(SFT_DIR, f"{name}_y.npy"), Y)
        print("Done.")
