"""
Downloads the two sources and writes plain-text files:

    data/mix/tinystories_train.txt   data/mix/tinystories_val.txt
    data/mix/cosmopedia_train.txt    data/mix/cosmopedia_val.txt

Every document ends with <EOS>. The documents come shuffled, so the first MB of
each file is a fair sample of the whole file (BPE_v3.py learns its merges from it).

Run:
    pip install datasets
    python prepare_data.py peek     # optional: see the 'audience' values of Cosmopedia first
    python prepare_data.py          # download and write the files
"""
import os
import sys
from collections import Counter

import config

EOS = "<EOS>"
SEED = 42

# Sizes are MB of text. Change them to change the mix.
# audiences: None = use everything. Or a list like ["a", "b"] (see `peek` for the real values).
SOURCES = {
    "tinystories": dict(path="roneneldan/TinyStories", name=None, train_mb=150, val_mb=3, audiences=None),
    "cosmopedia": dict(path="HuggingFaceTB/cosmopedia", name="wikihow", train_mb=150, val_mb=3, audiences=None),
}


def open_stream(cfg):
    from datasets import load_dataset
    ds = load_dataset(cfg["path"], cfg["name"], split="train", streaming=True)
    return ds.shuffle(seed=SEED, buffer_size=10_000)


def documents(rows, audiences=None):
    """Yield clean document texts from an iterable of dataset rows."""
    for row in rows:
        if audiences is not None and row.get("audience") not in audiences:
            continue
        text = row["text"].replace(EOS, "").strip()
        if text:
            yield text


def write_docs(docs, path, target_bytes):
    """Write documents (each followed by <EOS>) until target_bytes is reached."""
    written, n = 0, 0
    with open(path, "w", encoding="utf-8") as f:
        for doc in docs:
            f.write(doc + EOS)
            written += len(doc.encode("utf-8")) + len(EOS)
            n += 1
            if n % 20_000 == 0:
                print(f"  {os.path.basename(path)}: {n} docs, {written / 1e6:.0f} MB")
            if written >= target_bytes:
                break
    return n, written


def build_source(name, cfg):
    print(f"\n== {name} ==")
    docs = documents(open_stream(cfg), cfg["audiences"])      # ONE iterator: val first, then train
    for split, mb in (("val", cfg["val_mb"]), ("train", cfg["train_mb"])):
        path = config.mix_text_path(name, split)
        n, written = write_docs(docs, path, mb * 1_000_000)
        print(f"{path}: {n} docs, {written / 1e6:.1f} MB")
        if written < mb * 1_000_000 * 0.99:
            print(f"  WARNING: the source ended before reaching {mb} MB")


def peek():
    for name, cfg in SOURCES.items():
        audience, fmt = Counter(), Counter()
        for i, row in enumerate(open_stream(cfg)):
            if i >= 3000:
                break
            audience[row.get("audience")] += 1
            fmt[row.get("format")] += 1
        print(f"\n== {name} (first 3000 rows) ==")
        print("audience:", dict(audience))
        print("format:  ", dict(fmt))


if __name__ == "__main__":
    os.makedirs(config.MIX_DIR, exist_ok=True)
    if len(sys.argv) > 1 and sys.argv[1] == "peek":
        peek()
    else:
        for source_name, source_cfg in SOURCES.items():
            build_source(source_name, source_cfg)
