import os

#Routes

## Blake
ROUTE_TINY_BLAKE = os.path.join("data", "tiny_blake.txt")    # not curated
ROUTE_BLAKE_TEXT = os.path.join("data", "blake_text.txt")    # curated
##Shakespeare
ROUTE_TINY_SHAKESPEARE_EOS = os.path.join("data", "tiny_shakespeare_EOS.txt")    # used when special_caracter=True
ROUTE_TINY_SHAKESPEARE = os.path.join("data", "tiny_shakespeare.txt")            # used when special_caracter=False
## Tiny stories
ROUTE_TINY_STORIES_100MB = os.path.join("data", "tiny_stories_100MB.txt")
ROUTE_TINY_STORIES_100MB_TOKENS = os.path.join("data", "tinystories_100mb_tokens.pt")
ROUTE_TINY_STORIES_100MB_BPE = os.path.join("data", "tinystories_100mb_bpe.pkl")


D_MODEL = 0
VOCAB_SIZE = 2000
BLOCK_SIZE = 8


# Embedding
EMBEDDIGN_DIM = 0

# Attention
N_HEADS = 2


# ---------------------------------------------------------------
# v3: mixed corpus (TinyStories + Cosmopedia)
# Everything above is untouched, so your old scripts keep working.
# ---------------------------------------------------------------
MIX_DIR = os.path.join("data", "mix")
MIX_SOURCES = ["tinystories", "cosmopedia"]     # one text file per source and split
MIX_VOCAB_SIZE = 8000
MIX_SPECIAL_TOKENS = ["<EOS>"]                  # they take the LAST ids of the vocab
ROUTE_MIX_BPE = os.path.join(MIX_DIR, "bpe_8000.pkl")
ROUTE_MIX_TRAIN_TOKENS = os.path.join(MIX_DIR, "train.bin")   # uint16, all sources joined


def mix_text_path(source, split):
    # e.g. data/mix/tinystories_train.txt
    return os.path.join(MIX_DIR, f"{source}_{split}.txt")


def mix_val_tokens_path(source):
    # e.g. data/mix/tinystories_val.bin
    return os.path.join(MIX_DIR, f"{source}_val.bin")
