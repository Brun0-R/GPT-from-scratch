import os
import pickle
from array import array

import regex as re

import config


class Tokenizer:
    """
    Byte-level BPE. Same algorithm as your BPE.py, with three changes:
      1. The merges are learned from a sample of SEVERAL files (one per source).
      2. Special tokens are a list (e.g. ["<EOS>"]); they take the LAST ids of the vocab.
      3. encode_file() writes the ids straight into a uint16 .bin file,
         so there is no giant Python list in memory.
    """

    PATTERN = "|".join(
        [
            r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
            r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
            r"""\p{N}{1,3}""",
            r""" ?[^\s\p{L}\p{N}]+[\r\n/]*""",
            r"""\s*[\r\n]+""",
            r"""\s+(?!\S)""",
            r"""\s+""",
        ]
    )

    def __init__(self, corpus_paths, vocab_size, special_tokens=(), sample_chars_per_file=3_000_000):
        self.vocab_size = vocab_size
        self.merges = {}
        self._cache = {}   # chunk (str) -> its token ids; filled by encode()
        self.vocab = {idx: bytes([idx]) for idx in range(256)}

        # Special tokens take the last ids of the vocabulary.
        first_special = vocab_size - len(special_tokens)
        self.special_caracters = {tok: first_special + i for i, tok in enumerate(special_tokens)}
        for tok, idx in self.special_caracters.items():
            self.vocab[idx] = tok.encode("utf-8")   # decode() looks ids up in self.vocab
        self._compile()

        # Count the regex chunks in a sample of every file.
        counts = {}
        for path in corpus_paths:
            if not os.path.exists(path):
                raise FileNotFoundError(f"Training file not found: {path}")
            with open(path, "r", encoding="utf-8") as f:
                sample = f.read(sample_chars_per_file)
            for part in self._split_special(sample):
                if part in self.special_caracters:
                    continue   # never learn merges from the bytes of "<EOS>"
                for c in self._pat.findall(part):
                    counts[c] = counts.get(c, 0) + 1
        self.words = [[list(c.encode("utf-8")), n] for c, n in counts.items()]
        print(f"Unique chunks in the sample: {len(self.words)}")

    def _compile(self):
        self._pat = re.compile(self.PATTERN)
        if self.special_caracters:
            # The capture group "( )" makes re.split KEEP the special tokens.
            self._special_pat = re.compile(
                "(" + "|".join(re.escape(s) for s in self.special_caracters) + ")"
            )
        else:
            self._special_pat = None

    def _split_special(self, text):
        # Returns normal parts and special tokens, in order.
        if self._special_pat is None:
            return [text]
        return self._special_pat.split(text)

    def get_stats(self, words):
        # Count pairs INSIDE each chunk (never across two chunks),
        # weighted by how many times that chunk appears.
        counts = {}
        for ids, n in words:
            for pair in zip(ids, ids[1:]):
                counts[pair] = counts.get(pair, 0) + n
        return counts

    def merge(self, ids, pair, idx):
        new_ids = []
        i = 0
        while i < len(ids):
            if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                new_ids.append(idx)
                i += 2
            else:
                new_ids.append(ids[i])
                i += 1
        return new_ids

    def train(self):
        num_merges = self.vocab_size - (256 + len(self.special_caracters))
        self.merges = {}
        self._cache = {}   # merges are about to change: forget old encodings
        words = [[list(ids), n] for ids, n in self.words]  # copy, keep the original
        total_before = sum(len(ids) * n for ids, n in words)

        for i in range(num_merges):
            stats = self.get_stats(words)
            if not stats:
                print("No more pairs to merge. Stopping early.")
                break
            top_pair = max(stats, key=stats.get)
            idx = 256 + i
            self.merges[top_pair] = idx
            for w in words:
                if len(w[0]) > 1:
                    w[0] = self.merge(w[0], top_pair, idx)

            # Update vocab with the new merged token
            p0, p1 = top_pair
            self.vocab[idx] = self.vocab[p0] + self.vocab[p1]
            if i % 250 == 0:
                print(f"Merge {i + 1}/{num_merges}: {top_pair} -> {idx}  {self.vocab[idx]!r}  (x{stats[top_pair]})")

        total_after = sum(len(ids) * n for ids, n in words)
        print("Training completed. Final length:", total_after)
        print(f"Compression ratio on the sample: {total_before / total_after:.2f}X")

    def save(self, path):
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        skip = ("words", "_pat", "_special_pat", "_cache")   # not needed to use the tokenizer
        state = {k: v for k, v in self.__dict__.items() if k not in skip}
        with open(path, "wb") as f:
            pickle.dump(state, f)
        print(f"Tokenizer saved in {path}")

    @classmethod
    def load(cls, path):
        tok = cls.__new__(cls)
        with open(path, "rb") as f:
            tok.__dict__.update(pickle.load(f))
        tok._cache = {}
        tok._compile()
        return tok

    def _encode_chunk(self, chunk):
        # 1) Cache: a chunk like " the" is encoded once, then reused.
        if chunk in self._cache:
            return self._cache[chunk]
        ids = list(chunk.encode("utf-8"))
        # 2) Look only at the pairs that are really in this chunk and apply
        #    the one learned FIRST (lowest merge id).
        while len(ids) >= 2:
            pair = min(zip(ids, ids[1:]), key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break   # none of the pairs present was ever learned
            ids = self.merge(ids, pair, self.merges[pair])
        self._cache[chunk] = ids
        return ids

    def _encode_ordinary(self, text):
        # Normal text: regex split -> bytes -> merges, chunk by chunk.
        ids = []
        for chunk in self._pat.findall(text):
            ids.extend(self._encode_chunk(chunk))
        return ids

    def encode(self, text):
        ids = []
        for part in self._split_special(text):
            if part in self.special_caracters:
                ids.append(self.special_caracters[part])   # "<EOS>" -> its id
            elif part:
                ids.extend(self._encode_ordinary(part))    # regex + merges
        return ids

    def decode(self, ids):
        # self.vocab[idx] (not .get) so a missing id fails loudly
        tokens = b''.join(self.vocab[idx] for idx in ids)
        return tokens.decode("utf-8", errors="replace")

    def encode_file(self, in_path, out_file):
        """
        Encode a whole text file and write the ids to out_file (a file opened with 'wb')
        as uint16. Returns (number of tokens, number of characters).
        """
        with open(in_path, "r", encoding="utf-8") as f:
            text = f.read()
        buf = array("H")   # unsigned 16 bit: 2 bytes per token (vocab must be < 65536)
        n_tokens, done, last_report = 0, 0, 0
        for part in self._split_special(text):
            if part in self.special_caracters:
                buf.append(self.special_caracters[part])
            elif part:
                buf.extend(self._encode_ordinary(part))
            done += len(part)
            if len(buf) >= 4_000_000:
                buf.tofile(out_file)
                n_tokens += len(buf)
                buf = array("H")
            if done - last_report >= 25_000_000:
                print(f"  {os.path.basename(in_path)}: {done / 1e6:.0f}M of {len(text) / 1e6:.0f}M characters")
                last_report = done
        buf.tofile(out_file)
        n_tokens += len(buf)
        return n_tokens, len(text)

    def test(self, valtext):
        valtext2 = self.decode(self.encode(valtext))
        print("Decoded text matches original:", valtext2 == valtext)


if __name__ == "__main__":
    os.makedirs(config.MIX_DIR, exist_ok=True)
    sources = config.MIX_SOURCES

    # 1) Learn the merges and save the tokenizer
    print("Training tokenizer...")
    tok = Tokenizer(
        [config.mix_text_path(s, "train") for s in sources],
        config.MIX_VOCAB_SIZE,
        config.MIX_SPECIAL_TOKENS,
    )
    tok.train()
    tok.save(config.ROUTE_MIX_BPE)

    # 2) Round-trip test on the start of each validation file
    print("\nTesting tokenizer...")
    for s in sources:
        with open(config.mix_text_path(s, "val"), "r", encoding="utf-8") as f:
            tok.test(f.read(300_000))

    # 3) Encode. Training tokens of all sources go into ONE file.
    print("\nEncoding...")
    with open(config.ROUTE_MIX_TRAIN_TOKENS, "wb") as out:
        for s in sources:
            n, chars = tok.encode_file(config.mix_text_path(s, "train"), out)
            print(f"{s} train: {n:,} tokens ({chars / n:.2f} characters per token)")
    for s in sources:
        with open(config.mix_val_tokens_path(s), "wb") as out:
            n, chars = tok.encode_file(config.mix_text_path(s, "val"), out)
            print(f"{s} val:   {n:,} tokens")
