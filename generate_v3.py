import torch

import config
from gpt_v3 import GPT, device
from BPE_v3 import Tokenizer

CHECKPOINT = "data/Test_1(15K)/best_model.pt"     # <- your training name here

bpe = Tokenizer.load(config.ROUTE_MIX_BPE)
eos_id = bpe.special_caracters["<EOS>"]
model = GPT(vocab_size=bpe.vocab_size)
model.load_state_dict(torch.load(CHECKPOINT, map_location=device, weights_only=True))
m = model.to(device)
m.eval()


def generar(prompt="", max_new_tokens=400, temperature=0.8, top_k=40):
    # EOS first = "a new document starts here". It stops by itself when it writes EOS.
    ids = [eos_id] + bpe.encode(prompt)
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = m.generate(idx, max_new_tokens, temperature=temperature, top_k=top_k, stop_id=eos_id)
    return bpe.decode(out[0].tolist()[1:])


# No fixed seed: every run gives a different text.
for prompt in ["Once upon a time", "How to", ""]:
    print(f"--- prompt: {prompt!r} ---")
    print(generar(prompt))
    print()
