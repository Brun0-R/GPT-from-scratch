import torch

import config
from BPE_v3 import Tokenizer
from chat_format import reply
from gpt_v3 import GPT, block_size, device

CHECKPOINT = "data/Test_1(15K)/final_model.pt"

bpe = Tokenizer.load(config.ROUTE_MIX_BPE)
model = GPT(vocab_size=bpe.vocab_size)
model.load_state_dict(torch.load(CHECKPOINT, map_location=device, weights_only=True))
m = model.to(device)
m.eval()

print("Write your message. '/reset' forgets the conversation, 'quit' exits.")
history = []       # earlier (user, assistant) pairs. The model only remembers what fits in its context window.
while True:
    text = input("You: ").strip()
    if text.lower() in ("quit", "exit"):
        break
    if text == "/reset":
        history = []
        continue
    if not text:
        continue
    answer = reply(m, bpe, history, text, device, block_size)
    print(f"Bot: {answer}")
    history.append((text, answer))
