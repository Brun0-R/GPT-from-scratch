# GPT from scratch with a custom BPE tokenizer

A small GPT language model written from scratch in PyTorch, trained on
TinyStories + Cosmopedia with a BPE tokenizer I also built from scratch,
and then fine-tuned (SFT) to chat.

## What's inside

- **GPT model** (`gpt_v3.py`): decoder-only Transformer written from scratch in PyTorch.
- **BPE tokenizer** (`BPE_v3.py`): custom byte-pair encoding with one special token (`<EOS>`).
- **Generation** (`generate_v3.py`): sampling with temperature and top-k.
- **SFT** (`prepare_sft.py`, `sft.py`): fine-tuning on conversations so the model can chat.
- **Chat** (`chat.py`): talk to the fine-tuned model.

## Why I built it

I built this project to understand the GPT architecture and tokenization
in depth by implementing everything myself, and to have some fun doing it.

## Results

### Model

| Params | Layers | d_model | Heads | Context | Vocab |
|--------|--------|---------|-------|---------|-------|
| 13.81M | 6      | 384     | 6     | 256     | 8000  |

### Training

| Data | Steps | Tokens seen | Val loss | Hardware |
|------|-------|-------------|----------|----------|
| TinyStories + Cosmopedia | 15,000 | ~246M | ~2.30 | Mac mini M4 (MPS) |

### Before SFT

#### Story

> Once upon a time there was a little boy called Jack. He was three years old and loved to explore.
One day Jack went to the park. He saw a big box full of toys. He wanted to play with them, so he walked over to the box.
He opened the box and there were lots of old toys inside! He put them into a box and started looking for something to wear. Suddenly he found a box and thought it looked really fun.
Jack's mum said, "I think it's time to play with this toys, Jack. Let's make up some dolls!"
Jack was a little bit confused, but he agreed. He said, "OK, I'll make some dolls and make them look nice."
So Jack and his mum went to her room. Jack was so excited to play with them all. He said to his mum, "This is so cool! Let's make a lovely doll party!"
Jack was so excited. He grabbed the box and put all the dolls in the box. Everyone in the park smelled so yummy! Jack and his mum hugged and smiled. They had so much fun.<EOS>

#### Chat

> User: hello

> Bot: This tutorial will guide you through the process of sharing your name with your friend, providing in-depth explanations, key tips, and guidelines along the way. By following these steps, you can learn how to make an informed representation of your friend's name and ensure that all factors are legally identically and accurate.

### After SFT

After SFT the model answers in a conversational style, but it doesn't
really follow what the user says yet. At 13.8M parameters, that's expected.

#### Story

> Once upon a time, there was a big, shiny balloon that could fly very high and low until it touched the sky. It wanted to help the balloon fly very high in the sky. So, one day, a wise old owl came along. The owl told the balloon to the balloon, "If you help me, you can help me plant the balloon." The balloon was happy and said, "Thank you, tree!" The owl and the balloon flew to the balloon and landed down to drink water. They both drank the water and felt very full and happy. The end.<EOS>

#### Chat

> User: hello

> Bot: Yes, a nice lady. She lives on a big, red bus. We can buy ice cream and play together. Can you say 'orange'?

## How to run

```bash
pip install torch numpy
python prepare_data.py   # tokenize the dataset
python gpt_v3.py         # pretrain
python generate_v3.py    # generate a story
python prepare_sft.py    # prepare chat data
python sft.py            # fine-tune for chat
python chat.py           # chat with the model
```

## Limitations

This is a learning project. The architecture and the tokenizer are not
optimized for training large models on large datasets.