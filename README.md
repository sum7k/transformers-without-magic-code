# Transformers Without Magic — Companion Code

This repository contains minimal, runnable code examples that accompany the book *Transformers Without Magic*.

**This is not a framework.** It's a learning tool.

The goal is to let you *trace* the same arithmetic you learned in the book — not to build production systems.

## What's Here

```
companion-code/
├── notebooks/
│   ├── 01-tokenization.ipynb      # Chapter 2: From Text to Vectors (tokenization)
│   ├── 02-embeddings.ipynb        # Chapter 2: From Text to Vectors (embeddings)
│   ├── 03-attention.ipynb         # Chapter 5: Attention Mechanics
│   ├── 04-kv-cache.ipynb          # Chapter 15: The KV Cache
│   └── 05-forward-pass.ipynb      # Chapter 14: The Forward Pass
├── nano_transformer/
│   └── model.py                   # ~300 lines: minimal transformer (inference only)
└── requirements.txt
```

## Philosophy

1. **Inference only** — No training code. This mirrors the book's focus.
2. **Minimal dependencies** — PyTorch, tokenizers, and nothing else.
3. **Traceable** — Every tensor shape is printed. Every step matches a book chapter.
4. **Not production code** — No optimizations that obscure understanding.

## Getting Started

```bash
# Clone the repo
git clone https://github.com/sum7k/transformers-without-magic-code.git
cd transformers-without-magic-code/companion-code

# Create environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Launch Jupyter
jupyter notebook notebooks/
```

## Recommended Order

| Order | Notebook | Book Chapter | What You'll Trace |
|-------|----------|--------------|-------------------|
| 1 | `01-tokenization.ipynb` | Chapter 2 | "The cat sat" → token IDs |
| 2 | `02-embeddings.ipynb` | Chapter 2 | Token IDs → vectors |
| 3 | `03-attention.ipynb` | Chapter 5 | Q, K, V → attention weights → output |
| 4 | `04-kv-cache.ipynb` | Chapter 15 | Why we cache, what we cache |
| 5 | `05-forward-pass.ipynb` | Chapter 14 | Full pipeline: text in → logits out |

## The Nano Transformer

The `nano_transformer/model.py` file is a ~300 line implementation of a GPT-style transformer. It implements everything from Chapter 14 (The Forward Pass) in readable Python.

```python
from nano_transformer.model import NanoTransformer

model = NanoTransformer.from_pretrained("gpt2")
logits = model.forward("The cat sat on the")
```

This is intentionally *not* optimized. Every operation is explicit so you can step through it.

## What This Is NOT

- ❌ A production inference engine (use vLLM, llama.cpp)
- ❌ A training framework (use nanoGPT, Hugging Face)
- ❌ Comprehensive (use transformers library)

## What This IS

- ✅ A **learning tool** to make the book's concepts concrete
- ✅ Code you can **step through with a debugger**
- ✅ A **bridge** to deeper resources (nanoGPT, transformers, llama.cpp)

## Next Steps After This Repo

Once you've traced through these notebooks, you're ready for:

### nanoGPT
**[github.com/karpathy/nanoGPT](https://github.com/karpathy/nanoGPT)**

Andrej Karpathy's ~600-line GPT implementation. This is the natural next step: it shows *training* with the same clarity we aimed for with inference. The code is remarkably readable—Karpathy has a gift for stripping away accidental complexity until only the essential algorithm remains. If you can trace our forward pass, you can trace his training loop.

### llama.cpp
**[github.com/ggerganov/llama.cpp](https://github.com/ggerganov/llama.cpp)**

Production C++ inference. This is where you see the optimizations we deliberately avoided: quantization, memory mapping, SIMD intrinsics, and KV cache management at the metal. Good for understanding what inference engines actually do under the hood.

### Hugging Face transformers
**[github.com/huggingface/transformers](https://github.com/huggingface/transformers)**

The kitchen sink. Production Python with every model variant, every optimization, every edge case. Not where you learn—where you deploy. Once you've traced the fundamentals here, their code will make sense instead of feeling like magic.

## License

MIT — Use freely for learning.
