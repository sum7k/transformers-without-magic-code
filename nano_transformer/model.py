"""
Nano Transformer — Minimal GPT-style transformer for learning.

This is NOT production code. It's designed to be readable and traceable,
matching the explanations in "Transformers Without Magic."

Every operation prints its tensor shapes so you can follow the data flow.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class NanoConfig:
    """Configuration for a small GPT-2 style model."""
    
    def __init__(
        self,
        vocab_size: int = 50257,
        context_length: int = 1024,
        d_model: int = 768,
        n_heads: int = 12,
        n_layers: int = 12,
        d_ff: int = 3072,
        verbose: bool = True,
    ):
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.d_ff = d_ff
        self.d_head = d_model // n_heads
        self.verbose = verbose


class Attention(nn.Module):
    """
    Single-head attention (Chapter 5).
    
    Multi-head is running this in parallel (Chapter 6).
    """
    
    def __init__(self, config: NanoConfig):
        super().__init__()
        self.config = config
        self.d_head = config.d_head
        
        # Q, K, V projections (Chapter 5)
        self.W_q = nn.Linear(config.d_model, config.d_head, bias=False)
        self.W_k = nn.Linear(config.d_model, config.d_head, bias=False)
        self.W_v = nn.Linear(config.d_model, config.d_head, bias=False)
        
        # Causal mask (Chapter 5: "The Causal Mask")
        mask = torch.tril(torch.ones(config.context_length, config.context_length))
        self.register_buffer("mask", mask)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, seq_len, d_model)
        returns: (batch, seq_len, d_head)
        """
        B, T, C = x.shape
        
        # Step 1: Project to Q, K, V
        Q = self.W_q(x)  # (B, T, d_head)
        K = self.W_k(x)  # (B, T, d_head)
        V = self.W_v(x)  # (B, T, d_head)
        
        if self.config.verbose:
            print(f"  Q shape: {Q.shape}, K shape: {K.shape}, V shape: {V.shape}")
        
        # Step 2: Attention scores (dot product)
        scores = Q @ K.transpose(-2, -1)  # (B, T, T)
        
        # Step 3: Scale by sqrt(d_head) — Chapter 5
        scores = scores / math.sqrt(self.d_head)
        
        # Step 4: Apply causal mask
        scores = scores.masked_fill(self.mask[:T, :T] == 0, float('-inf'))
        
        # Step 5: Softmax to get attention weights
        weights = F.softmax(scores, dim=-1)  # (B, T, T)
        
        if self.config.verbose:
            print(f"  Attention weights shape: {weights.shape}")
        
        # Step 6: Weighted sum of values
        output = weights @ V  # (B, T, d_head)
        
        return output


class MultiHeadAttention(nn.Module):
    """
    Multi-head attention (Chapter 6).
    
    Run multiple attention heads in parallel, concatenate, project.
    """
    
    def __init__(self, config: NanoConfig):
        super().__init__()
        self.config = config
        self.heads = nn.ModuleList([Attention(config) for _ in range(config.n_heads)])
        self.W_o = nn.Linear(config.d_model, config.d_model, bias=False)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Run all heads in parallel
        head_outputs = [head(x) for head in self.heads]
        
        # Concatenate along the last dimension
        concatenated = torch.cat(head_outputs, dim=-1)  # (B, T, d_model)
        
        if self.config.verbose:
            print(f"  Concatenated heads shape: {concatenated.shape}")
        
        # Final projection
        output = self.W_o(concatenated)
        
        return output


class FeedForward(nn.Module):
    """
    Feed-forward network (Chapter 7).
    
    Two linear layers with GELU activation.
    """
    
    def __init__(self, config: NanoConfig):
        super().__init__()
        self.config = config
        self.fc1 = nn.Linear(config.d_model, config.d_ff)
        self.fc2 = nn.Linear(config.d_ff, config.d_model)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.fc2(x)
        
        if self.config.verbose:
            print(f"  FFN output shape: {x.shape}")
        
        return x


class TransformerBlock(nn.Module):
    """
    One transformer block (Chapter 10).
    
    Attention → Add & Norm → FFN → Add & Norm
    """
    
    def __init__(self, config: NanoConfig):
        super().__init__()
        self.attention = MultiHeadAttention(config)
        self.ffn = FeedForward(config)
        self.ln1 = nn.LayerNorm(config.d_model)
        self.ln2 = nn.LayerNorm(config.d_model)
        self.config = config
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Attention with residual (Chapters 8 and 9)
        x = x + self.attention(self.ln1(x))
        
        # FFN with residual
        x = x + self.ffn(self.ln2(x))
        
        if self.config.verbose:
            print(f"  Block output shape: {x.shape}")
        
        return x


class NanoTransformer(nn.Module):
    """
    Complete transformer (Chapter 14).
    
    Embedding → Positional Encoding → Blocks → Output Head
    """
    
    def __init__(self, config: NanoConfig):
        super().__init__()
        self.config = config
        
        # Token embeddings (Chapter 2)
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        
        # Positional encoding (Chapter 3)
        self.position_embedding = nn.Embedding(config.context_length, config.d_model)
        
        # Transformer blocks (Chapter 10)
        self.blocks = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.n_layers)
        ])
        
        # Final layer norm
        self.ln_f = nn.LayerNorm(config.d_model)
        
        # Output head (Chapter 12)
        self.output_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
    
    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        token_ids: (batch, seq_len) — integer token IDs
        returns: (batch, seq_len, vocab_size) — logits
        """
        B, T = token_ids.shape
        
        if self.config.verbose:
            print(f"\n=== Forward Pass ===")
            print(f"Input token_ids shape: {token_ids.shape}")
        
        # Step 1: Token embeddings
        tok_emb = self.token_embedding(token_ids)  # (B, T, d_model)
        
        if self.config.verbose:
            print(f"Token embeddings shape: {tok_emb.shape}")
        
        # Step 2: Position embeddings
        positions = torch.arange(T, device=token_ids.device)
        pos_emb = self.position_embedding(positions)  # (T, d_model)
        
        # Step 3: Add them
        x = tok_emb + pos_emb  # (B, T, d_model)
        
        if self.config.verbose:
            print(f"After position encoding: {x.shape}")
        
        # Step 4: Pass through transformer blocks
        for i, block in enumerate(self.blocks):
            if self.config.verbose:
                print(f"\n--- Block {i + 1} ---")
            x = block(x)
        
        # Step 5: Final layer norm
        x = self.ln_f(x)
        
        # Step 6: Output head — project to vocabulary
        logits = self.output_head(x)  # (B, T, vocab_size)
        
        if self.config.verbose:
            print(f"\nFinal logits shape: {logits.shape}")
        
        return logits
    
    @classmethod
    def from_pretrained(cls, model_name: str = "gpt2"):
        """
        Load weights from a pretrained Hugging Face model.
        
        This is a simplified loader — for learning, not production.
        """
        # This would load actual weights in a full implementation
        # For now, return a randomly initialized model
        print(f"Note: from_pretrained('{model_name}') returns random weights.")
        print("For real weights, see the Hugging Face transformers library.")
        
        config = NanoConfig(verbose=True)
        return cls(config)


# Quick test
if __name__ == "__main__":
    import tiktoken
    
    # Tokenize
    enc = tiktoken.get_encoding("gpt2")
    text = "The cat sat on the"
    token_ids = enc.encode(text)
    print(f"Text: '{text}'")
    print(f"Token IDs: {token_ids}")
    
    # Create model
    config = NanoConfig(
        n_layers=2,  # Small for demo
        n_heads=4,
        d_model=256,
        d_ff=512,
        verbose=True,
    )
    model = NanoTransformer(config)
    
    # Forward pass
    input_tensor = torch.tensor([token_ids])
    logits = model(input_tensor)
    
    # Get next token prediction
    next_token_logits = logits[0, -1, :]  # Last position
    next_token_id = torch.argmax(next_token_logits).item()
    next_token = enc.decode([next_token_id])
    
    print(f"\nPredicted next token: '{next_token}'")
