"""The one-hidden-layer MLP of Chughtai et al. (2023) for group composition.

    logits(a, b) = ReLU( [W_x[a] ; W_y[b]] @ W ) @ W_U

    W_x, W_y : (n, 256)   separate left/right embeddings of the n group elements.
                          (Separate, because in D_n we need a*b != b*a.)
    W        : (512, 128) hidden layer, no bias, ReLU
    W_U      : (128, n)   unembedding -> one logit per group element, no bias
    init     : every matrix ~ randn / sqrt(fan_in), exactly as in their code (`OneLayerMLP`).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GroupMLP(nn.Module):
    def __init__(self, order: int, seed: int, embed_dim: int = 256, hidden_dim: int = 128):
        super().__init__()
        g = torch.Generator().manual_seed(seed)   # the init depends on the seed only
        self.W_x = nn.Parameter(torch.randn(order, embed_dim, generator=g) / embed_dim ** 0.5)
        self.W_y = nn.Parameter(torch.randn(order, embed_dim, generator=g) / embed_dim ** 0.5)
        self.W = nn.Parameter(torch.randn(2 * embed_dim, hidden_dim, generator=g) / (2 * embed_dim) ** 0.5)
        self.W_U = nn.Parameter(torch.randn(hidden_dim, order, generator=g) / hidden_dim ** 0.5)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """a, b: (B,) element indices. Returns (B, n) logits.

        This computes ReLU([W_x[a] ; W_y[b]] @ W) @ W_U, but in a cheaper order. If W_top and
        W_bot are the two halves of W, then [W_x[a] ; W_y[b]] @ W = W_x[a] @ W_top + W_y[b] @ W_bot
        (Chughtai et al., App. C), and W_x[a] @ W_top is just row a of W_x @ W_top. So I multiply
        the small (n x 256) tables first and look rows up afterwards, which was a lot faster on
        my CPU than multiplying the whole (B x 512) batch. tests/test_model.py checks that both
        ways give the same output.
        """
        d = self.W_x.shape[1]
        left = self.W_x @ self.W[:d]      # (n, h): row a is W_x[a] @ W_top
        right = self.W_y @ self.W[d:]     # (n, h): row b is W_y[b] @ W_bot
        # F.embedding(a, M) is the same as M[a], but its backward pass was faster on CPU.
        h = torch.relu(F.embedding(a, left) + F.embedding(b, right))   # (B, h)
        return h @ self.W_U                                             # (B, n)

    @torch.no_grad()
    def weight_norm(self) -> float:
        """L2 norm of all parameters together (the 'w' of Omnigrok)."""
        return float(sum(p.pow(2).sum() for p in self.parameters()).sqrt())
