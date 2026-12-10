"""Checks on the model and the training loop.

Run with `python -m pytest tests` or simply `python tests/test_model.py`.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.train import train_run  # imported first: it decides whether torch may see the GPU
import torch

from src.data import make_table, pairs_to_examples, train_test_split
from src.model import GroupMLP

CFG = dict(train_frac=0.3, lr=1e-3, betas=[0.9, 0.98], eps=1e-8, embed_dim=256, hidden_dim=128,
           max_steps=100, eval_every=10, stop_test_acc=0.99, stop_margin=1.25)


def test_fast_forward_equals_literal_formula():
    """model(a, b) must equal ReLU([W_x[a]; W_y[b]] @ W) @ W_U, the formula in Chughtai et al."""
    m = GroupMLP(98, seed=3)
    tr, _ = train_test_split(98, 0.3, seed=3)
    a, b, _ = pairs_to_examples(tr, make_table("D49"))
    literal = torch.relu(torch.cat([m.W_x[a], m.W_y[b]], dim=-1) @ m.W) @ m.W_U
    assert torch.allclose(m(a, b), literal, atol=1e-5)


def test_init_depends_only_on_seed():
    m1, m2, m3 = GroupMLP(97, seed=1), GroupMLP(97, seed=1), GroupMLP(97, seed=2)
    assert all(torch.equal(p, q) for p, q in zip(m1.parameters(), m2.parameters()))
    assert not torch.equal(m1.W, m3.W)
    # randn / sqrt(fan_in): each embedding row has norm ~ 1
    assert abs(m1.W_x.norm(dim=1).mean().item() - 1.0) < 0.1


def test_training_is_deterministic_and_learns():
    torch.set_num_threads(1)
    r1 = train_run("Z97", 1.0, 1, CFG)
    r2 = train_run("Z97", 1.0, 1, CFG)
    assert r1["logs"] == r2["logs"]                       # bit-identical logs
    assert r1["logs"]["train_loss"][-1] < r1["logs"]["train_loss"][0]
    assert r1["logs"]["step"] == list(range(0, 101, 10))  # step 0 = before any update


def test_weight_decay_shrinks_weights():
    """With no gradient signal (lr tiny vs decay), AdamW multiplies w by (1 - lr*gamma) per step."""
    torch.set_num_threads(1)
    cfg = dict(CFG, max_steps=50)
    small = train_run("Z97", 0.1, 1, cfg)["logs"]["weight_norm"][-1]
    large = train_run("Z97", 10.0, 1, cfg)["logs"]["weight_norm"][-1]
    assert large < small


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
