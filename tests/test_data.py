"""Checks that the Cayley tables really are the groups we claim, and that splits are sane.

Run with `python -m pytest tests` or simply `python tests/test_data.py`.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.data import cyclic_table, dihedral_table, make_table, train_test_split

GROUPS = ["Z97", "Z98", "Z7xZ14", "Z2xZ6", "Z12", "D49", "D6", "D3"]


def check_group_axioms(T: torch.Tensor):
    n = T.shape[0]
    e = torch.arange(n)
    assert T.min() >= 0 and T.max() < n                      # closure
    assert torch.equal(T[0], e) and torch.equal(T[:, 0], e)  # index 0 is the identity
    # Every row and column is a permutation (Latin square) => inverses exist, cancellation holds.
    assert all(torch.equal(T[i].sort().values, e) for i in range(n))
    assert all(torch.equal(T[:, j].sort().values, e) for j in range(n))
    # Associativity (a*b)*c == a*(b*c) for all n^3 triples.
    ab_c = T[T[:, :, None], torch.arange(n)[None, None, :]]   # T[T[a,b], c]
    a_bc = T[torch.arange(n)[:, None, None], T[None, :, :]]   # T[a, T[b,c]]
    assert torch.equal(ab_c, a_bc)


def test_axioms():
    for name in GROUPS:
        check_group_axioms(make_table(name))


def test_cyclic_is_addition_mod_m():
    T = cyclic_table(97)
    assert T[50, 60] == (50 + 60) % 97
    assert torch.equal(T, T.T)  # abelian


def element_order(T: torch.Tensor, g: int) -> int:
    x, k = g, 1
    while x != 0:
        x, k = T[x, g].item(), k + 1
    return k


def test_product_group_is_abelian_not_cyclic():
    T = make_table("Z7xZ14")
    assert T.shape == (98, 98)
    assert torch.equal(T, T.T)                                     # abelian
    assert max(element_order(T, g) for g in range(98)) == 14       # no element of order 98
    assert max(element_order(cyclic_table(98), g) for g in range(98)) == 98   # Z_98 is cyclic
    D = dihedral_table(49)
    assert max(element_order(D, g) for g in range(98)) == 49       # D_49 is not cyclic either


def test_dihedral_relations():
    for n in [3, 6, 49]:
        T = dihedral_table(n)
        assert T.shape == (2 * n, 2 * n)
        r, s, e = 1, n, 0
        rk = e
        for _ in range(n):            # r^n = e, and r^k != e for 0 < k < n
            rk = T[rk, r].item()
        assert rk == e
        assert T[s, s] == e           # s^2 = e
        r_inv = n - 1
        assert T[T[s, r], s] == r_inv  # s r s = r^-1
        assert not torch.equal(T, T.T)  # non-abelian for n >= 3


def test_dihedral_matches_symmetries_of_polygon():
    """Independent check: r^i s^j acts on the vertices v in Z_n by v -> i + (-1)^j v.
    The table must agree with composition of these permutations: (g*h)(v) = g(h(v))."""
    for n in [5, 8, 49]:
        T = dihedral_table(n)
        v = torch.arange(n)
        perms = torch.stack([(k % n + (1 - 2 * (k // n)) * v) % n for k in range(2 * n)])
        for g in range(2 * n):
            for h in range(2 * n):
                assert torch.equal(perms[T[g, h]], perms[g][perms[h]])
        assert len({tuple(p.tolist()) for p in perms}) == 2 * n  # faithful: 2n distinct symmetries


def test_split():
    order, frac = 98, 0.3
    tr, te = train_test_split(order, frac, seed=1)
    assert len(tr) == int(frac * order ** 2) and len(tr) + len(te) == order ** 2
    assert len(set(tr.tolist()) & set(te.tolist())) == 0
    tr2, _ = train_test_split(order, frac, seed=1)
    tr3, _ = train_test_split(order, frac, seed=2)
    assert torch.equal(tr, tr2) and not torch.equal(tr, tr3)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
