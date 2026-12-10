"""Group multiplication tables (Cayley tables) and train/test splits.

A dataset for "group composition" is the full multiplication table of a finite
group G: every ordered pair (a, b) in G x G is one example, its label is a*b.
So |G|^2 examples in total, of which a fraction `train_frac` is used for training.

Group names used in configs:
    "Z97"  -> cyclic group Z_97 (addition mod 97), order 97
    "D49"  -> dihedral group D_49 (symmetries of a 49-gon), order 2*49 = 98
    "Z98"  -> cyclic group Z_98, order 98 (size-matched abelian control)
    "Z7xZ14" -> Z_7 x Z_14, order 98, abelian but not cyclic (second control)
(We follow Chughtai et al. 2023: D_n has order 2n.)
"""
import torch


def cyclic_table(m: int) -> torch.Tensor:
    """Cayley table of Z_m: table[a, b] = (a + b) mod m."""
    a = torch.arange(m)
    return (a[:, None] + a[None, :]) % m


def dihedral_table(n: int) -> torch.Tensor:
    """Cayley table of D_n = <r, s | r^n = s^2 = e, s r s = r^-1>, order 2n.

    Encoding (same as Chughtai et al.'s code): index k in [0, 2n) stands for
    r^(k mod n) s^(k // n), i.e. 0..n-1 are rotations, n..2n-1 are reflections,
    and 0 is the identity.

    Product rule, from s r^k = r^-k s:
        (r^i s^j)(r^k s^l) = r^(i + (-1)^j k) s^(j + l)
    """
    k = torch.arange(2 * n)
    i, j = k % n, k // n                      # rotation part, reflection bit
    sign = 1 - 2 * j                          # +1 if left factor is a rotation, -1 if reflection
    rot = (i[:, None] + sign[:, None] * i[None, :]) % n   # torch % is always >= 0 here
    ref = (j[:, None] + j[None, :]) % 2
    return rot + n * ref


def product_table(m1: int, m2: int) -> torch.Tensor:
    """Cayley table of Z_m1 x Z_m2 (componentwise addition), order m1*m2.

    Encoding: index k stands for the pair (k // m2, k % m2); 0 is the identity.
    Abelian; cyclic iff gcd(m1, m2) = 1. Z_7 x Z_14 has order 98 like D_49 but is not
    cyclic (largest element order lcm(7, 14) = 14), so it separates "abelian" from "cyclic".
    """
    k = torch.arange(m1 * m2)
    i, j = k // m2, k % m2
    return ((i[:, None] + i[None, :]) % m1) * m2 + (j[:, None] + j[None, :]) % m2


def make_table(name: str) -> torch.Tensor:
    """'Z97' -> cyclic_table(97); 'D49' -> dihedral_table(49); 'Z7xZ14' -> product_table(7, 14)."""
    if "x" in name.lower():
        m1, m2 = (int(part[1:]) for part in name.lower().split("x"))
        return product_table(m1, m2)
    kind, size = name[0].upper(), int(name[1:])
    if kind == "Z":
        return cyclic_table(size)
    if kind == "D":
        return dihedral_table(size)
    raise ValueError(f"unknown group {name!r} (use e.g. 'Z97' or 'D49')")


def train_test_split(order: int, train_frac: float, seed: int):
    """Random split of the order^2 pairs, reproducible from `seed`.

    Returns two LongTensors of pair indices q = a * order + b.
    """
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(order * order, generator=g)
    n_train = int(train_frac * order * order)
    return perm[:n_train], perm[n_train:]


def pairs_to_examples(q: torch.Tensor, table: torch.Tensor):
    """Pair indices -> (a, b, label) tensors of the same shape as q."""
    order = table.shape[0]
    a, b = q // order, q % order
    return a, b, table[a, b]
