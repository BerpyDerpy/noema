"""Repeatable randomness.

Every draw is named: uniform(seed, "purpose", "thing id", ...). The same name always
gives the same number, and a draw never depends on which draws happened before it.
That is what lets two agents on one seed meet the same world and the same noise, and
lets a matched pair differ in one setting only.
"""

import hashlib
import math
from statistics import NormalDist

_STANDARD_NORMAL = NormalDist()


def uniform(seed: int, *key) -> float:
    """A number strictly between 0 and 1."""
    name = "|".join(str(part) for part in (seed, *key))
    top64 = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "big")
    return min((top64 + 0.5) / 2**64, 1 - 2**-53)


def normal(seed: int, *key) -> float:
    """A draw from the standard bell curve (mean 0, sd 1)."""
    u = min(max(uniform(seed, *key), 1e-12), 1 - 1e-12)
    return _STANDARD_NORMAL.inv_cdf(u)


def pick(u: float, chances: dict[str, float]) -> str:
    """The entry that u falls on when the chances are laid end to end."""
    total = 0.0
    last = None
    for name, chance in chances.items():
        if chance <= 0:
            continue
        total += chance
        last = name
        if u < total:
            return name
    return last


def integer(u: float, low: int, high: int) -> int:
    """A whole number from low to high, both included."""
    return min(low + int(u * (high - low + 1)), high)


def choose_weighted(seed: int, key: tuple, weights: dict[str, float], count: int) -> list[str]:
    """Pick `count` different names, likelier with more weight.

    Each name gets its own draw, so changing one weight disturbs the rest as little as possible.
    """
    scored = [
        (-math.log(uniform(seed, *key, name)) / weight, name)
        for name, weight in weights.items()
        if weight > 0
    ]
    return [name for _, name in sorted(scored)[:count]]
