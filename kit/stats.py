"""Small-sample statistics used in every results file. No dependencies."""
from __future__ import annotations

from math import sqrt

Z95 = 1.959964


def wilson_raw(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """95% Wilson score interval for k successes out of n, not rounded (stays sensible at 0/n and n/n)."""
    if n == 0:
        return 0.0, 1.0
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def wilson(k: int, n: int, z: float = Z95) -> list[float]:
    """The Wilson interval to three decimals, as stored in the results files. Anything shown with fewer digits
    is rounded from wilson_raw, not from this: rounding twice can move a displayed bound by a point."""
    lo, hi = wilson_raw(k, n, z)
    return [round(lo, 3), round(hi, 3)]


def rate(k: int, n: int) -> dict:
    return {"k": k, "n": n, "rate": round(k / n, 3) if n else None, "ci95_wilson": wilson(k, n)}


def diff_raw(k1: int, n1: int, k2: int, n2: int, z: float = Z95) -> tuple[float, float, float]:
    """Difference of two independent proportions, p1 - p2, with Newcombe's hybrid score interval
    (Newcombe 1998, method 10), which is built from the two Wilson intervals. Not rounded."""
    p1, p2 = k1 / n1, k2 / n2
    (l1, u1), (l2, u2) = wilson_raw(k1, n1, z), wilson_raw(k2, n2, z)
    d = p1 - p2
    lo = d - sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = d + sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return d, max(-1.0, lo), min(1.0, hi)


def diff(k1: int, n1: int, k2: int, n2: int, z: float = Z95) -> dict:
    """diff_raw to three decimals."""
    if not n1 or not n2:
        return {"diff": None, "ci95_newcombe": [None, None]}
    d, lo, hi = diff_raw(k1, n1, k2, n2, z)
    return {"diff": round(d, 3), "ci95_newcombe": [round(lo, 3), round(hi, 3)]}
