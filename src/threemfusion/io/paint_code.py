"""Slicer triangle paint codes.

PrusaSlicer, Bambu Studio and OrcaSlicer store paint on a triangle as a hex
string: `slic3rpe:mmu_segmentation` in PrusaSlicer, `paint_color` in the other
two. The string is a tree, one hex digit per 4-bit value, LAST digit first:

  low two bits  = number of split edges (0 means this node is a leaf)
  high two bits = for a leaf, the filament number 0..2, or 3 for "read more":
                  each following digit F adds 15, the first other digit ends it,
                  and the filament number is 3 plus the total
                = for a split node, which corner the split is measured from

Children follow their node, last child first. Filament 0 means "not painted",
so the triangle uses the filament of the object it belongs to.

The format was determined from the behaviour of the slicers' file readers. This
is an independent implementation.
"""
from __future__ import annotations

import numpy as np

MAX_DEPTH = 32


class PaintCodeError(ValueError):
    pass


def decode(code: str):
    """Decode a code to a tree: an int for a leaf, else (edges, corner, children)."""
    try:
        digits = [int(c, 16) for c in reversed(code.strip())]
    except ValueError as e:
        raise PaintCodeError("not hexadecimal: %r" % code[:20]) from e
    pos = 0

    def take() -> int:
        nonlocal pos
        if pos >= len(digits):
            raise PaintCodeError("code ends early: %r" % code[:20])
        pos += 1
        return digits[pos - 1]

    def node(depth: int):
        if depth > MAX_DEPTH:
            raise PaintCodeError("paint is nested too deeply")
        n = take()
        edges, high = n & 3, n >> 2
        if edges == 0:
            if high < 3:
                return high
            total = 3
            while (d := take()) == 15:
                total += 15
            return total + d
        if edges < 3 and high == 3:
            raise PaintCodeError("invalid split corner in %r" % code[:20])
        children = [node(depth + 1) for _ in range(edges + 1)][::-1]
        return edges, 0 if edges == 3 else high, children

    tree = node(0)
    if pos != len(digits):
        raise PaintCodeError("extra digits in %r" % code[:20])
    return tree


def encode(tree) -> str:
    out: list[int] = []

    def node(t):
        if isinstance(t, (int, np.integer)):
            if t < 3:
                out.append(int(t) << 2)
            else:
                out.append(12)
                r = int(t) - 3
                while r >= 15:
                    out.append(15)
                    r -= 15
                out.append(r)
        else:
            edges, corner, children = t
            out.append(edges | (corner << 2))
            for c in reversed(children):
                node(c)
    node(tree)
    return "".join("%X" % d for d in reversed(out))


def expand(tree, tri: np.ndarray):
    """Yield (triangle 3x3, filament) for every leaf of a tree on a triangle."""
    if isinstance(tree, (int, np.integer)):
        yield tri, int(tree)
        return
    edges, k, ch = tree
    a, b, c = tri[k], tri[(k + 1) % 3], tri[(k + 2) % 3]
    if edges == 1:                      # the edge opposite the corner is halved
        m = (b + c) / 2
        subs = [(a, b, m), (m, c, a)]
    elif edges == 2:                    # both edges at the corner are halved
        p, q = (a + b) / 2, (c + a) / 2
        subs = [(a, p, q), (p, b, q), (b, c, q)]
    else:
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        subs = [(a, ab, ca), (ab, b, bc), (bc, c, ca), (ab, bc, ca)]
    for sub, child in zip(subs, ch):
        yield from expand(child, np.array(sub))
