"""Read the long lists of corners and triangles of a 3MF file in one compiled pass.

Only the plain form that slicers write is read here. Everything else, and every number that could be rounded
differently from Python's own reading, is left to the slower way, so the result is always the same to the last bit."""
from __future__ import annotations

import re

import numpy as np

from ..geometry.native import jit, shared

_TEN = np.array([10.0 ** k for k in range(23)])         # exact as doubles, all of them
WORDS = {b"vertices": (b'<vertex x="', b'" y="', b'" z="', b'"'), b"triangles": (b'<triangle v1="', b'" v2="', b'" v3="', b'"')}
CHUNK = 4_000_000


@jit
def _blank(c):
    return c == 32 or c == 10 or c == 13 or c == 9


@jit
def _read(b, i, e, words, ends, whole, out, more, ten):
    """Fill `out` with three numbers for each element between i and e, and `more` with where its other attributes stand.
    Returns how many elements, or -1 for anything unusual."""
    n = 0
    while True:
        while i < e and _blank(b[i]):
            i += 1
        if i >= e:
            return n
        if n >= len(out):
            return -1
        w = 0
        for k in range(4):
            stop = ends[k]
            while w < stop:
                if i >= e or b[i] != words[w]:
                    return -1
                i += 1
                w += 1
            if k == 3:
                break
            minus = i < e and b[i] == 45
            if i < e and (b[i] == 45 or b[i] == 43):
                i += 1
            value, digits, some, scale = 0, 0, 0, 0
            while i < e and 48 <= b[i] <= 57:
                value = value * 10 + (b[i] - 48)
                digits += value > 0
                some += 1
                i += 1
                if digits > 18:
                    return -1
            if i < e and b[i] == 46 and not whole:
                i += 1
                while i < e and 48 <= b[i] <= 57:
                    value = value * 10 + (b[i] - 48)
                    digits += value > 0
                    some += 1
                    scale -= 1
                    i += 1
                    if digits > 18:
                        return -1
            if some == 0:
                return -1
            if i < e and (b[i] == 101 or b[i] == 69) and not whole:
                i += 1
                down = i < e and b[i] == 45
                if i < e and (b[i] == 45 or b[i] == 43):
                    i += 1
                x, some = 0, 0
                while i < e and 48 <= b[i] <= 57 and some < 4:
                    x = x * 10 + (b[i] - 48)
                    some += 1
                    i += 1
                if some == 0:
                    return -1
                scale += -x if down else x
            # A whole number below 2^53 times or divided by an exact power of ten is rounded once, as it should be.
            if value > 9007199254740992 or (value and not -22 <= scale <= 22):
                return -1
            x = float(value)
            if value and scale:
                x = x / ten[-scale] if scale < 0 else x * ten[scale]
            out[n, k] = -x if minus else x
        start, quoted = i, False
        if whole:                               # triangles may carry paint and the like
            while i < e and (quoted or b[i] != 47):
                if b[i] == 60 or b[i] == 62 or b[i] == 38 or b[i] > 126 or b[i] < 32 and (quoted or not _blank(b[i])):
                    return -1
                quoted ^= b[i] == 34
                i += 1
            stop = i
            while stop > start and _blank(b[stop - 1]):
                stop -= 1
            if n and stop > start and stop - start == more[n - 1, 1] - more[n - 1, 0]:
                same = True                     # most are like the one before, and then point to the same text
                for k in range(stop - start):
                    if b[start + k] != b[more[n - 1, 0] + k]:
                        same = False
                        break
                if same:
                    start, stop = more[n - 1]
            more[n] = start, stop
        while i < e and _blank(b[i]):
            i += 1
        if i + 1 >= e or b[i] != 47 or b[i + 1] != 62:          # the end of an element: />
            return -1
        i += 2
        n += 1


_MORE = re.compile(rb'(?:[ \r\n\t]+([A-Za-z_][\w.:-]*)="([^"]*)")')


def _attributes(text: bytes):
    """The attributes in a piece of an element as a dict, or None when they are not written in the usual way."""
    found, at = {}, 0
    while at < len(text):
        m = _MORE.match(text, at)
        if not m or (k := m[1].decode()) in found or k in ("v1", "v2", "v3"):
            return None
        found[k], at = m[2].decode(), m.end()
    return found


def read_list(data, i: int, e: int, kind: bytes):
    """The list between two places of the file, or None when it has to be read the slow way: an (n, 3) array of its numbers, and for
    triangles with more attributes (the different sets of attributes, the rows that have any, which set each of them has), else None."""
    words = WORDS[kind]
    n = data.count(words[0], i, e)
    if n < 1000:
        return None
    whole = kind == b"triangles"
    cuts = [i]
    while e - cuts[-1] > 1.5 * CHUNK:
        at = data.find(b"<", cuts[-1] + CHUNK, e)
        if at < 0:
            break
        cuts.append(at)
    cuts.append(e)
    size = [data.count(words[0], a, b) for a, b in zip(cuts, cuts[1:])]
    if sum(size) != n:
        return None
    out = np.empty((n, 3), np.int64 if whole else np.float64)
    more = np.zeros((n if whole else 1, 2), np.int64)
    b, text = np.frombuffer(data, np.uint8), np.frombuffer(b"".join(words), np.uint8)
    ends, first = np.cumsum([len(w) for w in words]), np.cumsum([0, *size])
    got = shared(lambda k: _read(b, cuts[k], cuts[k + 1], text, ends, whole, out[first[k]:first[k + 1]],
                                 more[first[k]:first[k + 1]] if whole else more, _TEN), range(len(size)))
    if list(got) != size:
        return None
    rows = np.flatnonzero(more[:, 1] > more[:, 0]) if whole else ()
    if not len(rows):
        return out, None
    at = more[rows]
    new = np.r_[True, at[1:, 0] != at[:-1, 0]]
    sets, number, which = [], {}, []
    for a, z in at[new].tolist():
        t = bytes(data[a:z])
        k = number.get(t)
        if k is None:
            if (x := _attributes(t)) is None:
                return None
            k = number[t] = len(sets)
            sets.append(x)
        which.append(k)
    return out, (sets, rows, np.array(which)[np.cumsum(new) - 1])
