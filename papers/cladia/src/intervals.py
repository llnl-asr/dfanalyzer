"""Exact interval arithmetic on sets of [start, end) intervals.

A set of intervals is a pair of float64 arrays (starts, ends). A *union* is a set whose intervals
are sorted and disjoint. Everything here is exact: there is no time slice to choose.

* `union` sorts the intervals by start and keeps a running maximum of their ends; a new block of
  the union begins wherever a start lies beyond that maximum. One sort and one pass.
* `overlap` measures the time two unions share. A prefix sum over the blocks of the second union,
  queried by binary search at the ends of the first union's blocks, gives it without comparing
  any pair of intervals.
"""
import numpy as np

EMPTY = (np.empty(0), np.empty(0))


def union(starts, ends):
    """Union of intervals [starts[i], ends[i]) as sorted, disjoint blocks."""
    if len(starts) == 0:
        return np.empty(0), np.empty(0)
    order = np.argsort(starts, kind="stable")
    starts = starts[order]
    ends = ends[order]
    reach = np.maximum.accumulate(ends)
    new_block = np.empty(len(starts), bool)
    new_block[0] = True
    new_block[1:] = starts[1:] > reach[:-1]
    first = np.flatnonzero(new_block)
    block_starts = starts[first]
    block_ends = np.empty(len(first))
    block_ends[:-1] = reach[first[1:] - 1]
    block_ends[-1] = reach[-1]
    return block_starts, block_ends


def clip(u, lo, hi):
    """The part of union `u` inside the window [lo, hi)."""
    s, e = u
    if len(s) == 0:
        return u
    keep = (e > lo) & (s < hi)
    return np.maximum(s[keep], lo), np.minimum(e[keep], hi)


def measure(u):
    """Total length of a union."""
    return float((u[1] - u[0]).sum()) if len(u[0]) else 0.0


def _covered_before(u):
    """F(t) = length of union `u` that lies before time t (vectorised over t)."""
    starts, ends = u
    cum = np.concatenate([[0.0], np.cumsum(ends - starts)])

    def covered(t):
        i = np.searchsorted(starts, t, "right")
        out = cum[i].copy()
        inside = i > 0
        out[inside] -= np.maximum(0.0, ends[i[inside] - 1] - t[inside])
        return out

    return covered


def overlap(a, b):
    """Length of time shared by unions `a` and `b`."""
    if len(a[0]) == 0 or len(b[0]) == 0:
        return 0.0
    covered = _covered_before(b)
    return float((covered(a[1]) - covered(a[0])).sum())


def events_overlap(starts, ends, u):
    """Summed overlap of individual (possibly overlapping) events with union `u`."""
    if len(starts) == 0 or len(u[0]) == 0:
        return 0.0
    covered = _covered_before(u)
    return float((covered(ends) - covered(starts)).sum())


def merge(*unions):
    """Union of several unions."""
    starts = [u[0] for u in unions if len(u[0])]
    ends = [u[1] for u in unions if len(u[0])]
    if not starts:
        return np.empty(0), np.empty(0)
    return union(np.concatenate(starts), np.concatenate(ends))
