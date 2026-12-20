import numpy as np
import pytest

from cladia.intervals import clip, events_overlap, measure, merge, overlap, union


def brute_union(s, e):
    blocks = []
    for a, b in sorted(zip(s, e)):
        if blocks and a <= blocks[-1][1]:
            blocks[-1][1] = max(blocks[-1][1], b)
        else:
            blocks.append([a, b])
    return blocks


def pairwise_overlap(u, v):
    # both unions are disjoint, so pairwise intersections never double count
    return sum(max(0.0, min(b, d) - max(a, c)) for a, b in zip(*u) for c, d in zip(*v))


def random_events(rng, n):
    s = rng.integers(0, 1000, n).astype(float)
    return s, s + rng.integers(0, 60, n)


def test_union_matches_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(200):
        s, e = random_events(rng, rng.integers(1, 40))
        u = union(s, e)
        ref = brute_union(s, e)
        # touching intervals ([a,b) then [b,c)) stay separate blocks in `union`; the measure agrees
        assert measure(u) == pytest.approx(sum(b - a for a, b in ref))
        assert np.all(u[0][1:] >= u[1][:-1])


def test_overlap_matches_pairwise():
    rng = np.random.default_rng(1)
    for _ in range(200):
        a = union(*random_events(rng, rng.integers(1, 30)))
        b = union(*random_events(rng, rng.integers(1, 30)))
        assert overlap(a, b) == pytest.approx(pairwise_overlap(a, b))
        assert overlap(a, b) == pytest.approx(overlap(b, a))


def test_events_overlap_counts_each_event():
    c = union(np.array([10.0]), np.array([20.0]))
    # two identical events overlapping compute for 5 each
    assert events_overlap(np.array([15.0, 15.0]), np.array([30.0, 30.0]), c) == 10.0


def test_clip_and_merge():
    u = union(np.array([0.0, 50.0]), np.array([30.0, 80.0]))
    assert measure(clip(u, 20, 60)) == 20.0
    m = merge(u, union(np.array([25.0]), np.array([55.0])))
    assert measure(m) == 80.0
    assert measure(merge()) == 0.0
