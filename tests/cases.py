"""Test cases for the kNN implementations.

Each case is a tiny dataset. Hand-made cases carry `expected`: labels derived BY HAND
(see the comments), keyed by k. Random cases have no hand answer; they are checked
against the NumPy oracle in run_tests.py and against each other (CPU vs GPU).

Case fields:
  name, ref_x [n_ref, nf], ref_y [n_ref], query_x [n_query, nf],
  ks        : k values to run
  expected  : {k: [label per query]} or None
"""
import numpy as np


def _case(name, ref_x, ref_y, query_x, expected=None, ks=None):
    ref_x = np.asarray(ref_x, dtype=np.float32)
    query_x = np.asarray(query_x, dtype=np.float32)
    ref_y = np.asarray(ref_y, dtype=np.int32)
    return dict(name=name, ref_x=ref_x, ref_y=ref_y, query_x=query_x,
                expected=expected, ks=ks or sorted(expected))


def hand_cases():
    cases = []

    # k = 1 and the nearest-point tie. The last query (5,0) is at distance 25 from
    # both idx0 and idx1 -> the lower reference index wins -> label 1.
    cases.append(_case(
        "k1_basic",
        ref_x=[(0, 0), (10, 0), (0, 10)], ref_y=[1, 2, 3],
        query_x=[(1, 1), (9, 1), (1, 9), (6, 0), (5, 0)],
        expected={1: [1, 2, 3, 2, 1]}))

    # Plain majority vote, plus a distance tie at the k-th place.
    # refs: idx0..2 label 2 near the origin, idx3,4 label 1 near (5,5).
    #  q=(0.4,0.4): nearest three are idx0,1,2 -> 2.
    #  q=(5.5,5):   idx3,idx4 (d=.25), then idx1 (45.25) -> votes 1:2, 2:1 -> 1.
    #  q=(3,3):     idx3 (8), then idx1,idx2,idx4 all at 13 and only two fit:
    #               the lower indices idx1,idx2 stay -> labels 1,2,2 -> 2
    #               (keeping idx4 instead would give 1).
    # k=5=n_ref: votes 2:3, 1:2 -> 2 everywhere.
    # k=1: idx0 -> 2; (5.5,5) tie idx3/idx4 -> idx3 -> 1; (3,3) -> idx3 -> 1.
    cases.append(_case(
        "majority_k3",
        ref_x=[(0, 0), (1, 0), (0, 1), (5, 5), (6, 5)], ref_y=[2, 2, 2, 1, 1],
        query_x=[(0.4, 0.4), (5.5, 5), (3, 3)],
        expected={1: [2, 1, 1], 3: [2, 1, 2], 5: [2, 2, 2]}))

    # Vote ties -> smallest label. refs on the x axis, labels x=0..3: 5,4,5,4; far point label 1.
    #  q=(1.5,0): x=1,x=2 at .25, x=0,x=3 at 2.25.
    #     k=1: tie idx1/idx2 -> idx1 -> 4.   k=2: {idx1,idx2} labels 4,5 tie -> 4.
    #     k=3: third place tie idx0/idx3 -> idx0: labels 4,5,5 -> 5.   k=4: 2-2 tie -> 4.
    #  q=(2.5,0): x=2,x=3 at .25, x=1 at 2.25, x=0 at 6.25.
    #     k=1: idx2 (tie with idx3) -> 5.   k=2: 5,4 tie -> 4.   k=3: 5,4,4 -> 4.   k=4: 5,4,4,5 -> 4.
    #  q=(0,0): idx0 at 0.
    #     k=1: 5.   k=2: idx0,idx1 -> 5,4 -> 4.   k=3: idx0,1,2 -> 5,4,5 -> 5.   k=4: 5,4,5,4 -> 4.
    cases.append(_case(
        "vote_ties",
        ref_x=[(0, 0), (1, 0), (2, 0), (3, 0), (100, 0)], ref_y=[5, 4, 5, 4, 1],
        query_x=[(1.5, 0), (2.5, 0), (0, 0)],
        expected={1: [4, 5, 5], 2: [4, 4, 4], 3: [5, 4, 5], 4: [4, 4, 4]}))

    # Distance ties: idx0,1,2 are all at distance 1 from the origin.
    #  q=(0,0): k=1 -> idx0 -> 4.  k=2 -> idx0,idx1 -> 4,5 tie -> 4 (idx2 would give 5,5 -> 5).
    #           k=3 -> 4,5,5 -> 5.
    #  q=(3,3): idx3 (0); idx0,idx1 at 13; idx2 at 25.
    #           k=1 -> 1.  k=2 -> idx3,idx0 -> 1,4 tie -> 1.  k=3 -> 1,4,5 three-way tie -> 1.
    cases.append(_case(
        "dist_ties",
        ref_x=[(1, 0), (0, 1), (-1, 0), (3, 3)], ref_y=[4, 5, 5, 1],
        query_x=[(0, 0), (3, 3)],
        expected={1: [4, 1], 2: [4, 1], 3: [5, 1]}))

    # Duplicate reference points with different labels. idx0,1,2,4 sit at (1,1); idx3 at (5,5).
    #  q=(1,1): the four duplicates come first, in index order: labels 2,3,3,7, then 1.
    #           k=1 -> 2.  k=2 -> 2,3 -> 2.  k=3 -> 2,3,3 -> 3.  k=4 -> 3.  k=5 -> 2,3,3,1,7 -> 3.
    #  q=(5,5): idx3 first (label 1), then the duplicates in index order (2,3,3,7).
    #           k=1 -> 1.  k=2 -> 1,2 -> 1.  k=3 -> 1,2,3 -> 1.  k=4 -> 1,2,3,3 -> 3.  k=5 -> 3.
    cases.append(_case(
        "duplicates",
        ref_x=[(1, 1), (1, 1), (1, 1), (5, 5), (1, 1)], ref_y=[2, 3, 3, 1, 7],
        query_x=[(1, 1), (5, 5)],
        expected={1: [2, 1], 2: [2, 1], 3: [3, 1], 4: [3, 3], 5: [3, 3]}))

    # k = n_ref: every reference votes, so the query position is irrelevant.
    # labels 1,2,2,3,3 -> 2 and 3 tie with 2 votes -> smallest -> 2.
    cases.append(_case(
        "k_equals_nref",
        ref_x=[(0, 0), (1, 0), (0, 1), (7, 7), (-3, 2)], ref_y=[1, 2, 2, 3, 3],
        query_x=[(0, 0), (100, 100), (-5, 3), (7, 7)],
        expected={5: [2, 2, 2, 2]}))

    # Smallest possible problem: one reference point, k = 1 = n_ref.
    cases.append(_case(
        "single_ref",
        ref_x=[(2, 2, 2)], ref_y=[6],
        query_x=[(0, 0, 0), (2, 2, 2), (-9, 4, 1)],
        expected={1: [6, 6, 6]}))

    # Labels at both ends of the allowed range [0, 16): 0 and 15 (= MAX_LABELS - 1).
    #  q=(1,0): idx1 at 0; idx0 and idx2 tie at 1.  k=1 -> 0.  k=2 -> idx1,idx0 -> 0,15 tie -> 0.  k=3 -> 15.
    #  q=(0,0): idx0 (0), idx1 (1), idx2 (4).       k=1 -> 15. k=2 -> 15,0 tie -> 0.  k=3 -> 15.
    cases.append(_case(
        "label_range",
        ref_x=[(0, 0), (1, 0), (2, 0)], ref_y=[15, 0, 15],
        query_x=[(1, 0), (0, 0)],
        expected={1: [0, 15], 2: [0, 0], 3: [15, 15]}))

    return cases


def random_cases():
    rng = np.random.RandomState(1234)
    cases = []

    # Realistic shape: 54 features, float values, no ties expected.
    cases.append(_case(
        "rand_54f",
        ref_x=rng.randn(300, 54), ref_y=rng.randint(1, 8, 300),
        query_x=rng.randn(130, 54), ks=[1, 3, 15, 60]))

    # Integer grid in 3-D: only 27 distinct points for 200 references, so there are
    # masses of exact distance ties and duplicates (all arithmetic is exact in float32).
    cases.append(_case(
        "ties_grid",
        ref_x=rng.randint(0, 3, (200, 3)), ref_y=rng.randint(1, 8, 200),
        query_x=rng.randint(0, 3, (120, 3)), ks=[1, 2, 3, 5, 10, 31]))

    return cases


def all_cases():
    return hand_cases() + random_cases()
