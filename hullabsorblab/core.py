"""Exact census of convex-hull non-absorption for symmetric 2D random walks.

Model (self-defined lab, inspired only by the abstract of arXiv:2612.39201):
S_n is a symmetric random walk in Z^2 with finitely supported increments and
H_n = conv(S_1, ..., S_n).  We classify the origin as

  * "outside"  : 0 not in H_n,
  * "boundary" : 0 in H_n but 0 not in interior(H_n),
  * "interior" : 0 in interior(H_n)   (absorbed).

Key equivalence used by the exact DP: the nonzero visited points lie in some
closed half-plane through the origin iff 0 is not in interior(H_n), and in
some open half-plane iff 0 is outside H_n (provided 0 was never visited).
So the whole history compresses to the smallest closed convex cone generated
by the visited points, described by its two extreme primitive rays.  The DP
state is (current position, extreme-ray ranks, line flag, hit-origin flag);
counts are exact integers, probabilities exact Fractions.

The abstract's asymptotic (d = 2) is
  P[0 not in H_n]     ~ exp(-D/2) * log n / sqrt(pi n),
  P[0 not in int H_n] ~ exp(+D/2) * log n / sqrt(pi n),
  D = sum_k P[S_k = 0] / k.
We only read the abstract; no proof or author numerics are reproduced.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from fractions import Fraction
from math import atan2, gcd, pi, sqrt

# ---------------------------------------------------------------------------
# Step distributions: list of (dx, dy, weight), symmetric, spanning R^2.
# ---------------------------------------------------------------------------

DIAG = [(1, 1, 1), (1, -1, 1), (-1, 1, 1), (-1, -1, 1)]
AXIS = [(1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1)]
STRETCH = [(2, 1, 1), (2, -1, 1), (-2, 1, 1), (-2, -1, 1)]  # diag(2,1) image of DIAG
ROOK2 = [(2, 0, 1), (-2, 0, 1), (0, 2, 1), (0, -2, 1)]     # 2 * AXIS
KING8 = [(dx, dy, 1) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
KING9 = [(dx, dy, 1) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]  # incl. (0,0)
KNIGHT = [(1, 2, 1), (2, 1, 1), (-1, 2, 1), (-2, 1, 1),
          (1, -2, 1), (2, -1, 1), (-1, -2, 1), (-2, -1, 1)]
HEX6 = [(1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1), (1, -1, 1), (-1, 1, 1)]
WEIGHTED_DIAG = [(1, 1, 3), (-1, -1, 3), (1, -1, 1), (-1, 1, 1)]


def lazy_diag(zero_weight):
    """DIAG plus an atom at 0 of the given weight (each diag step weight 1)."""
    return [(0, 0, zero_weight)] + DIAG


DISTRIBUTIONS = {
    "diag": DIAG,
    "axis": AXIS,
    "stretch(2,1)": STRETCH,
    "rook2": ROOK2,
    "king8": KING8,
    "king9": KING9,
    "knight": KNIGHT,
    "hex6": HEX6,
    "weighted-diag": WEIGHTED_DIAG,
    "lazy-diag w=1": lazy_diag(1),
}


def total_weight(steps):
    return sum(w for _, _, w in steps)


def covariance(steps):
    """Exact covariance matrix entries (Fraction) of one increment."""
    W = total_weight(steps)
    exx = Fraction(sum(w * dx * dx for dx, _, w in steps), W)
    eyy = Fraction(sum(w * dy * dy for _, dy, w in steps), W)
    exy = Fraction(sum(w * dx * dy for dx, dy, w in steps), W)
    return exx, exy, eyy


# ---------------------------------------------------------------------------
# Direction ranks: primitive integer directions sorted CCW.  Opposite
# direction is exactly half the list away, so cone arcs become rank intervals.
# ---------------------------------------------------------------------------

def direction_table(radius):
    dirs = [(x, y) for x in range(-radius, radius + 1)
            for y in range(-radius, radius + 1)
            if (x or y) and gcd(abs(x), abs(y)) == 1]
    dirs.sort(key=lambda p: atan2(p[1], p[0]) % (2 * pi))
    return dirs, {d: i for i, d in enumerate(dirs)}


# ---------------------------------------------------------------------------
# Exact census DP over cone states.
# State: (x, y, ia, length, line, hit0)
#   ia     : rank of first extreme ray (-1 = no nonzero point visited yet)
#   length : rank distance CCW from first to second extreme ray, 0..M/2
#   line   : length == M/2 but all points collinear (cone is a line)
#   hit0   : origin visited at some S_i, i <= n
# Absorbed (interior) mass is aggregated separately; it never leaves.
# ---------------------------------------------------------------------------

def census(steps, nmax, detail_ns=()):
    """Exact counts per n = 1..nmax.

    Returns a list of dicts with integer counts outside/boundary/interior,
    the number of DP states, and (for n in detail_ns) cone-spread and
    boundary-decomposition statistics.
    """
    maxstep = max(max(abs(dx), abs(dy)) for dx, dy, _ in steps)
    dirs, rank = direction_table(maxstep * nmax)
    M = len(dirs)
    half = M // 2
    prim_cache = {}

    def rank_of(x, y):
        key = (x, y)
        r = prim_cache.get(key)
        if r is None:
            g = gcd(abs(x), abs(y))
            r = rank[(x // g, y // g)]
            prim_cache[key] = r
        return r

    W = total_weight(steps)
    dist = {(0, 0, -1, 0, 0, 0): 1}
    interior = 0
    rows = []
    for n in range(1, nmax + 1):
        nd = defaultdict(int)
        new_interior = 0
        for (x, y, ia, length, line, hit0), c in dist.items():
            ib = ia + length
            for dx, dy, w in steps:
                nx, ny = x + dx, y + dy
                cw = c * w
                if nx == 0 and ny == 0:
                    nd[(nx, ny, ia, length, line, 1)] += cw
                    continue
                r = rank_of(nx, ny)
                if ia < 0:
                    nd[(nx, ny, r, 0, 0, hit0)] += cw
                    continue
                rp = ia + (r - ia) % M  # representative in [ia, ia+M)
                if rp <= ib:
                    # inside the cone; a line cone becomes a half-plane
                    # once a strictly interior direction appears
                    nd[(nx, ny, ia, length, 0 if (line and ia < rp < ib) else line,
                        hit0)] += cw
                elif line:
                    # off-line point on the other side: half-plane flips side
                    nd[(nx, ny, ib % M, half, 0, hit0)] += cw
                elif rp - ia <= half:
                    nd[(nx, ny, ia, rp - ia,
                        1 if (rp - ia == half and length == 0) else 0, hit0)] += cw
                elif rp >= ib + half:
                    na = rp - M
                    nd[(nx, ny, na % M, ib - na, 0, hit0)] += cw
                else:
                    new_interior += cw
        interior = interior * W + new_interior
        dist = nd
        outside = boundary = 0
        for (x, y, ia, length, line, hit0), c in dist.items():
            if ia >= 0 and length < half and not hit0:
                outside += c
            else:
                boundary += c
        row = {
            "n": n,
            "states": len(dist),
            "outside": outside,
            "boundary": boundary,
            "interior": interior,
            "total": W ** n,
        }
        if n in detail_ns:
            row["detail"] = _detail(dist, dirs, M, half)
        rows.append(row)
    return rows


def _detail(dist, dirs, M, half):
    """Cone-spread means and boundary decomposition for one census layer."""
    spread_out = spread_bnd = 0.0
    cnt_out = cnt_bnd = 0
    decomp = {"hit0_only": 0, "halfplane": 0, "line": 0, "empty": 0,
              "hit0_and_halfplane": 0}
    buckets = [0] * 6  # outside spread in [0,30),...,[150,180) degrees
    for (x, y, ia, length, line, hit0), c in dist.items():
        if ia < 0:
            decomp["empty"] += c
            cnt_bnd += c
            continue
        a = dirs[ia]
        b = dirs[(ia + length) % M]
        ang = math.degrees(atan2(a[0] * b[1] - a[1] * b[0],
                                 a[0] * b[0] + a[1] * b[1]))
        if length < half and not hit0:
            spread_out += ang * c
            cnt_out += c
            buckets[min(5, int(ang // 30))] += c
        else:
            spread_bnd += ang * c
            cnt_bnd += c
            if line:
                decomp["line"] += c
            elif length == half:
                decomp["hit0_and_halfplane" if hit0 else "halfplane"] += c
            else:
                decomp["hit0_only"] += c
    return {
        "mean_spread_outside_deg": spread_out / cnt_out if cnt_out else None,
        "mean_spread_boundary_deg": spread_bnd / cnt_bnd if cnt_bnd else None,
        "outside_spread_buckets": buckets,
        "boundary_decomp": decomp,
    }


def probs(row):
    t = row["total"]
    return (Fraction(row["outside"], t), Fraction(row["boundary"], t),
            Fraction(row["interior"], t))


# ---------------------------------------------------------------------------
# Independent brute force: convex hull + origin location.
# ---------------------------------------------------------------------------

def _cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def classify_points(points):
    """Classify origin vs conv(points) by monotone-chain hull (exact ints)."""
    pts = sorted(set(points))
    if len(pts) == 1:
        return "boundary" if pts[0] == (0, 0) else "outside"
    lower = []
    for p in pts:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    if len(hull) == 2:  # segment
        a, b = hull
        if _cross(a, b, (0, 0)) != 0:
            return "outside"
        dot = (0 - a[0]) * (0 - b[0]) + (0 - a[1]) * (0 - b[1])
        return "boundary" if dot <= 0 else "outside"
    signs = [_cross(hull[i], hull[(i + 1) % len(hull)], (0, 0))
             for i in range(len(hull))]
    if all(s > 0 for s in signs):
        return "interior"
    if all(s >= 0 for s in signs):
        return "boundary"
    return "outside"


def brute_counts(steps, n):
    """Weighted enumeration of all paths; returns dict of integer counts."""
    counts = {"outside": 0, "boundary": 0, "interior": 0}

    def rec(x, y, pts, w, depth):
        if depth == n:
            counts[classify_points(pts)] += w
            return
        for dx, dy, sw in steps:
            pts.append((x + dx, y + dy))
            rec(x + dx, y + dy, pts, w * sw, depth + 1)
            pts.pop()

    rec(0, 0, [], 1, 0)
    return counts


# ---------------------------------------------------------------------------
# Return probabilities and D = sum_k P[S_k = 0] / k.
# ---------------------------------------------------------------------------

def return_probs(steps, kmax):
    """Float list p[k] = P[S_k = 0] for k = 0..kmax by position DP."""
    W = total_weight(steps)
    dist = {(0, 0): 1.0}
    out = [1.0]
    for _ in range(kmax):
        nd = defaultdict(float)
        for (x, y), c in dist.items():
            for dx, dy, w in steps:
                nd[(x + dx, y + dy)] += c * w / W
        dist = nd
        out.append(dist.get((0, 0), 0.0))
    return out


def d_estimate(steps, kmax=60):
    """Partial sum of D plus a local-limit tail estimate.

    Tail: k * p_k averages to a constant c (parity included), so the tail
    sum_{k>kmax} p_k/k ~ c / (kmax + 1/2).  c is estimated from the last
    20 values of k*p_k.  Returns (D_partial, D_estimate, c).
    """
    p = return_probs(steps, kmax)
    partial = sum(p[k] / k for k in range(1, kmax + 1))
    window = [k * p[k] for k in range(kmax - 19, kmax + 1)]
    c = sum(window) / len(window)
    return partial, partial + c / (kmax + 0.5), c


def diag_d(mmax=20000):
    """Accurate D for DIAG (and AXIS, same return probabilities).

    p_{2m} = [C(2m, m) / 4^m]^2, p_odd = 0; recurrence on the central
    binomial ratio.  Tail beyond mmax is ~ sum 1/(2 pi m^2), added in
    closed form approximately.
    """
    ratio = 1.0  # C(2m,m)/4^m at m=0
    total = 0.0
    for m in range(1, mmax + 1):
        ratio *= (2 * m - 1) / (2 * m)
        total += ratio * ratio / (2 * m)
    total += 1.0 / (2 * pi * mmax)  # tail integral of 1/(2 pi m^2)
    return total


def asymptotic(n, D):
    """Abstract's d=2 predictions (P outside, P not interior)."""
    base = math.log(n) / sqrt(pi * n)
    return math.exp(-D / 2) * base, math.exp(D / 2) * base


# ---------------------------------------------------------------------------
# Monte Carlo with early stop at absorption (interior is terminal).
# Cone kept as integer extreme rays; classification matches the census.
# ---------------------------------------------------------------------------

def _cone_update(cone, p):
    """cone = (a, b, line) with a->b CCW arc <= 180 deg, or None if empty.

    p must be nonzero.  Returns the new cone, or 'interior' once absorbed.
    """
    g = gcd(abs(p[0]), abs(p[1]))
    d = (p[0] // g, p[1] // g)
    if cone is None:
        return (d, d, False)
    a, b, line = cone

    def cr(u, v):
        return u[0] * v[1] - u[1] * v[0]

    if line:
        if cr(a, d) == 0:
            return cone
        if cr(a, d) > 0:
            return (a, (-a[0], -a[1]), False)
        return ((-a[0], -a[1]), a, False)
    if a == b:
        if d == a:
            return cone
        if d == (-a[0], -a[1]):
            return (a, d, True)
        if cr(a, d) > 0:
            return (a, d, False)
        return (d, a, False)
    if b == (-a[0], -a[1]):  # half-plane
        return cone if cr(a, d) >= 0 else "interior"
    if cr(a, d) >= 0 and cr(d, b) >= 0:
        return cone
    # candidate arcs [a, d] and [d, b]; at most one has length <= 180 deg
    if (cr(a, d) > 0 or d == (-a[0], -a[1])) and cr(b, d) >= 0:
        return (a, d, False)
    if (cr(d, b) > 0 or d == (-b[0], -b[1])) and cr(d, a) >= 0:
        return (d, b, False)
    return "interior"


def _cone_category(cone, hit0):
    if cone is None:
        return "boundary"
    a, b, line = cone
    if line or b == (-a[0], -a[1]) or hit0:
        return "boundary"
    return "outside"


def monte_carlo(steps, checkpoints, trials, seed=20261225):
    """Category frequencies at each checkpoint n (sorted ascending).

    Each trial stops early once absorbed (interior), which keeps large-n
    checkpoints cheap because survival decays like log n / sqrt(n).
    Returns (counts per checkpoint, list of absorption times <= max cp).
    """
    expanded = []
    for dx, dy, w in steps:
        expanded.extend([(dx, dy)] * w)
    W = len(expanded)
    rng = random.Random(seed)
    counts = {n: {"outside": 0, "boundary": 0, "interior": 0}
              for n in checkpoints}
    absorb_times = []
    nmax = max(checkpoints)
    cp_set = set(checkpoints)
    for _ in range(trials):
        x = y = 0
        cone = None
        hit0 = False
        absorbed_at = None
        for n in range(1, nmax + 1):
            dx, dy = expanded[rng.randrange(W)]
            x += dx
            y += dy
            if x == 0 and y == 0:
                hit0 = True
            else:
                cone = _cone_update(cone, (x, y))
                if cone == "interior":
                    absorbed_at = n
                    break
            if n in cp_set:
                counts[n][_cone_category(cone, hit0)] += 1
        if absorbed_at is not None:
            absorb_times.append(absorbed_at)
            for n in checkpoints:
                if n >= absorbed_at:
                    counts[n]["interior"] += 1
    return counts, absorb_times
