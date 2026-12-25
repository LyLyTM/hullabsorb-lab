import math
import unittest
from fractions import Fraction

from hullabsorblab.core import (
    AXIS, DIAG, KING8, KING9, ROOK2, STRETCH, WEIGHTED_DIAG,
    asymptotic, brute_counts, census, classify_points, covariance,
    d_estimate, diag_d, lazy_diag, monte_carlo, probs, return_probs,
)


class TestClassifyPoints(unittest.TestCase):
    def test_triangle(self):
        self.assertEqual(classify_points([(1, 0), (0, 1), (-1, -1)]), "interior")
        self.assertEqual(classify_points([(1, 0), (0, 1), (1, 1)]), "outside")
        self.assertEqual(classify_points([(1, 1), (-1, -1), (1, 0)]), "boundary")

    def test_segment_and_point(self):
        self.assertEqual(classify_points([(2, 0), (-1, 0)]), "boundary")
        self.assertEqual(classify_points([(2, 0), (1, 0)]), "outside")
        self.assertEqual(classify_points([(0, 0)]), "boundary")
        self.assertEqual(classify_points([(3, 4)]), "outside")
        self.assertEqual(classify_points([(0, 0), (5, 5)]), "boundary")

    def test_collinear_opposite_with_offline(self):
        # segment through origin plus an off-line point: still boundary
        self.assertEqual(classify_points([(1, 0), (-2, 0), (0, 3)]), "boundary")
        # adding a point on the other side absorbs
        self.assertEqual(
            classify_points([(1, 0), (-2, 0), (0, 3), (1, -1)]), "interior")


class TestCensusVsBrute(unittest.TestCase):
    def check(self, steps, n):
        row = census(steps, n)[-1]
        brute = brute_counts(steps, n)
        self.assertEqual(row["outside"], brute["outside"])
        self.assertEqual(row["boundary"], brute["boundary"])
        self.assertEqual(row["interior"], brute["interior"])
        self.assertEqual(row["outside"] + row["boundary"] + row["interior"],
                         row["total"])

    def test_diag(self):
        for n in (1, 2, 5, 7, 8):
            self.check(DIAG, n)

    def test_axis(self):
        self.check(AXIS, 7)

    def test_king8(self):
        self.check(KING8, 5)

    def test_lazy_atom(self):
        self.check(lazy_diag(2), 6)

    def test_weighted(self):
        self.check(WEIGHTED_DIAG, 6)


class TestInvariance(unittest.TestCase):
    def test_linear_images_of_diag_coincide(self):
        # AXIS, STRETCH and ROOK2 are invertible linear images of DIAG
        # (resp. of each other); origin-vs-hull is a linear invariant, so
        # all three category counts must agree exactly at every n.
        base = census(DIAG, 12)
        for steps in (AXIS, STRETCH, ROOK2):
            rows = census(steps, 12)
            for r0, r1 in zip(base, rows):
                self.assertEqual(
                    (r0["outside"], r0["boundary"], r0["interior"]),
                    (r1["outside"], r1["boundary"], r1["interior"]))

    def test_covariances_differ_despite_invariance(self):
        self.assertEqual(covariance(DIAG), (Fraction(1), Fraction(0), Fraction(1)))
        self.assertEqual(covariance(STRETCH), (Fraction(4), Fraction(0), Fraction(1)))


class TestKnownValues(unittest.TestCase):
    def test_n1_diag(self):
        # S_1 is a single nonzero point: origin always outside
        row = census(DIAG, 1)[-1]
        self.assertEqual(probs(row), (Fraction(1), Fraction(0), Fraction(0)))

    def test_n2_diag(self):
        # S_2 = 0 with prob 1/4 (boundary via hit), opposite-ray segment
        # never happens at n=2 for diag steps; check against brute force
        row = census(DIAG, 2)[-1]
        self.assertEqual(row["boundary"], 4)   # 4 of 16 paths return to 0
        self.assertEqual(row["interior"], 0)

    def test_interior_monotone_and_outside_vanishes(self):
        rows = census(DIAG, 14)
        interiors = [float(probs(r)[2]) for r in rows]
        self.assertEqual(interiors, sorted(interiors))
        self.assertLess(float(probs(rows[-1])[0]), float(probs(rows[3])[0]))

    def test_lazy_atom_kills_outside_at_n1(self):
        # P[S_1 = 0] = w/(w+4): those paths are boundary, never outside
        row = census(lazy_diag(4), 1)[-1]
        self.assertEqual(probs(row)[1], Fraction(1, 2))
        self.assertEqual(probs(row)[0], Fraction(1, 2))


class TestReturnAndD(unittest.TestCase):
    def test_diag_return_probs(self):
        p = return_probs(DIAG, 6)
        self.assertAlmostEqual(p[1], 0.0)
        self.assertAlmostEqual(p[2], 0.25)
        self.assertAlmostEqual(p[4], (6 / 16) ** 2)
        self.assertAlmostEqual(p[3], 0.0)

    def test_axis_same_return_probs_as_diag(self):
        pd = return_probs(DIAG, 12)
        pa = return_probs(AXIS, 12)
        for a, b in zip(pd, pa):
            self.assertAlmostEqual(a, b, places=12)

    def test_diag_d_value(self):
        D = diag_d()
        self.assertGreater(D, 0.20)
        self.assertLess(D, 0.25)

    def test_d_estimate_close_to_series(self):
        _, est, _ = d_estimate(DIAG, kmax=60)
        self.assertAlmostEqual(est, diag_d(), delta=0.01)

    def test_king9_atom_raises_d(self):
        # king9 has P[S_1=0]=1/9, contributing 1/9 to D alone
        _, est9, _ = d_estimate(KING9, kmax=40)
        self.assertGreater(est9, diag_d())

    def test_asymptotic_ratio_is_exp_d(self):
        out, notint = asymptotic(1000, 0.3)
        self.assertAlmostEqual(notint / out, math.exp(0.3), places=12)


class TestMonteCarlo(unittest.TestCase):
    def test_mc_matches_exact_small_n(self):
        counts, _ = monte_carlo(DIAG, [12], trials=6000, seed=7)
        exact = probs(census(DIAG, 12)[-1])
        for i, cat in enumerate(("outside", "boundary", "interior")):
            self.assertAlmostEqual(counts[12][cat] / 6000, float(exact[i]),
                                   delta=0.025)

    def test_mc_deterministic_seed(self):
        c1, a1 = monte_carlo(DIAG, [64, 256], trials=300, seed=42)
        c2, a2 = monte_carlo(DIAG, [64, 256], trials=300, seed=42)
        self.assertEqual(c1, c2)
        self.assertEqual(a1, a2)

    def test_mc_lazy_hit0_boundary(self):
        # lazy w=4: half the paths start at the origin, so outside <= 1/2
        counts, _ = monte_carlo(lazy_diag(4), [8], trials=2000, seed=3)
        self.assertLessEqual(counts[8]["outside"] / 2000, 0.5)
        exact = probs(census(lazy_diag(4), 8)[-1])
        self.assertAlmostEqual(counts[8]["outside"] / 2000, float(exact[0]),
                               delta=0.04)


if __name__ == "__main__":
    unittest.main()
