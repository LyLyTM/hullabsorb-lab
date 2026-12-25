"""Benchmark tables for hullabsorb-lab.  Run: python3 -m benchmarks.bench"""

import math
import time

from hullabsorblab.core import (
    AXIS, DIAG, DISTRIBUTIONS, KING9, ROOK2, STRETCH,
    asymptotic, census, d_estimate, diag_d, lazy_diag, monte_carlo, probs,
)


def fmt(x, nd=4):
    return f"{x:.{nd}f}"


def main():
    t0 = time.time()
    D_diag = diag_d()
    print(f"D(diag) = {D_diag:.6f}  exp(-D/2)={math.exp(-D_diag/2):.4f} "
          f"exp(+D/2)={math.exp(D_diag/2):.4f}  1-exp(-D)={1-math.exp(-D_diag):.4f}")

    diag_rows = census(DIAG, 22, detail_ns={12, 18, 22})

    print("\n== Table 1: diag exact census vs abstract asymptotic (d=2) ==")
    print(" n  states   P_out    P_bnd    P_int   P_out/asymp  P_notint/asymp"
          "  bnd/notint")
    for r in diag_rows:
        if r["n"] < 4:
            continue
        po, pb, pi = (float(x) for x in probs(r))
        ao, ani = asymptotic(r["n"], D_diag)
        print(f"{r['n']:3d} {r['states']:7d}  {fmt(po)}  {fmt(pb)}  {fmt(pi)}"
              f"    {fmt(po/ao,3)}        {fmt((po+pb)/ani,3)}"
              f"      {fmt(pb/(po+pb),3)}")

    print("\n== Table 2: linear invariance at n=12 (counts must coincide) ==")
    base = diag_rows[11]
    print(f"diag        outside={base['outside']} boundary={base['boundary']} "
          f"interior={base['interior']}")
    for name, steps in [("axis", AXIS), ("stretch(2,1)", STRETCH),
                        ("rook2", ROOK2)]:
        r = census(steps, 12)[-1]
        same = (r["outside"], r["boundary"], r["interior"]) == \
               (base["outside"], base["boundary"], base["interior"])
        print(f"{name:12s} outside={r['outside']} boundary={r['boundary']} "
              f"interior={r['interior']}  identical={same}")

    print("\n== Table 3: step distributions at n=12 (exact) + D estimate ==")
    dist_rows = {"diag": base}
    for name in ["king8", "king9", "hex6", "weighted-diag", "lazy-diag w=1"]:
        dist_rows[name] = census(DISTRIBUTIONS[name], 12)[-1]
    print("dist           P_out   P_bnd   P_int    D_est  exp(-D/2)  bnd/notint"
          "  limit 1-exp(-D)")
    d_ests = {}
    for name, r in dist_rows.items():
        po, pb, pi = (float(x) for x in probs(r))
        if name == "diag":
            d = D_diag
        else:
            _, d, _ = d_estimate(DISTRIBUTIONS[name], kmax=40)
        d_ests[name] = d
        print(f"{name:14s} {fmt(po)}  {fmt(pb)}  {fmt(pi)}  {fmt(d)}"
              f"   {fmt(math.exp(-d/2))}    {fmt(pb/(po+pb),3)}"
              f"       {fmt(1-math.exp(-d),3)}")

    print("\n== Table 4: D partial sums and local-limit tail (kmax=40) ==")
    print("dist           D_partial  D_est    c=lim k*p_k(avg)  P[S_1=0]")
    for name in ["diag", "king8", "king9", "hex6", "weighted-diag",
                 "lazy-diag w=1"]:
        steps = DISTRIBUTIONS[name]
        partial, est, c = d_estimate(steps, kmax=40)
        W = sum(w for _, _, w in steps)
        p1 = sum(w for dx, dy, w in steps if dx == 0 and dy == 0) / W
        print(f"{name:14s}  {fmt(partial)}    {fmt(est)}      {fmt(c,3)}"
              f"          {fmt(p1,3)}")

    print("\n== Table 5: diag boundary decomposition + mean cone spread ==")
    for n in (12, 18, 22):
        r = diag_rows[n - 1]
        det = r["detail"]
        dec = det["boundary_decomp"]
        tot_b = r["boundary"]
        print(f"n={n}: mean spread outside={det['mean_spread_outside_deg']:.1f}deg"
              f" boundary={det['mean_spread_boundary_deg']:.1f}deg; boundary"
              f" shares hit0-only={dec['hit0_only']/tot_b:.3f}"
              f" halfplane={dec['halfplane']/tot_b:.3f}"
              f" hit0+halfplane={dec['hit0_and_halfplane']/tot_b:.3f}"
              f" line={dec['line']/tot_b:.4f} empty={dec['empty']/tot_b:.4f}")

    print("\n== Table 6: diag outside cone-spread buckets (degrees) ==")
    for n in (12, 18, 22):
        r = diag_rows[n - 1]
        buckets = r["detail"]["outside_spread_buckets"]
        shares = [b / r["outside"] for b in buckets]
        print(f"n={n}: " + " ".join(
            f"[{30*i},{30*i+30})={s:.3f}" for i, s in enumerate(shares)))

    print("\n== Table 7: atom at 0 sweep, lazy-diag weight w, n=12 exact ==")
    print(" w   P[S_1=0]  P_out   P_bnd   P_int    D_est")
    for w in (0, 1, 2, 4, 8):
        if w == 0:
            r, d = base, D_diag
        elif w == 1:
            r, d = dist_rows["lazy-diag w=1"], d_ests["lazy-diag w=1"]
        else:
            r = census(lazy_diag(w), 12)[-1]
            _, d, _ = d_estimate(lazy_diag(w), kmax=40)
        po, pb, pi = (float(x) for x in probs(r))
        print(f"{w:2d}    {fmt(w/(w+4),3)}    {fmt(po)}  {fmt(pb)}  {fmt(pi)}"
              f"   {fmt(d)}")

    print("\n== Table 8: absorption (interior) growth, diag exact ==")
    prev = 0.0
    for r in diag_rows:
        if r["n"] % 2 == 0 and r["n"] >= 4:
            pi = float(probs(r)[2])
            print(f"n={r['n']:3d}  P_int={fmt(pi)}  increment/2steps={fmt(pi-prev)}")
            prev = pi

    checkpoints = [64, 256, 1024, 4096, 16384]
    print("\n== Table 9: Monte Carlo diag, large n vs asymptotic ==")
    counts, absorb = monte_carlo(DIAG, checkpoints, trials=4000, seed=20261225)
    for n in checkpoints:
        c = counts[n]
        po, pb = c["outside"] / 4000, c["boundary"] / 4000
        ao, ani = asymptotic(n, D_diag)
        print(f"n={n:6d}  P_out={fmt(po)} (asymp {fmt(ao)}, ratio {fmt(po/ao,3)})"
              f"  P_notint={fmt(po+pb)} (asymp {fmt(ani)},"
              f" ratio {fmt((po+pb)/ani,3)})  bnd/notint="
              f"{fmt(pb/(po+pb),3) if po+pb else float('nan')}")
    absorb_sorted = sorted(absorb)
    if absorb_sorted:
        med = absorb_sorted[len(absorb_sorted) // 2]
        print(f"absorbed by n=16384: {len(absorb)}/4000 trials; "
              f"median absorption time among absorbed = {med}")

    print("\n== Table 10: Monte Carlo king9 (atom 1/9) vs its asymptotic ==")
    d_king9 = d_ests["king9"]
    counts9, _ = monte_carlo(KING9, checkpoints, trials=2000, seed=20261225)
    for n in checkpoints:
        c = counts9[n]
        po, pb = c["outside"] / 2000, c["boundary"] / 2000
        ao, ani = asymptotic(n, d_king9)
        print(f"n={n:6d}  P_out={fmt(po)} (asymp {fmt(ao)}, ratio {fmt(po/ao,3)})"
              f"  P_notint={fmt(po+pb)} (asymp {fmt(ani)},"
              f" ratio {fmt((po+pb)/ani,3)})  bnd/notint="
              f"{fmt(pb/(po+pb),3) if po+pb else float('nan')}")

    print(f"\ntotal benchmark time: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
