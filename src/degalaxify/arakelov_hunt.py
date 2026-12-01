"""Pillar 3: Exact Arakelov Polygon/nd_min Verifier and Conjecture Hunt (Andre & Bost).

Implements:
  1. `exact_nd_min_z`: 100% exact rational Fincke-Pohst + Hodge duality + Gauss/Minkowski
     canonical polygon p_U(0..delta) and nd_min(U) verifier for Z-lattices of rank delta <= 6.
  2. `verify_skew_rank_theorem_delta5`: Exact rational verification of the skew-rank <= 4
     theorem proving d_{wedge^2 U}(1) == p_U(2) at delta = 5.
  3. Three multi-start continuous + evolutionary conjecture hunts with 100% exact rational audit:
       - Hunt 3A: Andre's exterior-power question at delta = 6, c = 2 (skew-rank-6 bivectors)
       - Hunt 3B: Andre's exterior-power question at delta = 5, c = 2 (higher-rank sublattices)
       - Hunt 3C: Bost's tensor semistability conjecture on U tensor U' (3x3 = 9, 4x4 = 16)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import itertools
import math
import time
from typing import Callable, Sequence

import numpy as np
from scipy.optimize import minimize

from .lattice import is_int_symmetric_pd, log_fraction, saturate_z_submodule
from .lll_bkz import bkz_reduce_gram, lll_reduce_gram
from .ring import _bareiss_det_int, _exact_solve_int


# ---------------------------------------------------------------------------
# Exact Rational Matrix Utilities for Low-Rank Z-Lattices (delta <= 16)
# ---------------------------------------------------------------------------

def _frac_mat_to_int_den(G: Sequence[Sequence[Fraction | int]]) -> tuple[list[list[int]], int]:
    d = len(G)
    den = 1
    fracs = [[Fraction(G[i][j]) for j in range(d)] for i in range(d)]
    for i in range(d):
        for j in range(i, d):
            den = math.lcm(den, fracs[i][j].denominator)
    G_int = [[fracs[i][j].numerator * (den // fracs[i][j].denominator) for j in range(d)] for i in range(d)]
    return G_int, den


def _frac_mat_det(G: Sequence[Sequence[Fraction]]) -> Fraction:
    G_int, den = _frac_mat_to_int_den(G)
    d = len(G_int)
    return Fraction(_bareiss_det_int(G_int), den ** d)


def _frac_mat_inv(G: Sequence[Sequence[Fraction]]) -> list[list[Fraction]]:
    G_int, den = _frac_mat_to_int_den(G)
    d = len(G_int)
    inv_cols: list[list[Fraction]] = []
    for c in range(d):
        rhs = [den if r == c else 0 for r in range(d)]
        nums, x_den = _exact_solve_int(G_int, rhs)
        inv_cols.append([Fraction(nums[r], x_den) for r in range(d)])
    return [[inv_cols[c][r] for c in range(d)] for r in range(d)]


def _exact_gso_frac(G: Sequence[Sequence[Fraction]]) -> tuple[list[list[Fraction]], list[Fraction]]:
    """Exact rational LDL^T / Gram-Schmidt factorization G = L^T * diag(B) * L (L unit upper-tri).

    Here L[i][j] = mu_{j, i} for j > i (so v^T G v = sum_{k=0}^{d-1} B[k] * (v[k] + sum_{l>k} L[k][l] v[l])^2).
    """
    d = len(G)
    L = [[Fraction(1) if i == j else Fraction(0) for j in range(d)] for i in range(d)]
    B = [Fraction(0)] * d
    for k in range(d):
        for j in range(k):
            s = G[k][j]
            for i in range(j):
                s -= L[i][k] * L[i][j] * B[i]
            L[j][k] = s / B[j]
        bk = G[k][k]
        for i in range(k):
            bk -= L[i][k] * L[i][k] * B[i]
        if bk <= 0:
            raise ValueError("Matrix is not positive definite in exact GSO")
        B[k] = bk
    return L, B


def _int_quad_form(G_int: list[list[int]], v: Sequence[int]) -> int:
    d = len(v)
    acc = 0
    for i in range(d):
        vi = v[i]
        if not vi:
            continue
        row = G_int[i]
        acc += row[i] * vi * vi
        for j in range(i + 1, d):
            vj = v[j]
            if vj:
                acc += 2 * row[j] * vi * vj
    return acc


def _int_bilinear(G_int: list[list[int]], u: Sequence[int], v: Sequence[int]) -> int:
    d = len(u)
    acc = 0
    for i in range(d):
        ui = u[i]
        if not ui:
            continue
        row = G_int[i]
        for j in range(d):
            vj = v[j]
            if vj:
                acc += ui * row[j] * vj
    return acc


# ---------------------------------------------------------------------------
# 100% Exact Rational Fincke-Pohst Sphere Enumerator (Zero Floating-Point Trust)
# ---------------------------------------------------------------------------

def fincke_pohst_exact_q(
    G: Sequence[Sequence[Fraction]],
    bound_r2: Fraction,
    max_vectors: int = 250_000,
) -> list[tuple[Fraction, tuple[int, ...]]]:
    """100% exact rational Fincke-Pohst enumeration of ALL nonzero v in Z^d (up to +-v)
    with v^T G v <= bound_r2.

    Uses exact Fraction GSO and exact integer isqrt bounds at every node: ZERO floating-point
    operations anywhere in the enumeration tree.
    """
    d = len(G)
    if bound_r2 <= 0 or d == 0:
        return []
    L, B = _exact_gso_frac(G)
    G_int, G_den = _frac_mat_to_int_den(G)

    results: list[tuple[Fraction, tuple[int, ...]]] = []
    v = [0] * d

    def _dfs(k: int, rho_above: Fraction, all_zero_above: bool) -> None:
        if len(results) >= max_vectors:
            return
        rem = bound_r2 - rho_above
        if rem < 0:
            return
        # Exact center c_k = -sum_{l = k+1}^{d-1} L[k][l] * v[l]
        ck = Fraction(0)
        Lk = L[k]
        for l in range(k + 1, d):
            vl = v[l]
            if vl:
                ck -= Lk[l] * vl

        # Exact integer bounds for (v_k - ck)^2 <= rem / B[k]:
        # Write ck = a / b (b > 0), rem / B[k] = p / q (p >= 0, q > 0):
        # |b * v_k - a| <= isqrt((b^2 * p) // q) =: M
        ratio = rem / B[k]
        p, q = ratio.numerator, ratio.denominator
        if p < 0:
            return
        a, b = ck.numerator, ck.denominator
        M = math.isqrt((b * b * p) // q)
        lo = (a - M + b - 1) // b  # exact ceil((a - M) / b)
        hi = (a + M) // b  # exact floor((a + M) / b)

        if all_zero_above:
            lo = max(lo, 1 if k == 0 else 0)
        if lo > hi:
            return

        Bk = B[k]
        if k == 0:
            for val in range(lo, hi + 1):
                v[0] = val
                diff = val - ck
                tot = rho_above + Bk * diff * diff
                if tot <= bound_r2:
                    # Cross-check exact quadratic form
                    q_exact = Fraction(_int_quad_form(G_int, v), G_den)
                    if q_exact <= bound_r2:
                        results.append((q_exact, tuple(v)))
                        if len(results) >= max_vectors:
                            return
            v[0] = 0
        else:
            for val in range(lo, hi + 1):
                v[k] = val
                diff = val - ck
                new_rho = rho_above + Bk * diff * diff
                if new_rho <= bound_r2:
                    _dfs(k - 1, new_rho, all_zero_above and (val == 0))
                    if len(results) >= max_vectors:
                        v[k] = 0
                        return
            v[k] = 0

    _dfs(d - 1, Fraction(0), True)
    results.sort(key=lambda item: item[0])
    return results


def fincke_pohst_fast_float(
    G: np.ndarray,
    bound_r2: float,
    max_vectors: int = 8000,
) -> list[tuple[float, np.ndarray]]:
    """Fast float64 Fincke-Pohst sphere enumeration for optimization inner loop (NOT for audit)."""
    d = G.shape[0]
    if bound_r2 <= 0.0:
        return []
    Gs = 0.5 * (G + G.T)
    try:
        L_low = np.linalg.cholesky(Gs)
    except np.linalg.LinAlgError:
        return []
    R = L_low.T  # R^T R = G
    diag = np.diag(R)
    B = diag * diag
    M_u = R / diag[:, None]

    lim = bound_r2 * (1.0 + 1e-7) + 1e-12
    results: list[tuple[float, np.ndarray]] = []
    v = np.zeros(d, dtype=np.int64)

    def _dfs(k: int, rho_above: float, az_above: bool) -> None:
        if len(results) >= max_vectors:
            return
        rem = lim - rho_above
        if rem < 0.0:
            return
        ck = 0.0
        for l in range(k + 1, d):
            if v[l] != 0:
                ck -= float(M_u[k, l]) * float(v[l])
        rad = math.sqrt(rem / float(B[k]))
        lo = int(math.ceil(ck - rad - 1e-12))
        hi = int(math.floor(ck + rad + 1e-12))
        if az_above:
            lo = max(lo, 1 if k == 0 else 0)
        if lo > hi:
            return
        Bk = float(B[k])
        if k == 0:
            for val in range(lo, hi + 1):
                diff = val - ck
                tot = rho_above + Bk * diff * diff
                if tot <= lim:
                    v[0] = val
                    results.append((tot, v.copy()))
                    if len(results) >= max_vectors:
                        return
            v[0] = 0
        else:
            for val in range(lo, hi + 1):
                diff = val - ck
                nr = rho_above + Bk * diff * diff
                if nr <= lim:
                    v[k] = val
                    _dfs(k - 1, nr, az_above and (val == 0))
                    if len(results) >= max_vectors:
                        v[k] = 0
                        return
            v[k] = 0

    _dfs(d - 1, 0.0, True)
    results.sort(key=lambda x: x[0])
    return results


# ---------------------------------------------------------------------------
# Exact Deterministic `exact_nd_min_z` & Canonical Polygon Verifier (delta <= 6)
# ---------------------------------------------------------------------------

@dataclass
class ExactPolygonZ:
    delta: int
    det_G: Fraction  # exact det(G) = vol(U)^2
    min_det_by_rank: dict[int, Fraction]  # exact m_g = min_{rk W = g} det(G_W)
    hull_vertices: list[tuple[int, Fraction]]  # exact upper concave hull [(g, m_g), ...]
    p_U_float: dict[int, float]  # p_U(g) for g = 0..delta
    d_U_float: dict[int, float]  # d_U(g) = -0.5 * ln(m_g) for g = 0..delta
    nd_min_rank: int  # g* achieving nd_min(U) = m_{g*}^{1 / (2 g*)}
    nd_min_det: Fraction  # exact m_{g*}
    nd_min_float: float
    is_semistable: bool


def _exact_min_rank1_det(G_red: list[list[Fraction]]) -> Fraction:
    d = len(G_red)
    B1 = min(G_red[i][i] for i in range(d))
    vecs = fincke_pohst_exact_q(G_red, B1)
    assert vecs, "Fincke-Pohst failed to find shortest vector"
    return vecs[0][0]


def _exact_min_rank2_det(G_red: list[list[Fraction]], m1: Fraction) -> Fraction:
    """Exact minimum determinant det(G_W) of a rank-2 sublattice W <= (Z^d, G_red).

    By Gauss reduction, any minimal rank-2 sublattice W* has basis (w1, w2) with
    ||w1||^2 <= ||w2||^2 and ||w1||^2 * ||w2||^2 <= (4/3) det(G_{W*}) <= (4/3) B2,
    so both vectors lie in the closed ball ||w||^2 <= (4/3) B2 / m1.
    """
    d = len(G_red)
    G_int, den = _frac_mat_to_int_den(G_red)
    # Tight initial upper bound B2 from all basis pairs (i < j)
    B2_int = min(
        G_int[i][i] * G_int[j][j] - G_int[i][j] * G_int[i][j]
        for i in range(d)
        for j in range(i + 1, d)
    )
    B2 = Fraction(B2_int, den * den)

    # First enumerate short vectors up to slightly tighter ball to tighten B2 before full Gauss ball
    vecs_short = fincke_pohst_exact_q(G_red, min(Fraction(4, 3) * B2 / m1, 4 * m1), max_vectors=4000)
    if len(vecs_short) >= 2:
        top_s = vecs_short[: min(len(vecs_short), 60)]
        for i in range(len(top_s)):
            wi = top_s[i][1]
            ni_int = _int_quad_form(G_int, wi)
            for j in range(i + 1, len(top_s)):
                wj = top_s[j][1]
                nj_int = _int_quad_form(G_int, wj)
                ip = _int_bilinear(G_int, wi, wj)
                det2 = ni_int * nj_int - ip * ip
                if 0 < det2 < B2_int:
                    B2_int = det2
        B2 = Fraction(B2_int, den * den)

    R2_bound = Fraction(4, 3) * B2 / m1
    vecs = fincke_pohst_exact_q(G_red, R2_bound, max_vectors=250_000)
    if len(vecs) >= 250_000:
        raise RuntimeError(f"Exact rank-2 ball too large (>= 250000 vectors); R2={float(R2_bound):.2f}")

    # Convert norms to integer units (multiplied by den)
    norms_int = [_int_quad_form(G_int, v) for _, v in vecs]
    v_list = [v for _, v in vecs]
    best_det2 = B2_int
    # Exact Gauss product pruning: 3 * ni * nj <= 4 * best_det2
    n_v = len(v_list)
    for i in range(n_v):
        ni = norms_int[i]
        if 3 * ni * ni > 4 * best_det2:
            break
        vi = v_list[i]
        for j in range(i + 1, n_v):
            nj = norms_int[j]
            if 3 * ni * nj > 4 * best_det2:
                break
            ip = _int_bilinear(G_int, vi, v_list[j])
            det2 = ni * nj - ip * ip
            if 0 < det2 < best_det2:
                best_det2 = det2
    return Fraction(best_det2, den * den)


def _exact_min_rank3_det(G_red: list[list[Fraction]], m1: Fraction, m2: Fraction) -> Fraction:
    """Exact minimum determinant det(G_W) of a rank-3 sublattice W <= (Z^6, G_red).

    By Minkowski/Gauss reduction in rank 3, a Minkowski-reduced basis (w1, w2, w3) satisfies
    ||w1||^2 <= ||w2||^2 <= ||w3||^2 and ||w1||^2 ||w2||^2 ||w3||^2 <= 2 det(G_W) <= 2 B3,
    with ||w1||^2 ||w2||^2 >= max(m2, m1^2), hence ||w3||^2 <= 2 B3 / max(m2, m1^2).
    """
    d = len(G_red)
    G_int, den = _frac_mat_to_int_den(G_red)

    def _det3_int(a00: int, a01: int, a02: int, a11: int, a12: int, a22: int) -> int:
        return (
            a00 * (a11 * a22 - a12 * a12)
            - a01 * (a01 * a22 - a12 * a02)
            + a02 * (a01 * a12 - a11 * a02)
        )

    B3_int = min(
        _det3_int(G_int[i][i], G_int[i][j], G_int[i][k], G_int[j][j], G_int[j][k], G_int[k][k])
        for i, j, k in itertools.combinations(range(d), 3)
    )
    B3 = Fraction(B3_int, den ** 3)

    # Tighten B3 quickly on shortest vectors
    denom_pair = max(m2, m1 * m1)
    R3_init = min(2 * B3 / denom_pair, 4 * m1)
    vecs_s = fincke_pohst_exact_q(G_red, R3_init, max_vectors=4000)
    top_s = [v for _, v in vecs_s[: min(len(vecs_s), 30)]]
    ns = len(top_s)
    if ns >= 3:
        ip_s = [[_int_bilinear(G_int, top_s[a], top_s[b]) for b in range(ns)] for a in range(ns)]
        for i in range(ns):
            for j in range(i + 1, ns):
                if ip_s[i][i] * ip_s[j][j] - ip_s[i][j] * ip_s[i][j] == 0:
                    continue
                for k in range(j + 1, ns):
                    d3 = _det3_int(ip_s[i][i], ip_s[i][j], ip_s[i][k], ip_s[j][j], ip_s[j][k], ip_s[k][k])
                    if 0 < d3 < B3_int:
                        B3_int = d3
        B3 = Fraction(B3_int, den ** 3)

    R3_bound = 2 * B3 / denom_pair
    vecs = fincke_pohst_exact_q(G_red, R3_bound, max_vectors=250_000)
    if len(vecs) >= 250_000:
        raise RuntimeError(f"Exact rank-3 ball too large (>= 250000 vectors); R3={float(R3_bound):.2f}")

    v_list = [v for _, v in vecs]
    norms_int = [_int_quad_form(G_int, v) for v in v_list]
    n_v = len(v_list)
    best_det3 = B3_int

    # Precompute inner products only for vectors that can participate in (w1, w2, w3)
    for i in range(n_v):
        ni = norms_int[i]
        if ni * ni * ni > 2 * best_det3:
            break
        vi = v_list[i]
        for j in range(i + 1, n_v):
            nj = norms_int[j]
            if ni * nj * nj > 2 * best_det3:
                break
            vj = v_list[j]
            ij = _int_bilinear(G_int, vi, vj)
            det2_ij = ni * nj - ij * ij
            if det2_ij <= 0:
                continue
            for k in range(j + 1, n_v):
                nk = norms_int[k]
                if ni * nj * nk > 2 * best_det3:
                    break
                vk = v_list[k]
                ik = _int_bilinear(G_int, vi, vk)
                jk = _int_bilinear(G_int, vj, vk)
                d3 = _det3_int(ni, ij, ik, nj, jk, nk)
                if 0 < d3 < best_det3:
                    best_det3 = d3
    return Fraction(best_det3, den ** 3)


def _exact_upper_concave_hull(min_det_by_rank: dict[int, Fraction], delta: int) -> list[tuple[int, Fraction]]:
    """Compute exact upper concave hull of (g, d_U(g) = -0.5 ln m_g) for g = 0..delta."""
    hull: list[tuple[int, Fraction]] = []
    for g_c in range(delta + 1):
        r_c = min_det_by_rank[g_c]
        while len(hull) >= 2:
            g_a, r_a = hull[-2]
            g_b, r_b = hull[-1]
            # Pop b iff slope(a->b) <= slope(b->c) iff (r_a/r_b)^(g_c - g_b) <= (r_b/r_c)^(g_b - g_a)
            if (r_a / r_b) ** (g_c - g_b) <= (r_b / r_c) ** (g_b - g_a):
                hull.pop()
            else:
                break
        hull.append((g_c, r_c))
    return hull


def _polygon_enclosing_segment(hull: Sequence[tuple[int, Fraction]], g: int) -> tuple[int, Fraction, int, Fraction]:
    for idx in range(len(hull)):
        gi, ri = hull[idx]
        if gi == g:
            return gi, ri, gi, ri
        if idx + 1 < len(hull):
            gj, rj = hull[idx + 1]
            if gi < g < gj:
                return gi, ri, gj, rj
    raise ValueError(f"Rank {g} outside hull")


def exact_nd_min_z(G_in: Sequence[Sequence[Fraction | int]]) -> ExactPolygonZ:
    """100% exact rational canonical polygon p_U(0..delta) and nd_min(U) for Z-lattice of rank 2 <= delta <= 6."""
    d = len(G_in)
    if not (2 <= d <= 6):
        raise ValueError(f"exact_nd_min_z supports 2 <= delta <= 6, got {d}")

    G_int, G_den = _frac_mat_to_int_den(G_in)
    if not is_int_symmetric_pd(G_int):
        raise ValueError("Input Gram matrix G is not symmetric positive definite")

    # Tight HKZ/BKZ reduction via exact unimodular U in GL_d(Z)
    U, G_red_int = bkz_reduce_gram(G_int, G_den, block_size=d, max_tours=8, delta=0.99)
    G_red = [[Fraction(G_red_int[i][j], G_den) for j in range(d)] for i in range(d)]
    det_G = _frac_mat_det(G_red)

    # Dual lattice G_dual = G_red^{-1}, also HKZ-reduced for Hodge duality!
    G_dual_raw = _frac_mat_inv(G_red)
    Gd_int, Gd_den = _frac_mat_to_int_den(G_dual_raw)
    _, Gd_red_int = bkz_reduce_gram(Gd_int, Gd_den, block_size=d, max_tours=8, delta=0.99)
    G_dual_red = [[Fraction(Gd_red_int[i][j], Gd_den) for j in range(d)] for i in range(d)]

    min_det: dict[int, Fraction] = {0: Fraction(1), d: det_G}

    m1 = _exact_min_rank1_det(G_red)
    min_det[1] = m1

    if d >= 3:
        m1_dual = _exact_min_rank1_det(G_dual_red)
        min_det[d - 1] = det_G * m1_dual

    if d >= 4:
        m2 = _exact_min_rank2_det(G_red, m1)
        min_det[2] = m2

    if d >= 5:
        m1_dual = min_det[d - 1] / det_G
        m2_dual = _exact_min_rank2_det(G_dual_red, m1_dual)
        min_det[d - 2] = det_G * m2_dual

    if d == 6:
        min_det[3] = _exact_min_rank3_det(G_red, min_det[1], min_det[2])

    hull = _exact_upper_concave_hull(min_det, d)

    # Compute float values of d_U(g) and p_U(g)
    d_U_f = {g: -0.5 * log_fraction(min_det[g]) for g in range(d + 1)}
    p_U_f: dict[int, float] = {}
    for g in range(d + 1):
        g1, r1, g2, r2 = _polygon_enclosing_segment(hull, g)
        if g1 == g2:
            p_U_f[g] = -0.5 * log_fraction(r1)
        else:
            t = float(g - g1) / float(g2 - g1)
            p_U_f[g] = (1.0 - t) * (-0.5 * log_fraction(r1)) + t * (-0.5 * log_fraction(r2))

    # Exact nd_min(U) = min_{1 <= g <= d} m_g^(1 / (2g))
    # Compare m_{g1}^(1/g1) < m_{g2}^(1/g2) <=> m_{g1}^{g2} < m_{g2}^{g1}
    best_g = 1
    best_m = min_det[1]
    for g in range(2, d + 1):
        mg = min_det[g]
        if (mg ** best_g) < (best_m ** g):
            best_g = g
            best_m = mg

    is_semi = all((min_det[g] ** d) >= (det_G ** g) for g in range(1, d))
    nd_min_f = math.exp(log_fraction(best_m) / (2.0 * best_g))

    return ExactPolygonZ(
        delta=d,
        det_G=det_G,
        min_det_by_rank=min_det,
        hull_vertices=hull,
        p_U_float=p_U_f,
        d_U_float=d_U_f,
        nd_min_rank=best_g,
        nd_min_det=best_m,
        nd_min_float=nd_min_f,
        is_semistable=is_semi,
    )


# ---------------------------------------------------------------------------
# Exterior Square & Tensor Product Gram Matrices + Exact Rational Comparisons
# ---------------------------------------------------------------------------

def exterior_square_gram_frac(G: Sequence[Sequence[Fraction]]) -> list[list[Fraction]]:
    """Exact Gram matrix of wedge^2 U in basis (e_i ^ e_j : 0 <= i < j < delta)."""
    d = len(G)
    pairs = list(itertools.combinations(range(d), 2))
    m = len(pairs)
    out = [[Fraction(0)] * m for _ in range(m)]
    for a, (i, j) in enumerate(pairs):
        for b in range(a, m):
            k, l = pairs[b]
            val = G[i][k] * G[j][l] - G[i][l] * G[j][k]
            out[a][b] = val
            out[b][a] = val
    return out


def exterior_square_gram_float(G: np.ndarray) -> np.ndarray:
    d = G.shape[0]
    pairs = list(itertools.combinations(range(d), 2))
    m = len(pairs)
    idx_i = np.array([p[0] for p in pairs], dtype=np.int64)
    idx_j = np.array([p[1] for p in pairs], dtype=np.int64)
    G_ext = G[np.ix_(idx_i, idx_i)] * G[np.ix_(idx_j, idx_j)] - G[np.ix_(idx_i, idx_j)] * G[np.ix_(idx_j, idx_i)]
    return 0.5 * (G_ext + G_ext.T)


def tensor_gram_frac(G1: Sequence[Sequence[Fraction]], G2: Sequence[Sequence[Fraction]]) -> list[list[Fraction]]:
    """Exact Kronecker product Gram matrix G1 (x) G2."""
    d1, d2 = len(G1), len(G2)
    out = [[Fraction(0)] * (d1 * d2) for _ in range(d1 * d2)]
    for i1 in range(d1):
        for j1 in range(d1):
            g1 = G1[i1][j1]
            if g1 == 0:
                continue
            for i2 in range(d2):
                for j2 in range(d2):
                    out[i1 * d2 + i2][j1 * d2 + j2] = g1 * G2[i2][j2]
    return out


def bivector_skew_rank_exact(y: Sequence[int], delta: int) -> int:
    """Exact skew-rank (2, 4, or 6) of an integer bivector y in wedge^2 Z^delta."""
    pairs = list(itertools.combinations(range(delta), 2))
    A = [[0] * delta for _ in range(delta)]
    for val, (i, j) in zip(y, pairs):
        A[i][j] = int(val)
        A[j][i] = -int(val)
    # Exact rank via SymPy QQ DomainMatrix
    from sympy import QQ
    from sympy.polys.matrices import DomainMatrix
    _, pivs = DomainMatrix.from_list([[QQ(x) for x in row] for row in A], QQ).rref()
    return len(pivs)


def exact_andre_sublattice_gap(
    poly: ExactPolygonZ,
    G_ext_q: list[list[Fraction]],
    B_cols: list[list[int]],
    c: int = 2,
) -> tuple[bool, float, Fraction, int]:
    """100% exact rational check whether mu(Y) > p_U(c) for saturated Y = sat(col_Z(B_cols)) <= wedge^2 U.

    Returns (violates_strictly, gap_float = mu(Y) - p_U(c), exact_det_Y, rank_Y).
    Exact inequality:
      Let enclosing hull segment at c be (g1, r1, g2, r2) with d_seg = g2 - g1.
      p_U(c) = -ln(r_eff) / (2 * d_seg) where r_eff = r1^(g2 - c) * r2^(c - g1) (or r1 if g1 == g2).
      mu(Y) = -ln(det_Y) / (2 * r)  >  p_U(c)
      <=>  det_Y^(d_seg) < r_eff^r   (if g1 < g2)   or   det_Y < r1^r   (if g1 == g2)!
    """
    B_sat = saturate_z_submodule(B_cols)
    if not B_sat or not B_sat[0]:
        return False, -float("inf"), Fraction(1), 0
    r = len(B_sat[0])
    dim = len(G_ext_q)
    G_int, den = _frac_mat_to_int_den(G_ext_q)
    B_obj = np.array(B_sat, dtype=object)
    G_obj = np.array(G_int, dtype=object)
    GY_int = ((B_obj.T @ G_obj) @ B_obj).tolist()
    det_Y = Fraction(_bareiss_det_int(GY_int), den ** r)
    assert det_Y > 0

    g1, r1, g2, r2 = _polygon_enclosing_segment(poly.hull_vertices, c)
    if g1 == g2:
        violates = det_Y < (r1 ** r)
    else:
        d_seg = g2 - g1
        r_eff = (r1 ** (g2 - c)) * (r2 ** (c - g1))
        violates = (det_Y ** d_seg) < (r_eff ** r)

    mu_Y = -0.5 * log_fraction(det_Y) / float(r)
    gap = mu_Y - poly.p_U_float[c]
    return violates, gap, det_Y, r


def exact_bost_sublattice_gap(
    poly1: ExactPolygonZ,
    poly2: ExactPolygonZ,
    G_tens_q: list[list[Fraction]],
    B_cols: list[list[int]],
) -> tuple[bool, float, Fraction, int]:
    """100% exact rational check whether nd(Y) < nd_min(U1) * nd_min(U2) for saturated Y <= U1 (x) U2.

    Exact inequality:
      nd(Y) = det_Y^(1/(2r)) < m1^(1/(2 g1)) * m2^(1/(2 g2))
      <=>  det_Y^(g1 * g2) < m1^(r * g2) * m2^(r * g1)!
    """
    B_sat = saturate_z_submodule(B_cols)
    if not B_sat or not B_sat[0]:
        return False, -float("inf"), Fraction(1), 0
    r = len(B_sat[0])
    G_int, den = _frac_mat_to_int_den(G_tens_q)
    B_obj = np.array(B_sat, dtype=object)
    G_obj = np.array(G_int, dtype=object)
    GY_int = ((B_obj.T @ G_obj) @ B_obj).tolist()
    det_Y = Fraction(_bareiss_det_int(GY_int), den ** r)
    assert det_Y > 0

    g1, m1 = poly1.nd_min_rank, poly1.nd_min_det
    g2, m2 = poly2.nd_min_rank, poly2.nd_min_det
    violates = (det_Y ** (g1 * g2)) < ((m1 ** (r * g2)) * (m2 ** (r * g1)))

    # Violation objective: -ln nd(Y) + ln nd_min(U1) + ln nd_min(U2) (> 0 iff counterexample!)
    ln_nd_Y = 0.5 * log_fraction(det_Y) / float(r)
    ln_nd_prod = math.log(poly1.nd_min_float) + math.log(poly2.nd_min_float)
    gap = ln_nd_prod - ln_nd_Y
    return violates, gap, det_Y, r


# ---------------------------------------------------------------------------
# Algebraic Seed Lattices & Cholesky Parameterization
# ---------------------------------------------------------------------------

def root_lattice_gram(name: str) -> np.ndarray:
    """Exact Gram matrices of classical root & dual lattices."""
    if name.startswith("A") and name[1:].isdigit():
        n = int(name[1:])
        G = np.full((n, n), 1.0)
        np.fill_diagonal(G, 2.0)
        # Standard A_n Cartan matrix: 2 on diag, -1 on super/sub-diag
        G = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            G[i, i] = 2.0
            if i + 1 < n:
                G[i, i + 1] = -1.0
                G[i + 1, i] = -1.0
        return G
    if name.startswith("D") and name[1:].isdigit():
        n = int(name[1:])
        # D_n basis: e1-e2, e2-e3, ..., e_{n-1}-e_n, e_{n-1}+e_n
        B = np.zeros((n, n), dtype=np.float64)
        for i in range(n - 1):
            B[i, i] = 1.0
            B[i + 1, i] = -1.0
        B[n - 2, n - 1] = 1.0
        B[n - 1, n - 1] = 1.0
        return B.T @ B
    if name == "E6":
        # Standard E6 Cartan Gram matrix (det = 3, strictly semistable, lambda_1^2 = 2!)
        G = np.diag([2.0] * 6)
        edges = [(0, 1), (1, 2), (2, 3), (3, 4), (2, 5)]
        for i, j in edges:
            G[i, j] = -1.0
            G[j, i] = -1.0
        return G
    if name.endswith("*"):
        base = root_lattice_gram(name[:-1])
        return np.linalg.inv(base)
    raise ValueError(f"Unknown root lattice: {name}")


def symplectic_isodual_gram(d: int, rng: np.random.Generator, scale: float = 0.7) -> np.ndarray:
    """Generate a random symplectic isodual Gram matrix G = L^T L with L in Sp_d(R) (d even)."""
    assert d % 2 == 0
    k = d // 2
    # Symplectic Lie algebra sp_d(R): [[A, B], [C, -A^T]] with B, C symmetric
    A = rng.normal(0.0, scale, size=(k, k))
    B = rng.normal(0.0, scale, size=(k, k))
    B = 0.5 * (B + B.T)
    C = rng.normal(0.0, scale, size=(k, k))
    C = 0.5 * (C + C.T)
    X = np.block([[A, B], [C, -A.T]])
    from scipy.linalg import expm
    L = expm(X)
    G = L.T @ L
    return 0.5 * (G + G.T)


def cyclotomic_trace_gram(d: int) -> np.ndarray:
    """Cyclotomic trace / Chebyshev Gram matrix of rank d."""
    if d in (3, 4, 5, 6):
        # Gram of (1, cos(2*pi*j/m), ...) or Z[zeta_{2d+1}]^+: build well-conditioned algebraic Gram
        m = 2 * d + 1
        # Real embeddings of 2 cos(2 pi k / m) for k = 1..d
        M = np.zeros((d, d), dtype=np.float64)
        for r in range(d):
            for c in range(d):
                M[r, c] = 1.0 if c == 0 else 2.0 * math.cos(2.0 * math.pi * c * (r + 1) / float(m))
        G = M.T @ M
        return 0.5 * (G + G.T)
    return np.eye(d)


def _cholesky_params_to_gram(theta: np.ndarray, d: int) -> np.ndarray:
    """Map unconstrained R^(d(d+1)/2 - 1) parameter vector to unit-det PD Gram matrix G = L L^T."""
    L = np.zeros((d, d), dtype=np.float64)
    # First d - 1 entries are log-diagonals; last log-diagonal enforces sum = 0 (det G == 1)
    log_diag = np.empty(d, dtype=np.float64)
    log_diag[: d - 1] = np.clip(theta[: d - 1], -2.2, 2.2)
    log_diag[d - 1] = -float(np.sum(log_diag[: d - 1]))
    np.fill_diagonal(L, np.exp(log_diag))
    idx = d - 1
    for i in range(1, d):
        for j in range(i):
            L[i, j] = float(np.clip(theta[idx], -3.0, 3.0))
            idx += 1
    G = L @ L.T
    return 0.5 * (G + G.T)


def _gram_to_cholesky_params(G: np.ndarray) -> np.ndarray:
    d = G.shape[0]
    Gs = 0.5 * (G + G.T)
    det_g = max(float(np.linalg.det(Gs)), 1e-30)
    Gs = Gs / (det_g ** (1.0 / d))
    L = np.linalg.cholesky(Gs)
    params = np.empty(d * (d + 1) // 2 - 1, dtype=np.float64)
    params[: d - 1] = np.log(np.maximum(np.diag(L)[: d - 1], 1e-12))
    idx = d - 1
    for i in range(1, d):
        for j in range(i):
            params[idx] = L[i, j]
            idx += 1
    return params


def _rationalize_gram(G: np.ndarray, mode: str = "dyadic20") -> list[list[Fraction]]:
    """Rationalize float64 symmetric PD matrix into exact symmetric PD Fraction matrix."""
    d = G.shape[0]
    Gs = 0.5 * (G + G.T)
    if mode == "dyadic20":
        scale = 1 << 20
        Q = [[Fraction(int(round(float(Gs[i, j]) * scale)), scale) for j in range(d)] for i in range(d)]
    elif mode == "dyadic40":
        scale = 1 << 40
        Q = [[Fraction(int(round(float(Gs[i, j]) * scale)), scale) for j in range(d)] for i in range(d)]
    elif mode == "cf1e6":
        Q = [[Fraction(float(Gs[i, j])).limit_denominator(10**6) for j in range(d)] for i in range(d)]
    else:
        raise ValueError(mode)
    # Enforce exact symmetry
    for i in range(d):
        for j in range(i + 1, d):
            Q[j][i] = Q[i][j]
    # Ensure exact PD (tiny ridge if near-boundary)
    G_int, _ = _frac_mat_to_int_den(Q)
    if not is_int_symmetric_pd(G_int):
        for i in range(d):
            Q[i][i] += Fraction(1, 1 << 16)
    return Q


# ---------------------------------------------------------------------------
# Fast Float64 Polygon Estimator (Strictly for Optimization Inner Loop)
# ---------------------------------------------------------------------------

def _fast_lll_float_gram(G: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fast exact-integer-backed LLL on tiny (d <= 16) float64 Gram matrix."""
    d = G.shape[0]
    Gs = 0.5 * (G + G.T)
    max_d = max(float(np.max(np.diag(Gs))), 1e-30)
    sc = float(1 << 28) / max_d
    G_int = np.rint(Gs * sc).astype(np.int64)
    G_int = np.triu(G_int) + np.triu(G_int, 1).T
    eigs = np.linalg.eigvalsh(G_int.astype(np.float64))
    if eigs[0] <= 1.0:
        G_int[np.diag_indices(d)] += int(math.ceil(-eigs[0] + 4.0))
    U, _ = lll_reduce_gram(G_int.tolist(), 1, delta=0.99)
    U_np = np.array(U, dtype=np.int64)
    G_red = U_np.T.astype(np.float64) @ Gs @ U_np.astype(np.float64)
    return U_np, 0.5 * (G_red + G_red.T)


def _fast_polygon_float(G: np.ndarray) -> tuple[dict[int, float], float]:
    """Fast float64 estimate of (p_U(0..d), nd_min(U)) for optimization inner loop (d <= 6)."""
    d = G.shape[0]
    _, G_red = _fast_lll_float_gram(G)
    det_G = max(float(np.linalg.det(G_red)), 1e-300)
    _, G_dual_red = _fast_lll_float_gram(np.linalg.inv(G_red))

    m_det = {0: 1.0, d: det_G}

    # g = 1
    b1 = float(np.min(np.diag(G_red)))
    v1 = fincke_pohst_fast_float(G_red, b1, max_vectors=2000)
    m1 = v1[0][0] if v1 else b1
    m_det[1] = max(m1, 1e-300)

    # g = d - 1
    if d >= 3:
        b1d = float(np.min(np.diag(G_dual_red)))
        v1d = fincke_pohst_fast_float(G_dual_red, b1d, max_vectors=2000)
        m1d = v1d[0][0] if v1d else b1d
        m_det[d - 1] = max(det_G * m1d, 1e-300)

    def _fast_m2(Gm: np.ndarray, m1_loc: float) -> float:
        B2 = min(float(Gm[i, i] * Gm[j, j] - Gm[i, j] ** 2) for i in range(d) for j in range(i + 1, d))
        vecs = fincke_pohst_fast_float(Gm, min((4.0 / 3.0) * B2 / max(m1_loc, 1e-30), 6.0 * B2 / max(m1_loc, 1e-30)), max_vectors=250)
        best = B2
        nv = min(len(vecs), 80)
        if nv >= 2:
            V_mat = np.stack([vecs[i][1].astype(np.float64) for i in range(nv)], axis=1)  # (d, nv)
            GV = Gm @ V_mat
            Gram_v = V_mat.T @ GV
            dg = np.diag(Gram_v)
            det_mat = np.outer(dg, dg) - Gram_v * Gram_v
            # Mask upper triangle and positive determinants
            mask = np.triu(det_mat > 1e-10 * max(B2, 1e-30), k=1)
            if np.any(mask):
                best = min(best, float(np.min(det_mat[mask])))
        return max(best, 1e-300)

    if d >= 4:
        m_det[2] = _fast_m2(G_red, m_det[1])
    if d >= 5:
        m_det[d - 2] = max(det_G * _fast_m2(G_dual_red, m_det[d - 1] / det_G), 1e-300)
    if d == 6:
        B3 = min(float(np.linalg.det(G_red[np.ix_(c, c)])) for c in itertools.combinations(range(6), 3))
        m_det[3] = max(B3, 1e-300)

    # Upper concave hull of (g, -0.5 * ln m_det[g])
    pts = [(g, -0.5 * math.log(m_det[g])) for g in range(d + 1)]
    hull: list[tuple[int, float]] = []
    for g_c, y_c in pts:
        while len(hull) >= 2:
            g_a, y_a = hull[-2]
            g_b, y_b = hull[-1]
            if (y_b - y_a) * (g_c - g_b) <= (y_c - y_b) * (g_b - g_a) + 1e-12:
                hull.pop()
            else:
                break
        hull.append((g_c, y_c))

    p_U: dict[int, float] = {}
    for g in range(d + 1):
        for idx in range(len(hull)):
            if hull[idx][0] == g:
                p_U[g] = hull[idx][1]
                break
            if idx + 1 < len(hull) and hull[idx][0] < g < hull[idx + 1][0]:
                g1, y1 = hull[idx]
                g2, y2 = hull[idx + 1]
                t = float(g - g1) / float(g2 - g1)
                p_U[g] = (1.0 - t) * y1 + t * y2
                break
    nd_min = min(math.exp(math.log(m_det[g]) / (2.0 * g)) for g in range(1, d + 1))
    return p_U, nd_min


# ---------------------------------------------------------------------------
# Three Targeted Conjecture Hunts + Skew-Rank Theorem Verification
# ---------------------------------------------------------------------------

def _evolutionary_polish(
    obj_fn: Callable[[np.ndarray], float],
    x0: np.ndarray,
    rng: np.random.Generator,
    evals: int = 80,
    sigma0: float = 0.25,
) -> tuple[np.ndarray, float]:
    """(1+lambda) / CMA-inspired adaptive evolutionary optimizer + Powell/Nelder-Mead polish."""
    best_x = x0.copy()
    best_val = obj_fn(best_x)
    sigma = sigma0
    dim = len(x0)
    lam = 8
    gens = max(1, evals // lam)

    for _ in range(gens):
        cand_xs = [best_x + rng.normal(0.0, sigma, size=dim) for _ in range(lam)]
        cand_vals = [obj_fn(cx) for cx in cand_xs]
        idx_b = int(np.argmax(cand_vals))
        if cand_vals[idx_b] > best_val + 1e-10:
            # Blend step with small momentum
            best_x = cand_xs[idx_b]
            best_val = cand_vals[idx_b]
            sigma = min(sigma * 1.15, 0.8)
        else:
            sigma *= 0.82
            if sigma < 1e-4:
                break

    # Local derivative-free Nelder-Mead refinement
    try:
        res = minimize(
            lambda x: -obj_fn(x),
            best_x,
            method="Nelder-Mead",
            options={"maxfev": 70, "xatol": 1e-4, "fatol": 1e-6},
        )
        val_nm = -float(res.fun)
        if math.isfinite(val_nm) and val_nm > best_val:
            best_x = res.x
            best_val = val_nm
    except Exception:
        pass
    return best_x, best_val


@dataclass
class AuditRecord:
    label: str
    hunt: str
    exact_violates: bool
    exact_gap: float
    exact_gap_by_mode: dict[str, float]
    sublattice_rank: int
    bivector_skew_rank: int | None
    is_semistable_U: bool
    G_exact_str: str
    witness_cols: list[list[int]]
    details: dict[str, float | int | str | bool] = field(default_factory=dict)


@dataclass
class ConjectureHuntSummary:
    hunt_name: str
    num_starts: int
    counterexample_found: bool
    supremum_exact_gap: float
    tightest_nontrivial_gap: float
    top_audits: list[AuditRecord]
    runtime_s: float
    notes: str = ""


def verify_skew_rank_theorem_delta5(num_instances: int = 25, seed: int = 2026) -> dict[str, object]:
    """Exact rational verification of the skew-rank <= 4 theorem at delta = 5, c = 2:
    every nonzero y in wedge^2 Z^5 has skew-rank <= 4, hence lies in wedge^2 H (rk H = 4),
    so max_y (-ln ||y|| - p_U(2)) <= 0 (and == 0 on rank-2 minimizers) identically.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    seeds_G: list[tuple[str, list[list[Fraction]]]] = [
        ("A5", _rationalize_gram(root_lattice_gram("A5"), "cf1e6")),
        ("D5", _rationalize_gram(root_lattice_gram("D5"), "cf1e6")),
        ("A5*", _rationalize_gram(root_lattice_gram("A5*"), "cf1e6")),
        ("D5*", _rationalize_gram(root_lattice_gram("D5*"), "cf1e6")),
        ("cyc5", _rationalize_gram(cyclotomic_trace_gram(5), "dyadic20")),
    ]
    for i in range(max(0, num_instances - len(seeds_G))):
        th = rng.normal(0.0, 0.45, size=5 * 6 // 2 - 1)
        G_f = _cholesky_params_to_gram(th, 5)
        seeds_G.append((f"rand5_{i}", _rationalize_gram(G_f, "dyadic20")))

    max_exact_gap = -float("inf")
    max_skew_rank = 0
    any_violation = False
    checked = 0

    for label, G_q in seeds_G:
        poly = exact_nd_min_z(G_q)
        G_ext_q = exterior_square_gram_frac(G_q)
        # Find exact shortest bivector of wedge^2 U!
        Ge_int, Ge_den = _frac_mat_to_int_den(G_ext_q)
        U_ext, Ge_red_int = bkz_reduce_gram(Ge_int, Ge_den, block_size=10, max_tours=4)
        Ge_red = [[Fraction(Ge_red_int[i][j], Ge_den) for j in range(10)] for i in range(10)]
        b1 = min(Ge_red[i][i] for i in range(10))
        short_vecs = fincke_pohst_exact_q(Ge_red, b1 * Fraction(5, 4), max_vectors=200)
        U_np = np.array(U_ext, dtype=object)
        for norm2_q, v_red in short_vecs[:8]:
            y_orig = [int(x) for x in (U_np @ np.array(v_red, dtype=object)).tolist()]
            sk = bivector_skew_rank_exact(y_orig, 5)
            max_skew_rank = max(max_skew_rank, sk)
            assert sk <= 4, f"Impossible skew rank {sk} > 4 in wedge^2 Z^5!"
            viol, gap, _, _ = exact_andre_sublattice_gap(poly, G_ext_q, [[x] for x in y_orig], c=2)
            if viol:
                any_violation = True
            if gap > max_exact_gap:
                max_exact_gap = gap
        checked += 1

    return {
        "checked_lattices": checked,
        "max_skew_rank_observed": max_skew_rank,
        "max_exact_gap": max_exact_gap,
        "any_violation": any_violation,
        "theorem_verified": (not any_violation and max_skew_rank <= 4),
        "runtime_s": time.perf_counter() - t0,
    }


def run_hunt_3a_andre_delta6(
    num_starts: int = 36,
    seed: int = 3001,
    time_budget_s: float = 45.0,
) -> ConjectureHuntSummary:
    """Hunt 3A: Andre's exterior-power question at delta = 6, c = 2 (skew-rank-6 bivectors in wedge^2 Z^6).

    Hunts for G in Sym_6^+(R) and skew-rank-6 bivectors y in wedge^2 Z^6 (dim 15) maximizing
    -ln ||y||_{wedge^2 U} - p_U(2) (so > 0 violates Andre's conjecture). Audits top candidates
    in 100% exact rational arithmetic across denominators 2^20, 2^40, and cf1e6.
    """
    t0 = time.perf_counter()
    deadline = t0 + time_budget_s
    rng = np.random.default_rng(seed)

    # Canonical skew-rank-6 bivector templates in wedge^2 Z^6 (pairs ordered lex: (0,1)=0, (2,3)=9, (4,5)=14)
    pairs6 = list(itertools.combinations(range(6), 2))
    p2i = {p: idx for idx, p in enumerate(pairs6)}
    y_templates = []
    # y0 = e0^e1 + e2^e3 + e4^e5, plus sign flips & non-orthogonal skew-rank-6 templates
    for s1, s2 in ((1, 1), (1, -1)):
        y = np.zeros(15, dtype=np.int64)
        y[p2i[(0, 1)]] = 1
        y[p2i[(2, 3)]] = s1
        y[p2i[(4, 5)]] = s2
        y_templates.append(y)
    # y_mix = e0^e1 + e2^e3 + e4^e5 + e0^e2 + e1^e4
    y_m = np.zeros(15, dtype=np.int64)
    y_m[p2i[(0, 1)]] = 1; y_m[p2i[(2, 3)]] = 1; y_m[p2i[(4, 5)]] = 1; y_m[p2i[(0, 2)]] = 1; y_m[p2i[(1, 4)]] = 1
    y_templates.append(y_m)

    def _eval_3a_rk6(theta: np.ndarray) -> float:
        """Directly optimize skew-rank-6 bivectors (unmasked by skew-rank-2 decomposables!)."""
        G = _cholesky_params_to_gram(theta, 6)
        try:
            p_U, _ = _fast_polygon_float(G)
        except Exception:
            return -10.0
        G_ext = exterior_square_gram_float(G)
        best_gap = -10.0
        for yt in y_templates:
            n2 = float(yt @ G_ext @ yt)
            if n2 > 1e-30:
                gap = -0.5 * math.log(n2) - p_U[2]
                if gap > best_gap:
                    best_gap = gap
        return best_gap

    def _eval_3a_general(theta: np.ndarray) -> float:
        """Also check LLL shortest vectors of wedge^2 U in case a non-template skew-rank-6 wins."""
        G = _cholesky_params_to_gram(theta, 6)
        try:
            p_U, _ = _fast_polygon_float(G)
        except Exception:
            return -10.0
        G_ext = exterior_square_gram_float(G)
        best_gap = -10.0
        for yt in y_templates:
            n2 = float(yt @ G_ext @ yt)
            if n2 > 1e-30:
                gap = -0.5 * math.log(n2) - p_U[2]
                if gap > best_gap:
                    best_gap = gap
        U_e, G_e_red = _fast_lll_float_gram(G_ext)
        for c_i in range(min(8, 15)):
            n2 = float(G_e_red[c_i, c_i])
            if n2 > 1e-30:
                gap = -0.5 * math.log(n2) - p_U[2]
                if gap > 1e-6 and gap > best_gap:
                    best_gap = gap
        return best_gap

    # Build diverse starts: I6, Sp6 isodual, root lattices (E6, D6, A6 + duals), cyclotomic, random
    starts: list[tuple[str, np.ndarray, bool]] = []  # (label, theta0, focus_rk6)
    starts.append(("I6", _gram_to_cholesky_params(np.eye(6)), True))
    for name in ("E6", "E6*", "D6", "D6*", "A6", "A6*"):
        G_s = root_lattice_gram(name)
        starts.append((name, _gram_to_cholesky_params(G_s), True))
        starts.append((f"{name}_pert", _gram_to_cholesky_params(G_s) + rng.normal(0.0, 0.14, size=20), True))
    starts.append(("cyc6", _gram_to_cholesky_params(cyclotomic_trace_gram(6)), True))
    for k in range(6):
        starts.append((f"Sp6_{k}", _gram_to_cholesky_params(symplectic_isodual_gram(6, rng, scale=0.45)), True))
    while len(starts) < num_starts:
        idx = len(starts)
        starts.append((f"rand6_{idx}", rng.normal(0.0, 0.45, size=20), (idx % 2 == 0)))

    candidates: list[tuple[float, str, np.ndarray]] = []
    for label, th0, focus_rk6 in starts:
        if time.perf_counter() > deadline * 0.72 + t0 * 0.28:
            break
        fn = _eval_3a_rk6 if focus_rk6 else _eval_3a_general
        v_init = fn(th0)
        candidates.append((v_init, f"{label}_init", th0.copy()))
        th_opt, v_opt = _evolutionary_polish(fn, th0, rng, evals=56, sigma0=0.22)
        candidates.append((v_opt, label, th_opt))

    candidates.sort(key=lambda item: item[0], reverse=True)

    # 100% Exact Rational Audit of top candidates (plus I6, E6, D6, A6 explicitly!)
    top_to_audit: list[tuple[str, np.ndarray]] = []
    seen_lbl: set[str] = set()
    for _, lbl, th in candidates[:8]:
        if lbl not in seen_lbl:
            seen_lbl.add(lbl)
            top_to_audit.append((lbl, th))
    for alg_name in ("I6", "E6", "D6", "A6"):
        if f"{alg_name}_init" not in seen_lbl:
            G_alg = np.eye(6) if alg_name == "I6" else root_lattice_gram(alg_name)
            top_to_audit.append((f"{alg_name}_exact", _gram_to_cholesky_params(G_alg)))

    audits: list[AuditRecord] = []
    sup_gap = -float("inf")
    tightest_rk6_gap = -float("inf")
    found_ce = False

    for lbl, th in top_to_audit:
        G_f = _cholesky_params_to_gram(th, 6)
        base_name = lbl.replace("_init", "").replace("_exact", "")
        if base_name == "I6":
            G_f_use = np.eye(6)
            modes = ("cf1e6",)
        elif base_name in ("E6", "D6", "A6", "E6*", "D6*", "A6*"):
            G_f_use = root_lattice_gram(base_name)
            modes = ("cf1e6",)
        else:
            G_f_use = G_f
            modes = ("dyadic20", "cf1e6", "dyadic40")

        best_rec_for_cand: AuditRecord | None = None
        mode_gaps: dict[str, float] = {}

        for m_idx, mode in enumerate(modes):
            G_q = _rationalize_gram(G_f_use, mode)
            try:
                poly = exact_nd_min_z(G_q)
            except Exception:
                continue
            G_ext_q = exterior_square_gram_frac(G_q)
            Ge_int, Ge_den = _frac_mat_to_int_den(G_ext_q)
            U_ext, Ge_red_int = bkz_reduce_gram(Ge_int, Ge_den, block_size=10, max_tours=4)
            U_ext_np = np.array(U_ext, dtype=object)

            # Gather candidate bivectors: all 15 BKZ basis vectors + pairwise sums/diffs of top 6 + templates
            y_cands: list[list[int]] = []
            for c_i in range(15):
                y_cands.append([int(U_ext[r][c_i]) for r in range(15)])
            for i in range(6):
                for j in range(i + 1, 6):
                    y_cands.append([int(U_ext[r][i] + U_ext[r][j]) for r in range(15)])
                    y_cands.append([int(U_ext[r][i] - U_ext[r][j]) for r in range(15)])
            for yt in y_templates:
                y_cands.append([int(x) for x in yt])

            # Evaluate exact gap on ALL candidates, tracking BOTH overall max AND skew-rank-6 max!
            best_overall = (-float("inf"), False, y_cands[0], 2)
            best_rk6 = (-float("inf"), False, y_templates[0].tolist(), 6)

            for yv in y_cands:
                if all(x == 0 for x in yv):
                    continue
                viol, gap, det_y, _ = exact_andre_sublattice_gap(poly, G_ext_q, [[x] for x in yv], c=2)
                sk = bivector_skew_rank_exact(yv, 6)
                if gap > best_overall[0]:
                    best_overall = (gap, viol, yv, sk)
                if sk == 6 and gap > best_rk6[0]:
                    best_rk6 = (gap, viol, yv, 6)

            # Prefer reporting the violation if any; otherwise report the tightest skew-rank-6 bivector!
            chosen = best_overall if best_overall[1] else best_rk6
            mode_gaps[mode] = chosen[0]

            if m_idx == 0 or chosen[1]:
                best_rec_for_cand = AuditRecord(
                    label=lbl,
                    hunt="3A_andre_delta6_rk1",
                    exact_violates=chosen[1],
                    exact_gap=chosen[0],
                    exact_gap_by_mode=mode_gaps,
                    sublattice_rank=1,
                    bivector_skew_rank=chosen[3],
                    is_semistable_U=poly.is_semistable,
                    G_exact_str=str([[str(x) for x in row] for row in G_q]),
                    witness_cols=[[x] for x in chosen[2]],
                    details={
                        "best_overall_gap": best_overall[0],
                        "best_overall_skew_rank": best_overall[3],
                        "best_rk6_gap": best_rk6[0],
                        "p_U_2": poly.p_U_float[2],
                        "d_U_2": poly.d_U_float[2],
                        "nd_min_U": poly.nd_min_float,
                    },
                )
            if chosen[1]:
                found_ce = True
                break

        if best_rec_for_cand is not None:
            best_rec_for_cand.exact_gap_by_mode = mode_gaps
            audits.append(best_rec_for_cand)
            if best_rec_for_cand.details["best_overall_gap"] > sup_gap:
                sup_gap = float(best_rec_for_cand.details["best_overall_gap"])
            if best_rec_for_cand.details["best_rk6_gap"] > tightest_rk6_gap:
                tightest_rk6_gap = float(best_rec_for_cand.details["best_rk6_gap"])

    audits.sort(key=lambda r: (r.exact_violates, r.exact_gap), reverse=True)
    return ConjectureHuntSummary(
        hunt_name="Hunt 3A: Andre (delta=6, c=2, skew-rank-6 bivectors)",
        num_starts=len(starts),
        counterexample_found=found_ce,
        supremum_exact_gap=sup_gap,
        tightest_nontrivial_gap=tightest_rk6_gap,
        top_audits=audits[:6],
        runtime_s=time.perf_counter() - t0,
        notes=(
            "COUNTEREXAMPLE CERTIFIED IN EXACT Q!"
            if found_ce
            else f"No violation across {len(starts)} starts; tightest exact skew-rank-6 gap = {tightest_rk6_gap:.6f}."
        ),
    )


def run_hunt_3b_andre_delta5_highrank(
    num_starts: int = 32,
    seed: int = 3002,
    time_budget_s: float = 45.0,
) -> ConjectureHuntSummary:
    """Hunt 3B: Andre's exterior-power question at delta = 5, c = 2 (higher-rank sublattices Y <= wedge^2 Z^5, dim 10).

    Maximizes mu(Y) - p_U(2) over sublattices Y of rank r in {2, 3, 4, 5, 6, 7, 8} extracted from
    HKZ/BKZ-10 prefixes of wedge^2 U, dual prefixes (Hodge duality in dim 10), Plucker-isotropic
    subspaces, and fixed entangled subspace templates.
    """
    t0 = time.perf_counter()
    deadline = t0 + time_budget_s
    rng = np.random.default_rng(seed)

    pairs5 = list(itertools.combinations(range(5), 2))
    p2i = {p: idx for idx, p in enumerate(pairs5)}

    # Fixed entangled subspace templates in wedge^2 Z^5 (rank 2, 3, 4, 5)
    # e.g., span(e0^e1 + e2^e3, e0^e2 + e1^e4, e0^e3 + e2^e4, e0^e4 + e1^e3, e1^e2 + e3^e4)
    def _vec5(terms: list[tuple[tuple[int, int], int]]) -> np.ndarray:
        v = np.zeros(10, dtype=np.int64)
        for p, c in terms:
            v[p2i[p]] = c
        return v

    entangled_5 = np.column_stack([
        _vec5([((0, 1), 1), ((2, 3), 1)]),
        _vec5([((0, 2), 1), ((1, 4), 1)]),
        _vec5([((0, 3), 1), ((2, 4), 1)]),
        _vec5([((0, 4), 1), ((1, 3), 1)]),
        _vec5([((1, 2), 1), ((3, 4), 1)]),
    ])
    sub_templates: list[np.ndarray] = [
        entangled_5[:, :2],
        entangled_5[:, :3],
        entangled_5[:, :4],
        entangled_5,
    ]

    def _eval_3b(theta: np.ndarray, penalize_unstable: bool = False) -> float:
        G = _cholesky_params_to_gram(theta, 5)
        try:
            p_U, nd_min = _fast_polygon_float(G)
        except Exception:
            return -10.0
        # For unit-det G, nd(U) = 1.0, so instability penalty = max(0, -ln(nd_min))
        instab_pen = 16.0 * max(0.0, -math.log(max(nd_min, 1e-30))) if penalize_unstable else 0.0
        G_ext = exterior_square_gram_float(G)
        best_gap = -10.0

        # 1. Fixed entangled templates
        for B_t in sub_templates:
            r = B_t.shape[1]
            Gt = B_t.T.astype(np.float64) @ G_ext @ B_t.astype(np.float64)
            sgn, ld = np.linalg.slogdet(0.5 * (Gt + Gt.T))
            if sgn > 0:
                gap = -0.5 * float(ld) / float(r) - p_U[2]
                if gap > best_gap:
                    best_gap = gap

        # 2. LLL prefix sublattices of wedge^2 U of ranks r = 2..8
        _, G_red = _fast_lll_float_gram(G_ext)
        try:
            L = np.linalg.cholesky(G_red)
            log_b = 2.0 * np.log(np.maximum(np.diag(L), 1e-300))
            cum = 0.0
            for r in range(1, 9):
                cum += float(log_b[r - 1])
                if r >= 2:
                    gap = -0.5 * cum / float(r) - p_U[2]
                    if gap > best_gap:
                        best_gap = gap
        except np.linalg.LinAlgError:
            pass
        return best_gap - instab_pen

    starts: list[tuple[str, np.ndarray, bool]] = []
    for name in ("D5", "D5*", "A5", "A5*"):
        Gs = root_lattice_gram(name)
        starts.append((name, _gram_to_cholesky_params(Gs), True))
        starts.append((f"{name}_pert_semi", _gram_to_cholesky_params(Gs) + rng.normal(0.0, 0.12, size=14), True))
        starts.append((f"{name}_pert_free", _gram_to_cholesky_params(Gs) + rng.normal(0.0, 0.20, size=14), False))
    starts.append(("cyc5", _gram_to_cholesky_params(cyclotomic_trace_gram(5)), True))
    while len(starts) < num_starts:
        idx = len(starts)
        starts.append((f"rand5_{idx}", rng.normal(0.0, 0.45, size=14), (idx % 2 == 0)))

    candidates: list[tuple[float, bool, str, np.ndarray]] = []
    for label, th0, pen_semi in starts:
        if time.perf_counter() > deadline * 0.72 + t0 * 0.28:
            break
        fn = lambda x, _ps=pen_semi: _eval_3b(x, penalize_unstable=_ps)
        candidates.append((_eval_3b(th0, pen_semi), pen_semi, f"{label}_init", th0.copy()))
        th_opt, v_opt = _evolutionary_polish(fn, th0, rng, evals=64, sigma0=0.18 if pen_semi else 0.25)
        candidates.append((v_opt, pen_semi, label, th_opt))

    semi_cands = sorted([c for c in candidates if c[1]], key=lambda item: item[0], reverse=True)
    free_cands = sorted([c for c in candidates if not c[1]], key=lambda item: item[0], reverse=True)

    top_to_audit: list[tuple[str, np.ndarray]] = []
    seen_lbl: set[str] = set()
    for _, _, lbl, th in semi_cands[:8]:
        if lbl not in seen_lbl:
            seen_lbl.add(lbl)
            top_to_audit.append((lbl, th))
    for _, _, lbl, th in free_cands[:4]:
        if lbl not in seen_lbl:
            seen_lbl.add(lbl)
            top_to_audit.append((lbl, th))
    for alg_name in ("D5", "D5*", "A5", "A5*", "I5"):
        tag = f"{alg_name}_exact"
        if tag not in seen_lbl and f"{alg_name}_init" not in seen_lbl:
            G_alg = np.eye(5) if alg_name == "I5" else root_lattice_gram(alg_name)
            top_to_audit.append((tag, _gram_to_cholesky_params(G_alg)))

    audits: list[AuditRecord] = []
    sup_gap = -float("inf")
    tightest_semi_gap = -float("inf")
    found_ce = False

    for lbl, th in top_to_audit:
        base_name = lbl.replace("_init", "").replace("_exact", "")
        if base_name in ("D5", "D5*", "A5", "A5*", "I5"):
            G_f_use = np.eye(5) if base_name == "I5" else root_lattice_gram(base_name)
            modes = ("cf1e6",)
        else:
            G_f_use = _cholesky_params_to_gram(th, 5)
            modes = ("dyadic20", "cf1e6", "dyadic40")

        mode_gaps: dict[str, float] = {}
        best_rec: AuditRecord | None = None

        for m_idx, mode in enumerate(modes):
            G_q = _rationalize_gram(G_f_use, mode)
            try:
                poly = exact_nd_min_z(G_q)
            except Exception:
                continue
            G_ext_q = exterior_square_gram_frac(G_q)
            Ge_int, Ge_den = _frac_mat_to_int_den(G_ext_q)
            # Full exact HKZ (BKZ-10 on dim 10!) to extract tightest sublattices of ranks r = 2..8
            U_hkz, _ = bkz_reduce_gram(Ge_int, Ge_den, block_size=10, max_tours=6)

            sub_cands: list[tuple[str, list[list[int]]]] = []
            for r in range(2, 9):
                B_pref = [[int(U_hkz[row][col]) for col in range(r)] for row in range(10)]
                sub_cands.append((f"hkz_prefix_r{r}", B_pref))
            for idx_t, B_t in enumerate(sub_templates):
                sub_cands.append((f"entangled_tmpl{idx_t}_r{B_t.shape[1]}", B_t.tolist()))

            best_sub = (-float("inf"), False, sub_cands[0][1], 2, "none")
            for tag, B_cols in sub_cands:
                viol, gap, _, rk_y = exact_andre_sublattice_gap(poly, G_ext_q, B_cols, c=2)
                if gap > best_sub[0]:
                    best_sub = (gap, viol, B_cols, rk_y, tag)

            mode_gaps[mode] = best_sub[0]
            if m_idx == 0 or best_sub[1]:
                best_rec = AuditRecord(
                    label=lbl,
                    hunt="3B_andre_delta5_highrank",
                    exact_violates=best_sub[1],
                    exact_gap=best_sub[0],
                    exact_gap_by_mode=mode_gaps,
                    sublattice_rank=best_sub[3],
                    bivector_skew_rank=None,
                    is_semistable_U=poly.is_semistable,
                    G_exact_str=str([[str(x) for x in row] for row in G_q]),
                    witness_cols=best_sub[2],
                    details={
                        "best_sub_tag": best_sub[4],
                        "p_U_2": poly.p_U_float[2],
                        "d_U_2": poly.d_U_float[2],
                        "nd_min_U": poly.nd_min_float,
                    },
                )
            if best_sub[1]:
                found_ce = True
                break

        if best_rec is not None:
            best_rec.exact_gap_by_mode = mode_gaps
            audits.append(best_rec)
            if best_rec.exact_gap > sup_gap:
                sup_gap = best_rec.exact_gap
            if best_rec.is_semistable_U and best_rec.exact_gap > tightest_semi_gap:
                tightest_semi_gap = best_rec.exact_gap

    # Present violations first, then strictly semistable extremizers, then general extremizers!
    audits.sort(key=lambda r: (r.exact_violates, r.is_semistable_U, r.exact_gap), reverse=True)
    if tightest_semi_gap == -float("inf"):
        tightest_semi_gap = sup_gap
    return ConjectureHuntSummary(
        hunt_name="Hunt 3B: Andre (delta=5, c=2, higher-rank sublattices r=2..8)",
        num_starts=len(starts),
        counterexample_found=found_ce,
        supremum_exact_gap=sup_gap,
        tightest_nontrivial_gap=tightest_semi_gap,
        top_audits=audits[:8],
        runtime_s=time.perf_counter() - t0,
        notes=(
            "COUNTEREXAMPLE CERTIFIED IN EXACT Q!"
            if found_ce
            else f"No violation across {len(starts)} starts; tightest strictly-semistable rank>=2 gap = {tightest_semi_gap:.6f}."
        ),
    )


def run_hunt_3c_bost_tensor(
    num_starts_3x3: int = 24,
    num_starts_4x4: int = 20,
    seed: int = 3003,
    time_budget_s: float = 55.0,
) -> ConjectureHuntSummary:
    """Hunt 3C: Bost's Tensor Semistability Conjecture on U (x) U' (3x3 = 9 and 4x4 = 16).

    Maximizes -ln nd(Y) + ln nd_min(U) + ln nd_min(U') over pairs (G1, G2) — including
    symmetric (U, U), dual (U, U*), and independent (U, U') — across sublattices Y <= U (x) U'
    of ranks r in {2, 3, 4, 5, 6} extracted via BKZ-10/HKZ on G1 (x) G2.
    """
    t0 = time.perf_counter()
    deadline = t0 + time_budget_s
    rng = np.random.default_rng(seed)

    def _run_dim_pair(d: int, n_starts: int, sub_deadline: float) -> tuple[list[AuditRecord], float, bool]:
        p_dim = d * (d + 1) // 2 - 1

        def _eval_pair(G1: np.ndarray, G2: np.ndarray, penalize_unstable: bool = True) -> float:
            try:
                _, nd1 = _fast_polygon_float(G1)
                _, nd2 = _fast_polygon_float(G2)
            except Exception:
                return -10.0
            ln_prod = math.log(nd1) + math.log(nd2)
            # For unit-det G1, G2, semistable <=> nd1 >= 1 and nd2 >= 1
            instab_pen = (
                16.0 * (max(0.0, -math.log(max(nd1, 1e-30))) + max(0.0, -math.log(max(nd2, 1e-30))))
                if penalize_unstable
                else 0.0
            )
            G_tens = np.kron(G1, G2)
            _, G_red = _fast_lll_float_gram(G_tens)
            best_gap = -10.0
            try:
                L = np.linalg.cholesky(G_red)
                log_b = 2.0 * np.log(np.maximum(np.diag(L), 1e-300))
                cum = 0.0
                for r in range(1, min(7, d * d)):
                    cum += float(log_b[r - 1])
                    if r >= 2:
                        ln_nd_y = 0.5 * cum / float(r)
                        gap = ln_prod - ln_nd_y
                        if gap > best_gap:
                            best_gap = gap
            except np.linalg.LinAlgError:
                pass
            return best_gap - instab_pen

        starts: list[tuple[str, str, np.ndarray, bool]] = []  # (label, pairing_mode, theta, pen_semi)
        alg_names = ("A3", "A3*") if d == 3 else ("D4", "A4", "A4*")
        for nm in alg_names:
            Gs = root_lattice_gram(nm)
            th = _gram_to_cholesky_params(Gs)
            starts.append((f"{d}x{d}_{nm}_self", "self", th, True))
            starts.append((f"{d}x{d}_{nm}_dual", "dual", th, True))
            starts.append((f"{d}x{d}_{nm}_pert_dual", "dual", th + rng.normal(0.0, 0.12, size=p_dim), True))
        th_c = _gram_to_cholesky_params(cyclotomic_trace_gram(d))
        starts.append((f"{d}x{d}_cyc_dual", "dual", th_c, True))
        while len(starts) < n_starts:
            idx = len(starts)
            pen_flag = (idx % 4 != 3)  # 75% strictly targeting the semistable cone!
            if idx % 3 == 0:
                starts.append((f"{d}x{d}_rand_self_{idx}", "self", rng.normal(0.0, 0.35, size=p_dim), pen_flag))
            elif idx % 3 == 1:
                starts.append((f"{d}x{d}_rand_dual_{idx}", "dual", rng.normal(0.0, 0.35, size=p_dim), pen_flag))
            else:
                starts.append((f"{d}x{d}_rand_indep_{idx}", "indep", rng.normal(0.0, 0.35, size=2 * p_dim), pen_flag))

        cands: list[tuple[float, bool, str, str, np.ndarray]] = []
        for lbl, pmode, th0, pen_semi in starts:
            if time.perf_counter() > sub_deadline * 0.72 + t0 * 0.28:
                break

            def _obj(x: np.ndarray, _pm: str = pmode, _ps: bool = pen_semi) -> float:
                if _pm == "self":
                    G1 = _cholesky_params_to_gram(x, d)
                    return _eval_pair(G1, G1, penalize_unstable=_ps)
                if _pm == "dual":
                    G1 = _cholesky_params_to_gram(x, d)
                    return _eval_pair(G1, np.linalg.inv(G1), penalize_unstable=_ps)
                G1 = _cholesky_params_to_gram(x[:p_dim], d)
                G2 = _cholesky_params_to_gram(x[p_dim:], d)
                return _eval_pair(G1, G2, penalize_unstable=_ps)

            cands.append((_obj(th0), pen_semi, f"{lbl}_init", pmode, th0.copy()))
            th_opt, v_opt = _evolutionary_polish(_obj, th0, rng, evals=56, sigma0=0.16 if pen_semi else 0.25)
            cands.append((v_opt, pen_semi, lbl, pmode, th_opt))

        semi_cands = sorted([c for c in cands if c[1]], key=lambda x: x[0], reverse=True)
        free_cands = sorted([c for c in cands if not c[1]], key=lambda x: x[0], reverse=True)
        audits_d: list[AuditRecord] = []
        sup_d = -float("inf")
        semi_sup_d = -float("inf")
        ce_d = False

        # Always include exact algebraic root-lattice pairs (A3xA3, A3xA3*, D4xD4, D4xD4*, A4xA4*, I_dxI_d)!
        seen: set[str] = set()
        audit_queue: list[tuple[str, str, np.ndarray, str | None]] = []
        for _, _, lbl, pmode, th in semi_cands[:6]:
            if lbl not in seen:
                seen.add(lbl)
                audit_queue.append((lbl, pmode, th, None))
        for _, _, lbl, pmode, th in free_cands[:2]:
            if lbl not in seen:
                seen.add(lbl)
                audit_queue.append((lbl, pmode, th, None))
        for nm in (("A3", "I3") if d == 3 else ("D4", "A4", "I4")):
            for pm in (("self", "dual") if not nm.startswith("I") else ("self",)):
                tag = f"{d}x{d}_{nm}_{pm}_exact"
                if tag not in seen:
                    seen.add(tag)
                    G_nm = np.eye(d) if nm.startswith("I") else root_lattice_gram(nm)
                    audit_queue.append((tag, pm, _gram_to_cholesky_params(G_nm), nm))

        for lbl, pmode, th, exact_nm in audit_queue:
            if exact_nm is not None:
                G1_f = np.eye(d) if exact_nm.startswith("I") else root_lattice_gram(exact_nm)
                G2_f = G1_f if pmode == "self" else np.linalg.inv(G1_f)
                modes = ("cf1e6",)
            else:
                if pmode == "self":
                    G1_f = _cholesky_params_to_gram(th, d)
                    G2_f = G1_f
                elif pmode == "dual":
                    G1_f = _cholesky_params_to_gram(th, d)
                    G2_f = np.linalg.inv(G1_f)
                else:
                    G1_f = _cholesky_params_to_gram(th[:p_dim], d)
                    G2_f = _cholesky_params_to_gram(th[p_dim:], d)
                modes = ("dyadic20", "cf1e6")
            mode_gaps: dict[str, float] = {}
            best_rec: AuditRecord | None = None

            for m_idx, mode in enumerate(modes):
                G1_q = _rationalize_gram(G1_f, mode)
                G2_q = G1_q if pmode == "self" else (_frac_mat_inv(G1_q) if pmode == "dual" else _rationalize_gram(G2_f, mode))
                try:
                    poly1 = exact_nd_min_z(G1_q)
                    poly2 = poly1 if pmode == "self" else exact_nd_min_z(G2_q)
                except Exception:
                    continue
                G_tens_q = tensor_gram_frac(G1_q, G2_q)
                Gt_int, Gt_den = _frac_mat_to_int_den(G_tens_q)
                blk = min(10, d * d)
                U_bkz, _ = bkz_reduce_gram(Gt_int, Gt_den, block_size=blk, max_tours=4)

                best_sub = (-float("inf"), False, [[1 if r == c else 0 for c in range(2)] for r in range(d * d)], 2)
                for r_sub in range(2, min(7, d * d)):
                    B_pref = [[int(U_bkz[row][col]) for col in range(r_sub)] for row in range(d * d)]
                    viol, gap, _, rk_y = exact_bost_sublattice_gap(poly1, poly2, G_tens_q, B_pref)
                    if gap > best_sub[0]:
                        best_sub = (gap, viol, B_pref, rk_y)

                mode_gaps[mode] = best_sub[0]
                if m_idx == 0 or best_sub[1]:
                    best_rec = AuditRecord(
                        label=lbl,
                        hunt=f"3C_bost_{d}x{d}",
                        exact_violates=best_sub[1],
                        exact_gap=best_sub[0],
                        exact_gap_by_mode=mode_gaps,
                        sublattice_rank=best_sub[3],
                        bivector_skew_rank=None,
                        is_semistable_U=bool(poly1.is_semistable and poly2.is_semistable),
                        G_exact_str=str([[str(x) for x in row] for row in G1_q]),
                        witness_cols=best_sub[2],
                        details={
                            "dim_pair": f"{d}x{d}",
                            "pairing": pmode,
                            "nd_min_1": poly1.nd_min_float,
                            "nd_min_2": poly2.nd_min_float,
                            "semi_1": poly1.is_semistable,
                            "semi_2": poly2.is_semistable,
                            "G2_exact_str": str([[str(x) for x in row] for row in G2_q]),
                        },
                    )
                if best_sub[1]:
                    ce_d = True
                    break

            if best_rec is not None:
                best_rec.exact_gap_by_mode = mode_gaps
                audits_d.append(best_rec)
                if best_rec.exact_gap > sup_d:
                    sup_d = best_rec.exact_gap
                if best_rec.is_semistable_U and best_rec.exact_gap > semi_sup_d:
                    semi_sup_d = best_rec.exact_gap

        return audits_d, sup_d, semi_sup_d, ce_d

    mid_deadline = t0 + 0.48 * time_budget_s
    audits_3, sup_3, semi_3, ce_3 = _run_dim_pair(3, num_starts_3x3, mid_deadline)
    audits_4, sup_4, semi_4, ce_4 = _run_dim_pair(4, num_starts_4x4, deadline)

    all_audits = audits_3 + audits_4
    # Violations first, then strictly semistable pairs (actual Bost frontier!), then general pairs
    all_audits.sort(key=lambda r: (r.exact_violates, r.is_semistable_U, r.exact_gap), reverse=True)
    sup_all = max(sup_3, sup_4)
    semi_all = max(semi_3, semi_4)
    if semi_all == -float("inf"):
        semi_all = sup_all
    found_ce = ce_3 or ce_4

    return ConjectureHuntSummary(
        hunt_name="Hunt 3C: Bost Tensor Semistability (3x3 = 9 and 4x4 = 16)",
        num_starts=num_starts_3x3 + num_starts_4x4,
        counterexample_found=found_ce,
        supremum_exact_gap=sup_all,
        tightest_nontrivial_gap=semi_all,
        top_audits=all_audits[:10],
        runtime_s=time.perf_counter() - t0,
        notes=(
            "COUNTEREXAMPLE CERTIFIED IN EXACT Q!"
            if found_ce
            else f"No violation across {num_starts_3x3 + num_starts_4x4} starts (semistable 3x3 max={semi_3:.6f}, 4x4 max={semi_4:.6f})."
        ),
    )
